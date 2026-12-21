"""Unit tests for brain_tumor_classifier.py.

Run with:
    pytest -q

The tests cover normal inputs, boundary cases and expected errors for every step
that does not need a GPU: the scan-grouped split, leakage detection, OpenCV
preprocessing, SMOTE balancing, the classification metrics and the fit
diagnosis. One test builds the CNN at a small size with random weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

import brain_tumor_classifier as btc

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def make_head_image(size: int = 128, radius: int = 40) -> np.ndarray:
    """Return a synthetic MRI-like image: a bright disc on a dark background."""
    image = np.full((size, size), 10, np.uint8)
    cv2.circle(image, (size // 2, size // 2), radius, 180, thickness=-1)
    return image


def make_images_table(scans_per_class: tuple[int, ...] = (20, 20, 10, 20), copies: int = 2) -> pd.DataFrame:
    """Return a fake images table with several augmented copies per scan."""
    rows = []
    for label, scans in enumerate(scans_per_class):
        for scan in range(scans):
            for copy in range(copies):
                rows.append({"label": label, "scan_id": f"{btc.CLASS_FOLDERS[label]}/S_{scan}", "copy": copy})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


def test_config_accepts_default_values(tmp_path: Path) -> None:
    config = btc.PipelineConfig(data_dir=tmp_path, output_dir=tmp_path / "out")
    assert config.model_path.name == "efficientnetb3_smote_best.keras"


@pytest.mark.parametrize(
    "overrides",
    [
        {"train_fraction": 0.7},  # fractions no longer add up to 1
        {"val_fraction": 0.0, "train_fraction": 0.9},
        {"image_size": 16},
        {"smote_neighbors": 0},
        {"batch_size": 0},
        {"fit_tolerance": -0.1},
    ],
)
def test_config_rejects_invalid_values(tmp_path: Path, overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        btc.PipelineConfig(data_dir=tmp_path, output_dir=tmp_path, **overrides)


# --------------------------------------------------------------------------------------
# Step 1: split
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("file_name", "expected_id", "expected_original"),
    [
        ("P_100.jpg", "pituitary_tumor/P_100", True),
        ("P_100_HF_.jpg", "pituitary_tumor/P_100", False),
        ("P_100_br_.jpg", "pituitary_tumor/P_100", False),
        ("P_HF_100.jpg", "pituitary_tumor/P_HF_100", True),  # suffix only counts at the end
    ],
)
def test_scan_id_groups_augmented_copies(file_name: str, expected_id: str, expected_original: bool) -> None:
    path = Path("pituitary_tumor") / file_name
    assert btc.get_scan_id(path) == expected_id
    assert btc.is_original_image(path) is expected_original


def test_split_keeps_every_scan_in_one_split() -> None:
    split = btc.split_dataset_by_scan(make_images_table())
    btc.validate_no_scan_leakage(split)  # must not raise
    assert split["split"].notna().all()


def test_split_fractions_and_stratification() -> None:
    images = make_images_table(scans_per_class=(100, 100, 50, 100), copies=1)
    split = btc.split_dataset_by_scan(images)
    shares = split["split"].value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.8, abs=0.01)
    assert shares["val"] == pytest.approx(0.1, abs=0.01)
    normal_share = split.groupby("split")["label"].apply(lambda labels: (labels == 2).mean())
    assert normal_share.max() - normal_share.min() < 0.03


def test_split_is_reproducible() -> None:
    images = make_images_table()
    first = btc.split_dataset_by_scan(images, seed=7)
    second = btc.split_dataset_by_scan(images, seed=7)
    pd.testing.assert_series_equal(first["split"], second["split"])


def test_split_rejects_table_without_scan_id() -> None:
    with pytest.raises(ValueError):
        btc.split_dataset_by_scan(pd.DataFrame({"label": [0, 1]}))


def test_leakage_check_detects_shared_scan() -> None:
    leaked = pd.DataFrame({"scan_id": ["a", "a", "b"], "split": ["train", "test", "val"]})
    with pytest.raises(btc.DataLeakageError):
        btc.validate_no_scan_leakage(leaked)


def test_list_images_rejects_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(btc.DatasetError):
        btc.list_dataset_images(tmp_path / "does_not_exist")


def test_list_images_reads_all_classes(tmp_path: Path) -> None:
    for folder in btc.CLASS_FOLDERS:
        (tmp_path / folder).mkdir()
        for name in ("X_1.jpg", "X_1_HF_.jpg"):
            cv2.imwrite(str(tmp_path / folder / name), make_head_image())
    images = btc.list_dataset_images(tmp_path)
    assert len(images) == 2 * btc.NUM_CLASSES
    assert images["is_original"].sum() == btc.NUM_CLASSES


# --------------------------------------------------------------------------------------
# Step 2: OpenCV preprocessing
# --------------------------------------------------------------------------------------


def test_head_box_finds_bright_disc() -> None:
    box = btc.find_head_bounding_box(make_head_image(size=128, radius=40))
    assert box is not None
    x, y, width, height = box
    assert width == pytest.approx(81, abs=6) and height == pytest.approx(81, abs=6)
    assert x == pytest.approx(24, abs=6) and y == pytest.approx(24, abs=6)


def test_head_box_returns_none_for_blank_image() -> None:
    assert btc.find_head_bounding_box(np.zeros((64, 64), np.uint8)) is None


def test_preprocess_returns_square_uint8_image(tmp_path: Path) -> None:
    path = tmp_path / "scan.png"
    cv2.imwrite(str(path), make_head_image(size=200))
    result = btc.preprocess_mri_image(path, image_size=64)
    assert result.shape == (64, 64)
    assert result.dtype == np.uint8


def test_preprocess_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        btc.preprocess_mri_image(tmp_path / "missing.png")


def test_preprocess_rejects_unreadable_file(tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_text("not an image")
    with pytest.raises(ValueError):
        btc.preprocess_mri_image(path)


def test_load_split_rejects_unknown_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        btc.load_split_arrays(tmp_path, "holdout")


def test_load_split_reports_missing_arrays(tmp_path: Path) -> None:
    with pytest.raises(btc.MissingArtifactError):
        btc.load_split_arrays(tmp_path, "train")


# --------------------------------------------------------------------------------------
# Step 3: SMOTE
# --------------------------------------------------------------------------------------


@pytest.fixture
def imbalanced_training_set() -> tuple[np.ndarray, np.ndarray]:
    """Small image set where the normal class (label 2) has half the images."""
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(btc.NUM_CLASSES), [20, 20, 10, 20]).astype(np.int64)
    images = rng.integers(0, 256, size=(len(labels), 16, 16), dtype=np.uint8)
    return images, labels


def test_smote_balances_every_class(imbalanced_training_set: tuple[np.ndarray, np.ndarray]) -> None:
    images, labels = imbalanced_training_set
    balanced_images, balanced_labels, is_synthetic = btc.balance_with_smote(images, labels)
    assert set(btc.count_images_per_class(balanced_labels).values()) == {20}
    assert is_synthetic.sum() == 10
    assert balanced_images.shape == (80, 16, 16) and balanced_images.dtype == np.uint8


def test_smote_keeps_original_images_unchanged(imbalanced_training_set: tuple[np.ndarray, np.ndarray]) -> None:
    images, labels = imbalanced_training_set
    balanced_images, balanced_labels, _ = btc.balance_with_smote(images, labels)
    np.testing.assert_array_equal(balanced_images[: len(images)], images)
    np.testing.assert_array_equal(balanced_labels[: len(labels)], labels)


def test_smote_blends_stay_between_their_source_images() -> None:
    """Blends of 100-valued and 200-valued images must lie in 100-200.

    With uint8 arithmetic, 100 - 200 would wrap around to 156 and push blends
    above 200, which is the bug this test guards against.
    """
    # Three images of each value, so each image's 5 nearest neighbours include the other value.
    minority = np.concatenate([np.full((3, 4, 4), 100), np.full((3, 4, 4), 200)]).astype(np.uint8)
    majority = np.full((20, 4, 4), 50, np.uint8)
    images = np.concatenate([minority, majority])
    labels = np.array([1] * 6 + [0] * 20, dtype=np.int64)
    balanced, balanced_labels, is_synthetic = btc.balance_with_smote(images, labels)
    synthetic = balanced[is_synthetic]
    assert len(synthetic) == 14 and set(balanced_labels[is_synthetic]) == {1}
    assert synthetic.min() >= 100 and synthetic.max() <= 200
    assert len(np.unique(synthetic)) > 2  # real blends, not just copies


def test_smote_rejects_class_smaller_than_neighbors() -> None:
    images = np.zeros((10, 4, 4), np.uint8)
    labels = np.array([0] * 7 + [1] * 3, dtype=np.int64)
    with pytest.raises(ValueError):
        btc.balance_with_smote(images, labels, neighbors=5)


def test_smote_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError):
        btc.balance_with_smote(np.zeros((5, 4, 4), np.uint8), np.zeros(4, np.int64))


# --------------------------------------------------------------------------------------
# Step 5: metrics and fit diagnosis
# --------------------------------------------------------------------------------------


def test_metrics_on_known_predictions() -> None:
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    predicted = np.array([0, 0, 1, 2, 2, 2, 3, 3])  # one meningioma predicted as normal
    probabilities = np.eye(4)[predicted] * 0.9 + 0.025
    probabilities[3] = [0.05, 0.35, 0.55, 0.05]  # the true class is the second most likely
    report = btc.compute_classification_metrics(labels, probabilities)
    assert report.overall["accuracy"] == pytest.approx(7 / 8)
    assert report.overall["error_rate"] == pytest.approx(1 / 8)
    assert report.confusion[1, 2] == 1 and np.trace(report.confusion) == 7
    assert report.per_class.loc["meningioma", "recall"] == pytest.approx(0.5)
    assert report.per_class.loc["normal", "precision"] == pytest.approx(2 / 3)
    assert report.per_class.loc["glioma", "specificity"] == pytest.approx(1.0)
    assert report.overall["top_2_accuracy"] == pytest.approx(1.0)


def test_metrics_for_perfect_predictions() -> None:
    labels = np.array([0, 1, 2, 3])
    report = btc.compute_classification_metrics(labels, np.eye(4))
    for name in ("accuracy", "balanced_accuracy", "f1_macro", "mcc", "cohen_kappa", "roc_auc_macro"):
        assert report.overall[name] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("labels", "probabilities"),
    [
        (np.array([], dtype=np.int64), np.empty((0, 4))),
        (np.array([0, 1]), np.eye(4)[:3]),
        (np.array([0, 1]), np.ones((2, 3)) / 3),
    ],
)
def test_metrics_reject_invalid_inputs(labels: np.ndarray, probabilities: np.ndarray) -> None:
    with pytest.raises(ValueError):
        btc.compute_classification_metrics(labels, probabilities)


@pytest.mark.parametrize(
    ("val_accuracy", "test_accuracy", "verdict"),
    [
        (0.987, 0.984, "good fit"),
        (0.987, 0.960, "overfitted"),
        (0.950, 0.980, "underfitted"),
        (0.980, 0.990, "good fit"),  # exactly at the tolerance
    ],
)
def test_fit_diagnosis(val_accuracy: float, test_accuracy: float, verdict: str) -> None:
    result = btc.diagnose_model_fit(0.999, val_accuracy, test_accuracy)
    assert result["verdict"] == verdict


@pytest.mark.parametrize(("accuracy", "tolerance"), [(1.2, 0.01), (0.9, -0.01)])
def test_fit_diagnosis_rejects_invalid_values(accuracy: float, tolerance: float) -> None:
    with pytest.raises(ValueError):
        btc.diagnose_model_fit(accuracy, 0.9, 0.9, tolerance=tolerance)


# --------------------------------------------------------------------------------------
# Model and pipeline wiring
# --------------------------------------------------------------------------------------


def test_cnn_model_outputs_one_probability_per_class() -> None:
    pytest.importorskip("tensorflow")
    model, backbone = btc.build_cnn_model(64, backbone_name="EfficientNetB0", weights="none")
    assert model.output_shape == (None, btc.NUM_CLASSES)
    assert backbone.trainable is False


def test_cnn_model_rejects_unknown_backbone() -> None:
    pytest.importorskip("tensorflow")
    with pytest.raises(ValueError):
        btc.build_cnn_model(64, backbone_name="NotANetwork", weights="none")


def test_pipeline_rejects_unknown_step(tmp_path: Path) -> None:
    config = btc.PipelineConfig(data_dir=tmp_path, output_dir=tmp_path)
    with pytest.raises(ValueError):
        btc.run_pipeline(config, ["split", "deploy"])


def test_main_returns_error_code_for_missing_dataset(tmp_path: Path) -> None:
    exit_code = btc.main(["--data-dir", str(tmp_path / "missing"), "--output-dir", str(tmp_path), "--steps", "split"])
    assert exit_code == 1
