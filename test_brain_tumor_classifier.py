"""Unit tests for brain_tumor_classifier.py.

Each group of tests checks one function or method with normal inputs,
boundary cases and invalid inputs. The tests use a small artificial
dataset, so they run in seconds and need no GPU.

Usage:
    pytest
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from brain_tumor_classifier import (
    CLASS_FOLDERS,
    CLASS_NAMES,
    NUM_CLASSES,
    BrainTumorClassifier,
    BrainTumorClassifierError,
    balance_with_smote,
    build_cnn_model,
    compute_classification_metrics,
    compute_per_class_metrics,
    count_images_per_class,
    diagnose_model_fit,
    find_data_directory,
    find_head_bounding_box,
    get_scan_id,
    is_original_image,
    make_tf_dataset,
    prepare_fine_tuning,
    preprocess_mri_image,
)

SMALL_IMAGE_SIZE = 64
SCANS_PER_CLASS = 10
AUGMENTATION_SUFFIXES = ("BR", "DA", "HF", "RO", "SP", "VF")


# ----------------------------------------------------------------------------
# Test data
# ----------------------------------------------------------------------------


def draw_fake_mri(seed: int) -> np.ndarray:
    """Draw a dark image with a bright oval 'head', like an MRI scan."""
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 20, (120, 120), dtype=np.uint8)
    cv2.ellipse(image, (60, 60), (35, 45), 0, 0, 360, int(rng.integers(120, 220)), -1)
    return image


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Create 10 scans per class, each with its 6 augmented copies (280 images)."""
    root = tmp_path / "mri"
    for class_index, folder in enumerate(CLASS_FOLDERS):
        (root / folder).mkdir(parents=True)
        for scan in range(SCANS_PER_CLASS):
            image = draw_fake_mri(class_index * 100 + scan)
            cv2.imwrite(str(root / folder / f"S_{scan}.jpg"), image)
            for suffix in AUGMENTATION_SUFFIXES:
                cv2.imwrite(str(root / folder / f"S_{scan}_{suffix}_.jpg"), image)
    return root


@pytest.fixture
def classifier(data_dir: Path, tmp_path: Path) -> BrainTumorClassifier:
    """A classifier for the small dataset, writing to a temporary folder."""
    return BrainTumorClassifier(data_dir, output_dir=tmp_path / "outputs", image_size=SMALL_IMAGE_SIZE, weights="none")


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


def test_find_data_directory_finds_class_folders(data_dir: Path) -> None:
    assert find_data_directory((str(data_dir.parent),)) == data_dir


def test_find_data_directory_raises_when_missing(tmp_path: Path) -> None:
    with pytest.raises(BrainTumorClassifierError):
        find_data_directory((str(tmp_path),))


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [
        ("P_100.jpg", "pituitary_tumor/P_100"),
        ("P_100_HF_.jpg", "pituitary_tumor/P_100"),
        ("P_100_br_.jpg", "pituitary_tumor/P_100"),
    ],
)
def test_get_scan_id_removes_suffix(file_name: str, expected: str) -> None:
    assert get_scan_id(Path("pituitary_tumor") / file_name) == expected


def test_get_scan_id_rejects_text() -> None:
    with pytest.raises(BrainTumorClassifierError):
        get_scan_id("P_100.jpg")  # type: ignore[arg-type]


def test_is_original_image() -> None:
    assert is_original_image(Path("normal/N_1.jpg"))
    assert not is_original_image(Path("normal/N_1_VF_.jpg"))


def test_find_head_bounding_box_finds_head() -> None:
    x, y, width, height = find_head_bounding_box(draw_fake_mri(0))  # type: ignore[misc]
    # The oval is centred at (60, 60) with half-widths 35 and 45.
    assert abs(x + width / 2 - 60) <= 3
    assert abs(y + height / 2 - 60) <= 3


def test_find_head_bounding_box_returns_none_for_blank_image() -> None:
    assert find_head_bounding_box(np.zeros((100, 100), np.uint8)) is None


def test_find_head_bounding_box_rejects_color_image() -> None:
    with pytest.raises(BrainTumorClassifierError):
        find_head_bounding_box(np.zeros((100, 100, 3), np.uint8))


def test_preprocess_mri_image_shape_and_type(data_dir: Path) -> None:
    image = preprocess_mri_image(data_dir / "normal" / "S_0.jpg", SMALL_IMAGE_SIZE)
    assert image.shape == (SMALL_IMAGE_SIZE, SMALL_IMAGE_SIZE)
    assert image.dtype == np.uint8


def test_preprocess_mri_image_missing_file(tmp_path: Path) -> None:
    with pytest.raises(BrainTumorClassifierError):
        preprocess_mri_image(tmp_path / "missing.jpg")


def test_preprocess_mri_image_unreadable_file(tmp_path: Path) -> None:
    broken = tmp_path / "broken.jpg"
    broken.write_text("not an image")
    with pytest.raises(BrainTumorClassifierError):
        preprocess_mri_image(broken)


def test_preprocess_mri_image_rejects_tiny_size(data_dir: Path) -> None:
    with pytest.raises(BrainTumorClassifierError):
        preprocess_mri_image(data_dir / "normal" / "S_0.jpg", 8)


def test_count_images_per_class() -> None:
    assert count_images_per_class(np.array([0, 0, 2, 3])) == {
        "glioma": 2,
        "meningioma": 0,
        "normal": 1,
        "pituitary": 1,
    }


def test_count_images_per_class_rejects_2d_input() -> None:
    with pytest.raises(BrainTumorClassifierError):
        count_images_per_class(np.zeros((2, 2), np.int64))


def make_unbalanced_images() -> tuple[np.ndarray, np.ndarray]:
    """Return 20 images each of classes 0, 1, 3 and 8 images of class 2.

    Class 2 has 4 images of brightness 100 and 4 of brightness 200, so every
    SMOTE blend of two class 2 images must lie between 100 and 200.
    """
    rng = np.random.default_rng(0)
    images, labels = [], []
    for label in (0, 1, 3):
        images.append(rng.integers(0, 256, (20, 8, 8), dtype=np.uint8))
        labels += [label] * 20
    images.append(np.full((4, 8, 8), 100, np.uint8))
    images.append(np.full((4, 8, 8), 200, np.uint8))
    labels += [2] * 8
    return np.concatenate(images), np.array(labels, np.int64)


def test_balance_with_smote_balances_all_classes() -> None:
    images, labels = make_unbalanced_images()
    balanced_images, balanced_labels, is_synthetic = balance_with_smote(images, labels)
    assert set(count_images_per_class(balanced_labels).values()) == {20}
    assert is_synthetic.sum() == 12
    assert balanced_images.shape[1:] == images.shape[1:]


def test_balance_with_smote_keeps_originals_unchanged() -> None:
    images, labels = make_unbalanced_images()
    balanced_images, balanced_labels, _ = balance_with_smote(images, labels)
    np.testing.assert_array_equal(balanced_images[: len(images)], images)
    np.testing.assert_array_equal(balanced_labels[: len(labels)], labels)


def test_balance_with_smote_has_no_uint8_wraparound() -> None:
    images, labels = make_unbalanced_images()
    balanced_images, _, is_synthetic = balance_with_smote(images, labels)
    synthetic = balanced_images[is_synthetic]
    assert synthetic.min() >= 100
    assert synthetic.max() <= 200


def test_balance_with_smote_rejects_tiny_class() -> None:
    images, labels = make_unbalanced_images()
    with pytest.raises(BrainTumorClassifierError):
        balance_with_smote(images[:-5], labels[:-5])  # class 2 keeps only 3 images


def test_balance_with_smote_rejects_mismatched_lengths() -> None:
    images, labels = make_unbalanced_images()
    with pytest.raises(BrainTumorClassifierError):
        balance_with_smote(images, labels[:-1])


def test_build_cnn_model_output_shape() -> None:
    model, backbone = build_cnn_model(SMALL_IMAGE_SIZE, weights="none")
    assert model.input_shape == (None, SMALL_IMAGE_SIZE, SMALL_IMAGE_SIZE, 1)
    assert model.output_shape == (None, NUM_CLASSES)
    assert not backbone.trainable


def test_build_cnn_model_rejects_unknown_weights() -> None:
    with pytest.raises(BrainTumorClassifierError):
        build_cnn_model(SMALL_IMAGE_SIZE, weights="unknown")


def test_prepare_fine_tuning_unfreezes_all_but_batchnorm() -> None:
    from tensorflow import keras

    model, backbone = build_cnn_model(SMALL_IMAGE_SIZE, weights="none")
    prepare_fine_tuning(model, backbone, keras.losses.CategoricalCrossentropy(), 100, 2)
    assert backbone.trainable
    for layer in backbone.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            assert not layer.trainable


def test_prepare_fine_tuning_rejects_zero_epochs() -> None:
    from tensorflow import keras

    model, backbone = build_cnn_model(SMALL_IMAGE_SIZE, weights="none")
    with pytest.raises(BrainTumorClassifierError):
        prepare_fine_tuning(model, backbone, keras.losses.CategoricalCrossentropy(), 100, 0)


def test_make_tf_dataset_batches_and_scales() -> None:
    images = np.full((5, 8, 8), 255, np.uint8)
    batch, labels = next(iter(make_tf_dataset(images, np.arange(5) % 4, batch_size=4)))
    assert batch.shape == (4, 8, 8, 1)
    assert float(batch.numpy().max()) == 1.0
    assert labels.shape == (4, NUM_CLASSES)


def test_make_tf_dataset_rejects_mismatched_labels() -> None:
    with pytest.raises(BrainTumorClassifierError):
        make_tf_dataset(np.zeros((5, 8, 8), np.uint8), np.zeros(4, np.int64))


def test_compute_classification_metrics_known_example() -> None:
    labels = np.array([0, 1, 2, 3])
    probabilities = np.array(
        [
            [0.7, 0.2, 0.1, 0.0],
            [0.2, 0.7, 0.1, 0.0],
            [0.0, 0.1, 0.7, 0.2],
            [0.0, 0.1, 0.6, 0.3],  # wrong: class 2 is predicted, class 3 is second
        ]
    )
    overall, per_class, confusion = compute_classification_metrics(labels, probabilities)
    assert overall["accuracy"] == pytest.approx(0.75)
    assert overall["error_rate"] == pytest.approx(0.25)
    assert overall["top_2_accuracy"] == pytest.approx(1.0)
    assert per_class.loc["pituitary", "recall"] == 0.0
    assert confusion[3, 2] == 1
    assert list(per_class.index) == list(CLASS_NAMES)


def test_compute_per_class_metrics_specificity() -> None:
    # Class 0 is predicted for one class-1 image: one false positive for class 0.
    labels = np.array([0, 1, 1, 2, 3])
    per_class, confusion = compute_per_class_metrics(labels, np.eye(4)[[0, 0, 1, 2, 3]])
    assert per_class.loc["glioma", "specificity"] == pytest.approx(3 / 4)
    assert per_class.loc["meningioma", "recall"] == pytest.approx(0.5)
    assert confusion.sum() == len(labels)


def test_compute_per_class_metrics_rejects_mismatch() -> None:
    with pytest.raises(BrainTumorClassifierError):
        compute_per_class_metrics(np.arange(3), np.eye(4))


def test_compute_classification_metrics_perfect_predictions() -> None:
    overall, _, _ = compute_classification_metrics(np.arange(4), np.eye(4))
    for name in ("accuracy", "balanced_accuracy", "f1_macro", "mcc", "roc_auc_macro"):
        assert overall[name] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("labels", "probabilities"),
    [
        (np.array([], np.int64), np.empty((0, 4))),  # empty
        (np.array([0, 1]), np.eye(4)[:3]),  # different lengths
        (np.array([0, 1]), np.eye(3)[:2]),  # wrong number of classes
    ],
)
def test_compute_classification_metrics_invalid_input(labels: np.ndarray, probabilities: np.ndarray) -> None:
    with pytest.raises(BrainTumorClassifierError):
        compute_classification_metrics(labels, probabilities)


@pytest.mark.parametrize(
    ("val_accuracy", "test_accuracy", "verdict"),
    [
        (0.98, 0.98, "good fit"),
        (0.9871, 0.9839, "good fit"),  # the project result
        (0.98, 0.99, "good fit"),  # exactly at the 1-point tolerance
        (0.98, 0.95, "overfitted"),  # test below validation
        (0.95, 0.98, "underfitted"),  # test above validation
    ],
)
def test_diagnose_model_fit(val_accuracy: float, test_accuracy: float, verdict: str) -> None:
    assert diagnose_model_fit(0.99, val_accuracy, test_accuracy)["verdict"] == verdict


@pytest.mark.parametrize(("accuracy", "tolerance"), [(1.5, 0.01), (0.9, -0.01)])
def test_diagnose_model_fit_invalid_input(accuracy: float, tolerance: float) -> None:
    with pytest.raises(BrainTumorClassifierError):
        diagnose_model_fit(0.99, 0.98, accuracy, tolerance)


# ----------------------------------------------------------------------------
# BrainTumorClassifier class
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "settings",
    [{"image_size": 8}, {"fine_tune_epochs": 0}, {"weights": "random"}],
)
def test_classifier_rejects_invalid_settings(data_dir: Path, tmp_path: Path, settings: dict[str, object]) -> None:
    with pytest.raises(BrainTumorClassifierError):
        BrainTumorClassifier(data_dir, output_dir=tmp_path, **settings)  # type: ignore[arg-type]


def test_load_dataset(classifier: BrainTumorClassifier) -> None:
    dataset = classifier.load_dataset()
    assert len(dataset) == len(CLASS_FOLDERS) * SCANS_PER_CLASS * 7
    assert dataset["is_original"].sum() == len(CLASS_FOLDERS) * SCANS_PER_CLASS
    assert set(dataset["class"]) == set(CLASS_NAMES)


def test_load_dataset_missing_folder(tmp_path: Path) -> None:
    classifier = BrainTumorClassifier(tmp_path / "missing", output_dir=tmp_path / "outputs")
    with pytest.raises(BrainTumorClassifierError):
        classifier.load_dataset()


def test_split_dataset_has_no_leakage(classifier: BrainTumorClassifier) -> None:
    classifier.load_dataset()
    dataset = classifier.split_dataset()
    assert dataset.groupby("scan_id")["split"].nunique().max() == 1


def test_split_dataset_fractions_and_stratification(classifier: BrainTumorClassifier) -> None:
    classifier.load_dataset()
    scans = classifier.split_dataset().drop_duplicates("scan_id")
    counts = scans["split"].value_counts()
    assert (counts["train"], counts["val"], counts["test"]) == (32, 4, 4)
    # Every set has one scan per class out of every four: stratified.
    assert (pd.crosstab(scans["split"], scans["class"]).loc["test"] == 1).all()


def test_split_dataset_is_reproducible(classifier: BrainTumorClassifier) -> None:
    classifier.load_dataset()
    first = classifier.split_dataset()["split"].tolist()
    second = classifier.split_dataset()["split"].tolist()
    assert first == second


def test_split_dataset_needs_loaded_dataset(classifier: BrainTumorClassifier) -> None:
    with pytest.raises(BrainTumorClassifierError):
        classifier.split_dataset()


def test_preprocess_images(classifier: BrainTumorClassifier) -> None:
    classifier.load_dataset()
    classifier.split_dataset()
    classifier.preprocess_images()
    assert classifier.images["train"].shape == (32 * 7, SMALL_IMAGE_SIZE, SMALL_IMAGE_SIZE)
    assert len(classifier.labels["test"]) == len(classifier.is_original["test"]) == 4 * 7


def test_preprocess_images_needs_split(classifier: BrainTumorClassifier) -> None:
    classifier.load_dataset()
    with pytest.raises(BrainTumorClassifierError):
        classifier.preprocess_images()


def test_balance_training_set_needs_images(classifier: BrainTumorClassifier) -> None:
    with pytest.raises(BrainTumorClassifierError):
        classifier.balance_training_set()


def test_train_model_needs_balanced_set(classifier: BrainTumorClassifier) -> None:
    with pytest.raises(BrainTumorClassifierError):
        classifier.train_model()


def test_evaluate_model_needs_model(classifier: BrainTumorClassifier) -> None:
    with pytest.raises(BrainTumorClassifierError):
        classifier.evaluate_model()


def test_save_training_results_needs_history(classifier: BrainTumorClassifier) -> None:
    with pytest.raises(BrainTumorClassifierError):
        classifier.save_training_results(1.0)


def test_run_stops_at_failing_step(tmp_path: Path) -> None:
    classifier = BrainTumorClassifier(tmp_path / "missing", output_dir=tmp_path / "outputs")
    with pytest.raises(BrainTumorClassifierError):
        classifier.run()
