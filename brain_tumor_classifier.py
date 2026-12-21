"""Brain tumor MRI classification with OpenCV preprocessing, SMOTE and a CNN.

This module runs the complete machine learning workflow for classifying brain MRI
slices into four classes: glioma, meningioma, pituitary tumor and normal.

Pipeline steps, in the order they run:

1. Split: a stratified 80/10/10 split into training, validation and test sets,
   grouped by original scan so augmented copies of one scan never cross splits.
2. Preprocess: OpenCV denoising, head cropping and CLAHE contrast enhancement,
   saved as one NumPy array per split.
3. SMOTE: synthetic minority over-sampling of the training set only.
4. Train: two-phase fine-tuning of an EfficientNetB3 CNN, monitored on the
   validation set.
5. Evaluate: every classification metric on the training, validation and test
   sets, plus an over/underfitting check.

Usage:
    python brain_tumor_classifier.py
    python brain_tumor_classifier.py --steps split preprocess smote
    python brain_tumor_classifier.py --data-dir archive/mri --output-dir outputs
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import cv2
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

if TYPE_CHECKING:
    import tensorflow as tf

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

CLASS_FOLDERS: tuple[str, ...] = ("glioma_tumor", "meningioma_tumor", "normal", "pituitary_tumor")
CLASS_NAMES: tuple[str, ...] = ("glioma", "meningioma", "normal", "pituitary")
NUM_CLASSES = len(CLASS_NAMES)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})

# Each original scan has six augmented copies whose file names end in one of these suffixes.
AUGMENTATION_SUFFIX = re.compile(r"_(BR|DA|HF|RO|SP|VF)_$", re.IGNORECASE)

DEFAULT_SEED = 42
DEFAULT_TRAIN_FRACTION = 0.80
DEFAULT_VAL_FRACTION = 0.10
DEFAULT_TEST_FRACTION = 0.10
DEFAULT_IMAGE_SIZE = 300  # native input size of EfficientNetB3
DEFAULT_SMOTE_NEIGHBORS = 5
DEFAULT_BACKBONE = "EfficientNetB3"
DEFAULT_WEIGHTS = "imagenet"
DEFAULT_BATCH_SIZE = 32
DEFAULT_HEAD_EPOCHS = 5
DEFAULT_FINE_TUNE_EPOCHS = 30
DEFAULT_HEAD_LEARNING_RATE = 1e-3
DEFAULT_FINE_TUNE_LEARNING_RATE = 1e-4
DEFAULT_WEIGHT_DECAY = 1e-5
DEFAULT_LABEL_SMOOTHING = 0.1
DEFAULT_EARLY_STOPPING_PATIENCE = 8
DEFAULT_FIT_TOLERANCE = 0.01  # largest test-vs-validation accuracy gap still counted as a good fit
GAP_DECIMALS = 10

# OpenCV preprocessing parameters
MEDIAN_BLUR_KERNEL = 3
MASK_MEDIAN_BLUR_KERNEL = 5
MASK_GAUSSIAN_KERNEL = (5, 5)
BORDER_WIDTH_PIXELS = 5
THRESHOLD_OFFSET = 15
MORPHOLOGY_KERNEL_SIZE = (7, 7)
MORPHOLOGY_CLOSE_ITERATIONS = 3
MIN_HEAD_AREA_FRACTION = 0.05
CROP_MARGIN_FRACTION = 0.02
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
MAX_PIXEL_VALUE = 255

# CNN architecture parameters
AUGMENT_ROTATION_FACTOR = 0.05  # fraction of a full turn, about 18 degrees
AUGMENT_ZOOM_FACTOR = 0.1
AUGMENT_CONTRAST_FACTOR = 0.1
HEAD_DROPOUT_RATE = 0.4
COSINE_DECAY_ALPHA = 0.02
PREDICTION_BATCH_SIZE = 64

# Numerical and reporting parameters
PROBABILITY_EPSILON = 1e-7
TOP_K = 2
FIGURE_DPI = 120
SYNTHETIC_EXAMPLES_TO_PLOT = 6
COLOR_BEFORE = "#9aa4b1"
COLOR_AFTER = "#2f7fd8"
SPLIT_COLORS: tuple[str, ...] = ("#9aa4b1", "#e0a030", "#2f7fd8")
SPLIT_LABELS = {"train": "training", "val": "validation", "test": "test"}


# --------------------------------------------------------------------------------------
# Exceptions and data containers
# --------------------------------------------------------------------------------------


class BrainTumorPipelineError(Exception):
    """Base class for every error raised by this pipeline."""


class DatasetError(BrainTumorPipelineError):
    """Raised when the dataset is missing, empty or malformed."""


class DataLeakageError(BrainTumorPipelineError):
    """Raised when one scan appears in more than one data split."""


class MissingArtifactError(BrainTumorPipelineError):
    """Raised when a step needs a file that an earlier step has not produced."""


class SplitArrays(NamedTuple):
    """Preprocessed images of one data split.

    Attributes:
        images: Grayscale images with shape (n, size, size) and dtype uint8.
        labels: Integer class labels with shape (n,).
        is_original: True for original scans, False for augmented copies.
    """

    images: NDArray[np.uint8]
    labels: NDArray[np.int64]
    is_original: NDArray[np.bool_]


class ClassificationReport(NamedTuple):
    """Classification metrics for one set of predictions.

    Attributes:
        overall: Metric name mapped to its value for all classes together.
        per_class: One row per class with precision, recall, specificity and more.
        confusion: Confusion matrix, rows are true classes and columns predictions.
    """

    overall: dict[str, float]
    per_class: pd.DataFrame
    confusion: NDArray[np.int64]


@dataclass(frozen=True)
class PipelineConfig:
    """Settings for one run of the pipeline.

    Attributes:
        data_dir: Folder that contains the four class folders.
        output_dir: Folder where every step writes its results.
        seed: Random seed for the split, SMOTE and training.
        train_fraction: Share of scans used for training.
        val_fraction: Share of scans used for validation.
        test_fraction: Share of scans used for testing.
        image_size: Side length in pixels of the preprocessed square images.
        smote_neighbors: Number of nearest neighbours SMOTE interpolates between.
        backbone: Name of the Keras application used as the CNN backbone.
        weights: Pretrained weights for the backbone, or "none" for random weights.
        batch_size: Training batch size.
        head_epochs: Epochs of phase 1, with the backbone frozen.
        fine_tune_epochs: Maximum epochs of phase 2, with the backbone unfrozen.
        fit_tolerance: Largest test-versus-validation accuracy gap counted as a good fit.
    """

    data_dir: Path
    output_dir: Path
    seed: int = DEFAULT_SEED
    train_fraction: float = DEFAULT_TRAIN_FRACTION
    val_fraction: float = DEFAULT_VAL_FRACTION
    test_fraction: float = DEFAULT_TEST_FRACTION
    image_size: int = DEFAULT_IMAGE_SIZE
    smote_neighbors: int = DEFAULT_SMOTE_NEIGHBORS
    backbone: str = DEFAULT_BACKBONE
    weights: str = DEFAULT_WEIGHTS
    batch_size: int = DEFAULT_BATCH_SIZE
    head_epochs: int = DEFAULT_HEAD_EPOCHS
    fine_tune_epochs: int = DEFAULT_FINE_TUNE_EPOCHS
    fit_tolerance: float = DEFAULT_FIT_TOLERANCE

    def __post_init__(self) -> None:
        """Validate the settings as soon as the configuration is created.

        Raises:
            ValueError: If a fraction, size, count or tolerance is out of range.
        """
        fractions = (self.train_fraction, self.val_fraction, self.test_fraction)
        if any(not 0 < value < 1 for value in fractions):
            raise ValueError("Split fractions must each be between 0 and 1.")
        if not np.isclose(sum(fractions), 1.0):
            raise ValueError("Split fractions must add up to 1.")
        if self.image_size < 32:
            raise ValueError("Image size must be at least 32 pixels.")
        if self.smote_neighbors < 1:
            raise ValueError("SMOTE needs at least one neighbour.")
        if min(self.batch_size, self.head_epochs, self.fine_tune_epochs) < 1:
            raise ValueError("Batch size and epoch counts must be positive.")
        if not 0 <= self.fit_tolerance < 1:
            raise ValueError("Fit tolerance must be between 0 and 1.")

    @property
    def split_csv(self) -> Path:
        """Path of the CSV file that records the split of every image."""
        return self.output_dir / "split.csv"

    @property
    def cache_dir(self) -> Path:
        """Folder of the preprocessed PNG images."""
        return self.output_dir / f"preprocessed_{self.image_size}"

    @property
    def array_dir(self) -> Path:
        """Folder of the NumPy arrays of each split."""
        return self.output_dir / "arrays"

    @property
    def figure_dir(self) -> Path:
        """Folder of the saved figures."""
        return self.output_dir / "figures"

    @property
    def metric_dir(self) -> Path:
        """Folder of the saved metric tables."""
        return self.output_dir / "metrics"

    @property
    def model_path(self) -> Path:
        """Path of the best trained model."""
        return self.output_dir / "models" / f"{self.backbone.lower()}_smote_best.keras"

    def create_output_folders(self) -> None:
        """Create every output folder that does not exist yet."""
        for folder in (self.cache_dir, self.array_dir, self.figure_dir, self.metric_dir, self.model_path.parent):
            folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------
# Step 1: stratified split by original scan
# --------------------------------------------------------------------------------------


def find_data_directory(search_roots: Sequence[str] = ("/kaggle/input", ".")) -> Path:
    """Find the folder that holds the four class folders.

    Args:
        search_roots: Folders searched recursively, in order.

    Returns:
        The shortest matching folder path.

    Raises:
        DatasetError: If no folder named after the first class is found.
    """
    for root in search_roots:
        hits = [
            hit
            for hit in glob.glob(os.path.join(root, "**", CLASS_FOLDERS[0]), recursive=True)
            if "preprocessed" not in hit and "outputs" not in hit
        ]
        if hits:
            return Path(os.path.dirname(min(hits, key=len)))
    raise DatasetError(f"No '{CLASS_FOLDERS[0]}' folder found under {', '.join(search_roots)}.")


def get_scan_id(image_path: Path) -> str:
    """Return the ID shared by an original scan and its six augmented copies.

    Args:
        image_path: Path of one image inside its class folder.

    Returns:
        The class folder and file name without augmentation suffix.

    Examples:
        >>> get_scan_id(Path("pituitary_tumor/P_100_HF_.jpg"))
        'pituitary_tumor/P_100'
    """
    return f"{image_path.parent.name}/{AUGMENTATION_SUFFIX.sub('', image_path.stem)}"


def is_original_image(image_path: Path) -> bool:
    """Return True when the image is an original scan, not an augmented copy.

    Args:
        image_path: Path of one image.

    Returns:
        Whether the file name lacks an augmentation suffix.
    """
    return AUGMENTATION_SUFFIX.search(image_path.stem) is None


def list_dataset_images(data_dir: Path) -> pd.DataFrame:
    """List every image of the dataset with its label and scan ID.

    Args:
        data_dir: Folder that contains the four class folders.

    Returns:
        One row per image with columns path, label, class, scan_id and is_original.

    Raises:
        DatasetError: If the folder or one of the class folders has no images.
    """
    if not data_dir.is_dir():
        raise DatasetError(f"Dataset folder not found: {data_dir}")

    rows: list[dict[str, Any]] = []
    for label, folder in enumerate(CLASS_FOLDERS):
        files = sorted(path for path in (data_dir / folder).glob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise DatasetError(f"No images found in {data_dir / folder}")
        rows.extend(
            {
                "path": str(path),
                "label": label,
                "class": CLASS_NAMES[label],
                "scan_id": get_scan_id(path),
                "is_original": is_original_image(path),
            }
            for path in files
        )
    logger.info("Found %d images in %s.", len(rows), data_dir)
    return pd.DataFrame(rows)


def split_dataset_by_scan(
    images: pd.DataFrame,
    *,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Assign every image to the training, validation or test set.

    Scans, not images, are split, stratified by class, so all copies of one scan
    land in the same set and every set keeps the class proportions of the dataset.

    Args:
        images: Output of list_dataset_images().
        val_fraction: Share of scans used for validation.
        test_fraction: Share of scans used for testing.
        seed: Random seed of the split.

    Returns:
        A copy of images with a new column split holding "train", "val" or "test".

    Raises:
        ValueError: If images lacks a required column.
    """
    missing = {"scan_id", "label"} - set(images.columns)
    if missing:
        raise ValueError(f"Images table is missing columns: {sorted(missing)}")

    scans = images.groupby("scan_id")["label"].first()
    scan_ids, labels = scans.index.to_numpy(), scans.to_numpy()
    holdout = val_fraction + test_fraction
    train_ids, rest_ids, _, rest_labels = train_test_split(
        scan_ids, labels, test_size=holdout, stratify=labels, random_state=seed
    )
    val_ids, test_ids = train_test_split(
        rest_ids, test_size=test_fraction / holdout, stratify=rest_labels, random_state=seed
    )
    split_of = {
        **dict.fromkeys(train_ids, "train"),
        **dict.fromkeys(val_ids, "val"),
        **dict.fromkeys(test_ids, "test"),
    }
    result = images.copy()
    result["split"] = result["scan_id"].map(split_of)
    return result


def validate_no_scan_leakage(split_images: pd.DataFrame) -> None:
    """Check that no scan appears in more than one split.

    Args:
        split_images: Output of split_dataset_by_scan().

    Raises:
        DataLeakageError: If a scan ID is found in two splits.
    """
    splits_per_scan = split_images.groupby("scan_id")["split"].nunique()
    leaked = splits_per_scan[splits_per_scan > 1]
    if not leaked.empty:
        raise DataLeakageError(f"{len(leaked)} scans appear in more than one split, e.g. {leaked.index[0]}.")


def run_split_step(config: PipelineConfig) -> pd.DataFrame:
    """Split the dataset, check for leakage and save the split table.

    Args:
        config: Pipeline settings.

    Returns:
        The split table, one row per image.
    """
    images = list_dataset_images(config.data_dir)
    split_images = split_dataset_by_scan(
        images, val_fraction=config.val_fraction, test_fraction=config.test_fraction, seed=config.seed
    )
    validate_no_scan_leakage(split_images)
    split_images.to_csv(config.split_csv, index=False)

    scan_counts = split_images.drop_duplicates("scan_id")["split"].value_counts()
    image_counts = split_images["split"].value_counts()
    for split in SPLIT_NAMES:
        logger.info("%-5s %6d images from %5d scans.", split, image_counts[split], scan_counts[split])
    logger.info("Images per class and split:\n%s", pd.crosstab(split_images["class"], split_images["split"]))
    scans = split_images.drop_duplicates("scan_id")
    class_share = pd.crosstab(scans["class"], scans["split"], normalize="columns").reindex(columns=list(SPLIT_NAMES))
    logger.info("Class share of scans in each split (stratified, so the columns match):\n%s", class_share.round(3))
    return split_images


# --------------------------------------------------------------------------------------
# Step 2: OpenCV preprocessing
# --------------------------------------------------------------------------------------


def find_head_bounding_box(gray_image: NDArray[np.uint8]) -> tuple[int, int, int, int] | None:
    """Locate the head in a grayscale MRI slice.

    The background level is measured on the image border, pixels clearly brighter
    than it form a mask, and the largest outline in the cleaned mask is the head.

    Args:
        gray_image: Grayscale image as a 2D uint8 array.

    Returns:
        Bounding box as (x, y, width, height), or None if no clear head outline is found.
    """
    blurred = cv2.GaussianBlur(cv2.medianBlur(gray_image, MASK_MEDIAN_BLUR_KERNEL), MASK_GAUSSIAN_KERNEL, 0)
    edge = BORDER_WIDTH_PIXELS
    border = np.concatenate(
        [blurred[:edge].ravel(), blurred[-edge:].ravel(), blurred[:, :edge].ravel(), blurred[:, -edge:].ravel()]
    )
    threshold = float(np.median(border)) + THRESHOLD_OFFSET
    _, mask = cv2.threshold(blurred, threshold, MAX_PIXEL_VALUE, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPHOLOGY_KERNEL_SIZE)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=MORPHOLOGY_CLOSE_ITERATIONS)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if width * height < MIN_HEAD_AREA_FRACTION * gray_image.size:
        return None
    return x, y, width, height


def read_grayscale_image(image_path: Path) -> NDArray[np.uint8]:
    """Read an image file as a grayscale uint8 array.

    Args:
        image_path: Path of the image file.

    Returns:
        The image as a 2D uint8 array.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If OpenCV cannot decode the file.
    """
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"OpenCV could not decode the image: {image_path}")
    return np.asarray(image, dtype=np.uint8)


def preprocess_mri_image(image_path: Path, image_size: int = DEFAULT_IMAGE_SIZE) -> NDArray[np.uint8]:
    """Apply the full OpenCV pipeline to one MRI image.

    Steps: grayscale read, median blur, crop to the head, CLAHE contrast
    enhancement and resize to a square image.

    Args:
        image_path: Path of the input image.
        image_size: Side length of the output image in pixels.

    Returns:
        The preprocessed image with shape (image_size, image_size) and dtype uint8.

    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If OpenCV cannot decode the file.
    """
    gray = read_grayscale_image(image_path)

    cleaned = cv2.medianBlur(gray, MEDIAN_BLUR_KERNEL)
    box = find_head_bounding_box(gray)
    if box is not None:
        x, y, width, height = box
        margin = int(CROP_MARGIN_FRACTION * max(gray.shape))
        cleaned = cleaned[max(0, y - margin) : y + height + margin, max(0, x - margin) : x + width + margin]

    # A new CLAHE object per image keeps this function safe to run in parallel threads.
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    enhanced = clahe.apply(cleaned)
    interpolation = cv2.INTER_AREA if max(enhanced.shape) >= image_size else cv2.INTER_CUBIC
    resized = cv2.resize(enhanced, (image_size, image_size), interpolation=interpolation)
    return np.asarray(resized, dtype=np.uint8)


def get_cache_path(image_path: Path, cache_dir: Path) -> Path:
    """Return where the preprocessed version of an image is stored.

    Args:
        image_path: Path of the original image.
        cache_dir: Folder of the preprocessed images.

    Returns:
        Path of the PNG file inside a subfolder named after the class.
    """
    return cache_dir / image_path.parent.name / f"{image_path.stem}.png"


def preprocess_and_cache_image(image_path: Path, cache_dir: Path, image_size: int) -> None:
    """Preprocess one image and save it, unless it is already cached.

    Args:
        image_path: Path of the original image.
        cache_dir: Folder of the preprocessed images.
        image_size: Side length of the output image in pixels.

    Raises:
        OSError: If the preprocessed image cannot be written.
    """
    output_path = get_cache_path(image_path, cache_dir)
    if output_path.exists():
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), preprocess_mri_image(image_path, image_size)):
        raise OSError(f"Could not write {output_path}")


def save_split_arrays(split_images: pd.DataFrame, cache_dir: Path, array_dir: Path) -> None:
    """Stack the preprocessed images of each split into NumPy arrays and save them.

    Args:
        split_images: Output of split_dataset_by_scan().
        cache_dir: Folder of the preprocessed images.
        array_dir: Folder where the arrays are written.
    """
    for split in SPLIT_NAMES:
        part = split_images[split_images["split"] == split]
        images = np.stack([read_grayscale_image(get_cache_path(Path(path), cache_dir)) for path in part["path"]])
        np.save(array_dir / f"{split}_images.npy", images)
        np.save(array_dir / f"{split}_labels.npy", part["label"].to_numpy(np.int64))
        np.save(array_dir / f"{split}_is_original.npy", part["is_original"].to_numpy(bool))
        logger.info("Saved %s array with shape %s (%.2f GB).", split, images.shape, images.nbytes / 1e9)


def load_split_arrays(array_dir: Path, split: str) -> SplitArrays:
    """Load the preprocessed arrays of one split.

    Args:
        array_dir: Folder written by save_split_arrays().
        split: One of "train", "val" or "test".

    Returns:
        The images, labels and original-scan flags of that split.

    Raises:
        ValueError: If split is not a known split name.
        MissingArtifactError: If the arrays have not been created yet.
    """
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split '{split}', expected one of {SPLIT_NAMES}.")
    paths = [array_dir / f"{split}_{name}.npy" for name in ("images", "labels", "is_original")]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise MissingArtifactError(f"Run the preprocess step first; missing {missing[0]}.")
    images, labels, is_original = (np.load(path) for path in paths)
    return SplitArrays(images, labels, is_original)


def run_preprocess_step(config: PipelineConfig) -> None:
    """Preprocess every image with OpenCV and save one array per split.

    Args:
        config: Pipeline settings.

    Raises:
        MissingArtifactError: If the split step has not run yet.
    """
    if not config.split_csv.exists():
        raise MissingArtifactError(f"Run the split step first; missing {config.split_csv}.")
    split_images = pd.read_csv(config.split_csv)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        list(
            pool.map(
                lambda path: preprocess_and_cache_image(Path(path), config.cache_dir, config.image_size),
                split_images["path"],
            )
        )
    logger.info("Preprocessed %d images in %.0f s.", len(split_images), time.perf_counter() - start)
    save_split_arrays(split_images, config.cache_dir, config.array_dir)


# --------------------------------------------------------------------------------------
# Step 3: SMOTE on the training set only
# --------------------------------------------------------------------------------------


def count_images_per_class(labels: NDArray[np.int64]) -> dict[str, int]:
    """Count the images of each class.

    Args:
        labels: Integer class labels.

    Returns:
        Class name mapped to its number of images, in class order.
    """
    return {name: int(np.sum(labels == index)) for index, name in enumerate(CLASS_NAMES)}


def balance_with_smote(
    images: NDArray[np.uint8],
    labels: NDArray[np.int64],
    *,
    neighbors: int = DEFAULT_SMOTE_NEIGHBORS,
    seed: int = DEFAULT_SEED,
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[np.bool_]]:
    """Balance the classes of a training set with SMOTE.

    Each image is flattened to a vector of pixel values. SMOTE creates new images
    for every smaller class by blending a real image with one of its nearest
    neighbours of the same class, until all classes match the largest one.
    Call this on training data only, after the split.

    Args:
        images: Training images with shape (n, size, size) and dtype uint8.
        labels: Training labels with shape (n,).
        neighbors: Number of nearest neighbours SMOTE chooses from.
        seed: Random seed.

    Returns:
        The balanced images and labels, and a mask that is True for synthetic images.
        The original images come first, unchanged.

    Raises:
        ValueError: If the inputs have mismatched lengths, the wrong shape, or a
            class with no more images than neighbors.
    """
    if images.ndim != 3 or len(images) != len(labels):
        raise ValueError("Images must have shape (n, size, size) and match the number of labels.")
    smallest_class = min(count for count in count_images_per_class(labels).values() if count > 0)
    if smallest_class <= neighbors:
        raise ValueError(f"SMOTE needs more than {neighbors} images in every class; smallest has {smallest_class}.")

    count, height, width = images.shape
    smote = SMOTE(sampling_strategy="auto", k_neighbors=neighbors, random_state=seed)
    # Pixels are converted to float first: SMOTE subtracts images, which would wrap around below 0 in uint8.
    flat_balanced, balanced_labels = smote.fit_resample(images.reshape(count, -1).astype(np.float32), labels)
    balanced_images = np.clip(np.rint(flat_balanced), 0, MAX_PIXEL_VALUE).astype(np.uint8)
    is_synthetic = np.arange(len(balanced_labels)) >= count  # imblearn appends new samples after the originals
    return balanced_images.reshape(-1, height, width), balanced_labels.astype(np.int64), is_synthetic


def run_smote_step(config: PipelineConfig) -> None:
    """Balance the training set with SMOTE and save the result.

    Args:
        config: Pipeline settings.
    """
    training = load_split_arrays(config.array_dir, "train")
    before = count_images_per_class(training.labels)
    images, labels, is_synthetic = balance_with_smote(
        training.images, training.labels, neighbors=config.smote_neighbors, seed=config.seed
    )
    after = count_images_per_class(labels)
    np.save(config.array_dir / "train_smote_images.npy", images)
    np.save(config.array_dir / "train_smote_labels.npy", labels)

    for name in CLASS_NAMES:
        logger.info("%-10s %5d -> %5d training images.", name, before[name], after[name])
    logger.info("SMOTE added %d synthetic images. Validation and test sets are unchanged.", is_synthetic.sum())
    plot_smote_class_balance(before, after, config.figure_dir / "smote_class_balance.png")
    plot_synthetic_examples(images, labels, is_synthetic, config.figure_dir / "smote_synthetic_examples.png")


# --------------------------------------------------------------------------------------
# Step 4: CNN model and training
# --------------------------------------------------------------------------------------


def build_cnn_model(
    image_size: int = DEFAULT_IMAGE_SIZE,
    *,
    backbone_name: str = DEFAULT_BACKBONE,
    weights: str = DEFAULT_WEIGHTS,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build the EfficientNet CNN with a new four-class head.

    Grayscale input, light random augmentation, three-channel conversion, the
    pretrained backbone, global average pooling, dropout and a softmax layer.

    Args:
        image_size: Side length of the input images in pixels.
        backbone_name: Name of a model in keras.applications, e.g. "EfficientNetB3".
        weights: "imagenet" for pretrained weights, or "none" for random weights.

    Returns:
        The full model and its backbone. The backbone starts frozen.

    Raises:
        ValueError: If backbone_name is not a Keras application.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    if not hasattr(keras.applications, backbone_name):
        raise ValueError(f"Unknown Keras application: {backbone_name}")

    inputs = keras.Input((image_size, image_size, 1))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(AUGMENT_ROTATION_FACTOR)(x)
    x = layers.RandomZoom(AUGMENT_ZOOM_FACTOR)(x)
    x = layers.RandomContrast(AUGMENT_CONTRAST_FACTOR)(x)
    x = layers.Concatenate()([x, x, x])
    x = layers.Rescaling(float(MAX_PIXEL_VALUE))(x)
    backbone = getattr(keras.applications, backbone_name)(
        include_top=False,
        weights=None if weights == "none" else weights,
        input_shape=(image_size, image_size, 3),
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(HEAD_DROPOUT_RATE)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name=f"{backbone_name.lower()}_mri"), backbone


def make_tf_dataset(
    images: NDArray[np.uint8],
    labels: NDArray[np.int64] | None = None,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    shuffle: bool = False,
    seed: int = DEFAULT_SEED,
) -> tf.data.Dataset:
    """Feed in-memory images to Keras in batches without copying them into the graph.

    Args:
        images: Images with shape (n, size, size) and dtype uint8.
        labels: Integer labels, or None when only predictions are needed.
        batch_size: Number of images per batch.
        shuffle: Whether to reshuffle the images every epoch.
        seed: Random seed of the shuffling.

    Returns:
        A dataset of (images scaled to 0-1, one-hot labels) batches.
    """
    import tensorflow as tf

    label_array = labels if labels is not None else np.zeros(len(images), np.int64)

    def gather_batch(indices: NDArray[np.int64]) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        ordered = np.sort(indices)
        batch = images[ordered].astype(np.float32)[..., None] / np.float32(MAX_PIXEL_VALUE)
        return batch, label_array[ordered].astype(np.int64)

    def load_batch(indices: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        batch, batch_labels = tf.numpy_function(gather_batch, [indices], [tf.float32, tf.int64])
        batch.set_shape([None, images.shape[1], images.shape[2], 1])
        batch_labels.set_shape([None])
        return batch, tf.one_hot(batch_labels, NUM_CLASSES)

    dataset = tf.data.Dataset.range(len(images))
    if shuffle:
        dataset = dataset.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).map(load_batch, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def predict_class_probabilities(model: tf.keras.Model, images: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Predict the class probabilities of every image, in input order.

    Args:
        model: A trained model.
        images: Images with shape (n, size, size) and dtype uint8.

    Returns:
        Probabilities with shape (n, number of classes).
    """
    dataset = make_tf_dataset(images, batch_size=PREDICTION_BATCH_SIZE).map(lambda batch, _: batch)
    return np.asarray(model.predict(dataset, verbose=0), dtype=np.float64)


def set_random_seeds(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow so that runs are repeatable.

    Args:
        seed: Random seed.
    """
    import random

    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_cnn_model(config: PipelineConfig) -> dict[str, list[float]]:
    """Train the CNN in two phases on the SMOTE-balanced training set.

    Phase 1 trains only the new head with the backbone frozen. Phase 2 unfreezes
    the backbone, except its BatchNorm layers, and fine-tunes everything with
    AdamW, a cosine learning-rate decay and label smoothing. Early stopping on
    validation accuracy keeps the best epoch, saved to config.model_path.
    The test set is not used here.

    Args:
        config: Pipeline settings.

    Returns:
        Training history: metric name mapped to one value per epoch.

    Raises:
        MissingArtifactError: If the SMOTE step has not run yet.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    smote_paths = [config.array_dir / f"train_smote_{name}.npy" for name in ("images", "labels")]
    if not all(path.exists() for path in smote_paths):
        raise MissingArtifactError("Run the smote step first.")
    train_images, train_labels = (np.load(path) for path in smote_paths)
    validation = load_split_arrays(config.array_dir, "val")
    logger.info("Training on %d images, validating on %d images.", len(train_labels), len(validation.labels))

    train_data = make_tf_dataset(
        train_images, train_labels, batch_size=config.batch_size, shuffle=True, seed=config.seed
    )
    val_data = make_tf_dataset(validation.images, validation.labels, batch_size=PREDICTION_BATCH_SIZE)
    model, backbone = build_cnn_model(config.image_size, backbone_name=config.backbone, weights=config.weights)
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=DEFAULT_LABEL_SMOOTHING)

    model.compile(optimizer=keras.optimizers.Adam(DEFAULT_HEAD_LEARNING_RATE), loss=loss, metrics=["accuracy"])
    head_history = model.fit(train_data, validation_data=val_data, epochs=config.head_epochs, verbose=2)

    backbone.trainable = True
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    decay_steps = config.fine_tune_epochs * int(np.ceil(len(train_labels) / config.batch_size))
    schedule = keras.optimizers.schedules.CosineDecay(
        DEFAULT_FINE_TUNE_LEARNING_RATE, decay_steps=decay_steps, alpha=COSINE_DECAY_ALPHA
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(schedule, weight_decay=DEFAULT_WEIGHT_DECAY), loss=loss, metrics=["accuracy"]
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=DEFAULT_EARLY_STOPPING_PATIENCE, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(str(config.model_path), monitor="val_accuracy", save_best_only=True),
    ]
    tune_history = model.fit(
        train_data, validation_data=val_data, epochs=config.fine_tune_epochs, callbacks=callbacks, verbose=2
    )
    return {key: head_history.history[key] + tune_history.history.get(key, []) for key in head_history.history}


def run_train_step(config: PipelineConfig) -> None:
    """Train the CNN, then save its history, training curves and a summary.

    Args:
        config: Pipeline settings.
    """
    import tensorflow as tf

    set_random_seeds(config.seed)
    if tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    start = time.perf_counter()
    history = train_cnn_model(config)
    minutes = (time.perf_counter() - start) / 60

    pd.DataFrame(history).rename_axis("epoch").to_csv(config.metric_dir / "training_history.csv")
    plot_training_history(history, config.head_epochs, config.figure_dir / "training_curves.png")
    best_epoch = int(np.argmax(history["val_accuracy"]))
    summary = {
        "backbone": config.backbone,
        "image_size": config.image_size,
        "training_images_after_smote": int(np.load(config.array_dir / "train_smote_labels.npy").size),
        "epochs_run": len(history["accuracy"]),
        "best_epoch": best_epoch + 1,
        "best_val_accuracy": float(history["val_accuracy"][best_epoch]),
        "training_minutes": round(minutes, 1),
    }
    (config.metric_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Training took %.1f min; best epoch %d.", minutes, best_epoch + 1)


# --------------------------------------------------------------------------------------
# Step 5: classification metrics and fit diagnosis
# --------------------------------------------------------------------------------------


def normalize_probabilities(probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
    """Clip probabilities away from 0 and rescale each row to sum to 1.

    Args:
        probabilities: Predicted probabilities with shape (n, number of classes).

    Returns:
        Probabilities safe to use in a logarithm.

    Raises:
        ValueError: If the array is not two-dimensional with one column per class.
    """
    if probabilities.ndim != 2 or probabilities.shape[1] != NUM_CLASSES:
        raise ValueError(f"Probabilities must have shape (n, {NUM_CLASSES}).")
    clipped = np.clip(probabilities.astype(np.float64), PROBABILITY_EPSILON, 1.0)
    return clipped / clipped.sum(axis=1, keepdims=True)


def compute_per_class_metrics(
    true_labels: NDArray[np.int64], probabilities: NDArray[np.float64]
) -> tuple[pd.DataFrame, NDArray[np.int64]]:
    """Compute precision, recall, specificity, F1, ROC-AUC and PR-AUC per class.

    Args:
        true_labels: True class labels.
        probabilities: Normalized predicted probabilities.

    Returns:
        A table with one row per class, and the confusion matrix.
    """
    class_ids = np.arange(NUM_CLASSES)
    predictions = probabilities.argmax(axis=1)
    confusion = confusion_matrix(true_labels, predictions, labels=class_ids)
    true_pos = np.diag(confusion)
    false_pos = confusion.sum(axis=0) - true_pos
    true_neg = confusion.sum() - confusion.sum(axis=1) - false_pos
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, predictions, labels=class_ids, zero_division=0
    )
    specificity = np.divide(true_neg, true_neg + false_pos, out=np.zeros(NUM_CLASSES), where=(true_neg + false_pos) > 0)

    one_hot = label_binarize(true_labels, classes=class_ids)
    roc_auc, pr_auc = np.full(NUM_CLASSES, np.nan), np.full(NUM_CLASSES, np.nan)
    for index in class_ids:
        if 0 < one_hot[:, index].sum() < len(true_labels):  # AUC needs both positives and negatives
            roc_auc[index] = roc_auc_score(one_hot[:, index], probabilities[:, index])
            pr_auc[index] = average_precision_score(one_hot[:, index], probabilities[:, index])

    table = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "support": support,
        },
        index=list(CLASS_NAMES),
    )
    return table, confusion


def compute_classification_metrics(
    true_labels: NDArray[np.int64], probabilities: NDArray[np.float64]
) -> ClassificationReport:
    """Compute every classification metric used in the project.

    Args:
        true_labels: True class labels with shape (n,).
        probabilities: Predicted probabilities with shape (n, number of classes).

    Returns:
        Overall metrics, per-class metrics and the confusion matrix.

    Raises:
        ValueError: If the inputs are empty or have different lengths.

    Examples:
        >>> labels = np.array([0, 1, 2, 3])
        >>> compute_classification_metrics(labels, np.eye(4)).overall["accuracy"]
        1.0
    """
    if len(true_labels) == 0 or len(true_labels) != len(probabilities):
        raise ValueError("Labels and probabilities must be non-empty and the same length.")
    probabilities = normalize_probabilities(probabilities)
    per_class, confusion = compute_per_class_metrics(true_labels, probabilities)
    predictions = probabilities.argmax(axis=1)
    weights = per_class["support"].to_numpy() / per_class["support"].sum()
    has_auc = per_class["roc_auc"].notna().to_numpy()

    overall = {
        "accuracy": accuracy_score(true_labels, predictions),
        "error_rate": 1 - accuracy_score(true_labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(true_labels, predictions),
        "precision_macro": per_class["precision"].mean(),
        "precision_weighted": float(per_class["precision"] @ weights),
        "recall_macro": per_class["recall"].mean(),
        "recall_weighted": float(per_class["recall"] @ weights),
        "specificity_macro": per_class["specificity"].mean(),
        "f1_macro": per_class["f1"].mean(),
        "f1_weighted": float(per_class["f1"] @ weights),
        "cohen_kappa": cohen_kappa_score(true_labels, predictions),
        "mcc": matthews_corrcoef(true_labels, predictions),
        "log_loss": log_loss(true_labels, probabilities, labels=np.arange(NUM_CLASSES)),
        "roc_auc_macro": per_class["roc_auc"].mean(),
        "roc_auc_weighted": float(np.nansum(per_class["roc_auc"] * weights) / weights[has_auc].sum())
        if has_auc.any()
        else float("nan"),
        "pr_auc_macro": per_class["pr_auc"].mean(),
        "top_2_accuracy": top_k_accuracy_score(true_labels, probabilities, k=TOP_K, labels=np.arange(NUM_CLASSES)),
        "images": float(len(true_labels)),
    }
    return ClassificationReport({key: float(value) for key, value in overall.items()}, per_class, confusion)


def diagnose_model_fit(
    train_accuracy: float,
    val_accuracy: float,
    test_accuracy: float,
    *,
    tolerance: float = DEFAULT_FIT_TOLERANCE,
) -> dict[str, float | str]:
    """Decide whether the model is overfitted, underfitted or a good fit.

    Test accuracy is compared with validation accuracy: below it by more than the
    tolerance means overfitted, above it by more than the tolerance means
    underfitted, otherwise the fit is good. The training-validation gap is
    reported as a second check.

    Args:
        train_accuracy: Accuracy on the training set.
        val_accuracy: Accuracy on the validation set.
        test_accuracy: Accuracy on the test set.
        tolerance: Largest gap still counted as a good fit.

    Returns:
        The three accuracies, both gaps and the verdict.

    Raises:
        ValueError: If an accuracy is outside 0-1 or the tolerance is negative.

    Examples:
        >>> diagnose_model_fit(0.99, 0.98, 0.98)["verdict"]
        'good fit'
    """
    if any(not 0 <= value <= 1 for value in (train_accuracy, val_accuracy, test_accuracy)):
        raise ValueError("Accuracies must be between 0 and 1.")
    if tolerance < 0:
        raise ValueError("Tolerance cannot be negative.")

    # Rounded so that a gap of exactly the tolerance is not tipped over it by floating-point error.
    gap = round(test_accuracy - val_accuracy, GAP_DECIMALS)
    if gap < -tolerance:
        verdict = "overfitted"
    elif gap > tolerance:
        verdict = "underfitted"
    else:
        verdict = "good fit"
    return {
        "train_accuracy": train_accuracy,
        "val_accuracy": val_accuracy,
        "test_accuracy": test_accuracy,
        "test_minus_val": gap,
        "train_minus_val": train_accuracy - val_accuracy,
        "verdict": verdict,
    }


def run_evaluate_step(config: PipelineConfig) -> dict[str, dict[str, float | str]]:
    """Score the trained model on the training, validation and test sets.

    Synthetic SMOTE images are never scored. Metrics are saved for all images and
    for original scans only, which are the headline numbers.

    Args:
        config: Pipeline settings.

    Returns:
        The fit diagnosis for all images and for original scans.

    Raises:
        MissingArtifactError: If the model has not been trained yet.
    """
    from tensorflow import keras

    if not config.model_path.exists():
        raise MissingArtifactError(f"Run the train step first; missing {config.model_path}.")
    model = keras.models.load_model(config.model_path)

    tables: dict[str, dict[str, dict[str, float]]] = {"all": {}, "original": {}}
    for split in SPLIT_NAMES:
        arrays = load_split_arrays(config.array_dir, split)
        probabilities = predict_class_probabilities(model, arrays.images)
        for subset, mask in (("all", np.ones(len(arrays.labels), bool)), ("original", arrays.is_original)):
            report = compute_classification_metrics(arrays.labels[mask], probabilities[mask])
            tables[subset][split] = report.overall
            report.per_class.to_csv(config.metric_dir / f"{split}_per_class_{subset}.csv")
            if subset == "original" and split != "train":
                title = f"{SPLIT_LABELS[split].capitalize()} set, original scans"
                plot_confusion_matrix(report.confusion, title, config.figure_dir / f"{split}_confusion_matrix.png")
                plot_roc_pr_curves(
                    arrays.labels[mask], probabilities[mask], title, config.figure_dir / f"{split}_roc_pr_curves.png"
                )

    diagnosis: dict[str, dict[str, float | str]] = {}
    for subset, columns in tables.items():
        table = pd.DataFrame(columns)
        table.to_csv(config.metric_dir / f"metrics_{subset}.csv")
        logger.info("Classification metrics, %s images:\n%s", subset, table.round(4))
        accuracies = (columns[split]["accuracy"] for split in SPLIT_NAMES)
        diagnosis[subset] = diagnose_model_fit(*accuracies, tolerance=config.fit_tolerance)
        logger.info("Fit diagnosis, %s images: %s.", subset, diagnosis[subset]["verdict"])
    plot_split_comparison(pd.DataFrame(tables["original"]), config.figure_dir / "train_val_test_comparison.png")
    (config.metric_dir / "fit_diagnosis.json").write_text(json.dumps(diagnosis, indent=2))
    return diagnosis


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def _new_figure(width: float, height: float, columns: int = 1) -> tuple[Any, Any]:
    """Create a Matplotlib figure without a display.

    Args:
        width: Figure width in inches.
        height: Figure height in inches.
        columns: Number of side-by-side panels.

    Returns:
        The figure and its axes.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt.subplots(1, columns, figsize=(width, height))


def _save_figure(figure: Any, output_path: Path) -> None:
    """Save a figure to disk and release its memory.

    Args:
        figure: A Matplotlib figure.
        output_path: Destination PNG file.
    """
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(figure)
    logger.debug("Saved figure %s.", output_path)


def plot_smote_class_balance(before: dict[str, int], after: dict[str, int], output_path: Path) -> None:
    """Plot training images per class before and after SMOTE.

    The legend sits above the plot area so that it never covers a bar.

    Args:
        before: Images per class before SMOTE.
        after: Images per class after SMOTE.
        output_path: Destination PNG file.
    """
    figure, axis = _new_figure(7.5, 4.2)
    positions = np.arange(len(before))
    for offset, counts, label, color in (
        (-0.2, before, "Before SMOTE", COLOR_BEFORE),
        (0.2, after, "After SMOTE", COLOR_AFTER),
    ):
        bars = axis.bar(positions + offset, list(counts.values()), 0.4, label=label, color=color)
        axis.bar_label(bars, fmt="{:,.0f}", fontsize=8, padding=2)
    axis.set_xticks(positions, list(before))
    axis.set_ylabel("Training images")
    axis.set_ylim(0, max(after.values()) * 1.12)
    axis.set_title("Training images per class before and after SMOTE", pad=30)
    axis.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axis.spines[["top", "right"]].set_visible(False)
    _save_figure(figure, output_path)


def plot_synthetic_examples(
    images: NDArray[np.uint8], labels: NDArray[np.int64], is_synthetic: NDArray[np.bool_], output_path: Path
) -> None:
    """Show a few synthetic images created by SMOTE.

    Args:
        images: Balanced training images.
        labels: Balanced training labels.
        is_synthetic: Mask of synthetic images.
        output_path: Destination PNG file.
    """
    synthetic = np.flatnonzero(is_synthetic)
    if synthetic.size == 0:
        logger.warning("No synthetic images to plot.")
        return
    count = min(SYNTHETIC_EXAMPLES_TO_PLOT, synthetic.size)
    chosen = np.random.default_rng(DEFAULT_SEED).choice(synthetic, size=count, replace=False)
    figure, axes = _new_figure(2.2 * count, 2.6, columns=count)
    for axis, index in zip(np.atleast_1d(axes), chosen, strict=True):
        axis.imshow(images[index], cmap="gray")
        axis.set_title(f"Synthetic {CLASS_NAMES[labels[index]]}", fontsize=9)
        axis.axis("off")
    _save_figure(figure, output_path)


def plot_training_history(history: dict[str, list[float]], head_epochs: int, output_path: Path) -> None:
    """Plot training and validation accuracy and loss per epoch.

    Args:
        history: Output of train_cnn_model().
        head_epochs: Number of phase-1 epochs, marked with a dotted line.
        output_path: Destination PNG file.
    """
    figure, axes = _new_figure(12, 4, columns=2)
    for axis, metric, title in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss (label-smoothed)"), strict=True):
        axis.plot(history[metric], label="Training")
        axis.plot(history[f"val_{metric}"], label="Validation")
        axis.axvline(head_epochs - 0.5, color="grey", linestyle=":", linewidth=1)
        axis.set(title=title, xlabel="Epoch")
        axis.legend(frameon=False)
        axis.grid(alpha=0.3)
    _save_figure(figure, output_path)


def plot_confusion_matrix(confusion: NDArray[np.int64], title: str, output_path: Path) -> None:
    """Plot a confusion matrix in counts and in row percentages.

    Args:
        confusion: Confusion matrix, rows are true classes.
        title: Figure title.
        output_path: Destination PNG file.
    """
    import seaborn as sns

    figure, axes = _new_figure(14, 5.5, columns=2)
    row_share = confusion / confusion.sum(axis=1, keepdims=True).clip(min=1)
    names = list(CLASS_NAMES)
    sns.heatmap(
        confusion, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, cbar=False, ax=axes[0]
    )
    sns.heatmap(
        row_share,
        annot=True,
        fmt=".1%",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=names,
        yticklabels=names,
        cbar=False,
        ax=axes[1],
    )
    axes[0].set_title(f"{title}: counts")
    axes[1].set_title(f"{title}: share of each true class")
    for axis in axes:
        axis.set(xlabel="Predicted class", ylabel="True class")
    _save_figure(figure, output_path)


def plot_roc_pr_curves(
    true_labels: NDArray[np.int64], probabilities: NDArray[np.float64], title: str, output_path: Path
) -> None:
    """Plot one-vs-rest ROC curves and precision-recall curves for every class.

    Args:
        true_labels: True class labels.
        probabilities: Predicted probabilities.
        title: Figure title.
        output_path: Destination PNG file.
    """
    figure, axes = _new_figure(14, 5.5, columns=2)
    one_hot = label_binarize(true_labels, classes=np.arange(NUM_CLASSES))
    for index, name in enumerate(CLASS_NAMES):
        if not 0 < one_hot[:, index].sum() < len(true_labels):
            continue
        false_pos_rate, true_pos_rate, _ = roc_curve(one_hot[:, index], probabilities[:, index])
        precision, recall, _ = precision_recall_curve(one_hot[:, index], probabilities[:, index])
        axes[0].plot(
            false_pos_rate,
            true_pos_rate,
            label=f"{name} (AUC {roc_auc_score(one_hot[:, index], probabilities[:, index]):.3f})",
        )
        axes[1].plot(
            recall,
            precision,
            label=f"{name} (AP {average_precision_score(one_hot[:, index], probabilities[:, index]):.3f})",
        )
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"{title}: ROC curves")
    axes[1].set(xlabel="Recall", ylabel="Precision", title=f"{title}: precision-recall curves")
    axes[0].legend(loc="lower right", frameon=False)
    axes[1].legend(loc="lower left", frameon=False)
    for axis in axes:
        axis.grid(alpha=0.3)
    _save_figure(figure, output_path)


def plot_split_comparison(metrics: pd.DataFrame, output_path: Path) -> None:
    """Compare key metrics on the training, validation and test sets.

    Args:
        metrics: Metric names as rows and the splits as columns.
        output_path: Destination PNG file.
    """
    names = ["accuracy", "balanced_accuracy", "f1_macro", "mcc"]
    figure, axis = _new_figure(8, 4.2)
    positions = np.arange(len(names))
    for offset, split, color in zip((-0.27, 0.0, 0.27), SPLIT_NAMES, SPLIT_COLORS, strict=True):
        bars = axis.bar(positions + offset, metrics.loc[names, split], 0.27, label=SPLIT_LABELS[split], color=color)
        axis.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    axis.set_xticks(positions, ["Accuracy", "Balanced accuracy", "Macro F1", "MCC"])
    axis.set_ylim(min(0.8, float(metrics.loc[names].min().min()) - 0.02), 1.01)
    axis.set_title("Original scans: training, validation and test", pad=28)
    axis.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axis.spines[["top", "right"]].set_visible(False)
    _save_figure(figure, output_path)


# --------------------------------------------------------------------------------------
# Command-line entry point
# --------------------------------------------------------------------------------------

PIPELINE_STEPS: dict[str, Callable[[PipelineConfig], object]] = {
    "split": run_split_step,
    "preprocess": run_preprocess_step,
    "smote": run_smote_step,
    "train": run_train_step,
    "evaluate": run_evaluate_step,
}


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command-line arguments.

    Args:
        argv: Arguments to parse; None reads them from the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Brain tumor MRI classification: OpenCV, SMOTE and a CNN.")
    parser.add_argument("--steps", nargs="+", choices=list(PIPELINE_STEPS), default=list(PIPELINE_STEPS))
    parser.add_argument("--data-dir", type=Path, help="folder with the four class folders (found automatically)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help='"imagenet" or "none"')
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--head-epochs", type=int, default=DEFAULT_HEAD_EPOCHS)
    parser.add_argument("--fine-tune-epochs", type=int, default=DEFAULT_FINE_TUNE_EPOCHS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Configure logging once, at the program entry point.

    Args:
        level: Name of the lowest level to show, e.g. "INFO".
    """
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-8s %(message)s", datefmt="%H:%M:%S")


def run_pipeline(config: PipelineConfig, steps: Sequence[str]) -> None:
    """Run the chosen pipeline steps in their fixed order.

    Args:
        config: Pipeline settings.
        steps: Names of the steps to run.

    Raises:
        ValueError: If a step name is unknown.
    """
    unknown = set(steps) - set(PIPELINE_STEPS)
    if unknown:
        raise ValueError(f"Unknown steps: {sorted(unknown)}")
    config.create_output_folders()
    for name, step in PIPELINE_STEPS.items():
        if name not in steps:
            continue
        logger.info("Starting step: %s.", name)
        start = time.perf_counter()
        step(config)
        logger.info("Finished step %s in %.1f min.", name, (time.perf_counter() - start) / 60)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pipeline from the command line.

    Args:
        argv: Command-line arguments; None reads them from sys.argv.

    Returns:
        0 on success, 1 if a pipeline error stopped the run.
    """
    arguments = parse_arguments(argv)
    configure_logging(arguments.log_level)
    try:
        config = PipelineConfig(
            data_dir=arguments.data_dir or find_data_directory(),
            output_dir=arguments.output_dir,
            seed=arguments.seed,
            image_size=arguments.image_size,
            backbone=arguments.backbone,
            weights=arguments.weights,
            batch_size=arguments.batch_size,
            head_epochs=arguments.head_epochs,
            fine_tune_epochs=arguments.fine_tune_epochs,
        )
        run_pipeline(config, arguments.steps)
    except (BrainTumorPipelineError, ValueError):
        logger.exception("The pipeline stopped with an error.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
