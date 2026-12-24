"""Brain tumor MRI classification with OpenCV, SMOTE and a CNN.

This program classifies brain MRI scans into four classes: glioma, meningioma,
pituitary tumor and normal (no tumor). It runs the complete machine learning
workflow from the raw images to the final classification metrics:

1. Load the dataset and split it 80/10/10 into training, validation and test
   sets, stratified by class and grouped by original scan.
2. Preprocess every image with OpenCV: denoise, crop to the head, enhance the
   contrast (CLAHE) and resize to 300 x 300 pixels.
3. Balance the training set with SMOTE. The validation and test sets are not
   changed.
4. Train an EfficientNetB3 CNN in two phases and keep the epoch with the best
   validation accuracy.
5. Evaluate the model with the classification metrics on all three sets and
   check for overfitting or underfitting.

The code has two parts:

- Functions: small, independent steps that work on one input, such as
  preprocessing one image or computing the metrics.
- The BrainTumorClassifier class: runs the workflow and keeps its data and
  model between the steps.

Usage:
    python brain_tumor_classifier.py
"""

from __future__ import annotations

import json
import logging
import random
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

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

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

# Dataset
CLASS_FOLDERS = ("glioma_tumor", "meningioma_tumor", "normal", "pituitary_tumor")
CLASS_NAMES = ("glioma", "meningioma", "normal", "pituitary")
NUM_CLASSES = len(CLASS_NAMES)
SPLIT_NAMES = ("train", "val", "test")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
DATA_SEARCH_ROOTS = ("/kaggle/input", ".")

# Every original scan has six augmented copies. Their file names end in one of
# these suffixes, for example P_100_HF_.jpg is a copy of P_100.jpg.
AUGMENTATION_SUFFIX = re.compile(r"_(BR|DA|HF|RO|SP|VF)_$", re.IGNORECASE)

# Data split
RANDOM_SEED = 42
VAL_FRACTION = 0.10
TEST_FRACTION = 0.10

# OpenCV preprocessing
IMAGE_SIZE = 300  # native input size of EfficientNetB3
MEDIAN_BLUR_KERNEL = 3
MASK_BLUR_KERNEL = 5
MASK_GAUSSIAN_KERNEL = (5, 5)
BORDER_WIDTH = 5
THRESHOLD_OFFSET = 15
MORPHOLOGY_KERNEL = (7, 7)
MORPHOLOGY_CLOSE_ITERATIONS = 3
MIN_HEAD_AREA_FRACTION = 0.05
CROP_MARGIN_FRACTION = 0.02
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
MAX_PIXEL_VALUE = 255

# SMOTE
SMOTE_NEIGHBORS = 5

# CNN model and training
WEIGHTS = "imagenet"
BATCH_SIZE = 32
PREDICTION_BATCH_SIZE = 64
HEAD_EPOCHS = 5
FINE_TUNE_EPOCHS = 30
HEAD_LEARNING_RATE = 1e-3
FINE_TUNE_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
LABEL_SMOOTHING = 0.1
EARLY_STOPPING_PATIENCE = 8
COSINE_DECAY_ALPHA = 0.02
AUGMENT_ROTATION = 0.05  # fraction of a full turn, about 18 degrees
AUGMENT_ZOOM = 0.1
AUGMENT_CONTRAST = 0.1
DROPOUT_RATE = 0.4

# Evaluation
FIT_TOLERANCE = 0.01  # largest test-vs-validation accuracy gap still counted as a good fit
GAP_DECIMALS = 10
PROBABILITY_EPSILON = 1e-7
TOP_K = 2

# Output
OUTPUT_DIR = Path("outputs")
MODEL_FILE_NAME = "efficientnetb3_smote_best.keras"
LOG_FILE_NAME = "brain_tumor_classifier.log"
LOG_FORMAT = "%(asctime)s %(levelname)-8s %(funcName)s: %(message)s"
FIGURE_DPI = 120
SYNTHETIC_EXAMPLES = 6
COLOR_BEFORE = "#9aa4b1"
COLOR_AFTER = "#2f7fd8"


class BrainTumorClassifierError(Exception):
    """Raised when any step of the brain tumor classifier fails."""


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------


def find_data_directory(search_roots: tuple[str, ...] = DATA_SEARCH_ROOTS) -> Path:
    """Find the folder that holds the four class folders.

    Args:
        search_roots: Folders to search, in order.

    Returns:
        The folder that contains the class folders.

    Raises:
        BrainTumorClassifierError: If no class folder is found.

    Examples:
        >>> find_data_directory(("archive",))
        PosixPath('archive/mri')
    """
    logger.info("Searching for the dataset in %s.", ", ".join(search_roots))
    try:
        for root in search_roots:
            # Look for the first class folder anywhere under this root.
            matches = [
                path for path in Path(root).rglob(CLASS_FOLDERS[0]) if path.is_dir() and "outputs" not in path.parts
            ]
            if matches:
                # The shortest path is the real dataset, not a nested copy.
                data_dir = min(matches, key=lambda path: len(path.parts)).parent
                logger.info("Found the dataset in %s.", data_dir)
                return data_dir
        raise FileNotFoundError(f"No '{CLASS_FOLDERS[0]}' folder found.")
    except OSError as error:
        logger.exception("Could not find the dataset.")
        raise BrainTumorClassifierError("Could not find the dataset.") from error


def get_scan_id(image_path: Path) -> str:
    """Return the ID shared by an original scan and its augmented copies.

    Args:
        image_path: Path of one image inside its class folder.

    Returns:
        The class folder and the file name without its augmentation suffix.

    Raises:
        BrainTumorClassifierError: If image_path is not a Path.

    Examples:
        >>> get_scan_id(Path("pituitary_tumor/P_100_HF_.jpg"))
        'pituitary_tumor/P_100'
    """
    try:
        if not isinstance(image_path, Path):
            raise TypeError(f"Expected a Path, got {type(image_path).__name__}.")
        # Remove the suffix, so all seven versions of a scan share one ID.
        file_stem = AUGMENTATION_SUFFIX.sub("", image_path.stem)
        return f"{image_path.parent.name}/{file_stem}"
    except TypeError as error:
        logger.exception("Could not get the scan ID.")
        raise BrainTumorClassifierError("Could not get the scan ID.") from error


def is_original_image(image_path: Path) -> bool:
    """Return True if the image is an original scan, not an augmented copy.

    Args:
        image_path: Path of one image.

    Returns:
        True if the file name has no augmentation suffix.

    Raises:
        BrainTumorClassifierError: If image_path is not a Path.

    Examples:
        >>> is_original_image(Path("pituitary_tumor/P_100.jpg"))
        True
        >>> is_original_image(Path("pituitary_tumor/P_100_HF_.jpg"))
        False
    """
    try:
        if not isinstance(image_path, Path):
            raise TypeError(f"Expected a Path, got {type(image_path).__name__}.")
        return AUGMENTATION_SUFFIX.search(image_path.stem) is None
    except TypeError as error:
        logger.exception("Could not check the image name.")
        raise BrainTumorClassifierError("Could not check the image name.") from error


def find_head_bounding_box(gray_image: NDArray[np.uint8]) -> tuple[int, int, int, int] | None:
    """Locate the head in a grayscale MRI scan.

    The background brightness is measured on the image border. Pixels clearly
    brighter than the background form a mask, and the largest shape in the
    cleaned mask is taken as the head.

    Args:
        gray_image: Grayscale image as a 2D uint8 array.

    Returns:
        The head's bounding box as (x, y, width, height), or None if no clear
        head shape is found.

    Raises:
        BrainTumorClassifierError: If the image is not a 2D uint8 array.

    Examples:
        >>> find_head_bounding_box(np.zeros((100, 100), np.uint8)) is None
        True
    """
    try:
        if not isinstance(gray_image, np.ndarray) or gray_image.ndim != 2 or gray_image.dtype != np.uint8:
            raise ValueError("The image must be a 2D uint8 array.")

        # Smooth the image so that noise does not create small false shapes.
        blurred = cv2.GaussianBlur(cv2.medianBlur(gray_image, MASK_BLUR_KERNEL), MASK_GAUSSIAN_KERNEL, 0)

        # The background level is the median brightness of the image border.
        edge = BORDER_WIDTH
        border = np.concatenate(
            [blurred[:edge].ravel(), blurred[-edge:].ravel(), blurred[:, :edge].ravel(), blurred[:, -edge:].ravel()]
        )
        threshold = float(np.median(border)) + THRESHOLD_OFFSET

        # Keep pixels brighter than the background, then fill holes and remove specks.
        _, mask = cv2.threshold(blurred, threshold, MAX_PIXEL_VALUE, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPHOLOGY_KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=MORPHOLOGY_CLOSE_ITERATIONS)

        # The largest outline is the head. Ignore it if it is too small to be one.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        x, y, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
        if width * height < MIN_HEAD_AREA_FRACTION * gray_image.size:
            return None
        return x, y, width, height
    except (ValueError, cv2.error) as error:
        logger.exception("Could not locate the head.")
        raise BrainTumorClassifierError("Could not locate the head.") from error


def preprocess_mri_image(image_path: Path, image_size: int = IMAGE_SIZE) -> NDArray[np.uint8]:
    """Apply the OpenCV preprocessing to one MRI image.

    Steps: read in grayscale, remove noise with a median blur, crop to the
    head, enhance the contrast with CLAHE and resize to a square image.

    Args:
        image_path: Path of the image file.
        image_size: Side length of the output image in pixels.

    Returns:
        The preprocessed image, shape (image_size, image_size), dtype uint8.

    Raises:
        BrainTumorClassifierError: If the file is missing, cannot be read, or
            image_size is too small.

    Examples:
        >>> preprocess_mri_image(Path("archive/mri/normal/N_1.jpg")).shape
        (300, 300)
    """
    try:
        if image_size < 32:
            raise ValueError("Image size must be at least 32 pixels.")
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Read the image as grayscale; MRI scans carry no color information.
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"OpenCV could not read the image: {image_path}")
        gray = np.asarray(image, dtype=np.uint8)

        # Remove salt-and-pepper noise, then crop to the head plus a small margin.
        cleaned = cv2.medianBlur(gray, MEDIAN_BLUR_KERNEL)
        box = find_head_bounding_box(gray)
        if box is not None:
            x, y, width, height = box
            margin = int(CROP_MARGIN_FRACTION * max(gray.shape))
            cleaned = cleaned[max(0, y - margin) : y + height + margin, max(0, x - margin) : x + width + margin]

        # CLAHE raises local contrast so that tumor edges stand out.
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
        enhanced = clahe.apply(cleaned)

        # Shrink with INTER_AREA and enlarge with INTER_CUBIC for the sharpest result.
        interpolation = cv2.INTER_AREA if max(enhanced.shape) >= image_size else cv2.INTER_CUBIC
        resized = cv2.resize(enhanced, (image_size, image_size), interpolation=interpolation)
        return np.asarray(resized, dtype=np.uint8)
    except (OSError, ValueError, cv2.error) as error:
        logger.exception("Could not preprocess %s.", image_path)
        raise BrainTumorClassifierError(f"Could not preprocess {image_path}.") from error


def count_images_per_class(labels: NDArray[np.int64]) -> dict[str, int]:
    """Count the images of each class.

    Args:
        labels: Integer class labels.

    Returns:
        Class name mapped to its number of images, in class order.

    Raises:
        BrainTumorClassifierError: If labels is not a 1D array.

    Examples:
        >>> count_images_per_class(np.array([0, 0, 2]))
        {'glioma': 2, 'meningioma': 0, 'normal': 1, 'pituitary': 0}
    """
    try:
        if np.ndim(labels) != 1:
            raise ValueError("Labels must be a 1D array.")
        return {name: int(np.sum(labels == index)) for index, name in enumerate(CLASS_NAMES)}
    except ValueError as error:
        logger.exception("Could not count the images per class.")
        raise BrainTumorClassifierError("Could not count the images per class.") from error


def balance_with_smote(
    images: NDArray[np.uint8],
    labels: NDArray[np.int64],
    neighbors: int = SMOTE_NEIGHBORS,
    seed: int = RANDOM_SEED,
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[np.bool_]]:
    """Balance the classes of the training set with SMOTE.

    Each image is flattened to a row of pixel values. SMOTE creates new images
    for the smaller classes by blending a real image with one of its nearest
    neighbors of the same class, until every class matches the largest one.
    Use it on the training set only, after the split.

    Args:
        images: Training images, shape (n, size, size), dtype uint8.
        labels: Training labels, shape (n,).
        neighbors: Number of nearest neighbors SMOTE chooses from.
        seed: Random seed.

    Returns:
        The balanced images and labels, and a mask that is True for the
        synthetic images. The original images come first, unchanged.

    Raises:
        BrainTumorClassifierError: If the shapes do not match or a class has
            too few images.

    Examples:
        >>> images, labels, is_synthetic = balance_with_smote(train_images, train_labels)
        >>> set(count_images_per_class(labels).values())
        {5110}
    """
    logger.info("Balancing %d training images with SMOTE.", len(labels))
    try:
        if images.ndim != 3 or len(images) != len(labels):
            raise ValueError("Images must have shape (n, size, size) and match the number of labels.")
        smallest_class = min(count for count in count_images_per_class(labels).values() if count > 0)
        if smallest_class <= neighbors:
            raise ValueError(f"Every class needs more than {neighbors} images; the smallest has {smallest_class}.")

        # Flatten each image to one row. Use float32, because SMOTE subtracts
        # images and uint8 values would wrap around below 0.
        count, height, width = images.shape
        flat_images = images.reshape(count, -1).astype(np.float32)
        smote = SMOTE(sampling_strategy="auto", k_neighbors=neighbors, random_state=seed)
        flat_balanced, balanced_labels = smote.fit_resample(flat_images, labels)

        # Convert back to whole pixel values and to image shape.
        balanced_images = np.clip(np.rint(flat_balanced), 0, MAX_PIXEL_VALUE).astype(np.uint8)
        balanced_images = balanced_images.reshape(-1, height, width)

        # SMOTE adds the new images after the originals.
        is_synthetic = np.arange(len(balanced_labels)) >= count
        logger.info("SMOTE added %d synthetic images.", int(is_synthetic.sum()))
        return balanced_images, balanced_labels.astype(np.int64), is_synthetic
    except (ValueError, MemoryError) as error:
        logger.exception("SMOTE failed.")
        raise BrainTumorClassifierError("SMOTE failed.") from error


def build_cnn_model(image_size: int = IMAGE_SIZE, weights: str = WEIGHTS) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build the EfficientNetB3 CNN with a new four-class output layer.

    Layers: grayscale input, light random augmentation (training only),
    conversion to three channels, the EfficientNetB3 backbone, global average
    pooling, dropout and a softmax output with one probability per class.

    Args:
        image_size: Side length of the input images in pixels.
        weights: "imagenet" for pretrained weights, or "none" for random ones.

    Returns:
        The full model and its backbone. The backbone starts frozen.

    Raises:
        BrainTumorClassifierError: If the settings are invalid or the model
            cannot be built.

    Examples:
        >>> model, backbone = build_cnn_model(weights="none")
        >>> model.output_shape
        (None, 4)
    """
    logger.info("Building the EfficientNetB3 model (%s weights).", weights)
    try:
        if weights not in ("imagenet", "none"):
            raise ValueError('Weights must be "imagenet" or "none".')
        if image_size < 32:
            raise ValueError("Image size must be at least 32 pixels.")

        # TensorFlow is imported here, so the rest of the file works without it.
        from tensorflow import keras
        from tensorflow.keras import layers

        # Random flips, rotations, zooms and contrast changes; active only while training.
        inputs = keras.Input((image_size, image_size, 1))
        x = layers.RandomFlip("horizontal")(inputs)
        x = layers.RandomRotation(AUGMENT_ROTATION)(x)
        x = layers.RandomZoom(AUGMENT_ZOOM)(x)
        x = layers.RandomContrast(AUGMENT_CONTRAST)(x)

        # EfficientNet expects three color channels with values 0-255.
        x = layers.Concatenate()([x, x, x])
        x = layers.Rescaling(float(MAX_PIXEL_VALUE))(x)

        # The pretrained backbone extracts the image features. It starts frozen.
        backbone = keras.applications.EfficientNetB3(
            include_top=False,
            weights=None if weights == "none" else weights,
            input_shape=(image_size, image_size, 3),
        )
        backbone.trainable = False
        x = backbone(x, training=False)

        # The new output layers turn the features into four class probabilities.
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(DROPOUT_RATE)(x)
        outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
        model = keras.Model(inputs, outputs, name="efficientnetb3_mri")
        logger.info("Built a model with %d parameters.", model.count_params())
        return model, backbone
    except (ValueError, ImportError) as error:
        logger.exception("Could not build the model.")
        raise BrainTumorClassifierError("Could not build the model.") from error


def prepare_fine_tuning(
    model: tf.keras.Model, backbone: tf.keras.Model, loss: tf.keras.losses.Loss, training_size: int, epochs: int
) -> None:
    """Unfreeze the backbone and set up the optimizer for fine-tuning (phase 2).

    The BatchNorm layers stay frozen, so their ImageNet statistics are not
    overwritten by small training batches. The learning rate falls smoothly
    from 1e-4 to 2% of it over the fine-tuning epochs (cosine decay).

    Args:
        model: The model trained in phase 1.
        backbone: Its EfficientNetB3 backbone.
        loss: The loss function used in phase 1.
        training_size: Number of training images.
        epochs: Maximum number of fine-tuning epochs.

    Raises:
        BrainTumorClassifierError: If the sizes are invalid.

    Examples:
        >>> prepare_fine_tuning(model, backbone, loss, 20440, 30)
    """
    try:
        if training_size < 1 or epochs < 1:
            raise ValueError("Training size and epochs must be positive.")
        from tensorflow import keras

        # Unfreeze the backbone, except its BatchNorm layers.
        backbone.trainable = True
        for layer in backbone.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False

        # AdamW with a cosine-decaying learning rate; recompiling applies the unfreezing.
        steps = epochs * int(np.ceil(training_size / BATCH_SIZE))
        schedule = keras.optimizers.schedules.CosineDecay(FINE_TUNE_LEARNING_RATE, steps, alpha=COSINE_DECAY_ALPHA)
        optimizer = keras.optimizers.AdamW(schedule, weight_decay=WEIGHT_DECAY)
        model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
        logger.info("Backbone unfrozen for fine-tuning over up to %d epochs.", epochs)
    except ValueError as error:
        logger.exception("Could not prepare fine-tuning.")
        raise BrainTumorClassifierError("Could not prepare fine-tuning.") from error


def make_tf_dataset(
    images: NDArray[np.uint8],
    labels: NDArray[np.int64] | None = None,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    seed: int = RANDOM_SEED,
) -> tf.data.Dataset:
    """Feed images to the model in batches, scaled to 0-1.

    The images stay in memory as uint8 and are converted one batch at a time,
    which keeps memory use low for 20,000+ images.

    Args:
        images: Images, shape (n, size, size), dtype uint8.
        labels: Integer labels, or None when only predictions are needed.
        batch_size: Number of images per batch.
        shuffle: Whether to shuffle the images every epoch.
        seed: Random seed of the shuffling.

    Returns:
        A TensorFlow dataset of (images, one-hot labels) batches.

    Raises:
        BrainTumorClassifierError: If the inputs are invalid.

    Examples:
        >>> dataset = make_tf_dataset(val_images, val_labels)
    """
    try:
        if images.ndim != 3 or len(images) == 0:
            raise ValueError("Images must be a non-empty array of shape (n, size, size).")
        if labels is not None and len(labels) != len(images):
            raise ValueError("Images and labels must have the same length.")
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")

        import tensorflow as tf

        label_array = labels if labels is not None else np.zeros(len(images), np.int64)

        def gather_batch(indices: NDArray[np.int64]) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
            # Copy one batch out of the big array and scale its pixels to 0-1.
            ordered = np.sort(indices)
            batch = images[ordered].astype(np.float32)[..., None] / np.float32(MAX_PIXEL_VALUE)
            return batch, label_array[ordered].astype(np.int64)

        def load_batch(indices: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            # Wrap the NumPy function so TensorFlow can call it, then one-hot the labels.
            batch, batch_labels = tf.numpy_function(gather_batch, [indices], [tf.float32, tf.int64])
            batch.set_shape([None, images.shape[1], images.shape[2], 1])
            batch_labels.set_shape([None])
            return batch, tf.one_hot(batch_labels, NUM_CLASSES)

        # The dataset holds only image indices; the images are loaded batch by batch.
        dataset = tf.data.Dataset.range(len(images))
        if shuffle:
            dataset = dataset.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
        return dataset.batch(batch_size).map(load_batch, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    except (ValueError, AttributeError) as error:
        logger.exception("Could not create the TensorFlow dataset.")
        raise BrainTumorClassifierError("Could not create the TensorFlow dataset.") from error


def compute_per_class_metrics(
    true_labels: NDArray[np.int64], probabilities: NDArray[np.float64]
) -> tuple[pd.DataFrame, NDArray[np.int64]]:
    """Compute precision, recall, specificity, F1, ROC-AUC and PR-AUC for each class.

    Args:
        true_labels: True class labels, shape (n,).
        probabilities: Predicted probabilities, shape (n, 4), each row summing to 1.

    Returns:
        A table with one row per class, and the confusion matrix (rows are
        true classes, columns predicted classes).

    Raises:
        BrainTumorClassifierError: If the inputs do not match.

    Examples:
        >>> per_class, confusion = compute_per_class_metrics(np.arange(4), np.eye(4))
        >>> per_class.loc["glioma", "recall"]
        1.0
    """
    try:
        if len(true_labels) != len(probabilities):
            raise ValueError("Labels and probabilities must have the same length.")
        predictions = probabilities.argmax(axis=1)
        class_ids = np.arange(NUM_CLASSES)

        # Specificity is not in scikit-learn, so it is counted from the confusion matrix.
        confusion = confusion_matrix(true_labels, predictions, labels=class_ids)
        true_pos = np.diag(confusion)
        false_pos = confusion.sum(axis=0) - true_pos
        true_neg = confusion.sum() - confusion.sum(axis=1) - false_pos
        specificity = np.divide(
            true_neg, true_neg + false_pos, out=np.zeros(NUM_CLASSES), where=(true_neg + false_pos) > 0
        )
        precision, recall, f1, support = precision_recall_fscore_support(
            true_labels, predictions, labels=class_ids, zero_division=0
        )

        # ROC-AUC and PR-AUC of each class against the rest.
        # A class needs both positive and negative examples to get an AUC.
        one_hot = label_binarize(true_labels, classes=class_ids)
        roc_auc = np.full(NUM_CLASSES, np.nan)
        pr_auc = np.full(NUM_CLASSES, np.nan)
        for index in class_ids:
            if 0 < one_hot[:, index].sum() < len(true_labels):
                roc_auc[index] = roc_auc_score(one_hot[:, index], probabilities[:, index])
                pr_auc[index] = average_precision_score(one_hot[:, index], probabilities[:, index])

        per_class = pd.DataFrame(
            {"precision": precision, "recall": recall, "specificity": specificity, "f1": f1,
             "roc_auc": roc_auc, "pr_auc": pr_auc, "support": support},
            index=list(CLASS_NAMES),
        )  # fmt: skip
        return per_class, confusion
    except (ValueError, IndexError) as error:
        logger.exception("Could not compute the per-class metrics.")
        raise BrainTumorClassifierError("Could not compute the per-class metrics.") from error


def compute_classification_metrics(
    true_labels: NDArray[np.int64], probabilities: NDArray[np.float64]
) -> tuple[dict[str, float], pd.DataFrame, NDArray[np.int64]]:
    """Compute the classification metrics for one set of predictions.

    Args:
        true_labels: True class labels, shape (n,).
        probabilities: Predicted probabilities, shape (n, 4).

    Returns:
        A dictionary of overall metrics, the table of per-class metrics and
        the confusion matrix.

    Raises:
        BrainTumorClassifierError: If the inputs are empty or do not match.

    Examples:
        >>> overall, per_class, confusion = compute_classification_metrics(np.arange(4), np.eye(4))
        >>> overall["accuracy"]
        1.0
    """
    try:
        if len(true_labels) == 0 or len(true_labels) != len(probabilities):
            raise ValueError("Labels and probabilities must be non-empty and the same length.")
        if probabilities.ndim != 2 or probabilities.shape[1] != NUM_CLASSES:
            raise ValueError(f"Probabilities must have shape (n, {NUM_CLASSES}).")

        # Keep probabilities away from 0 so that the log loss stays finite.
        probabilities = np.clip(probabilities.astype(np.float64), PROBABILITY_EPSILON, 1.0)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        predictions = probabilities.argmax(axis=1)
        per_class, confusion = compute_per_class_metrics(true_labels, probabilities)

        # Macro averages treat every class equally; weighted averages weight
        # each class by its number of images.
        weights = (per_class["support"] / per_class["support"].sum()).to_numpy()
        has_auc = per_class["roc_auc"].notna().to_numpy()
        accuracy = accuracy_score(true_labels, predictions)
        overall = {
            "accuracy": accuracy,
            "error_rate": 1 - accuracy,
            "balanced_accuracy": balanced_accuracy_score(true_labels, predictions),
            "precision_macro": per_class["precision"].mean(),
            "precision_weighted": per_class["precision"] @ weights,
            "recall_macro": per_class["recall"].mean(),
            "recall_weighted": per_class["recall"] @ weights,
            "specificity_macro": per_class["specificity"].mean(),
            "f1_macro": per_class["f1"].mean(),
            "f1_weighted": per_class["f1"] @ weights,
            "cohen_kappa": cohen_kappa_score(true_labels, predictions),
            "mcc": matthews_corrcoef(true_labels, predictions),
            "log_loss": log_loss(true_labels, probabilities, labels=np.arange(NUM_CLASSES)),
            "roc_auc_macro": per_class["roc_auc"].mean(),
            "roc_auc_weighted": np.nansum(per_class["roc_auc"] * weights) / weights[has_auc].sum()
            if has_auc.any()
            else np.nan,
            "pr_auc_macro": per_class["pr_auc"].mean(),
            "top_2_accuracy": top_k_accuracy_score(true_labels, probabilities, k=TOP_K, labels=np.arange(NUM_CLASSES)),
            "images": len(true_labels),
        }
        return {key: float(value) for key, value in overall.items()}, per_class, confusion
    except (ValueError, IndexError) as error:
        logger.exception("Could not compute the classification metrics.")
        raise BrainTumorClassifierError("Could not compute the classification metrics.") from error


def diagnose_model_fit(
    train_accuracy: float, val_accuracy: float, test_accuracy: float, tolerance: float = FIT_TOLERANCE
) -> dict[str, float | str]:
    """Decide whether the model is overfitted, underfitted or a good fit.

    Rule: test accuracy below validation accuracy means overfitted, test
    accuracy above validation accuracy means underfitted. A gap within the
    tolerance counts as a good fit.

    Args:
        train_accuracy: Accuracy on the training set.
        val_accuracy: Accuracy on the validation set.
        test_accuracy: Accuracy on the test set.
        tolerance: Largest gap still counted as a good fit.

    Returns:
        The three accuracies, the test-minus-validation gap and the verdict.

    Raises:
        BrainTumorClassifierError: If an accuracy is outside 0-1 or the
            tolerance is negative.

    Examples:
        >>> diagnose_model_fit(0.99, 0.9871, 0.9839)["verdict"]
        'good fit'
    """
    try:
        if any(not 0 <= value <= 1 for value in (train_accuracy, val_accuracy, test_accuracy)):
            raise ValueError("Accuracies must be between 0 and 1.")
        if tolerance < 0:
            raise ValueError("The tolerance cannot be negative.")

        # Round the gap, so that a gap of exactly the tolerance is not pushed
        # over it by floating-point error (0.99 - 0.98 = 0.010000000000000009).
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
            "verdict": verdict,
        }
    except ValueError as error:
        logger.exception("Could not diagnose the model fit.")
        raise BrainTumorClassifierError("Could not diagnose the model fit.") from error


def save_figure(figure: Any, output_path: Path) -> None:
    """Save a Matplotlib figure as a PNG file and close it.

    Args:
        figure: The Matplotlib figure.
        output_path: Destination file.

    Raises:
        BrainTumorClassifierError: If the file cannot be written.

    Examples:
        >>> save_figure(figure, Path("outputs/figures/example.png"))
    """
    try:
        import matplotlib.pyplot as plt

        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.tight_layout()
        figure.savefig(output_path, dpi=FIGURE_DPI)
        plt.close(figure)
        logger.info("Saved figure %s.", output_path)
    except OSError as error:
        logger.exception("Could not save the figure %s.", output_path)
        raise BrainTumorClassifierError(f"Could not save the figure {output_path}.") from error


def plot_class_balance(before: dict[str, int], after: dict[str, int], output_path: Path) -> None:
    """Plot the training images per class before and after SMOTE.

    The legend sits above the bars, so it never covers them.

    Args:
        before: Images per class before SMOTE.
        after: Images per class after SMOTE.
        output_path: Destination PNG file.

    Raises:
        BrainTumorClassifierError: If the figure cannot be drawn or saved.

    Examples:
        >>> plot_class_balance(before, after, Path("outputs/figures/smote_class_balance.png"))
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # draw to files only, no screen needed
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(7.5, 4.2))
        positions = np.arange(len(before))

        # Two bars per class, with the count written on top of each bar.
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
        save_figure(figure, output_path)
    except (ValueError, KeyError) as error:
        logger.exception("Could not plot the class balance.")
        raise BrainTumorClassifierError("Could not plot the class balance.") from error


def plot_synthetic_examples(
    images: NDArray[np.uint8], labels: NDArray[np.int64], is_synthetic: NDArray[np.bool_], output_path: Path
) -> None:
    """Show a few of the synthetic images that SMOTE created.

    Args:
        images: Balanced training images.
        labels: Balanced training labels.
        is_synthetic: True for the synthetic images.
        output_path: Destination PNG file.

    Raises:
        BrainTumorClassifierError: If the figure cannot be drawn or saved.

    Examples:
        >>> plot_synthetic_examples(images, labels, is_synthetic, Path("outputs/figures/smote_examples.png"))
    """
    try:
        synthetic = np.flatnonzero(is_synthetic)
        if synthetic.size == 0:
            logger.warning("There are no synthetic images to plot.")
            return

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Pick a few synthetic images at random, with a fixed seed.
        count = min(SYNTHETIC_EXAMPLES, synthetic.size)
        chosen = np.random.default_rng(RANDOM_SEED).choice(synthetic, size=count, replace=False)
        figure, axes = plt.subplots(1, count, figsize=(2.2 * count, 2.6))
        for axis, index in zip(np.atleast_1d(axes), chosen, strict=True):
            axis.imshow(images[index], cmap="gray")
            axis.set_title(f"Synthetic {CLASS_NAMES[labels[index]]}", fontsize=9)
            axis.axis("off")
        save_figure(figure, output_path)
    except (ValueError, IndexError) as error:
        logger.exception("Could not plot the synthetic examples.")
        raise BrainTumorClassifierError("Could not plot the synthetic examples.") from error


def plot_training_history(history: dict[str, list[float]], head_epochs: int, output_path: Path) -> None:
    """Plot the training and validation accuracy and loss for every epoch.

    Args:
        history: Metric name mapped to one value per epoch.
        head_epochs: Number of phase 1 epochs, marked with a dotted line.
        output_path: Destination PNG file.

    Raises:
        BrainTumorClassifierError: If a metric is missing or the figure
            cannot be saved.

    Examples:
        >>> plot_training_history(history, 5, Path("outputs/figures/training_curves.png"))
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 2, figsize=(12, 4))
        for axis, metric, title in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss"), strict=True):
            axis.plot(history[metric], label="Training")
            axis.plot(history[f"val_{metric}"], label="Validation")
            # The dotted line shows where fine-tuning (phase 2) starts.
            axis.axvline(head_epochs - 0.5, color="grey", linestyle=":", linewidth=1)
            axis.set(title=title, xlabel="Epoch")
            axis.legend(frameon=False)
            axis.grid(alpha=0.3)
        save_figure(figure, output_path)
    except (KeyError, ValueError) as error:
        logger.exception("Could not plot the training history.")
        raise BrainTumorClassifierError("Could not plot the training history.") from error


def plot_confusion_matrix(confusion: NDArray[np.int64], title: str, output_path: Path) -> None:
    """Plot a confusion matrix as counts and as row percentages.

    Args:
        confusion: Confusion matrix, rows are true classes.
        title: Figure title.
        output_path: Destination PNG file.

    Raises:
        BrainTumorClassifierError: If the figure cannot be drawn or saved.

    Examples:
        >>> plot_confusion_matrix(confusion, "Test set", Path("outputs/figures/test_confusion_matrix.png"))
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        names = list(CLASS_NAMES)

        # Left: number of images. Right: share of each true class.
        row_share = confusion / confusion.sum(axis=1, keepdims=True).clip(min=1)
        sns.heatmap(
            confusion, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, cbar=False, ax=axes[0]
        )
        sns.heatmap(
            row_share, annot=True, fmt=".1%", cmap="Blues", vmin=0, vmax=1,
            xticklabels=names, yticklabels=names, cbar=False, ax=axes[1],
        )  # fmt: skip
        axes[0].set_title(f"{title}: counts")
        axes[1].set_title(f"{title}: share of each true class")
        for axis in axes:
            axis.set(xlabel="Predicted class", ylabel="True class")
        save_figure(figure, output_path)
    except ValueError as error:
        logger.exception("Could not plot the confusion matrix.")
        raise BrainTumorClassifierError("Could not plot the confusion matrix.") from error


def plot_roc_curves(
    true_labels: NDArray[np.int64], probabilities: NDArray[np.float64], title: str, output_path: Path
) -> None:
    """Plot the one-vs-rest ROC curve of every class.

    Args:
        true_labels: True class labels.
        probabilities: Predicted probabilities.
        title: Figure title.
        output_path: Destination PNG file.

    Raises:
        BrainTumorClassifierError: If the figure cannot be drawn or saved.

    Examples:
        >>> plot_roc_curves(test_labels, probabilities, "Test set", Path("outputs/figures/test_roc_curves.png"))
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(7, 5.5))
        one_hot = label_binarize(true_labels, classes=np.arange(NUM_CLASSES))
        for index, name in enumerate(CLASS_NAMES):
            # Skip a class that has no positive or no negative examples.
            if not 0 < one_hot[:, index].sum() < len(true_labels):
                continue
            false_pos_rate, true_pos_rate, _ = roc_curve(one_hot[:, index], probabilities[:, index])
            auc = roc_auc_score(one_hot[:, index], probabilities[:, index])
            axis.plot(false_pos_rate, true_pos_rate, label=f"{name} (AUC {auc:.3f})")

        # The dashed diagonal is what random guessing would score.
        axis.plot([0, 1], [0, 1], "k--", linewidth=1)
        axis.set(xlabel="False positive rate", ylabel="True positive rate", title=f"{title}: ROC curves")
        axis.legend(loc="lower right", frameon=False)
        axis.grid(alpha=0.3)
        save_figure(figure, output_path)
    except ValueError as error:
        logger.exception("Could not plot the ROC curves.")
        raise BrainTumorClassifierError("Could not plot the ROC curves.") from error


# ----------------------------------------------------------------------------
# Class
# ----------------------------------------------------------------------------


class BrainTumorClassifier:
    """Run the brain tumor classification workflow and keep its results.

    Each method is one step of the workflow. The data of each step is stored
    on the object, so the next step can use it:

    load_dataset -> split_dataset -> preprocess_images -> balance_training_set
    -> train_model -> evaluate_model. The run method calls all of them in order.

    Attributes:
        data_dir: Folder that holds the four class folders.
        output_dir: Folder for the model, metrics, figures and log file.
        image_size: Side length of the preprocessed images in pixels.
        fine_tune_epochs: Maximum training epochs of fine-tuning (phase 2).
        weights: "imagenet" for pretrained weights, or "none" for random ones.
        dataset: One row per image after load_dataset, with its split after
            split_dataset.
        images, labels, is_original: Preprocessed arrays for each split.
        train_images, train_labels: The training set balanced by SMOTE.
        model: The trained CNN.
        history: Accuracy and loss for every training epoch.
    """

    def __init__(
        self,
        data_dir: Path,
        *,
        output_dir: Path = OUTPUT_DIR,
        image_size: int = IMAGE_SIZE,
        fine_tune_epochs: int = FINE_TUNE_EPOCHS,
        weights: str = WEIGHTS,
    ) -> None:
        """Check the settings and create the output folders.

        Args:
            data_dir: Folder that holds the four class folders.
            output_dir: Folder for the model, metrics, figures and log file.
            image_size: Side length of the preprocessed images in pixels.
            fine_tune_epochs: Maximum training epochs of fine-tuning.
            weights: "imagenet" for pretrained weights, or "none".

        Raises:
            BrainTumorClassifierError: If a setting is invalid or a folder
                cannot be created.

        Examples:
            >>> classifier = BrainTumorClassifier(Path("archive/mri"))
        """
        try:
            if image_size < 32:
                raise ValueError("Image size must be at least 32 pixels.")
            if fine_tune_epochs < 1:
                raise ValueError("The number of fine-tuning epochs must be positive.")
            if weights not in ("imagenet", "none"):
                raise ValueError('Weights must be "imagenet" or "none".')

            self.data_dir = Path(data_dir)
            self.output_dir = Path(output_dir)
            self.image_size = image_size
            self.fine_tune_epochs = fine_tune_epochs
            self.weights = weights

            # Results of the steps, filled in as the workflow runs.
            self.dataset = pd.DataFrame()
            self.images: dict[str, NDArray[np.uint8]] = {}
            self.labels: dict[str, NDArray[np.int64]] = {}
            self.is_original: dict[str, NDArray[np.bool_]] = {}
            self.train_images = np.empty((0, image_size, image_size), np.uint8)
            self.train_labels = np.empty(0, np.int64)
            self.model: tf.keras.Model | None = None
            self.history: dict[str, list[float]] = {}

            # One folder for the figures, one for the metric tables.
            self.figure_dir = self.output_dir / "figures"
            self.metric_dir = self.output_dir / "metrics"
            self.model_path = self.output_dir / MODEL_FILE_NAME
            self.figure_dir.mkdir(parents=True, exist_ok=True)
            self.metric_dir.mkdir(parents=True, exist_ok=True)
        except (ValueError, TypeError, OSError) as error:
            logger.exception("Could not create the classifier.")
            raise BrainTumorClassifierError("Could not create the classifier.") from error

    def load_dataset(self) -> pd.DataFrame:
        """List every image with its class, scan ID and original-scan flag.

        Returns:
            One row per image with columns path, label, class, scan_id and
            is_original.

        Raises:
            BrainTumorClassifierError: If the dataset folder or a class folder
                is missing or empty.

        Examples:
            >>> classifier.load_dataset().shape
            (21672, 5)
        """
        logger.info("Loading the dataset from %s.", self.data_dir)
        try:
            if not self.data_dir.is_dir():
                raise FileNotFoundError(f"Dataset folder not found: {self.data_dir}")

            rows = []
            for label, folder in enumerate(CLASS_FOLDERS):
                # Sort the files so that every run lists them in the same order.
                files = sorted(
                    path for path in (self.data_dir / folder).glob("*") if path.suffix.lower() in IMAGE_EXTENSIONS
                )
                if not files:
                    raise FileNotFoundError(f"No images found in {self.data_dir / folder}")
                for path in files:
                    rows.append(
                        {
                            "path": str(path),
                            "label": label,
                            "class": CLASS_NAMES[label],
                            "scan_id": get_scan_id(path),
                            "is_original": is_original_image(path),
                        }
                    )

            self.dataset = pd.DataFrame(rows)
            logger.info("Found %d images:\n%s", len(self.dataset), self.dataset["class"].value_counts().sort_index())
            return self.dataset
        except OSError as error:
            logger.exception("Could not load the dataset.")
            raise BrainTumorClassifierError("Could not load the dataset.") from error

    def split_dataset(self) -> pd.DataFrame:
        """Split the dataset 80/10/10 into training, validation and test sets.

        Scans, not images, are split, stratified by class. All seven versions
        of a scan land in the same set, so the model is never tested on a copy
        of a scan it trained on, and every set keeps the class proportions.

        Returns:
            The dataset with a new column split: "train", "val" or "test".

        Raises:
            BrainTumorClassifierError: If the dataset is not loaded or a scan
                ends up in two sets.

        Examples:
            >>> classifier.split_dataset()["split"].value_counts()["test"]
            2170
        """
        logger.info("Splitting the dataset 80/10/10 by scan.")
        try:
            if self.dataset.empty:
                raise ValueError("Load the dataset first.")

            # One row per scan, with its class, so that scans are split, not images.
            scans = self.dataset.groupby("scan_id")["label"].first()
            scan_ids, scan_labels = scans.index.to_numpy(), scans.to_numpy()

            # First split off 20% of the scans, then cut that 20% in half.
            holdout = VAL_FRACTION + TEST_FRACTION
            train_ids, rest_ids, _, rest_labels = train_test_split(
                scan_ids, scan_labels, test_size=holdout, stratify=scan_labels, random_state=RANDOM_SEED
            )
            val_ids, test_ids = train_test_split(
                rest_ids, test_size=TEST_FRACTION / holdout, stratify=rest_labels, random_state=RANDOM_SEED
            )

            # Give every image the split of its scan.
            split_of = {
                **dict.fromkeys(train_ids, "train"),
                **dict.fromkeys(val_ids, "val"),
                **dict.fromkeys(test_ids, "test"),
            }
            self.dataset["split"] = self.dataset["scan_id"].map(split_of)

            # Safety check: no scan may appear in more than one set.
            splits_per_scan = self.dataset.groupby("scan_id")["split"].nunique()
            if (splits_per_scan > 1).any():
                raise ValueError("Data leakage: a scan appears in more than one set.")

            self.dataset.to_csv(self.output_dir / "split.csv", index=False)
            logger.info("Images per class and set:\n%s", pd.crosstab(self.dataset["class"], self.dataset["split"]))
            return self.dataset
        except (ValueError, KeyError, OSError) as error:
            logger.exception("Could not split the dataset.")
            raise BrainTumorClassifierError("Could not split the dataset.") from error

    def preprocess_images(self) -> None:
        """Preprocess every image with OpenCV and store one array per set.

        Raises:
            BrainTumorClassifierError: If the dataset is not split or an image
                cannot be preprocessed.

        Examples:
            >>> classifier.preprocess_images()
            >>> classifier.images["test"].shape
            (2170, 300, 300)
        """
        logger.info("Preprocessing %d images with OpenCV.", len(self.dataset))
        try:
            if "split" not in self.dataset.columns:
                raise ValueError("Split the dataset first.")

            start = time.perf_counter()
            for split in SPLIT_NAMES:
                part = self.dataset[self.dataset["split"] == split]
                # Stack the preprocessed images of this set into one array.
                self.images[split] = np.stack(
                    [preprocess_mri_image(Path(path), self.image_size) for path in part["path"]]
                )
                self.labels[split] = part["label"].to_numpy(np.int64)
                self.is_original[split] = part["is_original"].to_numpy(bool)
                logger.info("%s set: %s images.", split, f"{len(part):,}")
            logger.info("Preprocessing took %.1f min.", (time.perf_counter() - start) / 60)
        except (ValueError, MemoryError) as error:
            logger.exception("Could not preprocess the images.")
            raise BrainTumorClassifierError("Could not preprocess the images.") from error

    def balance_training_set(self) -> None:
        """Balance the training set with SMOTE and plot the result.

        The validation and test sets are not changed, so they stay real scans.

        Raises:
            BrainTumorClassifierError: If the images are not preprocessed or
                SMOTE fails.

        Examples:
            >>> classifier.balance_training_set()
            >>> len(classifier.train_labels)
            20440
        """
        logger.info("Balancing the training set with SMOTE.")
        try:
            if "train" not in self.images:
                raise ValueError("Preprocess the images first.")

            before = count_images_per_class(self.labels["train"])
            self.train_images, self.train_labels, is_synthetic = balance_with_smote(
                self.images["train"], self.labels["train"], seed=RANDOM_SEED
            )
            after = count_images_per_class(self.train_labels)

            for name in CLASS_NAMES:
                logger.info("%-10s %5d -> %5d training images.", name, before[name], after[name])
            plot_class_balance(before, after, self.figure_dir / "smote_class_balance.png")
            plot_synthetic_examples(
                self.train_images, self.train_labels, is_synthetic, self.figure_dir / "smote_synthetic_examples.png"
            )
        except ValueError as error:
            logger.exception("Could not balance the training set.")
            raise BrainTumorClassifierError("Could not balance the training set.") from error

    def train_model(self) -> dict[str, list[float]]:
        """Train the CNN in two phases on the balanced training set.

        Phase 1 trains only the new output layers, with the backbone frozen.
        Phase 2 unfreezes the backbone (except its BatchNorm layers) and
        fine-tunes everything with a smaller, slowly decreasing learning rate.
        Early stopping watches the validation accuracy and keeps the best
        epoch, which is saved to disk. The test set is not used here.

        Returns:
            Accuracy and loss for every epoch, for training and validation.

        Raises:
            BrainTumorClassifierError: If the training set is not balanced or
                training fails.

        Examples:
            >>> history = classifier.train_model()
            >>> max(history["val_accuracy"])
            0.9871
        """
        logger.info("Training the CNN on %d images.", len(self.train_labels))
        import tensorflow as tf
        from tensorflow import keras

        try:
            if len(self.train_labels) == 0:
                raise ValueError("Balance the training set first.")

            # Fix every random seed, so that the run can be repeated.
            random.seed(RANDOM_SEED)
            np.random.seed(RANDOM_SEED)
            tf.random.set_seed(RANDOM_SEED)

            # On a GPU, 16-bit math roughly halves the training time.
            if tf.config.list_physical_devices("GPU"):
                keras.mixed_precision.set_global_policy("mixed_float16")

            train_data = make_tf_dataset(
                self.train_images, self.train_labels, BATCH_SIZE, shuffle=True, seed=RANDOM_SEED
            )
            val_data = make_tf_dataset(self.images["val"], self.labels["val"], PREDICTION_BATCH_SIZE)
            model, backbone = build_cnn_model(self.image_size, self.weights)
            # Label smoothing stops the model from becoming overconfident.
            loss = keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)

            # Phase 1: train only the new output layers.
            start = time.perf_counter()
            model.compile(optimizer=keras.optimizers.Adam(HEAD_LEARNING_RATE), loss=loss, metrics=["accuracy"])
            phase_1 = model.fit(train_data, validation_data=val_data, epochs=HEAD_EPOCHS, verbose=2)

            # Phase 2: fine-tune the whole network. Stop when validation accuracy
            # has not improved for 8 epochs, and keep (and save) the best epoch.
            prepare_fine_tuning(model, backbone, loss, len(self.train_labels), self.fine_tune_epochs)
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor="val_accuracy", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True
                ),
                keras.callbacks.ModelCheckpoint(str(self.model_path), monitor="val_accuracy", save_best_only=True),
            ]
            phase_2 = model.fit(
                train_data, validation_data=val_data, epochs=self.fine_tune_epochs, callbacks=callbacks, verbose=2
            )

            # Join the two phases into one history and save it.
            self.model = model
            self.history = {key: phase_1.history[key] + phase_2.history.get(key, []) for key in phase_1.history}
            self.save_training_results((time.perf_counter() - start) / 60)
            return self.history
        except (ValueError, OSError, tf.errors.OpError) as error:
            logger.exception("Training failed.")
            raise BrainTumorClassifierError("Training failed.") from error

    def save_training_results(self, minutes: float) -> None:
        """Save the training history, the training curves and a short summary.

        Args:
            minutes: How long the training took.

        Raises:
            BrainTumorClassifierError: If there is no training history or a
                file cannot be written.

        Examples:
            >>> classifier.save_training_results(170.0)
        """
        try:
            if not self.history:
                raise ValueError("Train the model first.")
            best_epoch = int(np.argmax(self.history["val_accuracy"]))
            pd.DataFrame(self.history).rename_axis("epoch").to_csv(self.metric_dir / "training_history.csv")
            plot_training_history(self.history, HEAD_EPOCHS, self.figure_dir / "training_curves.png")
            summary = {
                "training_images_after_smote": len(self.train_labels),
                "epochs_run": len(self.history["accuracy"]),
                "best_epoch": best_epoch + 1,
                "best_val_accuracy": float(self.history["val_accuracy"][best_epoch]),
                "training_minutes": round(minutes, 1),
            }
            (self.metric_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
            logger.info("Training took %.1f min. Best epoch: %d.", minutes, best_epoch + 1)
        except (ValueError, KeyError, OSError) as error:
            logger.exception("Could not save the training results.")
            raise BrainTumorClassifierError("Could not save the training results.") from error

    def predict_probabilities(self, images: NDArray[np.uint8]) -> NDArray[np.float64]:
        """Predict the class probabilities of preprocessed images.

        Args:
            images: Preprocessed images, shape (n, size, size), dtype uint8.

        Returns:
            Probabilities, shape (n, 4), in the same order as the images.

        Raises:
            BrainTumorClassifierError: If there is no trained model or the
                images have the wrong shape.

        Examples:
            >>> classifier.predict_probabilities(classifier.images["test"]).shape
            (2170, 4)
        """
        try:
            if self.model is None:
                raise ValueError("Train the model first.")
            dataset = make_tf_dataset(images, batch_size=PREDICTION_BATCH_SIZE).map(lambda batch, _: batch)
            return np.asarray(self.model.predict(dataset, verbose=0), dtype=np.float64)
        except ValueError as error:
            logger.exception("Prediction failed.")
            raise BrainTumorClassifierError("Prediction failed.") from error

    def evaluate_model(self) -> dict[str, dict[str, float | str]]:
        """Compute the classification metrics on the three sets and check the fit.

        Metrics are reported twice: for the original scans only (the headline
        numbers) and for all images including the augmented copies. The
        synthetic SMOTE images are never scored.

        Returns:
            The fit diagnosis for original scans and for all images.

        Raises:
            BrainTumorClassifierError: If there is no trained model or the
                metrics cannot be computed.

        Examples:
            >>> classifier.evaluate_model()["original"]["verdict"]
            'good fit'
        """
        logger.info("Evaluating the model on the training, validation and test sets.")
        try:
            if self.model is None or not self.images:
                raise ValueError("Preprocess the images and train the model first.")

            metrics: dict[str, dict[str, dict[str, float]]] = {"original": {}, "all": {}}
            for split in SPLIT_NAMES:
                probabilities = self.predict_probabilities(self.images[split])
                labels = self.labels[split]
                all_images = np.ones(len(labels), bool)

                for subset, mask in (("original", self.is_original[split]), ("all", all_images)):
                    overall, per_class, confusion = compute_classification_metrics(labels[mask], probabilities[mask])
                    metrics[subset][split] = overall

                    # Per-class table and figures for the test set, original scans, as in the paper.
                    if split == "test" and subset == "original":
                        per_class.to_csv(self.metric_dir / "test_per_class.csv")
                        title = "Test set, original scans"
                        plot_confusion_matrix(confusion, title, self.figure_dir / "test_confusion_matrix.png")
                        plot_roc_curves(
                            labels[mask], probabilities[mask], title, self.figure_dir / "test_roc_curves.png"
                        )

            # Save the metric tables and apply the overfitting/underfitting rule.
            diagnosis = {}
            for subset, table in metrics.items():
                frame = pd.DataFrame(table)
                frame.to_csv(self.metric_dir / f"metrics_{subset}.csv")
                logger.info("Classification metrics, %s images:\n%s", subset, frame.round(4))
                diagnosis[subset] = diagnose_model_fit(
                    table["train"]["accuracy"], table["val"]["accuracy"], table["test"]["accuracy"]
                )
                logger.info("Model fit, %s images: %s.", subset, diagnosis[subset]["verdict"])
            (self.metric_dir / "fit_diagnosis.json").write_text(json.dumps(diagnosis, indent=2))
            return diagnosis
        except (ValueError, KeyError, OSError) as error:
            logger.exception("Evaluation failed.")
            raise BrainTumorClassifierError("Evaluation failed.") from error

    def run(self) -> dict[str, dict[str, float | str]]:
        """Run the complete workflow, from loading the data to evaluation.

        Returns:
            The fit diagnosis from evaluate_model.

        Raises:
            BrainTumorClassifierError: If any step fails.

        Examples:
            >>> BrainTumorClassifier(Path("archive/mri")).run()["original"]["verdict"]
            'good fit'
        """
        logger.info("Starting the brain tumor classification workflow.")
        steps = (
            self.load_dataset,
            self.split_dataset,
            self.preprocess_images,
            self.balance_training_set,
            self.train_model,
        )
        step_name = ""
        try:
            # Run the steps in order; each one uses the results of the one before.
            for step in steps:
                step_name = step.__name__
                step()
            step_name = "evaluate_model"
            diagnosis = self.evaluate_model()
        except BrainTumorClassifierError:
            # The step already logged the details; record where the workflow stopped.
            logger.error("The workflow stopped at the step %s.", step_name)
            raise
        logger.info("Workflow finished. Results are in %s.", self.output_dir)
        return diagnosis


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def configure_logging(log_file: Path) -> None:
    """Send log messages to the console and to a log file.

    Args:
        log_file: Path of the log file.

    Raises:
        BrainTumorClassifierError: If the log file cannot be created.

    Examples:
        >>> configure_logging(Path("outputs/brain_tumor_classifier.log"))
    """
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format=LOG_FORMAT,
            datefmt="%H:%M:%S",
            handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)],
            force=True,
        )
    except OSError as error:
        raise BrainTumorClassifierError(f"Could not create the log file {log_file}.") from error


def main() -> int:
    """Run the brain tumor classifier and report the total running time.

    Returns:
        0 if the program finished, 1 if it stopped with an error.

    Examples:
        $ python brain_tumor_classifier.py
    """
    start = time.perf_counter()
    try:
        configure_logging(OUTPUT_DIR / LOG_FILE_NAME)
        classifier = BrainTumorClassifier(find_data_directory())
        classifier.run()
    except BrainTumorClassifierError as error:
        # The failing function already logged the full details; give a one-line summary here.
        logger.error("The program stopped with an error: %s", error)
        return 1
    finally:
        logger.info("Total running time: %.1f min.", (time.perf_counter() - start) / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
