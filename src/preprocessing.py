"""Step 2: OpenCV preprocessing of every image, then one NumPy array per split.

For each MRI image:
    grayscale -> median blur (denoise) -> find the head outline (threshold + morphology + largest contour)
    -> crop to the head -> CLAHE contrast enhancement -> resize to IMG_SIZE x IMG_SIZE

Preprocessed images are cached as PNG files, then stacked into uint8 arrays (train / val / test) that the SMOTE
and training steps load directly.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config as C


def find_head_box(gray):
    """Bounding box (x, y, w, h) of the head, or None if no clear outline is found."""
    blur = cv2.GaussianBlur(cv2.medianBlur(gray, 5), (5, 5), 0)
    border = np.concatenate([blur[:5].ravel(), blur[-5:].ravel(), blur[:, :5].ravel(), blur[:, -5:].ravel()])
    _, mask = cv2.threshold(blur, float(np.median(border)) + 15, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return (x, y, w, h) if w * h >= 0.05 * gray.size else None


def preprocess_image(path, size=C.IMG_SIZE):
    """Full OpenCV pipeline for one image; returns a size x size uint8 grayscale array."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"OpenCV could not read {path}")
    clean = cv2.medianBlur(gray, 3)
    box = find_head_box(gray)
    if box is not None:
        x, y, w, h = box
        pad = int(0.02 * max(gray.shape))
        clean = clean[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    clean = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(clean)   # one object per image: thread-safe
    interp = cv2.INTER_AREA if max(clean.shape) >= size else cv2.INTER_CUBIC
    return cv2.resize(clean, (size, size), interpolation=interp)


def cache_path(path):
    p = Path(path)
    return C.CACHE_DIR / p.parent.name / (p.stem + ".png")


def preprocess_and_cache(path):
    out = cache_path(path)
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), preprocess_image(path))


def build_split_arrays(df):
    """Stack the cached images of each split into X (N, S, S) uint8 plus labels and an is-original flag."""
    for split in ("train", "val", "test"):
        part = df[df.split == split]
        X = np.stack([cv2.imread(str(cache_path(p)), cv2.IMREAD_GRAYSCALE) for p in part.path])
        np.save(C.ARRAY_DIR / f"{split}_X.npy", X)
        np.save(C.ARRAY_DIR / f"{split}_y.npy", part.label.to_numpy(np.int64))
        np.save(C.ARRAY_DIR / f"{split}_is_original.npy", part.is_original.to_numpy(bool))
        print(f"  {split:<5} X {X.shape} ({X.nbytes / 1e9:.2f} GB)")


def load_split(split):
    """Load the arrays of one split: X (uint8), y (int), is_original (bool)."""
    return tuple(np.load(C.ARRAY_DIR / f"{split}_{name}.npy") for name in ("X", "y", "is_original"))


def main():
    C.make_dirs()
    df = pd.read_csv(C.SPLIT_CSV)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        list(pool.map(preprocess_and_cache, df.path))
    print(f"OpenCV preprocessed {len(df)} images at {C.IMG_SIZE}x{C.IMG_SIZE} in {time.time() - t0:.0f}s")
    build_split_arrays(df)
    print(f"Saved arrays to {C.ARRAY_DIR}")


if __name__ == "__main__":
    main()
