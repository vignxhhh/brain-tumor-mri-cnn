"""Project settings shared by every step of the pipeline.

Each value can be overridden with an environment variable of the same name, for example
    IMG_SIZE=224 FT_EPOCHS=10 python src/main.py
"""
import glob
import os
from pathlib import Path

env = os.environ.get

# ---- Reproducibility ----------------------------------------------------------------------------
SEED = int(env("SEED", 42))

# ---- Classes ------------------------------------------------------------------------------------
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "normal", "pituitary_tumor"]   # dataset folder names
SHORT_NAMES = ["glioma", "meningioma", "normal", "pituitary"]                     # names used in reports
NUM_CLASSES = len(CLASS_NAMES)

# ---- Data split (stratified, by original scan) ---------------------------------------------------
TRAIN_FRAC = float(env("TRAIN_FRAC", 0.80))
VAL_FRAC = float(env("VAL_FRAC", 0.10))
TEST_FRAC = float(env("TEST_FRAC", 0.10))

# ---- Preprocessing and SMOTE --------------------------------------------------------------------
IMG_SIZE = int(env("IMG_SIZE", 300))            # EfficientNetB3's native input size
SMOTE_K_NEIGHBORS = int(env("SMOTE_K_NEIGHBORS", 5))

# ---- Model and training -------------------------------------------------------------------------
BACKBONE = env("BACKBONE", "EfficientNetB3")    # a CNN pretrained on ImageNet
WEIGHTS = env("WEIGHTS", "imagenet")            # "none" trains from random weights (used for quick tests)
BATCH_SIZE = int(env("BATCH_SIZE", 32))
HEAD_EPOCHS = int(env("HEAD_EPOCHS", 5))
FT_EPOCHS = int(env("FT_EPOCHS", 30))
FT_LR = float(env("FT_LR", 1e-4))
LABEL_SMOOTHING = float(env("LABEL_SMOOTHING", 0.1))
PATIENCE = int(env("PATIENCE", 8))

# ---- Fit diagnosis: how far apart test and validation scores may be and still count as a good fit --
FIT_TOLERANCE = float(env("FIT_TOLERANCE", 0.01))


def find_data_dir():
    """Return the folder that holds the four class folders (Kaggle, Colab or a local copy)."""
    if env("DATA_DIR"):
        return Path(env("DATA_DIR"))
    hits = glob.glob("/kaggle/input/**/glioma_tumor", recursive=True) or glob.glob("**/glioma_tumor", recursive=True)
    hits = [h for h in hits if "preprocessed" not in h and "outputs" not in h]
    return Path(os.path.dirname(sorted(hits, key=len)[0])) if hits else Path("archive/mri")


DATA_DIR = find_data_dir()
OUT_DIR = Path(env("OUT_DIR", "/kaggle/working/outputs" if os.path.isdir("/kaggle/working") else "outputs"))

# Where each step writes its results
SPLIT_CSV = OUT_DIR / "split.csv"
CACHE_DIR = OUT_DIR / f"preprocessed_{IMG_SIZE}"
ARRAY_DIR = OUT_DIR / "arrays"
MODEL_DIR = OUT_DIR / "models"
FIG_DIR = OUT_DIR / "figures"
METRIC_DIR = OUT_DIR / "metrics"
MODEL_PATH = MODEL_DIR / f"{BACKBONE.lower()}_smote_best.keras"


def make_dirs():
    for d in (OUT_DIR, CACHE_DIR, ARRAY_DIR, MODEL_DIR, FIG_DIR, METRIC_DIR):
        d.mkdir(parents=True, exist_ok=True)


def main():
    assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9, "split fractions must add up to 1"
    settings = {k: v for k, v in globals().items() if k.isupper()}
    width = max(map(len, settings))
    for k, v in settings.items():
        print(f"{k:<{width}}  {v}")


if __name__ == "__main__":
    main()
