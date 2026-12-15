"""Step 1: stratified 80 / 10 / 10 split of the dataset into training, validation and test sets.

The dataset holds every MRI scan once as an original plus six augmented copies (suffixes _BR_, _DA_, _HF_,
_RO_, _SP_, _VF_). Splitting image by image would put copies of the same scan in both training and test, which
leaks the answer. So the split is done on *scans*: all seven images of a scan land in the same set. The split is
stratified by class, so every set keeps the same class proportions as the full dataset.

This runs BEFORE SMOTE. SMOTE is applied later to the training set only.
"""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C

AUG_SUFFIX = re.compile(r"_(BR|DA|HF|RO|SP|VF)_$", re.IGNORECASE)
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def scan_id(path):
    """Images of the same scan share this id, e.g. 'glioma_tumor/G_10' for G_10.jpg and G_10_HF_.jpg."""
    return f"{path.parent.name}/{AUG_SUFFIX.sub('', path.stem)}"


def is_original(path):
    return AUG_SUFFIX.search(path.stem) is None


def list_images(data_dir):
    rows = []
    for label, cls in enumerate(C.CLASS_NAMES):
        files = sorted(p for p in (data_dir / cls).glob("*") if p.suffix.lower() in IMAGE_EXT)
        if not files:
            raise FileNotFoundError(f"No images found in {data_dir / cls}")
        rows += [{"path": str(p), "label": label, "class": C.SHORT_NAMES[label], "scan_id": scan_id(p),
                  "is_original": is_original(p)} for p in files]
    return pd.DataFrame(rows)


def split_scans(df):
    """Assign each scan to 'train', 'val' or 'test' with a stratified split on the scan's class."""
    scans = df.groupby("scan_id")["label"].first()
    ids, labels = scans.index.to_numpy(), scans.to_numpy()
    holdout = C.VAL_FRAC + C.TEST_FRAC
    train_ids, rest_ids, _, rest_y = train_test_split(ids, labels, test_size=holdout, stratify=labels,
                                                      random_state=C.SEED)
    val_ids, test_ids = train_test_split(rest_ids, test_size=C.TEST_FRAC / holdout, stratify=rest_y,
                                         random_state=C.SEED)
    split_of = {**dict.fromkeys(train_ids, "train"), **dict.fromkeys(val_ids, "val"),
                **dict.fromkeys(test_ids, "test")}
    out = df.copy()
    out["split"] = out["scan_id"].map(split_of)
    return out


def check_no_leak(df):
    sets = {s: set(df.loc[df.split == s, "scan_id"]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]), \
        "a scan appears in more than one split"


def summary(df):
    table = pd.crosstab(df["class"], df["split"]).reindex(columns=["train", "val", "test"])
    table.loc["total"] = table.sum()
    scans = pd.crosstab(df.drop_duplicates("scan_id")["class"], df.drop_duplicates("scan_id")["split"])
    share = (scans / scans.sum()).reindex(columns=["train", "val", "test"]).round(3)
    return table, share


def main():
    C.make_dirs()
    df = split_scans(list_images(C.DATA_DIR))
    check_no_leak(df)
    df.to_csv(C.SPLIT_CSV, index=False)
    table, share = summary(df)
    n_scans = df.scan_id.nunique()
    print(f"Dataset: {C.DATA_DIR} | {len(df)} images from {n_scans} scans")
    for s in ("train", "val", "test"):
        part = df[df.split == s]
        print(f"  {s:<5} {len(part):>6} images  {part.scan_id.nunique():>5} scans  "
              f"({part.scan_id.nunique() / n_scans:.1%} of scans)")
    print("\nImages per class and split:\n" + table.to_string())
    print("\nClass share of scans in each split (stratified, so the columns match):\n" + share.to_string())
    print(f"\nNo scan appears in two splits. Saved {C.SPLIT_CSV}")


if __name__ == "__main__":
    main()
