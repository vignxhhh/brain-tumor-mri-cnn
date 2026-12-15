"""Step 3: balance the TRAINING set with SMOTE (Synthetic Minority Over-sampling Technique).

The 'normal' class has roughly half as many scans as each tumor class. SMOTE creates new, synthetic training
images for the smaller classes until every class matches the largest one. For each new sample it:
    1. picks a real image x of the minority class,
    2. finds its k nearest neighbours of the same class (k = SMOTE_K_NEIGHBORS),
    3. picks one neighbour n and a random number t between 0 and 1,
    4. creates x_new = x + t * (n - x), a point on the line between the two images.

Each image is flattened to a vector of IMG_SIZE * IMG_SIZE pixel values for this.

SMOTE is applied ONLY to the training set, and only AFTER the split. The validation and test sets stay
untouched, real scans. Running SMOTE before splitting would let synthetic copies of test images leak into
training and inflate the test score.
"""
import numpy as np
from imblearn.over_sampling import SMOTE

import config as C
from preprocessing import load_split


def apply_smote(X, y):
    """Return (X_balanced, y_balanced, is_synthetic). X is (N, S, S) uint8; the output keeps that shape."""
    n, h, w = X.shape
    smote = SMOTE(sampling_strategy="auto", k_neighbors=C.SMOTE_K_NEIGHBORS, random_state=C.SEED)
    # Float pixels: SMOTE subtracts images (n - x), which would wrap around below 0 with uint8 values
    X_res, y_res = smote.fit_resample(X.reshape(n, h * w).astype(np.float32), y)
    is_synthetic = np.arange(len(y_res)) >= n          # imblearn appends the new samples after the originals
    X_res = np.clip(np.rint(X_res), 0, 255).astype(np.uint8).reshape(-1, h, w)
    return X_res, y_res.astype(np.int64), is_synthetic


def class_counts(y):
    return {C.SHORT_NAMES[k]: int((y == k).sum()) for k in range(C.NUM_CLASSES)}


def save_figures(X_res, y_res, is_synthetic, before, after):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6))
    pos = np.arange(C.NUM_CLASSES)
    ax.bar(pos - 0.2, list(before.values()), 0.4, label="before SMOTE", color="#9aa4b1")
    ax.bar(pos + 0.2, list(after.values()), 0.4, label="after SMOTE", color="#2f7fd8")
    ax.set_xticks(pos, C.SHORT_NAMES)
    ax.set_ylabel("training images")
    ax.set_title("Training set class balance (validation and test are unchanged)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "smote_class_balance.png", dpi=120)
    plt.close(fig)

    synth = np.flatnonzero(is_synthetic)
    if len(synth):
        pick = np.random.default_rng(C.SEED).choice(synth, size=min(6, len(synth)), replace=False)
        fig, axes = plt.subplots(1, len(pick), figsize=(2.2 * len(pick), 2.6))
        for a, i in zip(np.atleast_1d(axes), pick):
            a.imshow(X_res[i], cmap="gray")
            a.set_title(f"synthetic {C.SHORT_NAMES[y_res[i]]}", fontsize=9)
            a.axis("off")
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / "smote_synthetic_examples.png", dpi=120)
        plt.close(fig)


def main():
    C.make_dirs()
    X, y, _ = load_split("train")
    before = class_counts(y)
    X_res, y_res, is_synthetic = apply_smote(X, y)
    after = class_counts(y_res)
    np.save(C.ARRAY_DIR / "train_smote_X.npy", X_res)
    np.save(C.ARRAY_DIR / "train_smote_y.npy", y_res)
    np.save(C.ARRAY_DIR / "train_smote_is_synthetic.npy", is_synthetic)
    save_figures(X_res, y_res, is_synthetic, before, after)
    print("Training images per class")
    print(f"  {'class':<11}{'before':>8}{'after':>8}{'added':>8}")
    for k in before:
        print(f"  {k:<11}{before[k]:>8}{after[k]:>8}{after[k] - before[k]:>8}")
    print(f"  {'total':<11}{len(y):>8}{len(y_res):>8}{int(is_synthetic.sum()):>8}")
    print("Validation and test sets are not touched by SMOTE.")


if __name__ == "__main__":
    main()
