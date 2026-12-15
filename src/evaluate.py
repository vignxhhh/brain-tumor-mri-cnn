"""Step 5: score the trained CNN on the training, validation and test sets with every classification metric,
then diagnose over- or underfitting.

* Training set: the REAL training images only (SMOTE's synthetic images are left out).
* Validation set and test set: real scans, never touched by SMOTE. The test set is scored here for the first and
  only time.

Every metric is reported twice: on all images, and on original scans only (augmented copies of a scan are not
independent images, so 'original scans' is the headline number).

Fit diagnosis (the professor's rule, comparing test with validation):
    test score  <  validation score  -> the model is overfitted
    test score  >  validation score  -> the model is underfitted
    within +/- FIT_TOLERANCE         -> good fit
The usual training-versus-validation gap is reported next to it as a second check.
"""
import json

import numpy as np
import pandas as pd
from tensorflow import keras

import config as C
from metrics import compute_metrics
from model import predict_probs
from preprocessing import load_split

SPLITS = ("train", "val", "test")
SPLIT_NAMES = {"train": "training", "val": "validation", "test": "test"}


def diagnose_fit(train_acc, val_acc, test_acc, tol=C.FIT_TOLERANCE):
    diff = test_acc - val_acc
    if diff < -tol:
        verdict = "OVERFITTED: test accuracy is below validation accuracy"
    elif diff > tol:
        verdict = "UNDERFITTED: test accuracy is above validation accuracy"
    else:
        verdict = "GOOD FIT: test and validation accuracy agree"
    return {"train accuracy": train_acc, "validation accuracy": val_acc, "test accuracy": test_acc,
            "test - validation": diff, "train - validation": train_acc - val_acc, "tolerance": tol,
            "verdict (test vs validation)": verdict}


def save_plots(y_true, probs, cm, tag, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score, roc_curve)
    from sklearn.preprocessing import label_binarize

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=C.SHORT_NAMES, yticklabels=C.SHORT_NAMES,
                ax=ax[0], cbar=False)
    ax[0].set_title(f"{title}: confusion matrix (counts)")
    sns.heatmap(cm / cm.sum(1, keepdims=True).clip(min=1), annot=True, fmt=".1%", cmap="Blues", vmin=0, vmax=1,
                xticklabels=C.SHORT_NAMES, yticklabels=C.SHORT_NAMES, ax=ax[1], cbar=False)
    ax[1].set_title("row-normalised (each row = 100% of that true class)")
    for a in ax:
        a.set_xlabel("Predicted")
        a.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"{tag}_confusion_matrix.png", dpi=110)
    plt.close(fig)

    y_bin = label_binarize(y_true, classes=np.arange(C.NUM_CLASSES))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for k, name in enumerate(C.SHORT_NAMES):
        if 0 < y_bin[:, k].sum() < len(y_true):
            fpr, tpr, _ = roc_curve(y_bin[:, k], probs[:, k])
            ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_bin[:, k], probs[:, k]):.4f})")
            pr, rc, _ = precision_recall_curve(y_bin[:, k], probs[:, k])
            ax[1].plot(rc, pr, label=f"{name} (AP {average_precision_score(y_bin[:, k], probs[:, k]):.4f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title=f"{title}: ROC curves")
    ax[1].set(xlabel="Recall", ylabel="Precision", title=f"{title}: precision-recall curves")
    ax[0].legend(loc="lower right")
    ax[1].legend(loc="lower left")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"{tag}_roc_pr_curves.png", dpi=110)
    plt.close(fig)


def save_split_comparison(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["accuracy", "balanced accuracy", "F1 (macro)", "MCC"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    pos = np.arange(len(names))
    for i, (split, color) in enumerate(zip(SPLITS, ["#9aa4b1", "#e0a030", "#2f7fd8"])):
        vals = [table.loc[n, split] for n in names]
        bars = ax.bar(pos + (i - 1) * 0.27, vals, 0.27, label=SPLIT_NAMES[split], color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(pos, names)
    ax.set_ylim(min(0.8, table.loc[names].min().min() - 0.02), 1.01)
    ax.set_title("Original scans: training vs validation vs test", pad=28)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "train_val_test_comparison.png", dpi=120)
    plt.close(fig)


def main():
    C.make_dirs()
    model = keras.models.load_model(C.MODEL_PATH)
    tables = {"all images": {}, "original scans": {}}
    for split in SPLITS:
        X, y, orig = load_split(split)
        probs = predict_probs(model, X)
        for subset, mask in [("all images", np.ones(len(y), bool)), ("original scans", orig)]:
            overall, per_class, cm = compute_metrics(y[mask], probs[mask])
            tables[subset][split] = overall
            short = subset.split()[0]
            per_class.to_csv(C.METRIC_DIR / f"{split}_per_class_{short}.csv")
            if split in ("val", "test") and subset == "original scans":
                save_plots(y[mask], probs[mask], cm, f"{split}_original",
                           f"{C.BACKBONE} + SMOTE, {SPLIT_NAMES[split]} scans")
            if split == "test":
                print(f"\n===== Test set, {subset} ({mask.sum()} images): per class =====")
                print(per_class.round(4).to_string())

    for subset, cols in tables.items():
        table = pd.DataFrame(cols)
        table.to_csv(C.METRIC_DIR / f"metrics_{subset.split()[0]}.csv")
        print(f"\n===== All classification metrics, {subset} =====")
        print(table.rename(columns=SPLIT_NAMES).round(4).to_string())
    orig_table = pd.DataFrame(tables["original scans"])
    save_split_comparison(orig_table)

    fit = {subset: diagnose_fit(*(tables[subset][s]["accuracy"] for s in SPLITS)) for subset in tables}
    (C.METRIC_DIR / "fit_diagnosis.json").write_text(json.dumps(fit, indent=2))
    print("\n===== Fit diagnosis =====")
    for subset, d in fit.items():
        print(f"{subset:>15}: train {d['train accuracy']:.4f} | validation {d['validation accuracy']:.4f} | "
              f"test {d['test accuracy']:.4f} -> {d['verdict (test vs validation)']} "
              f"(test - validation = {d['test - validation']:+.4f}, train - validation = "
              f"{d['train - validation']:+.4f})")


if __name__ == "__main__":
    main()
