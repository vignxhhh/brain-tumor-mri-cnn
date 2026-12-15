"""Classification metrics: every metric used in the project, for one set of predictions.

Overall: accuracy, error rate, balanced accuracy, precision / recall (sensitivity) / specificity / F1 (macro and
weighted), Cohen's kappa, Matthews correlation coefficient (MCC), log loss, ROC-AUC (macro and weighted,
one-vs-rest), PR-AUC (macro) and top-2 accuracy.
Per class: precision, recall, specificity, F1, ROC-AUC, PR-AUC and support. Plus the confusion matrix.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, log_loss, matthews_corrcoef, precision_recall_fscore_support,
                             roc_auc_score, top_k_accuracy_score)
from sklearn.preprocessing import label_binarize

import config as C


def compute_metrics(y_true, probs):
    """Return (overall: dict, per_class: DataFrame, confusion_matrix: ndarray)."""
    probs = np.clip(np.asarray(probs, np.float64), 1e-7, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    y_true = np.asarray(y_true)
    y_pred = probs.argmax(axis=1)
    K, lab = C.NUM_CLASSES, np.arange(C.NUM_CLASSES)

    cm = confusion_matrix(y_true, y_pred, labels=lab)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    tn = cm.sum() - tp - fp - fn
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=lab, zero_division=0)
    spec = np.divide(tn, tn + fp, out=np.zeros(K), where=(tn + fp) > 0)

    y_bin = label_binarize(y_true, classes=lab)
    roc_k, ap_k = np.full(K, np.nan), np.full(K, np.nan)
    for k in lab:
        if 0 < y_bin[:, k].sum() < len(y_true):
            roc_k[k] = roc_auc_score(y_bin[:, k], probs[:, k])
            ap_k[k] = average_precision_score(y_bin[:, k], probs[:, k])

    w = support / max(support.sum(), 1)
    has_auc = ~np.isnan(roc_k)
    overall = {
        "accuracy": accuracy_score(y_true, y_pred),
        "error rate": 1 - accuracy_score(y_true, y_pred),
        "balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision (macro)": prec.mean(), "precision (weighted)": float(prec @ w),
        "recall / sensitivity (macro)": rec.mean(), "recall / sensitivity (weighted)": float(rec @ w),
        "specificity (macro)": spec.mean(),
        "F1 (macro)": f1.mean(), "F1 (weighted)": float(f1 @ w),
        "Cohen's kappa": cohen_kappa_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "log loss": log_loss(y_true, probs, labels=lab),
        "ROC-AUC (macro, OvR)": float(np.nanmean(roc_k)) if has_auc.any() else np.nan,
        "ROC-AUC (weighted, OvR)": float(np.nansum(roc_k * w) / w[has_auc].sum()) if has_auc.any() else np.nan,
        "PR-AUC (macro)": float(np.nanmean(ap_k)) if has_auc.any() else np.nan,
        "top-2 accuracy": top_k_accuracy_score(y_true, probs, k=2, labels=lab),
        "images": int(len(y_true)),
    }
    per_class = pd.DataFrame({"precision": prec, "recall (sensitivity)": rec, "specificity": spec, "F1": f1,
                              "ROC-AUC": roc_k, "PR-AUC (AP)": ap_k, "support": support}, index=C.SHORT_NAMES)
    return overall, per_class, cm


def main():
    """Self-check on a tiny hand-made example where the right answers are easy to verify."""
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    probs = np.eye(4)[[0, 0, 1, 2, 2, 2, 3, 3]] * 0.9 + 0.025      # one meningioma predicted as normal
    overall, per_class, cm = compute_metrics(y_true, probs)
    print(pd.Series(overall).round(4).to_string())
    print("\n" + per_class.round(3).to_string())
    print("\nConfusion matrix:\n", cm)
    assert abs(overall["accuracy"] - 7 / 8) < 1e-9
    assert cm[1, 2] == 1 and np.trace(cm) == 7
    print("\nmetrics.py self-check passed")


if __name__ == "__main__":
    main()
