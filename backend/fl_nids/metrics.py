"""Evaluation metrics: accuracy, macro precision / recall / F1, false-positive rate, confusion matrix."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

BENIGN_NAMES = {"benign", "normal", "normal traffic", "legitimate", "0"}


def compute_metrics(y_true, y_pred, class_names):
    C = len(class_names)
    labels = list(range(C))
    cm = confusion_matrix(y_true, y_pred, labels=labels)  # rows = actual, cols = predicted
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)

    n = cm.sum()
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = n - tp - fp - fn
    fpr = np.divide(fp, fp + tn, out=np.zeros(C), where=(fp + tn) > 0)  # one-vs-rest FPR per class

    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "fpr_macro": float(fpr.mean()),
        "per_class": [
            {"class": class_names[c], "precision": float(precision[c]), "recall": float(recall[c]),
             "f1": float(f1[c]), "fpr": float(fpr[c]), "support": int(support[c])}
            for c in labels
        ],
        "confusion": cm.tolist(),
        "binary_fpr": None,
        "binary_detection_rate": None,
    }

    # Intrusion-detection view: Benign vs "any attack"
    benign = next((i for i, c in enumerate(class_names) if str(c).strip().lower() in BENIGN_NAMES), None)
    if benign is not None:
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        is_benign = y_true == benign
        if is_benign.any():
            result["binary_fpr"] = float((y_pred[is_benign] != benign).mean())  # false alarms
        if (~is_benign).any():
            result["binary_detection_rate"] = float((y_pred[~is_benign] != benign).mean())
    return result
