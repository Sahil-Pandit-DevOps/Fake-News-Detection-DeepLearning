# src/evaluate.py
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import json


def evaluate_binary(y_true, y_pred_probs, threshold=0.5, print_report=True):
    """
    y_pred_probs: probabilities or logits convertible to probabilities (0..1)
    """
    y_true = np.array(y_true)
    y_pred_probs = np.array(y_pred_probs)
    y_pred = (y_pred_probs >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    if print_report:
        print("Accuracy:", acc)
        print("Precision:", precision, "Recall:", recall, "F1:", f1)
        print("Classification report:")
        print(classification_report(y_true, y_pred))
        print("Confusion matrix:")
        print(confusion_matrix(y_true, y_pred))
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def save_metrics(metrics_dict, out_path="metrics.json"):
    with open(out_path, "w") as f:
        json.dump(metrics_dict, f, indent=2)
