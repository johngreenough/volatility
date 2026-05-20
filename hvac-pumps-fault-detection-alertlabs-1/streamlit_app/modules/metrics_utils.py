"""Metrics and evaluation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report, precision_recall_fscore_support


def get_classification_report(y_true, y_pred, labels, target_names) -> str:
    """Return a formatted classification report string."""
    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        digits=3,
        zero_division=0,
        output_dict=False,
    )


def compute_binary_kpis(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Compute precision, recall, f1 for binary labels."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        (y_true == 1).astype(int),
        (y_pred == 1).astype(int),
        average="binary",
        zero_division=0,
    )
    return float(precision), float(recall), float(f1)


def compute_early_kpis(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Compute precision, recall, f1 for early warning (label > 0)."""
    binary_true = (y_true > 0).astype(int)
    binary_pred = (np.asarray(y_pred) > 0).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        binary_true,
        binary_pred,
        average="binary",
        zero_division=0,
    )
    return float(precision), float(recall), float(f1)
