"""Evaluation and plotting helpers.

Wraps the cross-validation, scoring and visualisation code that was scattered
across the notebook into small reusable functions.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import cross_val_predict, cross_val_score


def cv_accuracy(model, X, y, cv: int = 5) -> np.ndarray:
    """Return the per-fold accuracy scores of ``model`` on ``(X, y)``."""
    return cross_val_score(model, X, y, cv=cv, scoring="accuracy")


def cross_val_decision_scores(model, X, y, cv: int = 5) -> np.ndarray:
    """Out-of-fold decision function scores (falls back to ``predict_proba``)."""
    try:
        return cross_val_predict(model, X, y, cv=cv, method="decision_function")
    except (AttributeError, ValueError):
        proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
        return proba[:, 1]


def cross_val_proba(model, X, y, cv: int = 5) -> np.ndarray:
    """Out-of-fold probability estimates for the positive class."""
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    return proba[:, 1]


def evaluate_model(model, X, y, cv: int = 5) -> dict:
    """Run cross-validation and collect common evaluation artefacts.

    Returns a dict with ``accuracy_scores``, ``mean_accuracy``,
    ``scores`` (out-of-fold decision/probability scores), and
    ``confusion_matrix`` (computed at threshold 0.5 on the scores).
    """
    scores = cross_val_decision_scores(model, X, y, cv=cv)
    return {
        "accuracy_scores": cv_accuracy(model, X, y, cv=cv),
        "mean_accuracy": float(np.mean(cv_accuracy(model, X, y, cv=cv))),
        "scores": scores,
        "confusion_matrix": confusion_matrix(y, scores > 0.5),
    }


def plot_pr_curve(y_true, scores, ax=None, label: str | None = None):
    """Plot the precision/recall vs threshold curve (and PR curve)."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, precisions[:-1], label="precision")
    ax.plot(thresholds, recalls[:-1], label="recall")
    ax.set_xlabel("threshold")
    ax.set_title(f"Precision/Recall vs threshold{f' - {label}' if label else ''}")
    ax.legend()
    return ax


def plot_roc_curve(y_true, scores, ax=None, label: str | None = None):
    """Plot the ROC curve for the given scores."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=label or "ROC")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC curve{f' - {label}' if label else ''}")
    ax.legend()
    return ax


def plot_calibration(model, X, y, cv: int = 5, n_bins: int = 10):
    """Compare the calibrated vs uncalibrated model on a calibration plot."""
    calibrated = CalibratedClassifierCV(model, method="sigmoid", cv=cv)
    calibrated.fit(X, y)
    fig, ax = plt.subplots(figsize=(10, 6))
    CalibrationDisplay.from_estimator(model, X, y, n_bins=n_bins, ax=ax, name="Uncalibrated")
    CalibrationDisplay.from_estimator(calibrated, X, y, n_bins=n_bins, ax=ax, name="Calibrated")
    ax.set_title("Probability calibration")
    return ax
