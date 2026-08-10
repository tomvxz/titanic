"""End-to-end pipeline: train the best model and produce a Kaggle submission.

Run with::

    uv run python -m titanic.pipeline
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import PASSENGER_ID, TARGET, load_test, load_train
from .evaluate import cv_accuracy
from .models import fine_tune_tree, get_best_tree

SUBMISSION_DIR = Path("submissions")
SUBMISSION_PATH = SUBMISSION_DIR / "submission.csv"


def run_pipeline() -> pd.DataFrame:
    """Load data, fine-tune the decision tree, evaluate it and predict the test set.

    Returns the submission DataFrame (also written to ``submissions/submission.csv``).
    """
    X, y = load_train()
    test = load_test()

    print("Fine-tuning the decision tree with RandomizedSearchCV (roc_auc)...")
    search = fine_tune_tree()
    search.fit(X, y)
    best_tree = get_best_tree(search)
    print(f"Best parameters: {search.best_params_}")

    scores = cv_accuracy(best_tree, X, y, cv=5)
    print(f"Cross-validated accuracy: {scores}")
    print(f"Mean accuracy: {scores.mean():.4f}")

    print("Predicting the test set...")
    predictions = best_tree.predict(test)

    SUBMISSION_DIR.mkdir(exist_ok=True)
    submission = pd.DataFrame({PASSENGER_ID: test[PASSENGER_ID], TARGET: predictions.astype(int)})
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Wrote {len(submission)} predictions to {SUBMISSION_PATH}")
    return submission


if __name__ == "__main__":
    run_pipeline()
