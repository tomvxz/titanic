"""Data loading for the Titanic competition.

The CSV files are expected in the ``data/`` directory (gitignored, supplied
locally by the user). Download them from the Kaggle competition page:
https://www.kaggle.com/c/titanic/data
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

TARGET = "Survived"
PASSENGER_ID = "PassengerId"


def load_train() -> tuple[pd.DataFrame, pd.Series]:
    """Load the training set.

    Returns
    -------
    (X, y) where ``X`` is the feature DataFrame (without ``Survived``) and
    ``y`` is the ``Survived`` target Series.
    """
    train = pd.read_csv(TRAIN_PATH)
    y = train[TARGET].copy()
    X = train.drop(columns=[TARGET])
    return X, y


def load_test() -> pd.DataFrame:
    """Load the test set (features only, no target)."""
    return pd.read_csv(TEST_PATH)
