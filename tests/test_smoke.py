"""Smoke tests using synthetic data (no Kaggle CSVs required)."""

import numpy as np
import pandas as pd
import pytest

from titanic.evaluate import evaluate_model, plot_calibration, plot_pr_curve, plot_roc_curve
from titanic.models import build_decision_tree, build_dummy, build_sgd, fine_tune_tree
from titanic.pipeline import run_pipeline
from titanic.preprocessing import build_preprocessor


@pytest.fixture()
def synthetic_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame(
        {
            "PassengerId": np.arange(n),
            "Survived": rng.integers(0, 2, size=n),
            "Pclass": rng.integers(1, 4, size=n),
            "Name": [f"Person {i}" for i in range(n)],
            "Sex": rng.choice(["male", "female"], size=n),
            "Age": rng.normal(35, 10, size=n),
            "SibSp": rng.integers(0, 5, size=n),
            "Parch": rng.integers(0, 5, size=n),
            "Ticket": [f"T{i}" for i in range(n)],
            "Fare": rng.normal(30, 15, size=n),
            "Cabin": [f"C{i}" for i in range(n)],
            "Embarked": rng.choice(["S", "C", "Q"], size=n),
        }
    )
    y = df["Survived"]
    X = df.drop(columns=["Survived"])
    return X, y


def test_preprocessor_shape(synthetic_data):
    X, _ = synthetic_data
    prep = build_preprocessor()
    out = prep.fit_transform(X)
    # numeric(2) + onehot (Sex=2, Embarked=3 -> 5) + ordinal(3) = 10 columns
    assert out.shape[0] == len(X)
    assert out.shape[1] == 10
    assert np.isfinite(out).all()


def test_models_build():
    for builder in (build_dummy, build_sgd, build_decision_tree):
        pipe = builder()
        assert pipe.steps[-1][0] == "model"
    search = fine_tune_tree(n_iter=3, cv=2)
    assert search.scoring == "roc_auc"


def test_models_fit(synthetic_data):
    X, y = synthetic_data
    for builder in (build_dummy, build_sgd, build_decision_tree):
        pipe = builder()
        pipe.fit(X, y)
        assert len(pipe.predict(X)) == len(X)


def test_evaluate_and_plots(synthetic_data):
    X, y = synthetic_data
    res = evaluate_model(build_sgd(), X, y, cv=2)
    assert len(res["accuracy_scores"]) == 2
    assert res["scores"].shape[0] == len(X)
    assert res["confusion_matrix"].shape == (2, 2)
    plot_pr_curve(y, res["scores"])
    plot_roc_curve(y, res["scores"])
    plot_calibration(build_decision_tree(), X, y, cv=2)


def test_pipeline_import():
    # run_pipeline is importable (execution requires data files)
    assert callable(run_pipeline)
