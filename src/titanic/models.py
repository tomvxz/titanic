"""Model definitions for the Titanic competition.

Each builder returns a :class:`~sklearn.pipeline.Pipeline` that chains the
shared preprocessor (see :mod:`titanic.preprocessing`) with an estimator, so
the models can be fitted directly on the raw feature DataFrame.
"""

from __future__ import annotations

from scipy.stats import randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import build_preprocessor

RANDOM_STATE = 42


def _make_pipeline(final_step) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", final_step)])


def build_dummy() -> Pipeline:
    """Baseline classifier that always predicts the most frequent class."""
    return _make_pipeline(DummyClassifier(strategy="most_frequent"))


def build_sgd() -> Pipeline:
    """Stochastic gradient descent (linear SVM hinge loss) classifier."""
    return _make_pipeline(SGDClassifier(random_state=RANDOM_STATE))


def build_decision_tree() -> Pipeline:
    """Decision tree with the hand-tuned hyperparameters from the notebook."""
    return _make_pipeline(
        DecisionTreeClassifier(
            min_samples_leaf=4,
            max_depth=27,
            ccp_alpha=0.003,
            random_state=RANDOM_STATE,
        )
    )


def fine_tune_tree(
    cv: int = 5,
    n_iter: int = 50,
    scoring: str = "roc_auc",
    random_state: int = RANDOM_STATE,
) -> RandomizedSearchCV:
    """Randomized search over the decision tree's hyperparameters.

    The search is wrapped around :func:`build_decision_tree` and operates on
    the ``model`` step of the pipeline.
    """
    param_distributions = {
        "model__max_depth": randint(5, 50),
        "model__min_samples_leaf": randint(1, 10),
        "model__ccp_alpha": uniform(0.0, 0.05),
    }
    return RandomizedSearchCV(
        estimator=build_decision_tree(),
        param_distributions=param_distributions,
        cv=cv,
        n_iter=n_iter,
        scoring=scoring,
        random_state=random_state,
    )


def get_best_tree(fine_tune: RandomizedSearchCV) -> Pipeline:
    """Return the best estimator found by :func:`fine_tune_tree`."""
    return fine_tune.best_estimator_
