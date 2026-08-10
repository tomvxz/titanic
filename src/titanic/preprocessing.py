"""Preprocessing pipeline for the Titanic dataset.

Three groups of features are handled by a :class:`ColumnTransformer`:

* numeric (``Age``, ``Fare``): median imputation -> standard scaling
* one-hot categorical (``Sex``, ``Embarked``): most-frequent imputation ->
  one-hot encoding
* ordinal categorical (``Pclass``, ``SibSp``, ``Parch``): most-frequent
  imputation -> ordinal encoding

The remaining columns (``Name``, ``Ticket``, ``Cabin``, ``PassengerId``) are
dropped.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUMERIC_FEATURES = ["Age", "Fare"]
ONEHOT_FEATURES = ["Sex", "Embarked"]
ORDINAL_FEATURES = ["Pclass", "SibSp", "Parch"]


def build_preprocessor() -> ColumnTransformer:
    """Build the feature-engineering :class:`ColumnTransformer`."""
    num_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    onehot_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    ordinal_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "enc",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("num", num_pipeline, NUMERIC_FEATURES),
            ("onehot", onehot_pipeline, ONEHOT_FEATURES),
            ("ord", ordinal_pipeline, ORDINAL_FEATURES),
        ],
        remainder="drop",
    )
