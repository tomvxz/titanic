# Titanic: Machine Learning from Disaster

Predict passenger survival on the Titanic using scikit-learn. This is a learning
project based on the classic [Kaggle Titanic competition](https://www.kaggle.com/c/titanic).

The reusable code (data loading, preprocessing, models, evaluation) lives in the
`titanic` Python package under `src/`. The notebook in `notebooks/` is a lighter
exploration companion that imports from the package and keeps the instructive
plots and results.

## Project structure

```
titanic/
├── data/                 # train.csv & test.csv go here (gitignored)
├── submissions/          # generated submission.csv (gitignored)
├── notebooks/
│   └── titanic.ipynb     # exploration & visualisation notebook
├── src/titanic/
│   ├── data.py           # load_train / load_test
│   ├── preprocessing.py  # build_preprocessor() ColumnTransformer
│   ├── models.py         # build_sgd / build_decision_tree / build_dummy / fine_tune_tree
│   ├── evaluate.py       # cv_accuracy, evaluate_model, plot_pr_curve, plot_roc_curve, plot_calibration
│   └── pipeline.py       # run_pipeline(): tune -> evaluate -> predict -> submission.csv
├── tests/
│   └── test_smoke.py     # smoke tests on synthetic data (no CSVs needed)
├── pyproject.toml        # uv project + deps
├── LICENSE               # GPLv3
└── README.md
```

## Results

5-fold cross-validated accuracy on the training set:

| Model               | Mean accuracy |
|---------------------|---------------|
| Dummy (most freq.)  | ~0.62         |
| SGDClassifier       | ~0.70         |
| Decision Tree (tuned) | ~0.81       |

The decision tree's hyperparameters were tuned with `RandomizedSearchCV`
(50 iterations, ROC-AUC scoring). Its predicted probabilities are also
calibrated with `CalibratedClassifierCV` (sigmoid) in the notebook.

## Data

Download `train.csv` and `test.csv` from the
[Kaggle data page](https://www.kaggle.com/c/titanic/data) and place them in the
`data/` directory:

```
data/train.csv
data/test.csv
```

The `data/` directory is gitignored, so the CSVs are never committed.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
uv sync --extra dev      # install runtime + dev dependencies
```

Python >= 3.10 is required.

## Usage

**Reproduce the full pipeline** (fine-tune the tree, evaluate, predict the test
set and write a Kaggle submission):

```bash
uv run python -m titanic.pipeline
# -> writes submissions/submission.csv (PassengerId,Survived)
```

**Explore** interactively:

```bash
uv run jupyter lab notebooks/titanic.ipynb
```

The notebook is committed **without outputs**. Re-run all cells after placing
the data files to populate the plots and results. To keep diffs clean when
working on the notebook, install
[nbstripout](https://github.com/kynan/nbstripout) in your environment
(included in the `dev` extras):

```bash
uv run nbstripout --install
```

**Run the tests** (they use synthetic data, so no CSV files are required):

```bash
uv run pytest
```

## Methodology

1. **Preprocessing** — numeric features are median-imputed and standard-scaled;
   `Sex` and `Embarked` are one-hot encoded; `Pclass`, `SibSp` and `Parch` are
   ordinal-encoded. `Name`, `Ticket`, `Cabin` and `PassengerId` are dropped.
2. **Models** — a `DummyClassifier` baseline, an `SGDClassifier`, and a
   `DecisionTreeClassifier`.
3. **Fine-tuning** — `RandomizedSearchCV` over `max_depth`, `min_samples_leaf`
   and `ccp_alpha`, optimised for ROC-AUC with 5-fold CV.
4. **Evaluation** — cross-validated accuracy, confusion matrix, precision/recall
   and ROC curves.
5. **Calibration** — sigmoid calibration of the tree's probabilities via
   `CalibratedClassifierCV`.

## Licence

Licensed under the [GNU General Public License v3](LICENSE).

## Acknowledgements

Data: [Kaggle Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic).
