# Batted Balls and Pitch Shapes: Machine Learning on MLB Statcast

CMOR 438 / INDE 577 final project (Rice University, Fall 2026) by team CMOR438BMA.

We implemented the course's machine-learning algorithms ourselves as a tested Python package (`dsm_project`), then used them in eight case-study notebooks on MLB Statcast data from the 2023–2025 seasons. Each notebook answers one baseball question, explains the method's mathematics, checks our implementation against scikit-learn, and evaluates it on a season the model has never seen.

## Contents

- [Goals](#goals)
- [Results at a glance](#results-at-a-glance)
- [Installation](#installation)
- [Running the tests](#running-the-tests)
- [Running the notebooks and examples](#running-the-notebooks-and-examples)
- [Notebook and algorithm map](#notebook-and-algorithm-map)
- [Package organization](#package-organization)
- [Data sources and licenses](#data-sources-and-licenses)
- [How we evaluate](#how-we-evaluate)
- [Known limitations](#known-limitations)
- [Team and contributions](#team-and-contributions)
- [Repository map](#repository-map)

## Goals

1. **Implement the course algorithms from scratch.** Linear and logistic regression, k-nearest neighbors, classification and regression trees, random forests, AdaBoost, a neural network, PCA, k-means and DBSCAN. Each one validates its inputs, controls its randomness, documents its fitted state and is tested against hand-computed cases and scikit-learn.
2. **Answer real questions with them.** Batted balls: how far will a ball travel, and how likely is it to become a hit? Pitches: do MLB pitch shapes form natural groups, and which pitches are unusual?
3. **Evaluate honestly.** Every notebook fits on 2023, makes its choices on 2024 and reports 2025 once. It compares against simple baselines, reports uncertainty and looks for where the method fails.

## Results at a glance

**Hit probability on the 2025 test season** (10,000 balls in play; lower log loss is better). All models use exit velocity, launch angle and `pull_angle`, and all are fitted on 2023. The notebooks tuned their models separately, so this table is context, not one controlled experiment.

| Model | Notebook | 2025 log loss |
| --- | --- | --- |
| Always predict the 2023 hit rate | all | 0.627 |
| Logistic regression, raw features | [02](notebooks/02-logistic-regression-hit-probability.ipynb) | 0.592 |
| Logistic regression, polynomial features | [02](notebooks/02-logistic-regression-hit-probability.ipynb) | 0.474 |
| Neural network, (16, 8) hidden units | [06](notebooks/06-neural-network-hit-probability.ipynb) | 0.423 |
| Single decision tree, depth 8 | [04](notebooks/04-trees-and-random-forest.ipynb) | 0.419 |
| AdaBoost with engineered features, calibrated | [05](notebooks/05-adaboost-hit-classification.ipynb) | 0.415 |
| K-nearest neighbors, k = 30 | [03](notebooks/03-knn-hit-probability.ipynb) | 0.385 |
| Random forest, 200 trees, tuned on 2024 | [04](notebooks/04-trees-and-random-forest.ipynb) | **0.370** |

**Batted-ball distance on 2025** ([notebook 01](notebooks/01-linear-regression-batted-ball-distance.ipynb)): the selected polynomial linear model has an RMSE of 29.4 ft, against 135.2 ft for predicting the mean and 98.5 ft for a plain straight-line fit. On 2024 validation, the regression tree and forest in [notebook 04](notebooks/04-trees-and-random-forest.ipynb) reach 15.7 ft and 13.7 ft.

**Pitch shapes on 2025** ([notebooks 07](notebooks/07-pca-and-kmeans-pitch-shapes.ipynb) and [08](notebooks/08-dbscan-pitch-density.ipynb)): pitch shapes do not split into MLB's nine pitch types. K-means picks two broad families (adjusted Rand index 0.261 against MLB's labels). DBSCAN at its selected setting puts most pitches in one giant cluster, with curveballs as a small separate island, and labels about 23% as noise. At a stricter setting it separates two dense cores (four-seam fastballs with sinkers, and sliders with cutters) and labels about half of all pitches as noise, mostly curveballs, changeups, splitters and sweepers.

## Installation

You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/). uv installs the pinned Python version (3.12 or newer) and the exact dependency versions in `uv.lock`. VS Code with the Python and Jupyter extensions is recommended for the notebooks.

```bash
git clone https://github.com/bl88-code/CMOR438BMA.git
cd CMOR438BMA
uv sync --locked
uv run python scripts/setup_project.py
```

`uv sync --locked` creates `.venv` with the locked dependencies. `setup_project.py` checks the imports and installs the **DSM Project** Jupyter kernel that the notebooks use. No data download, credentials or environment variables are needed: the data the notebooks use is committed (see [Data sources and licenses](#data-sources-and-licenses)).

The commands work in macOS and Linux terminals and in Windows PowerShell.

## Running the tests

```bash
uv run pytest -q                      # everything, including running every notebook
uv run pytest tests/test_trees.py -q  # one algorithm's tests
uv run ruff check src tests scripts   # lint
```

The full run executes every notebook from a clean kernel, so it takes several minutes. The tests in `tests/` cover, for each algorithm:

- hand-computable examples with known answers (for example a split chosen by hand, or a least-squares fit on exact data);
- core computations such as gradients, impurity, distances and probabilities;
- invalid inputs and use before fitting, which raise `ValueError` and `RuntimeError`;
- output shapes and contracts;
- determinism with a fixed `random_state`;
- agreement with scikit-learn.

GitHub Actions (`.github/workflows/quality.yml`) runs on every push to `main` and every pull request. It does a locked install, sets up the kernel, runs ruff, builds the package, runs the full test suite including the notebooks, and runs an end-to-end smoke test.

## Running the notebooks and examples

**Project notebooks** are in [`notebooks/`](notebooks/). Open the repository folder in VS Code, open a notebook, select the **DSM Project** kernel, then choose **Restart and Run All**. Every notebook finds the repository root on its own, so it runs from either the root or `notebooks/`. To run one from the command line:

```bash
uv run jupyter execute --inplace notebooks/04-trees-and-random-forest.ipynb
```

On Windows, set `$env:PYTHONUTF8 = "1"` first so that degree signs and other symbols are saved correctly.

**Course examples** are in [`examples/`](examples/). They are the course template's worked examples on synthetic data, not our project work, and they run the same way. `uv run dsm-project verify` checks the package's reference data and model paths from the command line.

## Notebook and algorithm map

Every required algorithm is used in at least one notebook. "Student" means our implementation in `src/dsm_project/algorithms/student/`; scikit-learn appears only as a reference comparison.

| Notebook | Question | Student algorithms | Data |
| --- | --- | --- | --- |
| [01 Linear regression](notebooks/01-linear-regression-batted-ball-distance.ipynb) | How far will a batted ball travel, and what does a linear model need to capture a curved relationship? | Linear regression (least squares, polynomial and physics features) | Batted balls |
| [02 Logistic regression](notebooks/02-logistic-regression-hit-probability.ipynb) | How likely is a ball in play to become a hit, and what must a linear boundary add to find the sweet spot? | Logistic regression | Batted balls |
| [03 K-nearest neighbors](notebooks/03-knn-hit-probability.ipynb) | How well does the hit rate of the most similar past balls predict a new ball? | KNN classifier and regressor; logistic and linear regression as comparisons | Batted balls |
| [04 Trees and random forest](notebooks/04-trees-and-random-forest.ipynb) | Is one decision tree stable and accurate enough, or do we need a forest? | Classification tree, regression tree, random forest classifier and regressor; KNN, logistic and linear regression as comparisons | Batted balls |
| [05 AdaBoost](notebooks/05-adaboost-hit-classification.ipynb) | Can a weighted vote of one-question rules separate hits from outs, and what can it not learn? | AdaBoost (SAMME with decision stumps), the additional ensemble; random forest and logistic regression as comparisons | Batted balls |
| [06 Neural network](notebooks/06-neural-network-hit-probability.ipynb) | Can a small neural network learn the contact-quality surface better than logistic regression? | Neural network (multilayer perceptron); logistic regression as comparison | Batted balls |
| [07 PCA and k-means](notebooks/07-pca-and-kmeans-pitch-shapes.ipynb) | Do pitch shapes form natural groups, and how do they compare with MLB's pitch types? | PCA, k-means | Pitches |
| [08 DBSCAN](notebooks/08-dbscan-pitch-density.ipynb) | If density defines the clusters, which pitches form dense families and which are outliers? | DBSCAN; k-means as comparison | Pitches |

| Algorithm | Module | Tests | Notebooks |
| --- | --- | --- | --- |
| Linear regression | `linear_regression.py` | `tests/test_linear_regression.py` | 01, 03, 04 |
| Logistic regression | `logistic.py` | `tests/test_logistic.py` | 02, 03, 04, 05, 06 |
| K-nearest neighbors | `neighbors.py` | `tests/test_neighbors.py` | 03, 04 |
| Classification and regression trees | `trees.py` | `tests/test_trees.py` | 04 |
| Random forest | `forest.py` | `tests/test_forest.py` | 04, 05 |
| AdaBoost | `boosting.py` | `tests/test_boosting.py` | 05 |
| Neural network | `neural.py` | `tests/test_neural.py` | 06 |
| PCA | `pca.py` | `tests/test_pca.py` | 07 |
| K-means | `kmeans.py` | `tests/test_kmeans.py` | 07, 08 |
| DBSCAN | `dbscan.py` | `tests/test_dbscan.py` | 08 |

## Package organization

```text
src/dsm_project/
├── algorithms/
│   ├── student/              # our implementations, one file per algorithm family
│   │   ├── validation.py     # shared input checks used by every estimator
│   │   ├── linear_regression.py
│   │   ├── logistic.py
│   │   ├── neighbors.py
│   │   ├── trees.py
│   │   ├── forest.py
│   │   ├── boosting.py
│   │   ├── neural.py
│   │   ├── pca.py
│   │   ├── kmeans.py
│   │   └── dbscan.py
│   └── registry.py           # maps names such as "random_forest_classifier" to classes
├── data/                     # CSV adapter, schema checks and dataset loaders
├── config.py                 # reads the dataset configs in configs/
├── evaluation/, experiments/ # shared metrics and experiment helpers
└── artifacts/, service/, monitoring/, cli.py   # from the course template (see below)
```

Every estimator follows the same interface as scikit-learn: `fit`, then `predict`, plus `predict_proba` for classifiers and `transform` or `fit_predict` for PCA and the clustering methods. Fitted attributes end in an underscore (for example `feature_importances_`). Invalid inputs raise `ValueError`, and use before fitting raises `RuntimeError`. Estimators are documented with NumPy-style docstrings and type hints. [`src/dsm_project/algorithms/student/README.md`](src/dsm_project/algorithms/student/README.md) describes the shared validation helpers and who wrote each module.

A short example: load the batted-ball data, fit our random forest on 2023, and predict hit probabilities for 2024.

```python
from dsm_project.algorithms import create_student_algorithm
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset

dataset = load_project_dataset(load_config("configs/statcast_batted_balls.toml"))
frame = dataset.observations
features = list(dataset.tasks["classification"].feature_columns)
train, valid = frame[frame.season == 2023], frame[frame.season == 2024]

forest = create_student_algorithm(
    "random_forest_classifier", n_estimators=50, min_samples_leaf=20, max_features=2, random_state=438
)
forest.fit(train[features].to_numpy(float), train["hit"].to_numpy())
print(forest.predict_proba(valid[features].to_numpy(float))[:3, 1])  # P(hit) for three balls
```

The classes can also be imported directly, for example `from dsm_project.algorithms.student.forest import ForestClassifier`.

**Layout note.** We kept the course template's layout (one file per algorithm under `algorithms/student/`, notebooks in `notebooks/`) rather than subpackages, so that teammates rarely edited the same file. The template's API service, model-artifact, monitoring and Docker files are left in place and still pass their tests, but our notebooks don't depend on them.

## Data sources and licenses

All project notebooks use **MLB Statcast** data from the 2023, 2024 and 2025 regular seasons, published by MLB Advanced Media through [Baseball Savant](https://baseballsavant.mlb.com).

| Table | Rows | One row | Used in |
| --- | --- | --- | --- |
| [`data/statcast/batted_balls.csv`](data/statcast/batted_balls.csv) | 30,000 (10,000 per season) | A ball put in play: exit velocity, launch angle, `pull_angle`; targets `hit` and `distance` | 01–06 |
| [`data/statcast/pitches.csv`](data/statcast/pitches.csv) | 30,000 (10,000 per season) | A pitch: release speed, spin rate, arm-side break, induced vertical break; MLB's `pitch_type` kept only for evaluation | 07–08 |

- **License and permission.** Used with permission from MLB Advanced Media (granted March 2, 2026) for this course project only. The data remains MLB Advanced Media's property.
- **Download.** Nothing to download: the two sampled tables are committed, and the notebooks and CI use them directly. The full source file (every regular-season pitch, 1,993,150 rows, about 1.4 GB) was scraped with the R package `baseballr` and is not committed. [`data/README.md`](data/README.md) explains how to obtain it and rebuild the tables with `scripts/build_statcast_tables.py`, which gives byte-identical output (seed 438).
- **Privacy.** The data describes on-field events in public games. Player IDs are MLB's public IDs and are never used as features.

[`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) has the full provenance, schema, sampling, leakage checks and limitations.

## How we evaluate

- **Split by season, never at random:** fit on 2023, choose hyperparameters and compare models on 2024, report 2025 once at the end. Every ball or pitch from one game stays on one side of the split, and the test season is genuinely unseen.
- **Leakage controls.** Outcome fields and MLB's own expected-statistics columns are dropped by the build script, and `tests/test_statcast_data.py` checks that they are absent. `distance` is never a feature for `hit`.
- **Metrics that fit the question.** Log loss (primary), Brier score, ROC AUC and calibration plots for hit probability, because only about a third of balls in play are hits and accuracy alone would mislead. RMSE and MAE in feet for distance. Silhouette, adjusted Rand index against MLB's labels (used only for evaluation), stability and noise share for clustering.
- **Uncertainty.** Bootstrap intervals that resample whole games as well as single rows, and paired bootstraps for differences between models.
- **Subgroups.** Batter or pitcher handedness, batted-ball direction, launch-angle bands and pitch type.

## Known limitations

- **`pull_angle` is recorded after the play.** It comes from Statcast's hit coordinates, where the ball was fielded or landed. The batted-ball models are therefore retrospective descriptions of recorded balls in play, not predictions at the moment of contact. Notebooks 03 and 04 measure how much it adds; a model meant for use at contact should drop it and be re-validated.
- **Missing context.** Hits also depend on fielder positioning, park dimensions, weather and runner speed, none of which are features. The models measure contact quality, not a player's skill or worth, and must not be used alone for personnel decisions.
- **Drift.** The hit rate on balls in play fell from 33.2% (2023) to 31.6% (2024) and 31.9% (2025), and 2025 includes exit velocities above anything in 2023. Tree models cannot extrapolate beyond the training range.
- **Samples, not full seasons.** 10,000 rows per season (about 9% of balls in play and 1.5% of pitches) is enough for these methods but too few to model individual players.
- **Separate tuning.** Each notebook tuned its own models, so cross-notebook comparisons are context rather than a single controlled model-selection experiment.
- **Pitch clusters are exploratory.** Neither k-means nor DBSCAN recovers MLB's nine pitch types, and MLB's labels are themselves model-assisted classifications rather than ground truth.
- **Scope.** Results describe MLB in 2023–2025, after the 2023 rule changes, and may not carry over to other seasons or leagues.

## Team and contributions

| Member | Built |
| --- | --- |
| [@bl88-code](https://github.com/bl88-code) | Shared validation and package setup, linear regression, logistic regression, DBSCAN, AdaBoost, the Statcast data pipeline and dataset card, notebook CI, notebooks 01, 02, 05 and 08 |
| [@as656-jpg](https://github.com/as656-jpg) | Decision trees, random forest, k-nearest neighbors, notebooks 03 and 04 |
| [@mj4cohen](https://github.com/mj4cohen) | PCA, k-means, the neural network and their documentation, notebooks 06 and 07 |

Our work went through issues, branches and reviewed pull requests with passing CI. [`docs/TEAM_OWNERSHIP.md`](docs/TEAM_OWNERSHIP.md) records ownership, integration decisions and maintenance responsibilities.

## Repository map

| Location | Contents |
| --- | --- |
| `notebooks/` | The eight project case studies (00 is the course's blank template) |
| `src/dsm_project/algorithms/student/` | Our algorithm implementations |
| `tests/` | Unit, reference-comparison, notebook and repository tests |
| `data/statcast/`, `configs/` | The committed data samples and their dataset configs |
| `scripts/` | Data build script, setup and smoke tests |
| `docs/` | Dataset card, team ownership and other project records |
| `examples/` | The course template's worked examples (reference only) |
| `.github/workflows/` | CI (`quality.yml`), container system test and release workflows |
