# Team ownership and integration

This record covers the work merged to `main` through pull request #61 (December 12, 2026). Pull request numbers refer to <https://github.com/bl88-code/CMOR438BMA>.

## Participants

| GitHub handle | Role |
| --- | --- |
| [@bl88-code](https://github.com/bl88-code) | Repository owner; package foundation, data pipeline, continuous integration and linear-family and boosting algorithms |
| [@as656-jpg](https://github.com/as656-jpg) | Tree, forest and nearest-neighbor algorithms; notebooks 03 and 04; this document |
| [@mj4cohen](https://github.com/mj4cohen) | Neural network, PCA and k-means; notebooks 06 and 07 |

## Shared core

The team owns these decisions and checks jointly.

- **One interface for every algorithm.** Each estimator lives in its own file under `src/dsm_project/algorithms/student/`, follows scikit-learn's `fit` and `predict` conventions, validates inputs with the shared helpers in `validation.py`, raises `ValueError` for invalid inputs and `RuntimeError` when used before fitting, and is registered by name in `src/dsm_project/algorithms/registry.py`. [@bl88-code](https://github.com/bl88-code) wrote the shared helpers (#14); everyone else adds a registry entry (see the integration history below).
- **One dataset and one evaluation rule.** All notebooks use the MLB Statcast samples loaded through `load_project_dataset` (#24, #41), split by season: train 2023, validate 2024, test 2025, scored once. Hit probability is scored by log loss, Brier score and ROC AUC; distance by RMSE and MAE. The shared `evaluate_supervised_estimator` helper splits at random, so the notebooks do not use it for the main evaluation.
- **One notebook contract.** Notebooks follow `notebooks/00-guided-case-study-template.ipynb`, use the `dsm-project` kernel, are saved with outputs, and are executed from a clean kernel by `tests/test_notebooks.py` (#26). A notebook may not define an estimator or metric that exists only in the notebook.
- **One honest statement about `pull_angle`.** The feature is recorded where the ball was fielded or landed, so every batted-ball model is a retrospective description, not a prediction at contact (#57, #61, `docs/DATASET_CARD.md`).
- **Review.** Every change goes through an issue, a branch, a pull request and a teammate's review with passing CI. The author merges after approval.

## Individual vertical slices

### @bl88-code

- **Need served.** A trustworthy foundation: shared validation, data the other notebooks can rely on, and checks that stop a broken notebook from merging.
- **Interfaces and algorithms.** `validation.py`; least-squares and batch linear regression, logistic regression, DBSCAN and AdaBoost (SAMME with decision stumps); `src/dsm_project/data/project_datasets.py`; `scripts/build_statcast_tables.py`.
- **Tests and documentation.** `tests/test_validation.py`, `test_linear_regression.py`, `test_logistic.py`, `test_dbscan.py`, `test_boosting.py`, `test_project_datasets.py`, `test_notebooks.py`; `README.md`, `docs/DATASET_CARD.md`, `data/README.md`.
- **Notebooks.** 01 (distance), 02 (hit probability by logistic regression), 05 (AdaBoost), 08 (DBSCAN).
- **Pull requests.** #14, #16, #18, #20, #22, #24, #26, #41, #43, #47, #49, #51, #57, #61.
- **Operations.** Owns the CI workflow (including the notebook execution added in #26) and merged the dependency updates (#1 to #6).
- **Depends on teammates.** Notebook 05 compares against the random forest (@as656-jpg), and notebook 08 against k-means (@mj4cohen).

### @as656-jpg

- **Need served.** Readable rules and honest probabilities for a recorded ball in play: a single tree an analyst can read, a forest that scores better, and a nearest-neighbor model that shows what "similar past balls" predict.
- **Interfaces and algorithms.** `DecisionTreeClassifier`, `DecisionTreeRegressor` (`trees.py`); `ForestClassifier`, `ForestRegressor` (`forest.py`); `KNNClassifier`, `KNNRegressor` (`neighbors.py`). Registered as `decision_tree_classifier`, `decision_tree_regressor`, `random_forest_classifier`, `random_forest_regressor`, `knn_classifier` and `knn_regressor`.
- **Tests.** `tests/test_trees.py` (37 tests), `tests/test_forest.py` (39), `tests/test_neighbors.py` (33): hand-computed splits and votes, an XOR case, optimality of every split, ties, determinism, out-of-bag scores, and agreement with scikit-learn.
- **Documentation.** The trees, forest and KNN sections of `src/dsm_project/algorithms/student/README.md`; the two notebooks below; this document.
- **Notebooks.** 03 (KNN hit probability, issue #52, #53) and 04 (trees and random forest, issue #58, #59).
- **Pull requests.** #30 (trees), #34 (KNN), #36 (forest), #53, #59.
- **Operations.** None beyond the shared CI. The notebooks fix their random seeds, and every cell stays under the 180 s CI limit.
- **Depends on teammates.** `validation.py`, the registry and the data loader (@bl88-code); logistic and linear regression as comparison models in notebooks 03 and 04 (@bl88-code). The forest depends on the tree module, which is mine.

### @mj4cohen

- **Need served.** A flexible model for the hit-probability surface (neural network) and a way to ask whether pitch shapes form natural groups (PCA and k-means).
- **Interfaces and algorithms.** `NeuralNetworkClassifier`, `NeuralNetworkRegressor` (`neural.py`), `PCA` (`pca.py`), `KMeansClustering` (`kmeans.py`).
- **Tests.** `tests/test_neural.py`, `tests/test_pca.py`, `tests/test_kmeans.py`.
- **Documentation.** Algorithm documentation in `src/dsm_project/algorithms/student/README.md` (#39).
- **Notebooks.** 06 (neural network) and 07 (PCA and k-means).
- **Pull requests.** #29, #32, #38, #39, #45, #55.
- **Operations.** None beyond the shared CI.
- **Depends on teammates.** The data loader and pitch table (@bl88-code); logistic regression as the baseline in notebook 06 (@bl88-code).

## Integration and conflict history

### 1. Two algorithms edited the registry at the same time (#29 and #30)

**Competing intentions.** Both the PCA branch (@mj4cohen, #29) and the decision-tree branch (@as656-jpg, #30) were opened from the same `main`, and each added its own import and dictionary entries to `src/dsm_project/algorithms/registry.py`. Whichever merged second had a conflict in the very lines the other had changed. Dropping either side would have silently removed a registered algorithm.

**Evidence used.** PCA merged first (#29). On the decision-tree branch, @as656-jpg merged `main` into the branch (commit `7e8f9b7`) and kept both sides of the conflict. A dropped registration would likely show up as a failing test, because each algorithm's tests include a check that builds the estimator by its registry name.

**Resulting contract.** The registry is one dictionary of estimators by name, and a branch that touches it must keep every entry already on `main`. When two branches conflict there, the later one merges `main` in and keeps both sides. `main` now registers fifteen estimators, including both PCA and the two tree classes.

### 2. A retrospective feature in a hit-probability model (#53, #57, #61)

**Competing intentions.** `pull_angle` improves every hit model, but it comes from the hit coordinates, where the ball was fielded or landed, so it is not known at the moment of contact. The notebooks first described all three features as measured at contact. Dropping the feature would have made the models far worse (the forest's log loss goes from 0.369 to 0.430 on validation), while keeping it silently would have overstated what the models can do.

**Evidence used.** @bl88-code raised the wording on review of notebook 03 (#53). The notebooks then measured what the feature adds. Notebook 04, for example, refits the forest on speed and angle alone and gets a validation log loss of 0.430, against 0.369 with direction; notebook 03 reports the same kind of speed-and-angle-only comparison for KNN.

**Resulting contract.** Every batted-ball notebook states that its model is retrospective, and notebooks 03 and 04 report a speed-and-angle-only comparison. @bl88-code corrected notebooks 01, 02 and 05 (#57) and the dataset card and README (#61). A model meant for use at contact must drop `pull_angle` and be re-validated, including a fresh test evaluation.

### 3. From scikit-learn sample data to Statcast, and from random splits to season splits (#24, #41)

**Competing intentions.** The first plan used two small scikit-learn datasets and a random train/test split. MLB Statcast data gave a real question and permission to use it, but balls from the same game are correlated, and the next season is the realistic test.

**Evidence used.** Rows from the same game, batter and pitcher are dependent (`docs/DATASET_CARD.md`), so a random split can put near-duplicates on both sides. A season split keeps every game on one side and also exposes drift: the hit rate on balls in play was 33.2% in 2023, 31.6% in 2024 and 31.9% in 2025.

**Resulting contract.** Train 2023, validate 2024, test 2025 scored once, with game-level bootstrap intervals. The two scikit-learn datasets remain in `project_datasets.py` and are tested, but no notebook uses them.

## Maintenance responsibility

Each person investigates defects in the components they wrote, through final review. Shared infrastructure goes to @bl88-code.

| Component | First responder | Back-up |
| --- | --- | --- |
| `validation.py`, registry, CI workflows, dependency updates | @bl88-code | @as656-jpg |
| `data/`, `project_datasets.py`, `scripts/build_statcast_tables.py`, `docs/DATASET_CARD.md` | @bl88-code | @mj4cohen |
| `linear_regression.py`, `logistic.py`, `dbscan.py`, `boosting.py`; notebooks 01, 02, 05, 08 | @bl88-code | @as656-jpg |
| `trees.py`, `forest.py`, `neighbors.py`; notebooks 03, 04 | @as656-jpg | @bl88-code |
| `neural.py`, `pca.py`, `kmeans.py`; notebooks 06, 07 | @mj4cohen | @bl88-code |
| `README.md` | @bl88-code | @as656-jpg |
| `docs/TEAM_OWNERSHIP.md` | @as656-jpg | @bl88-code |

**Procedure.** A defect starts as an issue that names the failing test or notebook cell and the data it ran on. The first responder fixes it on a branch, adds or tightens a test that fails before the fix, and opens a pull request that a teammate reviews. If the fix changes a number quoted in a notebook, the notebook is re-run and the number updated in the same pull request.
