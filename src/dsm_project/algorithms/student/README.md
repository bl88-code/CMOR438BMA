# Student-owned implementations

Write the project's course algorithms in this package. Use one module per
coherent family, for example `logistic.py`, `neighbors.py`, or `trees.py`.

Do not paste a complete implementation into a notebook and do not satisfy this
boundary with a thin wrapper around scikit-learn. Trusted libraries belong in
the reference and differential-comparison path.

Every public estimator must document its mathematics and fitted attributes,
validate inputs, reject use before fitting, control randomness, and have tests.
Register it in `../registry.py` only after its minimum contract passes.

## Where each algorithm goes

Using one file per algorithm keeps teammates from editing the same file.

| Module | Algorithm | Test file | Owner |
| --- | --- | --- | --- |
| `validation.py` | Shared input checks | `tests/test_validation.py` | Brendan |
| `linear_regression.py` | Linear regression | `tests/test_linear_regression.py` | Brendan |
| `logistic.py` | Logistic regression | `tests/test_logistic.py` | Brendan |
| `dbscan.py` | DBSCAN clustering | `tests/test_dbscan.py` | Brendan |
| `boosting.py` | AdaBoost (additional ensemble) | `tests/test_boosting.py` | Brendan |
| `trees.py` | Classification and regression trees (CART) | `tests/test_trees.py` | Alex |
| `forest.py` | Random forest | `tests/test_forest.py` | Alex |
| `neighbors.py` | K-nearest neighbors | `tests/test_neighbors.py` | Alex |
| `neural.py` | Neural network | `tests/test_neural.py` | MJ |
| `kmeans.py` | K-means clustering | `tests/test_kmeans.py` | MJ |
| `pca.py` | Principal component analysis | `tests/test_pca.py` | MJ |

A linear SVM (`svm.py`, Brendan) is optional extra work and is added only
after every required algorithm is merged.

## Shared validation

Use `validation.py` instead of rewriting input checks. It covers structure only,
so checks specific to one method stay in that estimator.

| Helper | Use it for |
| --- | --- |
| `validate_features` | The observation matrix in `fit`, `predict`, and `transform` |
| `validate_regression_targets` | Numeric targets |
| `validate_class_labels` | Class labels |
| `check_is_fitted` | Rejecting use before `fit` |
| `validate_int`, `validate_float` | Hyperparameters |
| `validate_random_state` | A local random generator |

Errors are `ValueError`, except use before fitting, which is `RuntimeError`.

```python
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_features,
    validate_float,
    validate_regression_targets,
)


class ExampleRegressor:
    """Show where each helper belongs."""

    def __init__(self, *, learning_rate: float = 0.01) -> None:
        self.learning_rate = validate_float(
            learning_rate, "learning_rate", minimum=0.0, exclusive_minimum=True
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        array = validate_features(features)
        target_array = validate_regression_targets(targets, array.shape[0])
        self.mean_ = float(target_array.mean())
        self.n_features_in_ = array.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "mean_", "n_features_in_")
        array = validate_features(features, n_features=self.n_features_in_)
        return np.full(array.shape[0], self.mean_)
```

## DBSCAN (`dbscan.py`, Brendan)

`DBSCANClustering(eps=0.5, min_samples=5)` finds clusters as dense regions and labels points in sparse regions as noise (`-1`). It does not need the number of clusters in advance, and it can find clusters of any shape.

| Point type | Meaning |
| --- | --- |
| Core | At least `min_samples` points, counting itself, lie within distance `eps` |
| Border | Not core, but within `eps` of a core point; joins that core point's cluster |
| Noise | Neither core nor border; labeled `-1` |

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.dbscan import DBSCANClustering

model = make_pipeline(StandardScaler(), DBSCANClustering(eps=2.0, min_samples=5))
labels = model.fit_predict(features)
```

After fitting, the model has these attributes:

- `labels_`
- `core_sample_indices_`
- `components_` (the core points)
- `n_clusters_`
- `n_noise_`
- `fitted_eps_`

`predict` assigns a new point to the cluster of its nearest core point if that point is within `eps`, and otherwise returns `-1`. This is an extension: classic DBSCAN only labels the rows it was fitted on.

Tests check the labels against scikit-learn's `DBSCAN`; they match exactly. Neighbor search compares all pairs of points, which takes `O(n^2 p)` time. That is fine for thousands of rows, but not millions.

**Limitations:**

- One `eps` cannot fit clusters of very different densities.
- Distances mix units, so scale the features first.
- To choose `eps`, use a k-distance plot.

## AdaBoost (`boosting.py`, Brendan)

`AdaBoostStumpClassifier(n_estimators=50, learning_rate=1.0)` is the project's additional ensemble method, alongside random forest. It trains one-question decision stumps one after another. Each new stump focuses on the points the earlier stumps got wrong, and the final prediction is a weighted vote.

| Step | Rule (SAMME, Zhu et al., 2009) |
| --- | --- |
| Weighted error | `err = sum(w_i * [stump wrong on i]) / sum(w)` |
| Vote weight | `alpha = learning_rate * (log((1 - err) / err) + log(K - 1))` |
| Reweight | `w_i *= exp(alpha)` for each misclassified point, then normalize |
| Predict | The class with the largest total vote; probabilities are `softmax(votes / (K - 1))` |

```python
from dsm_project.algorithms.student.boosting import AdaBoostStumpClassifier

model = AdaBoostStumpClassifier(n_estimators=100, learning_rate=0.5).fit(X_train, y_train)
model.predict_proba(X_valid)
for stage_predictions in model.staged_predict(X_valid):  # learning curve
    ...
```

After fitting, the model has these attributes:

- `estimators_` (the stumps)
- `estimator_weights_`
- `estimator_errors_`
- `feature_importances_`
- `classes_`

Each stump is chosen by weighted Gini impurity, which is the rule scikit-learn's depth-1 trees use. Because of that, tests can match scikit-learn's `AdaBoostClassifier` exactly: the same stumps, vote weights, predictions and probabilities.

Training has no randomness, so the same data always gives the same model, and there is no `random_state`.

Stumps live inside `boosting.py`, so this module does not depend on the CART trees.

**Limitations:**

- It is sensitive to label noise and outliers, because their weight keeps growing.
- Interactions between features need many rounds.

## Decision trees (`trees.py`, Alex)

`DecisionTreeClassifier` and `DecisionTreeRegressor` implement CART: each node asks one question, `x[feature] <= threshold`, chosen to make the two answers as pure as possible. A node stops splitting when it is pure or reaches a limit you set.

| Estimator | Impurity | Leaf prediction |
| --- | --- | --- |
| `DecisionTreeClassifier(criterion="gini" or "entropy")` | Gini, or entropy in bits | Most common class; `predict_proba` gives the class shares |
| `DecisionTreeRegressor` | Variance (squared error) | Mean target |

```python
from dsm_project.algorithms.student.trees import DecisionTreeClassifier

model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5).fit(X_train, y_train)
predictions = model.predict(X_test)
```

Fitted attributes: `classes_` (classifier only), `feature_`, `threshold_`, `children_left_`, `children_right_`, `value_`, `impurity_`, `n_node_samples_`, `feature_importances_`, `depth_`, `n_leaves_` and `node_count_`. Leaves are marked `-1`. `apply(X)` returns the leaf each row lands in.

Plain CART is deterministic. `random_state` matters only when `max_features` is set below the number of features, which is how the random forest uses these trees.

Tests check hand-computed trees, every split against a brute-force search, and exact agreement with scikit-learn's trees on data where the best split is unique.

**Limitations:**

- An unlimited tree memorizes the training data, so set `max_depth` or `min_samples_leaf`.
- Splits are axis-aligned, so diagonal boundaries need many splits.
- A regression tree cannot predict beyond the range of its training targets.
- There is no pruning, sample weighting or missing-value support.

## k-nearest neighbors (`neighbors.py`, Alex)

`KNNClassifier` and `KNNRegressor` store the training data and predict from the `k` closest training points by Euclidean distance. The classifier takes a (weighted) vote and the regressor takes a (weighted) mean.

| Option | Meaning |
| --- | --- |
| `n_neighbors` | How many neighbors to use, from 1 up to the number of training rows |
| `weights="uniform"` | Every neighbor counts equally |
| `weights="distance"` | Closer neighbors count more (weight `1 / distance`); a query that lands exactly on a training point is decided by that point alone |

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.neighbors import KNNClassifier

model = make_pipeline(StandardScaler(), KNNClassifier(n_neighbors=5, weights="distance"))
model.fit(X_train, y_train)
```

`kneighbors(X)` returns the distances and training-row indices of each query's neighbors, nearest first.

**Tie rules.** Equally far points keep training order, so the earlier row wins. Exactly tied class votes go to the class that sorts first in `classes_`. The algorithm is deterministic, so there is no `random_state`.

Tests check hand-computed neighbors, exact matches, tie rules, a brute-force neighbor search, and exact agreement with scikit-learn's `KNeighborsClassifier` and `KNeighborsRegressor`.

**Limitations:**

- Features are used as given, so a feature with large numbers dominates the distance. Scale first (as above) unless the units are comparable.
- Every prediction compares the query with all training rows, so large training sets are slow.
- Irrelevant features add noise to the distances.
- Only Euclidean distance and a single target column are supported.

## Random forests (`forest.py`, Alex)

`ForestClassifier` and `ForestRegressor` train many CART trees from `trees.py`, each on its own bootstrap sample (rows drawn with replacement) and with random feature subsets at every split, then average them. The classifier averages the trees' class shares and the regressor averages their predictions.

| Option | Meaning |
| --- | --- |
| `n_estimators` | Number of trees |
| `max_depth`, `min_samples_split`, `min_samples_leaf`, `min_impurity_decrease` | Stopping rules passed to every tree |
| `max_features` | Features each split may examine: `"sqrt"` (classifier default), `None` for all (regressor default), `"log2"`, or a count |
| `bootstrap` | Train each tree on a bootstrap sample (`True`) or on all rows (`False`) |
| `oob_score` | Also compute `oob_score_`, accuracy (classifier) or R squared (regressor) measured on the rows each tree did not see |
| `random_state` | Seed; draws one seed per tree from a single generator |

```python
from dsm_project.algorithms.student.forest import ForestClassifier

forest = ForestClassifier(n_estimators=200, oob_score=True, random_state=438)
forest.fit(X_train, y_train)
print(forest.oob_score_, forest.feature_importances_)
```

A fixed `random_state` always gives the same forest. With `bootstrap=False` and `max_features=None`, a one-tree forest equals a single CART tree.

Tests check hand-built bootstrap samples, averaging, the out-of-bag score, repeatability, and that accuracy and R squared stay within a stated tolerance of scikit-learn's random forests on noisy problems. Exact agreement is not possible because the two libraries draw different random trees.

**Limitations:**

- Many deep trees use more time and memory than one tree, and a forest is hard to read.
- Impurity-based `feature_importances_` favor features with many distinct values and can mislead when features are correlated.
- Averaging trees cannot predict outside the range of the training targets.
- There is no sample weighting, class weighting or missing-value support.
