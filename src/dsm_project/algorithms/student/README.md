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


## Principal component analysis (`pca.py`, MJ)

`PCA` implements principal component analysis using NumPy
and singular value decomposition (SVD). The algorithm
centers the input features and identifies orthogonal
directions that maximize explained variance.

| Option | Meaning |
| --- | --- |
| `n_components` | Number of principal components to retain; `None` retains all available components |

The implementation supports dimensionality reduction,
reconstruction of original features, and explained variance
analysis. Component signs are standardized for deterministic
interpretation.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.pca import PCA

model = make_pipeline(
    StandardScaler(),
    PCA(n_components=2),
)

transformed = model.fit_transform(X)
```

Public methods:

- `fit`
- `transform`
- `fit_transform`
- `inverse_transform`

Fitted attributes:

- `mean_`
- `components_`
- `singular_values_`
- `explained_variance_`
- `explained_variance_ratio_`
- `n_components_`
- `n_features_in_`
- `n_samples_`

**Verification:**

- Hand-computed mathematical examples.
- Orthogonality of principal components.
- Explained variance and variance ratio calculations.
- Reconstruction accuracy.
- Comparisons with scikit-learn's PCA implementation.
- Constant-feature and rank-deficient data handling.
- Input validation and fitted-state checks.
- Estimator cloning, pipeline, and registry compatibility.

**Limitations:**

- PCA captures linear relationships only.
- Features are centered but not automatically standardized.
- Principal components maximize variance rather than
  predictive relevance.
- The implementation uses full SVD rather than randomized
  or incremental decomposition.
- Missing and nonfinite values are not supported.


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


## K-means clustering (`kmeans.py`, MJ)

`KMeansClustering` implements Lloyd's K-means clustering
algorithm using NumPy. The algorithm partitions observations
into clusters by minimizing the within-cluster sum of
squared Euclidean distances.

| Option | Meaning |
| --- | --- |
| `n_clusters` | Number of cluster centers |
| `max_iter` | Maximum iterations per initialization |
| `tol` | Absolute centroid movement tolerance |
| `n_init` | Number of independent initializations |
| `random_state` | Seed or local NumPy random generator |

The implementation uses K-means++ initialization,
nearest-centroid assignment, and iterative centroid updates.
Empty clusters are reinitialized using observations farthest
from their assigned centers. Multiple independent runs are
performed, and the solution with the lowest inertia is retained.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.kmeans import (
    KMeansClustering,
)

model = make_pipeline(
    StandardScaler(),
    KMeansClustering(
        n_clusters=3,
        n_init=10,
        random_state=438,
    ),
)

labels = model.fit_predict(X)
```

Public methods:

- `fit`
- `predict`
- `fit_predict`
- `transform`
- `score`

Fitted attributes:

- `cluster_centers_`
- `labels_`
- `inertia_`
- `n_iter_`
- `converged_`
- `n_features_in_`
- `n_clusters_`
- `n_occupied_clusters_`

**Verification:**

- Hand-computed centroid and inertia calculations.
- Nearest-centroid assignment and distance calculations.
- Comparisons with scikit-learn's KMeans implementation.
- Adjusted Rand index comparisons on separated clusters.
- K-means++ initialization and multiple-start behavior.
- Empty-cluster and duplicate-observation handling.
- Convergence and iteration-limit behavior.
- Random seed reproducibility.
- Input validation and fitted-state checks.
- Estimator cloning, pipeline, and registry compatibility.

**Limitations:**

- The number of clusters must be specified beforehand.
- Optimization is nonconvex and does not guarantee a
  globally optimal clustering solution.
- Euclidean distance makes clustering sensitive to
  feature scaling and outliers.
- K-means generally favors compact, approximately
  spherical clusters.
- Duplicate observations may result in fewer occupied
  clusters than requested.
- Early termination may leave centroids that are not the
  exact means of the final assigned observations.
- The absolute convergence tolerance differs from
  scikit-learn's tolerance convention.
- Missing and nonfinite values are not supported.


## Neural networks (`neural.py`, MJ)

`NeuralNetworkClassifier` and `NeuralNetworkRegressor`
implement fully connected multilayer perceptrons using NumPy.
Each layer applies an affine transformation followed by a
nonlinear activation, except for the output layer.

Classification uses softmax cross-entropy, while regression
uses a linear output and half the mean squared error.

| Option | Meaning |
| --- | --- |
| `hidden_layer_sizes` | Tuple of hidden-layer widths |
| `activation` | ReLU or tanh |
| `learning_rate` | Gradient-descent step size |
| `max_iterations` | Maximum training epochs |
| `tolerance` | Full-data gradient norm stopping threshold |
| `l2_penalty` | L2 weight regularization strength |
| `batch_size` | Observations per gradient update |
| `random_state` | Seed or local NumPy random generator |

Weights use He initialization for ReLU hidden layers and
Xavier initialization for tanh and output layers. Analytical
backpropagation computes gradients, and shuffled mini-batch
gradient descent updates weights and biases.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.neural import (
    NeuralNetworkClassifier,
)

model = make_pipeline(
    StandardScaler(),
    NeuralNetworkClassifier(
        hidden_layer_sizes=(24, 12),
        random_state=438,
    ),
)

model.fit(X_train, y_train)
predictions = model.predict(X_valid)
```

Common fitted attributes:

- `coefs_`
- `intercepts_`
- `loss_history_`
- `loss_`
- `gradient_norm_`
- `n_iter_`
- `converged_`
- `n_features_in_`
- `n_layers_`
- `n_outputs_`
- `activation_`

The classifier additionally exposes `classes_`,
`predict_proba`, and `decision_function`.

**Verification:**

- Hand-computed forward propagation, losses, and gradients.
- Finite-difference checks of 156 weight and bias derivatives
  across classification, regression, ReLU, and tanh.
- Maximum observed absolute gradient error of 5.341e-11.
- Perfect classification of the nonlinear XOR problem.
- Analytical regression recovery of y = 3x + 2.
- Held-out comparisons with scikit-learn's MLPClassifier
  and MLPRegressor.
- Reproducibility, numerical stability, input validation,
  cloning, and pipeline compatibility.

Exact agreement with scikit-learn is not expected because
initialization and stopping conventions differ.

**Limitations:**

- Neural network optimization is nonconvex and does not
  guarantee a global optimum.
- Feature scaling is important and should be performed
  within a training pipeline.
- Training is sensitive to architecture, initialization,
  learning rate, and regularization.
- There is no momentum, Adam optimizer, dropout, sample
  weighting, or missing-value support.
- Regression supports a single continuous target.
- Reaching the iteration limit does not imply convergence.
