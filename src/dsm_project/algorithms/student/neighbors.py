"""k-nearest neighbors for classification and regression.

Idea
----
A k-nearest-neighbors model does no learning in ``fit``. It stores the
training data. To predict a new point it finds the ``k`` closest training
points and lets them vote (classification) or average their targets
(regression).

Distance
--------
Closeness is Euclidean distance. For a query ``q`` and a training point
``x``, each with ``p`` features::

    d(q, x) = sqrt( sum_j (q_j - x_j)^2 )

Distances are computed from direct differences (not the expanded
``|q|^2 - 2 q.x + |x|^2`` form), so they are accurate even when the points
are far from the origin but close to each other.

Features are used as given. A feature with large numbers dominates the
distance, so scale features first (for example with ``StandardScaler`` in a
pipeline) unless their units are comparable.

Choosing the neighbors
----------------------
The ``k`` neighbors are the training points with the smallest distances. If
several points are equally far, the one that appears *earlier in the training
data* is preferred. This holds for the whole ordering, so it also decides which
point is kept when a tie straddles the ``k``-th place.

Weights
-------
Each neighbor ``i`` gets a weight ``w_i``:

* ``weights="uniform"``: ``w_i = 1``.
* ``weights="distance"``: ``w_i = 1 / d_i``, so closer points count more. If the
  query coincides with one or more training points (``d_i = 0``), those points
  get weight 1 and all other neighbors get weight 0, because ``1 / 0`` is
  undefined and an exact match should decide the answer.

Prediction
----------
Classification. The vote for class ``c`` is ``V_c = sum of w_i over neighbors in
class c``. ``predict_proba`` returns ``V_c / sum_c V_c`` and ``predict`` returns
the class with the largest vote. If votes tie exactly, the class that comes
first in ``classes_`` (sorted order) wins.

Regression. The prediction is the weighted mean::

    y_hat = sum_i w_i * y_i / sum_i w_i

With uniform weights this is the plain average of the ``k`` neighbors' targets.

Randomness
----------
None. The same data always gives the same model and predictions, so there is
no ``random_state``.

Limitations
-----------
Prediction compares the query with every training point, so it takes
``O(n * p)`` time per query and the whole training set must stay in memory.
Results depend on the feature scales and get worse as the number of irrelevant
features grows. With a very small ``k`` the model follows noise; with a very
large ``k`` it blurs real structure. Only Euclidean distance and a single
target column are supported.
"""

from __future__ import annotations

from typing import Literal, Self, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_class_labels,
    validate_features,
    validate_int,
    validate_regression_targets,
)

_WEIGHTS = ("uniform", "distance")

_MAX_ELEMENTS = 4_000_000
"""Most numbers held in memory at once when comparing queries with the training
set. Queries are processed in blocks so large inputs do not exhaust memory."""


def _nearest_neighbors(
    training: NDArray[np.float64], queries: NDArray[np.float64], k: int
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Return the ``k`` smallest distances and their training indices per query.

    Rows are sorted from nearest to farthest. Equal distances keep training
    order, because the sort is stable.
    """

    n_train, n_features = training.shape
    n_queries = queries.shape[0]
    distances = np.empty((n_queries, k))
    indices = np.empty((n_queries, k), dtype=np.intp)
    block = max(1, _MAX_ELEMENTS // (n_train * n_features))
    for start in range(0, n_queries, block):
        chunk = queries[start : start + block]
        difference = chunk[:, np.newaxis, :] - training[np.newaxis, :, :]
        all_distances = np.sqrt(np.einsum("qtp,qtp->qt", difference, difference))
        order = np.argsort(all_distances, axis=1, kind="stable")[:, :k]
        indices[start : start + block] = order
        distances[start : start + block] = np.take_along_axis(
            all_distances, order, axis=1
        )
    return distances, indices


def _neighbor_weights(
    distances: NDArray[np.float64], weights: str
) -> NDArray[np.float64]:
    """Return one weight per neighbor under the ``weights`` rule."""

    if weights == "uniform":
        return np.ones_like(distances)
    exact = distances == 0.0
    with np.errstate(divide="ignore"):
        result = 1.0 / distances
    has_exact_match = exact.any(axis=1)
    # An exact match decides alone: its weight is 1 and every other weight is 0.
    result[has_exact_match] = exact[has_exact_match].astype(float)
    return result


class _BaseNearestNeighbors(BaseEstimator):
    """Hyperparameters and neighbor search shared by both estimators."""

    def __init__(self, *, n_neighbors: int = 5, weights: str = "uniform") -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self._checked_parameters()

    def _checked_parameters(self) -> tuple[int, str]:
        """Validate hyperparameters, including any changed by ``set_params``."""

        n_neighbors = validate_int(self.n_neighbors, "n_neighbors", minimum=1)
        if self.weights not in _WEIGHTS:
            raise ValueError(
                f"weights must be 'uniform' or 'distance'; got {self.weights!r}"
            )
        return n_neighbors, self.weights

    def _store_training_features(self, features: ArrayLike) -> NDArray[np.float64]:
        """Validate and keep a private copy of the training features."""

        n_neighbors, _ = self._checked_parameters()
        array = validate_features(features)
        if n_neighbors > array.shape[0]:
            raise ValueError(
                f"n_neighbors must be at most the number of training observations "
                f"({array.shape[0]}); got {n_neighbors}"
            )
        self.training_features_ = array.copy()
        self.n_features_in_ = array.shape[1]
        self.n_samples_fit_ = array.shape[0]
        return array

    @overload
    def kneighbors(
        self,
        features: ArrayLike,
        n_neighbors: int | None = None,
        *,
        return_distance: Literal[True] = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]: ...

    @overload
    def kneighbors(
        self,
        features: ArrayLike,
        n_neighbors: int | None = None,
        *,
        return_distance: Literal[False],
    ) -> NDArray[np.intp]: ...

    def kneighbors(
        self,
        features: ArrayLike,
        n_neighbors: int | None = None,
        *,
        return_distance: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]] | NDArray[np.intp]:
        """Find the nearest training points of each row.

        Parameters
        ----------
        features
            Query rows with ``n_features_in_`` columns.
        n_neighbors
            How many neighbors to return. Defaults to the ``n_neighbors``
            hyperparameter.
        return_distance
            Also return the distances.

        Returns
        -------
        distances : numpy.ndarray of shape (n_queries, k)
            Euclidean distances, nearest first. Only if ``return_distance``.
        indices : numpy.ndarray of shape (n_queries, k)
            Row numbers into the training data, in the same order.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        ValueError
            If the features are invalid or ``n_neighbors`` is out of range.
        """

        check_is_fitted(self, "training_features_", "n_features_in_")
        if n_neighbors is None:
            n_neighbors, _ = self._checked_parameters()
        else:
            n_neighbors = validate_int(
                n_neighbors, "n_neighbors", minimum=1, maximum=self.n_samples_fit_
            )
        queries = validate_features(features, n_features=self.n_features_in_)
        distances, indices = _nearest_neighbors(
            self.training_features_, queries, n_neighbors
        )
        return (distances, indices) if return_distance else indices

    def _weighted_neighbors(
        self, features: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """Return each query's neighbor weights and training indices."""

        _, weights = self._checked_parameters()
        distances, indices = self.kneighbors(features)
        return _neighbor_weights(distances, weights), indices


class KNNClassifier(ClassifierMixin, _BaseNearestNeighbors):
    """k-nearest-neighbors classifier with Euclidean distance.

    Parameters
    ----------
    n_neighbors
        Number of neighbors that vote, at least 1 and at most the number of
        training observations.
    weights
        ``"uniform"`` (every neighbor counts equally) or ``"distance"`` (closer
        neighbors count more, weight ``1 / distance``).

    Attributes
    ----------
    classes_ : numpy.ndarray
        Sorted class labels.
    training_features_ : numpy.ndarray of shape (n_samples, n_features)
        The stored training features.
    training_labels_ : numpy.ndarray of shape (n_samples,)
        The stored training labels.
    training_label_indices_ : numpy.ndarray of shape (n_samples,)
        Each training label as an index into ``classes_``.
    n_features_in_, n_samples_fit_ : int
        Training data dimensions.

    Examples
    --------
    >>> points = [[0.0], [1.0], [2.0], [10.0]]
    >>> model = KNNClassifier(n_neighbors=3).fit(points, [0, 0, 1, 1])
    >>> model.predict([[1.4]]).tolist()
    [0]
    >>> model.predict_proba([[1.4]]).round(3).tolist()
    [[0.667, 0.333]]
    """

    def __init__(self, *, n_neighbors: int = 5, weights: str = "uniform") -> None:
        super().__init__(n_neighbors=n_neighbors, weights=weights)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store the training data.

        A single class is allowed: every query is then assigned to it.

        Raises
        ------
        ValueError
            If the inputs or hyperparameters are invalid, or ``n_neighbors`` is
            larger than the number of training observations.
        """

        array = self._store_training_features(features)
        labels = validate_class_labels(targets, array.shape[0], min_classes=1)
        classes, indices = np.unique(labels, return_inverse=True)
        self.classes_ = classes
        self.training_labels_ = labels.copy()
        self.training_label_indices_ = indices.astype(np.intp)
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return each class's share of the weighted vote, in ``classes_`` order."""

        check_is_fitted(self, "classes_", "training_label_indices_")
        weights, neighbors = self._weighted_neighbors(features)
        neighbor_classes = self.training_label_indices_[neighbors]
        votes = np.stack(
            [
                np.sum(weights * (neighbor_classes == index), axis=1)
                for index in range(self.classes_.size)
            ],
            axis=1,
        )
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return the class with the largest weighted vote."""

        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]


class KNNRegressor(RegressorMixin, _BaseNearestNeighbors):
    """k-nearest-neighbors regressor with Euclidean distance.

    Parameters
    ----------
    n_neighbors, weights
        As for :class:`KNNClassifier`.

    Attributes
    ----------
    training_features_ : numpy.ndarray of shape (n_samples, n_features)
        The stored training features.
    training_targets_ : numpy.ndarray of shape (n_samples,)
        The stored training targets.
    n_features_in_, n_samples_fit_ : int
        Training data dimensions.

    Examples
    --------
    >>> points = [[0.0], [1.0], [2.0], [10.0]]
    >>> model = KNNRegressor(n_neighbors=2).fit(points, [0.0, 1.0, 4.0, 9.0])
    >>> model.predict([[1.4]]).tolist()
    [2.5]
    """

    def __init__(self, *, n_neighbors: int = 5, weights: str = "uniform") -> None:
        super().__init__(n_neighbors=n_neighbors, weights=weights)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store the training data.

        Raises
        ------
        ValueError
            If the inputs or hyperparameters are invalid, or ``n_neighbors`` is
            larger than the number of training observations.
        """

        array = self._store_training_features(features)
        self.training_targets_ = validate_regression_targets(
            targets, array.shape[0]
        ).copy()
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the weighted mean target of each row's neighbors."""

        check_is_fitted(self, "training_targets_")
        weights, neighbors = self._weighted_neighbors(features)
        values = self.training_targets_[neighbors]
        return np.sum(weights * values, axis=1) / np.sum(weights, axis=1)
