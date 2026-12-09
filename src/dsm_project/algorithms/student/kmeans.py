"""K-Means clustering using Lloyd's algorithm.

Idea
----
K-Means partitions observations into a fixed number of clusters by
minimizing the squared Euclidean distance between observations and
their assigned cluster centers.

Definitions
-----------
For observations x_i and cluster centers mu_j, the objective is

    inertia = sum_i ||x_i - mu_{label_i}||^2

Each observation belongs to its nearest cluster center. Each nonempty
cluster center is the mean of the observations assigned to it.

Algorithm
---------
1. Initialize cluster centers using K-Means++.
2. Assign each observation to its nearest center.
3. Update each nonempty center to its assigned observations' mean.
4. Reinitialize empty centers using observations far from their
   assigned centers.
5. Repeat until centroid movement is within tolerance, assignments
   stabilize, or the maximum iteration count is reached.
6. Recompute assignments using the final centers.
7. Repeat from independent initializations and retain the solution
   with the lowest inertia.

Cost
----
For n observations, p features, k clusters, t iterations, and r
initializations, the approximate computational cost is O(r * t * n * k * p).
Distance calculations are processed in blocks to limit memory usage.

Limitations
-----------
K-Means requires the number of clusters in advance and is sensitive
to feature scales, outliers, and initialization. It works best for
compact clusters separated by Euclidean distance.

The algorithm may converge to a local rather than global optimum.
Multiple initializations reduce this risk but do not eliminate it.
Duplicate observations may result in fewer occupied clusters than
requested. Features should be standardized when their units differ.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_features,
    validate_float,
    validate_int,
    validate_random_state,
)

_MAX_BLOCK_ELEMENTS = 4_000_000
"""Approximate maximum number of floats in a distance calculation block."""


def _squared_distances(
    queries: NDArray[np.float64],
    centers: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return squared Euclidean distances between observations and centers."""

    differences = queries[:, np.newaxis, :] - centers[np.newaxis, :, :]
    return np.einsum("ijk,ijk->ij", differences, differences)


def _assign_clusters(
    features: NDArray[np.float64],
    centers: NDArray[np.float64],
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Assign observations to their nearest centers in memory-limited blocks.

    Returns
    -------
    labels
        Index of the nearest center for each observation.
    distances
        Squared distance from each observation to its assigned center.
    """

    n_samples = features.shape[0]
    per_query = max(1, centers.shape[0] * centers.shape[1])
    block = max(1, _MAX_BLOCK_ELEMENTS // per_query)

    labels = np.empty(n_samples, dtype=np.intp)
    distances = np.empty(n_samples, dtype=float)

    for start in range(0, n_samples, block):
        stop = min(start + block, n_samples)
        squared = _squared_distances(features[start:stop], centers)

        nearest = np.argmin(squared, axis=1)

        labels[start:stop] = nearest
        distances[start:stop] = squared[np.arange(nearest.size), nearest]

    return labels, distances


def _initialize_centers(
    features: NDArray[np.float64],
    n_clusters: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Select initial centers using K-Means++.

    The first center is selected uniformly. Subsequent centers are
    sampled with probabilities proportional to squared distance from
    the nearest previously selected center.

    If all remaining distances are zero, choose an unused observation
    uniformly. This handles duplicate and constant observations.
    """

    n_samples, n_features = features.shape
    centers = np.empty((n_clusters, n_features), dtype=float)

    selected = np.zeros(n_samples, dtype=bool)

    first = int(rng.integers(n_samples))
    centers[0] = features[first]
    selected[first] = True

    closest = _squared_distances(features, centers[:1])[:, 0]

    for index in range(1, n_clusters):
        total = float(closest.sum())

        if total > 0.0:
            probabilities = closest / total
            chosen = int(rng.choice(n_samples, p=probabilities))
        else:
            available = np.flatnonzero(~selected)
            chosen = int(rng.choice(available))

        centers[index] = features[chosen]
        selected[chosen] = True

        new_distances = _squared_distances(features, centers[index : index + 1])[:, 0]

        closest = np.minimum(closest, new_distances)

    return centers


def _update_centers(
    features: NDArray[np.float64],
    labels: NDArray[np.intp],
    distances: NDArray[np.float64],
    n_clusters: int,
) -> NDArray[np.float64]:
    """Update centers and reinitialize empty clusters.

    Nonempty centers become the mean of their assigned observations.
    Empty centers are placed at distinct observations with the largest
    squared distances from their assigned centers.
    """

    n_features = features.shape[1]
    centers = np.zeros((n_clusters, n_features), dtype=float)

    counts = np.bincount(labels, minlength=n_clusters)
    np.add.at(centers, labels, features)

    occupied = counts > 0
    centers[occupied] /= counts[occupied, np.newaxis]

    empty = np.flatnonzero(~occupied)

    if empty.size:
        farthest = np.argsort(-distances, kind="stable")
        centers[empty] = features[farthest[: empty.size]]

    return centers


def _lloyd_run(
    features: NDArray[np.float64],
    initial_centers: NDArray[np.float64],
    max_iter: int,
    tol: float,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.intp],
    float,
    int,
    bool,
]:
    """Run one initialization of Lloyd's algorithm."""

    centers = initial_centers.copy()
    n_clusters = centers.shape[0]
    previous_labels = None
    converged = False

    for _iteration in range(1, max_iter + 1):
        labels, distances = _assign_clusters(features, centers)

        updated = _update_centers(features, labels, distances, n_clusters)

        movement = float(np.linalg.norm(updated - centers))

        stable_labels = (
            previous_labels is not None
            and np.array_equal(labels, previous_labels)
            and np.unique(labels).size == n_clusters
        )

        centers = updated

        if stable_labels or movement <= tol:
            converged = True
            break

        previous_labels = labels.copy()

    # Final assignments must correspond to the final cluster centers.
    labels, distances = _assign_clusters(features, centers)
    inertia = float(distances.sum())

    return centers, labels, inertia, _iteration, converged


class KMeansClustering(ClusterMixin, BaseEstimator):
    """Partition observations using student-owned K-Means clustering.

    Parameters
    ----------
    n_clusters
        Positive number of requested clusters.
    max_iter
        Maximum number of Lloyd iterations per initialization.
    tol
        Nonnegative absolute tolerance for the Frobenius norm of
        centroid movement.
    n_init
        Number of independent K-Means++ initializations.
    random_state
        Nonnegative integer seed, NumPy random generator, or None.

    Attributes
    ----------
    cluster_centers_ : numpy.ndarray of shape (n_clusters, n_features)
        Final cluster centers from the best initialization.
    labels_ : numpy.ndarray of shape (n_samples,)
        Cluster assignments for the training observations.
    inertia_ : float
        Sum of squared distances to assigned cluster centers.
    n_iter_ : int
        Number of iterations in the selected initialization.
    converged_ : bool
        Whether the selected initialization met a convergence criterion.
    n_features_in_ : int
        Number of features observed during fitting.
    n_clusters_ : int
        Number of requested centers used during fitting.
    n_occupied_clusters_ : int
        Number of distinct clusters represented in the final labels.

    Examples
    --------
    >>> points = [[0.0], [2.0], [10.0], [12.0]]
    >>> model = KMeansClustering(n_clusters=2, random_state=438)
    >>> model = model.fit(points)
    >>> sorted(model.cluster_centers_.ravel().tolist())
    [1.0, 11.0]
    >>> model.inertia_
    4.0
    """

    def __init__(
        self,
        *,
        n_clusters: int = 8,
        max_iter: int = 300,
        tol: float = 1e-4,
        n_init: int = 10,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self._checked_parameters()

    def _checked_parameters(self) -> tuple[int, int, float, int]:
        """Validate hyperparameters, including changes from set_params."""

        if self.random_state is not None and not isinstance(
            self.random_state, np.random.Generator
        ):
            validate_int(self.random_state, "random_state", minimum=0)

        return (
            validate_int(self.n_clusters, "n_clusters", minimum=1),
            validate_int(self.max_iter, "max_iter", minimum=1),
            validate_float(self.tol, "tol", minimum=0.0),
            validate_int(self.n_init, "n_init", minimum=1),
        )

    def fit(
        self,
        features: ArrayLike,
        targets: object = None,
    ) -> Self:
        """Fit cluster centers and retain the lowest-inertia solution.

        Parameters
        ----------
        features
            Numeric observation matrix of shape (n_samples, n_features).
        targets
            Ignored. Accepted for estimator and pipeline compatibility.

        Raises
        ------
        ValueError
            If features or hyperparameters are invalid, or n_clusters
            exceeds the number of training observations.
        """

        n_clusters, max_iter, tol, n_init = self._checked_parameters()

        array = validate_features(features)
        n_samples, n_features = array.shape

        if n_clusters > n_samples:
            raise ValueError("n_clusters must not exceed the number of samples")

        rng = validate_random_state(self.random_state)

        best_result = None

        for _ in range(n_init):
            initial_centers = _initialize_centers(array, n_clusters, rng)

            result = _lloyd_run(array, initial_centers, max_iter, tol)

            if best_result is None or result[2] < best_result[2]:
                best_result = result

        assert best_result is not None

        (
            self.cluster_centers_,
            self.labels_,
            self.inertia_,
            self.n_iter_,
            self.converged_,
        ) = best_result

        self.n_features_in_ = n_features
        self.n_clusters_ = n_clusters
        self.n_occupied_clusters_ = int(np.unique(self.labels_).size)

        return self

    def predict(self, features: ArrayLike) -> NDArray[np.intp]:
        """Assign new observations to their nearest fitted centers.

        Raises
        ------
        RuntimeError
            If called before fit.
        ValueError
            If features are invalid or have incompatible dimensions.
        """

        check_is_fitted(self, "cluster_centers_", "n_features_in_")

        array = validate_features(features, n_features=self.n_features_in_)

        labels, _ = _assign_clusters(array, self.cluster_centers_)

        return labels

    def fit_predict(
        self,
        features: ArrayLike,
        targets: object = None,
    ) -> NDArray[np.intp]:
        """Fit the estimator and return the training cluster assignments."""

        return self.fit(features, targets).labels_

    def transform(
        self,
        features: ArrayLike,
    ) -> NDArray[np.float64]:
        """Return Euclidean distances to every fitted cluster center."""

        check_is_fitted(self, "cluster_centers_", "n_features_in_")

        array = validate_features(features, n_features=self.n_features_in_)

        centers = self.cluster_centers_
        result = np.empty((array.shape[0], centers.shape[0]), dtype=float)

        per_query = max(1, centers.shape[0] * centers.shape[1])
        block = max(1, _MAX_BLOCK_ELEMENTS // per_query)

        for start in range(0, array.shape[0], block):
            stop = min(start + block, array.shape[0])
            result[start:stop] = np.sqrt(_squared_distances(array[start:stop], centers))

        return result

    def score(
        self,
        features: ArrayLike,
        targets: object = None,
    ) -> float:
        """Return negative inertia for the supplied observations."""

        check_is_fitted(self, "cluster_centers_", "n_features_in_")

        array = validate_features(features, n_features=self.n_features_in_)

        _, distances = _assign_clusters(array, self.cluster_centers_)

        return -float(distances.sum())
