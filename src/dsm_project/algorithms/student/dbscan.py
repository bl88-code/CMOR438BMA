"""DBSCAN: density-based spatial clustering of applications with noise.

Idea
----
A cluster is a region where points are packed closely together. Points in
sparse regions are noise. Unlike k-means, DBSCAN does not need the number of
clusters in advance, can find clusters of any shape, and can leave points
unassigned.

Definitions
-----------
For a distance threshold ``eps`` and a count ``min_samples``:

- The eps-neighborhood of point ``x_i`` is every point ``x_j`` with Euclidean
  distance ``||x_i - x_j|| <= eps``. It includes ``x_i`` itself.
- ``x_i`` is a **core point** if its eps-neighborhood holds at least
  ``min_samples`` points.
- A **border point** is not core, but lies in the eps-neighborhood of some
  core point.
- A **noise point** is neither core nor border. It gets the label ``-1``.

Two core points belong to the same cluster when a chain of core points links
them, each within ``eps`` of the next. Each border point joins the cluster of
a core point it neighbors.

Algorithm
---------
1. Find every point's eps-neighborhood and mark the core points.
2. Visit core points in index order. Each core point not yet in a cluster
   starts a new cluster. Expand it breadth-first: add every neighbor, and
   keep expanding through neighbors that are themselves core points.
3. Everything left unlabeled is noise.

A border point within ``eps`` of two clusters joins the one discovered first,
which is the cluster containing the lower-indexed core point. scikit-learn
uses the same rule, so the labels match it exactly. Only border points can
depend on row order; core points and noise never do.

Cost
----
Neighborhoods are found by comparing every pair of points, which takes
``O(n^2 * p)`` time. Pairs are processed in blocks, so memory stays bounded.
That is fine for this project's data of a few thousand rows, but not for
millions.

Limitations
-----------
One global ``eps`` cannot describe clusters with very different densities.
Distances mix units, so scale features first. In high dimensions all
distances become similar, so choosing ``eps`` gets harder. A k-distance plot
(each point's distance to its ``min_samples``-th nearest neighbor, sorted)
helps choose ``eps``.
"""

from __future__ import annotations

from collections import deque
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_features,
    validate_float,
    validate_int,
)

NOISE = -1
"""Label given to points that belong to no cluster."""

_MAX_BLOCK_ELEMENTS = 4_000_000
"""Largest number of floats held at once while computing pairwise distances."""


def pairwise_distances_to(
    queries: NDArray[np.float64], references: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return Euclidean distances from each query row to each reference row.

    Differences are taken directly rather than through the expansion
    ``||a||^2 + ||b||^2 - 2 a.b``, so a point at exactly ``eps`` is not
    pushed across the boundary by rounding error.

    Returns
    -------
    numpy.ndarray of shape (n_queries, n_references)
    """

    differences = queries[:, np.newaxis, :] - references[np.newaxis, :, :]
    return np.sqrt(np.einsum("ijk,ijk->ij", differences, differences))


def radius_neighbors(
    queries: NDArray[np.float64], references: NDArray[np.float64], eps: float
) -> list[NDArray[np.intp]]:
    """Return, for each query, the sorted indices of references within ``eps``.

    Rows are processed in blocks of at most ``_MAX_BLOCK_ELEMENTS`` floats,
    so memory does not grow with ``n_queries * n_references``.
    """

    per_query = max(1, references.shape[0] * references.shape[1])
    block = max(1, _MAX_BLOCK_ELEMENTS // per_query)
    neighborhoods: list[NDArray[np.intp]] = []
    for start in range(0, queries.shape[0], block):
        distances = pairwise_distances_to(queries[start : start + block], references)
        neighborhoods.extend(np.flatnonzero(row <= eps) for row in distances)
    return neighborhoods


class DBSCANClustering(ClusterMixin, BaseEstimator):
    """Density-based clustering that labels sparse points as noise.

    Parameters
    ----------
    eps
        Positive neighborhood radius, in the same units as the features.
    min_samples
        Positive count of points, including the point itself, that an
        eps-neighborhood must hold for its center to be a core point.

    Attributes
    ----------
    labels_ : numpy.ndarray of shape (n_samples,)
        Cluster index for each training row: ``0, 1, ...`` in the order
        clusters were found, or ``-1`` for noise.
    core_sample_indices_ : numpy.ndarray of shape (n_core,)
        Sorted indices of the core points.
    components_ : numpy.ndarray of shape (n_core, n_features)
        Copies of the core points, used by ``predict``.
    n_clusters_ : int
        Number of clusters found (noise is not a cluster).
    n_noise_ : int
        Number of training rows labeled noise.
    fitted_eps_ : float
        The ``eps`` used by ``fit``. ``predict`` uses it too, so changing
        ``eps`` later with ``set_params`` cannot silently change predictions.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> points = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [50, 50]])
    >>> DBSCANClustering(eps=1.5, min_samples=2).fit_predict(points).tolist()
    [0, 0, 0, 1, 1, -1]
    """

    def __init__(self, *, eps: float = 0.5, min_samples: int = 5) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self._checked_parameters()

    def _checked_parameters(self) -> tuple[float, int]:
        """Validate hyperparameters, including any changed by ``set_params``."""

        return (
            validate_float(self.eps, "eps", minimum=0.0, exclusive_minimum=True),
            validate_int(self.min_samples, "min_samples", minimum=1),
        )

    def fit(self, features: ArrayLike, targets: object = None) -> Self:
        """Find core points, grow clusters from them, and label the rest noise.

        Parameters
        ----------
        features
            Numeric array of shape ``(n_samples, n_features)``.
        targets
            Ignored. Accepted so DBSCAN fits in scikit-learn pipelines.

        Raises
        ------
        ValueError
            If the features or hyperparameters are invalid.
        """

        eps, min_samples = self._checked_parameters()
        array = validate_features(features)
        neighborhoods = radius_neighbors(array, array, eps)
        is_core = np.array([len(found) >= min_samples for found in neighborhoods])

        labels = np.full(array.shape[0], NOISE, dtype=np.intp)
        cluster = 0
        for seed in np.flatnonzero(is_core):
            if labels[seed] != NOISE:
                continue
            labels[seed] = cluster
            frontier = deque([seed])
            # Breadth-first expansion: only core points pass the cluster on.
            while frontier:
                point = frontier.popleft()
                for neighbor in neighborhoods[point]:
                    if labels[neighbor] != NOISE:
                        continue
                    labels[neighbor] = cluster
                    if is_core[neighbor]:
                        frontier.append(neighbor)
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.components_ = array[is_core].copy()
        self.n_clusters_ = cluster
        self.n_noise_ = int(np.sum(labels == NOISE))
        self.fitted_eps_ = eps
        self.n_features_in_ = array.shape[1]
        return self

    def fit_predict(
        self, features: ArrayLike, targets: object = None
    ) -> NDArray[np.intp]:
        """Fit and return ``labels_`` for the training rows."""

        return self.fit(features, targets).labels_

    def predict(self, features: ArrayLike) -> NDArray[np.intp]:
        """Assign new points to the cluster of their nearest core point.

        A new point within ``eps`` of at least one core point gets that
        nearest core point's cluster. Otherwise it gets ``-1``. New points
        never become core points and never change the fitted clusters. This
        is an extension: classic DBSCAN only labels the rows it was fit on.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        ValueError
            If the features are invalid or have the wrong number of columns.
        """

        check_is_fitted(self, "labels_", "components_", "fitted_eps_", "n_features_in_")
        array = validate_features(features, n_features=self.n_features_in_)
        result = np.full(array.shape[0], NOISE, dtype=np.intp)
        if self.components_.shape[0] == 0:
            return result

        core_labels = self.labels_[self.core_sample_indices_]
        per_query = self.components_.shape[0] * self.components_.shape[1]
        block = max(1, _MAX_BLOCK_ELEMENTS // max(1, per_query))
        eps = self.fitted_eps_
        for start in range(0, array.shape[0], block):
            distances = pairwise_distances_to(
                array[start : start + block], self.components_
            )
            nearest = np.argmin(distances, axis=1)
            close = distances[np.arange(nearest.size), nearest] <= eps
            chunk = result[start : start + block]
            chunk[close] = core_labels[nearest[close]]
        return result
