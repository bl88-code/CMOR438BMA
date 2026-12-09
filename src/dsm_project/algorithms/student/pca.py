"""Principal component analysis using singular value decomposition.

Model
-----
PCA identifies orthogonal directions of maximum variance in centered data.

For a centered feature matrix X_c, singular value decomposition gives::

    X_c = U @ S @ Vt

The rows of Vt are the principal component directions. The explained
variance of component j is::

    variance_j = S_j**2 / (n_samples - 1)

Transformation projects centered observations onto the retained components.

Limitations
-----------
PCA captures linear structure and is sensitive to feature scales and
outliers. Standardize features before fitting when their units differ.
Component directions may not be unique when singular values are repeated.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_features,
    validate_int,
)


class PCA(TransformerMixin, BaseEstimator):
    """Principal component analysis fitted using NumPy SVD.

    Parameters
    ----------
    n_components : int or None, default=None
        Number of principal components to retain. If None, retain
        min(n_samples, n_features) components.

    Attributes
    ----------
    components_ : numpy.ndarray of shape (n_components, n_features)
        Principal component directions ordered by decreasing variance.
    mean_ : numpy.ndarray of shape (n_features,)
        Feature means estimated from the training data.
    explained_variance_ : numpy.ndarray of shape (n_components,)
        Sample variance explained by each retained component.
    explained_variance_ratio_ : numpy.ndarray of shape (n_components,)
        Proportion of total variance explained by each retained component.
    singular_values_ : numpy.ndarray of shape (n_components,)
        Singular values corresponding to retained components.
    n_components_ : int
        Number of retained components.
    n_features_in_ : int
        Number of features seen during fit.
    n_samples_ : int
        Number of samples seen during fit.
    """

    def __init__(self, *, n_components: int | None = None) -> None:
        self.n_components = n_components
        self._checked_parameters()

    def _checked_parameters(self) -> int | None:
        """Validate the number of requested components."""

        if self.n_components is None:
            return None

        return validate_int(
            self.n_components,
            "n_components",
            minimum=1,
        )

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> Self:
        """Fit PCA using centered features and singular value decomposition.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training observations.
        targets : array-like or None, default=None
            Ignored. Included for estimator API compatibility.

        Returns
        -------
        self
            Fitted PCA estimator.

        Raises
        ------
        ValueError
            If fewer than two samples are supplied or n_components
            exceeds min(n_samples, n_features).
        """

        requested = self._checked_parameters()
        array = validate_features(features, min_samples=2)

        n_samples, n_features = array.shape

        max_components = min(n_samples, n_features)

        n_components = max_components if requested is None else requested

        if n_components > max_components:
            raise ValueError("n_components must not exceed min(n_samples, n_features)")

        mean = array.mean(axis=0)
        centered = array - mean

        _, singular_values, vt = np.linalg.svd(
            centered,
            full_matrices=False,
        )

        # Make the largest absolute loading in each component positive.
        max_indices = np.argmax(np.abs(vt), axis=1)
        signs = np.sign(vt[np.arange(vt.shape[0]), max_indices])
        signs[signs == 0] = 1.0
        vt = vt * signs[:, np.newaxis]

        # Compute variance before truncating the components.
        explained_variance = singular_values**2 / (n_samples - 1)
        total_variance = explained_variance.sum()

        if total_variance > 0:
            explained_variance_ratio = explained_variance / total_variance
        else:
            explained_variance_ratio = np.zeros_like(explained_variance)

        self.mean_ = mean
        self.components_ = vt[:n_components].copy()
        self.singular_values_ = singular_values[:n_components].copy()
        self.explained_variance_ = explained_variance[:n_components].copy()
        self.explained_variance_ratio_ = explained_variance_ratio[:n_components].copy()
        self.n_components_ = n_components
        self.n_features_in_ = n_features
        self.n_samples_ = n_samples

        return self

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Project observations onto the retained principal components.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_components)
            Principal component scores.
        """

        check_is_fitted(
            self,
            "components_",
            "mean_",
            "n_features_in_",
        )

        array = validate_features(
            features,
            n_features=self.n_features_in_,
        )

        return (array - self.mean_) @ self.components_.T

    def fit_transform(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Fit PCA and return the transformed training observations."""

        return self.fit(features, targets).transform(features)

    def inverse_transform(
        self,
        features: ArrayLike,
    ) -> NDArray[np.float64]:
        """Reconstruct observations from principal component scores.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_features)
            Reconstructed observations in the original feature space.
        """

        check_is_fitted(
            self,
            "components_",
            "mean_",
            "n_components_",
        )

        array = validate_features(
            features,
            n_features=self.n_components_,
        )

        return array @ self.components_ + self.mean_
