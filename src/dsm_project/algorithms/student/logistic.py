"""Logistic regression fitted by batch gradient descent.

Model
-----
For two classes, labels are encoded as ``y = 0`` for ``classes_[0]`` and
``y = 1`` for ``classes_[1]``. The score is ``z = X @ w + b`` and the
probability of ``classes_[1]`` is the sigmoid ``p = 1 / (1 + exp(-z))``.

Objective
---------
Mean log loss with an optional ridge (L2) penalty ``alpha``::

    L(w, b) = (1 / n) * sum(log(1 + exp(z_i)) - y_i * z_i) + (alpha / 2) * ||w||^2
    gradient_w = (1 / n) * X.T @ (p - y) + alpha * w
    gradient_b = mean(p - y)

The intercept is never penalized. ``log(1 + exp(z))`` is computed with
``numpy.logaddexp`` and the sigmoid with ``exp(-|z|)``, so neither overflows
for extreme scores.

Decisions
---------
``predict_proba`` estimates probabilities. ``predict`` then applies a separate
``threshold`` to the probability of ``classes_[1]``, so changing the decision
rule never changes the probability estimates.

More than two classes
---------------------
One binary model is fitted per class against all the others (one-vs-rest).
Probabilities are the per-class sigmoids rescaled to sum to one, as in
scikit-learn's ``OneVsRestClassifier``. ``predict`` returns the most probable
class, and ``threshold`` does not apply.

Limitations
-----------
On perfectly separable data without a penalty, the weights grow without bound.
Fitting then stops at ``max_iterations`` with ``converged_`` set to ``False``.
Use ``l2_penalty > 0`` to get a finite solution. Scale features first when
their units differ.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_class_labels,
    validate_features,
    validate_float,
    validate_int,
)


def sigmoid(scores: ArrayLike) -> NDArray[np.float64]:
    """Return ``1 / (1 + exp(-scores))`` without overflow."""

    array = np.asarray(scores, dtype=float)
    exp_neg_abs = np.exp(-np.abs(array))
    return np.where(
        array >= 0, 1.0 / (1.0 + exp_neg_abs), exp_neg_abs / (1.0 + exp_neg_abs)
    )


def logistic_objective(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    bias: float,
    l2_penalty: float,
) -> tuple[float, NDArray[np.float64], float]:
    """Return the penalized log loss and its gradients for 0/1 targets.

    Returns
    -------
    tuple
        ``(loss, gradient_weights, gradient_bias)``.
    """

    scores = features @ weights + bias
    loss = np.mean(np.logaddexp(0.0, scores) - targets * scores)
    loss += 0.5 * l2_penalty * weights @ weights
    errors = sigmoid(scores) - targets
    gradient_weights = features.T @ errors / features.shape[0] + l2_penalty * weights
    return float(loss), gradient_weights, float(errors.mean())


class LogisticRegressionClassifier(ClassifierMixin, BaseEstimator):
    """Logistic regression with a separate decision threshold.

    Parameters
    ----------
    learning_rate
        Positive gradient-descent step size.
    max_iterations
        Positive limit on gradient steps for each binary model.
    tolerance
        Nonnegative stopping threshold on the gradient norm.
    l2_penalty
        Nonnegative ridge strength ``alpha``.
    threshold
        Probability of ``classes_[1]`` at or above which ``predict`` chooses
        ``classes_[1]``. Must be strictly between 0 and 1. Binary problems only.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Sorted class labels.
    coef_ : numpy.ndarray of shape (n_models, n_features)
        Weights, one row per binary model. ``n_models`` is 1 for two classes.
    intercept_ : numpy.ndarray of shape (n_models,)
        Intercepts, one per binary model.
    loss_history_ : list of numpy.ndarray
        Objective value before each step, one array per binary model.
    n_iter_ : numpy.ndarray of shape (n_models,)
        Steps taken by each binary model.
    converged_ : bool
        Whether every binary model met ``tolerance``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.5,
        max_iterations: int = 5_000,
        tolerance: float = 1e-6,
        l2_penalty: float = 0.0,
        threshold: float = 0.5,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.l2_penalty = l2_penalty
        self.threshold = threshold
        self._checked_parameters()

    def _checked_parameters(self) -> tuple[float, int, float, float, float]:
        """Validate hyperparameters, including any changed by ``set_params``."""

        return (
            validate_float(
                self.learning_rate,
                "learning_rate",
                minimum=0.0,
                exclusive_minimum=True,
            ),
            validate_int(self.max_iterations, "max_iterations", minimum=1),
            validate_float(self.tolerance, "tolerance", minimum=0.0),
            validate_float(self.l2_penalty, "l2_penalty", minimum=0.0),
            validate_float(
                self.threshold,
                "threshold",
                minimum=0.0,
                maximum=1.0,
                exclusive_minimum=True,
                exclusive_maximum=True,
            ),
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit one binary model, or one per class for more than two classes.

        Raises
        ------
        ValueError
            If the inputs or hyperparameters are invalid, or there is only one
            class.
        RuntimeError
            If gradient descent diverges.
        """

        learning_rate, max_iterations, tolerance, alpha, _ = self._checked_parameters()
        array = validate_features(features)
        labels = validate_class_labels(targets, array.shape[0])
        classes, encoded = np.unique(labels, return_inverse=True)

        if classes.size == 2:
            binary_targets = [encoded.astype(float)]
        else:
            binary_targets = [
                (encoded == index).astype(float) for index in range(classes.size)
            ]

        fits = [
            _fit_binary(array, target, alpha, learning_rate, max_iterations, tolerance)
            for target in binary_targets
        ]
        self.classes_ = classes
        self.coef_ = np.vstack([weights for weights, _, _, _ in fits])
        self.intercept_ = np.array([bias for _, bias, _, _ in fits])
        self.loss_history_ = [np.asarray(losses) for _, _, losses, _ in fits]
        self.n_iter_ = np.array([len(losses) - 1 for _, _, losses, _ in fits])
        self.converged_ = all(converged for _, _, _, converged in fits)
        self.n_features_in_ = array.shape[1]
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return scores ``X @ w + b``: shape ``(n,)`` for two classes."""

        check_is_fitted(self, "coef_", "intercept_", "classes_", "n_features_in_")
        array = validate_features(features, n_features=self.n_features_in_)
        scores = array @ self.coef_.T + self.intercept_
        return scores.ravel() if self.classes_.size == 2 else scores

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities with columns in ``classes_`` order."""

        scores = self.decision_function(features)
        if self.classes_.size == 2:
            positive = sigmoid(scores)
            return np.column_stack([1.0 - positive, positive])
        # log(sigmoid(z)) = -log(1 + exp(-z)); normalize in log space for safety.
        log_sigmoid = -np.logaddexp(0.0, -scores)
        shifted = np.exp(log_sigmoid - log_sigmoid.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return predicted labels, applying ``threshold`` for two classes."""

        probabilities = self.predict_proba(features)
        if self.classes_.size == 2:
            threshold = self._checked_parameters()[-1]
            return self.classes_[(probabilities[:, 1] >= threshold).astype(int)]
        return self.classes_[np.argmax(probabilities, axis=1)]


def _fit_binary(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    l2_penalty: float,
    learning_rate: float,
    max_iterations: int,
    tolerance: float,
) -> tuple[NDArray[np.float64], float, list[float], bool]:
    """Run gradient descent for one 0/1 problem from all-zero parameters."""

    weights = np.zeros(features.shape[1])
    bias = 0.0
    losses: list[float] = []
    for _ in range(max_iterations):
        loss, gradient_weights, gradient_bias = logistic_objective(
            features, targets, weights, bias, l2_penalty
        )
        if not np.isfinite(loss):
            raise RuntimeError(
                "gradient descent diverged; use a smaller learning_rate "
                "or scale the features"
            )
        losses.append(loss)
        gradient_norm = np.sqrt(gradient_weights @ gradient_weights + gradient_bias**2)
        if gradient_norm <= tolerance:
            return weights, bias, losses, True
        weights = weights - learning_rate * gradient_weights
        bias -= learning_rate * gradient_bias
    return weights, bias, losses, False
