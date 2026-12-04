"""Least-squares linear regression with an exact solver and gradient descent.

Model
-----
For features ``X`` with shape ``(n, p)``, the prediction is ``y_hat = X @ w + b``.

Objective
---------
Mean squared error with an optional ridge (L2) penalty ``alpha``::

    L(w, b) = (1 / (2n)) * ||y - X @ w - b||^2 + (alpha / 2) * ||w||^2

The intercept ``b`` is never penalized.

Centering
---------
Let ``x_bar`` and ``y_bar`` be the column and target means, and ``Xc`` and
``yc`` the centered data. For any ``w``, the best intercept is
``b = y_bar - x_bar @ w``. Substituting it leaves a problem in ``w`` alone::

    L(w) = (1 / (2n)) * ||yc - Xc @ w||^2 + (alpha / 2) * ||w||^2
    gradient = -(1 / n) * Xc.T @ (yc - Xc @ w) + alpha * w

Setting the gradient to zero gives the normal equations
``(Xc.T @ Xc + n * alpha * I) @ w = Xc.T @ yc``. This module never forms or
inverts that matrix.

Solvers
-------
``"lstsq"``
    Solves the least-squares problem directly with ``numpy.linalg.lstsq``. For
    ``alpha > 0`` it uses the stacked design ``[Xc; sqrt(n * alpha) * I]``,
    which has the same solution. When ``alpha = 0`` and columns are linearly
    dependent, it returns the minimum-norm solution.
``"gradient"``
    Batch gradient descent from ``w = 0``. It stops when the gradient norm falls
    below ``tolerance``. Starting from zero, it also approaches the minimum-norm
    solution for dependent columns. Scale features first when their units
    differ, or convergence can be very slow.

Complexity
----------
``"lstsq"`` costs about ``O(n * p^2)``. Each gradient step costs ``O(n * p)``.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_features,
    validate_float,
    validate_int,
    validate_regression_targets,
)

SOLVERS = ("lstsq", "gradient")


def squared_error_objective(
    centered_features: NDArray[np.float64],
    centered_targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    l2_penalty: float,
) -> float:
    """Return the centered least-squares objective for ``weights``.

    With centered data this equals the full objective at the best intercept.
    """

    residual = centered_targets - centered_features @ weights
    return float(0.5 * np.mean(residual**2) + 0.5 * l2_penalty * weights @ weights)


class LeastSquaresRegressor(RegressorMixin, BaseEstimator):
    """Linear regression fitted by exact least squares or gradient descent.

    Parameters
    ----------
    solver
        ``"lstsq"`` for the exact solution or ``"gradient"`` for batch gradient
        descent.
    l2_penalty
        Nonnegative ridge strength ``alpha``. ``0`` gives ordinary least
        squares.
    learning_rate
        Positive step size. Used only by ``"gradient"``.
    max_iterations
        Positive limit on gradient steps. Used only by ``"gradient"``.
    tolerance
        Nonnegative gradient-norm stopping threshold. Used only by
        ``"gradient"``.

    Attributes
    ----------
    coef_ : numpy.ndarray of shape (n_features,)
        Fitted weights ``w``.
    intercept_ : float
        Fitted intercept ``b``.
    rank_ : int
        Rank of the centered design matrix. Below ``n_features`` means some
        columns are linearly dependent.
    loss_history_ : numpy.ndarray
        Objective value before each gradient step. For ``"lstsq"`` it holds the
        final objective only.
    n_iter_ : int
        Number of gradient steps taken. ``0`` for ``"lstsq"``.
    converged_ : bool
        Whether gradient descent met ``tolerance``. Always ``True`` for
        ``"lstsq"``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def __init__(
        self,
        *,
        solver: str = "lstsq",
        l2_penalty: float = 0.0,
        learning_rate: float = 0.1,
        max_iterations: int = 10_000,
        tolerance: float = 1e-8,
    ) -> None:
        self.solver = solver
        self.l2_penalty = l2_penalty
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self._checked_parameters()

    def _checked_parameters(self) -> tuple[str, float, float, int, float]:
        """Validate hyperparameters, including any changed by ``set_params``."""

        if self.solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}; got {self.solver!r}")
        return (
            self.solver,
            validate_float(self.l2_penalty, "l2_penalty", minimum=0.0),
            validate_float(
                self.learning_rate,
                "learning_rate",
                minimum=0.0,
                exclusive_minimum=True,
            ),
            validate_int(self.max_iterations, "max_iterations", minimum=1),
            validate_float(self.tolerance, "tolerance", minimum=0.0),
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the weights and intercept.

        Raises
        ------
        ValueError
            If the inputs or hyperparameters are invalid.
        RuntimeError
            If gradient descent diverges.
        """

        solver, alpha, learning_rate, max_iterations, tolerance = (
            self._checked_parameters()
        )
        array = validate_features(features)
        target_array = validate_regression_targets(targets, array.shape[0])

        feature_means = array.mean(axis=0)
        target_mean = float(target_array.mean())
        centered = array - feature_means
        centered_targets = target_array - target_mean

        if solver == "lstsq":
            weights = _solve_least_squares(centered, centered_targets, alpha)
            loss = squared_error_objective(centered, centered_targets, weights, alpha)
            losses = [loss]
            n_iter, converged = 0, True
        else:
            weights, losses, n_iter, converged = _gradient_descent(
                centered,
                centered_targets,
                alpha,
                learning_rate,
                max_iterations,
                tolerance,
            )

        self.coef_ = weights
        self.intercept_ = float(target_mean - feature_means @ weights)
        self.rank_ = int(np.linalg.matrix_rank(centered))
        self.loss_history_ = np.asarray(losses)
        self.n_iter_ = n_iter
        self.converged_ = converged
        self.n_features_in_ = array.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return ``features @ coef_ + intercept_`` for each row."""

        check_is_fitted(self, "coef_", "intercept_", "n_features_in_")
        array = validate_features(features, n_features=self.n_features_in_)
        return array @ self.coef_ + self.intercept_


def _solve_least_squares(
    centered: NDArray[np.float64],
    centered_targets: NDArray[np.float64],
    l2_penalty: float,
) -> NDArray[np.float64]:
    """Solve the centered problem without forming ``Xc.T @ Xc``."""

    design, response = centered, centered_targets
    if l2_penalty > 0:
        sample_count, feature_count = centered.shape
        penalty_rows = np.sqrt(sample_count * l2_penalty) * np.eye(feature_count)
        design = np.vstack([centered, penalty_rows])
        response = np.concatenate([centered_targets, np.zeros(feature_count)])
    return np.linalg.lstsq(design, response, rcond=None)[0]


def _gradient_descent(
    centered: NDArray[np.float64],
    centered_targets: NDArray[np.float64],
    l2_penalty: float,
    learning_rate: float,
    max_iterations: int,
    tolerance: float,
) -> tuple[NDArray[np.float64], list[float], int, bool]:
    """Run batch gradient descent and return weights, losses, steps and status."""

    sample_count = centered.shape[0]
    weights = np.zeros(centered.shape[1])
    losses: list[float] = []
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(max_iterations):
            residual = centered @ weights - centered_targets
            loss = float(
                0.5 * np.mean(residual**2) + 0.5 * l2_penalty * weights @ weights
            )
            if not np.isfinite(loss):
                raise RuntimeError(
                    "gradient descent diverged; use a smaller learning_rate "
                    "or scale the features"
                )
            losses.append(loss)
            gradient = centered.T @ residual / sample_count + l2_penalty * weights
            if np.linalg.norm(gradient) <= tolerance:
                return weights, losses, step, True
            weights = weights - learning_rate * gradient
    return weights, losses, max_iterations, False
