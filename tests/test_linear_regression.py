"""Mathematical, comparison, and failure tests for LeastSquaresRegressor."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.linear_regression import (
    LeastSquaresRegressor,
    squared_error_objective,
)

SOLVERS = ["lstsq", "gradient"]


def _random_problem() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(120, 3))
    targets = features @ np.array([1.0, -2.0, 1.5]) + 0.4
    targets += rng.normal(scale=0.1, size=120)
    return features, targets


@pytest.mark.parametrize("solver", SOLVERS)
def test_recovers_an_exact_line(solver: str) -> None:
    features = np.linspace(-1.0, 1.0, 50).reshape(-1, 1)
    targets = 1.25 + 2.5 * features[:, 0]

    model = LeastSquaresRegressor(solver=solver).fit(features, targets)

    np.testing.assert_allclose(model.coef_, [2.5], atol=1e-6)
    assert model.intercept_ == pytest.approx(1.25, abs=1e-6)
    np.testing.assert_allclose(model.predict([[2.0]]), [6.25], atol=1e-6)


def test_hand_computed_two_point_fit() -> None:
    # The line through (0, 1) and (2, 5) has slope 2 and intercept 1.
    model = LeastSquaresRegressor().fit([[0.0], [2.0]], [1.0, 5.0])

    np.testing.assert_allclose(model.coef_, [2.0])
    assert model.intercept_ == pytest.approx(1.0)


@pytest.mark.parametrize("solver", SOLVERS)
def test_agrees_with_trusted_least_squares(solver: str) -> None:
    features, targets = _random_problem()

    model = LeastSquaresRegressor(solver=solver).fit(features, targets)
    trusted = LinearRegression().fit(features, targets)

    np.testing.assert_allclose(model.coef_, trusted.coef_, atol=1e-6)
    assert model.intercept_ == pytest.approx(trusted.intercept_, abs=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_ridge_agrees_with_trusted_ridge(solver: str) -> None:
    features, targets = _random_problem()
    alpha = 0.3

    model = LeastSquaresRegressor(solver=solver, l2_penalty=alpha).fit(
        features, targets
    )
    # scikit-learn minimizes ||r||^2 + a * ||w||^2, so a = n * alpha matches.
    trusted = Ridge(alpha=len(targets) * alpha).fit(features, targets)

    np.testing.assert_allclose(model.coef_, trusted.coef_, atol=1e-6)
    assert model.intercept_ == pytest.approx(trusted.intercept_, abs=1e-6)


def test_ridge_penalty_shrinks_weights_but_not_the_intercept() -> None:
    features, targets = _random_problem()

    model = LeastSquaresRegressor(l2_penalty=1e8).fit(features, targets)

    np.testing.assert_allclose(model.coef_, 0.0, atol=1e-6)
    assert model.intercept_ == pytest.approx(targets.mean(), abs=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_rank_deficient_design_gives_the_minimum_norm_solution(solver: str) -> None:
    rng = np.random.default_rng(1)
    column = rng.normal(size=40)
    features = np.column_stack([column, column])
    targets = 3.0 * column + 1.0

    model = LeastSquaresRegressor(solver=solver).fit(features, targets)
    centered = features - features.mean(axis=0)
    minimum_norm = np.linalg.pinv(centered) @ (targets - targets.mean())

    assert model.rank_ == 1
    np.testing.assert_allclose(model.coef_, minimum_norm, atol=1e-6)
    np.testing.assert_allclose(model.coef_, [1.5, 1.5], atol=1e-6)
    np.testing.assert_allclose(model.predict(features), targets, atol=1e-6)


def test_gradient_loss_never_increases_with_a_stable_step() -> None:
    features, targets = _random_problem()

    model = LeastSquaresRegressor(solver="gradient", learning_rate=0.1).fit(
        features, targets
    )

    assert model.converged_
    assert model.n_iter_ == len(model.loss_history_) - 1
    assert np.all(np.diff(model.loss_history_) <= 1e-12)


def test_final_loss_matches_the_objective_function() -> None:
    features, targets = _random_problem()
    model = LeastSquaresRegressor().fit(features, targets)

    expected = squared_error_objective(
        features - features.mean(axis=0),
        targets - targets.mean(),
        model.coef_,
        0.0,
    )

    assert model.loss_history_[-1] == pytest.approx(expected)


def test_reports_when_gradient_descent_stops_early() -> None:
    features, targets = _random_problem()

    model = LeastSquaresRegressor(solver="gradient", max_iterations=3).fit(
        features, targets
    )

    assert not model.converged_
    assert model.n_iter_ == 3
    assert len(model.loss_history_) == 3


def test_divergence_raises_a_clear_error() -> None:
    features, targets = _random_problem()
    model = LeastSquaresRegressor(solver="gradient", learning_rate=50.0)

    with pytest.raises(RuntimeError, match="diverged"):
        model.fit(features * 100, targets)


def test_single_observation_predicts_its_target() -> None:
    model = LeastSquaresRegressor().fit([[3.0, 4.0]], [7.0])

    np.testing.assert_allclose(model.predict([[0.0, 0.0], [9.0, 9.0]]), [7.0, 7.0])


def test_fit_does_not_modify_the_inputs() -> None:
    features, targets = _random_problem()
    features_before, targets_before = features.copy(), targets.copy()

    LeastSquaresRegressor(solver="gradient").fit(features, targets)

    np.testing.assert_array_equal(features, features_before)
    np.testing.assert_array_equal(targets, targets_before)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"solver": "qr"}, "solver must be one of"),
        ({"l2_penalty": -1.0}, "l2_penalty must be at least 0.0"),
        ({"learning_rate": 0.0}, "learning_rate must be greater than 0.0"),
        ({"max_iterations": 0}, "max_iterations must be at least 1"),
        ({"tolerance": -1.0}, "tolerance must be at least 0.0"),
    ],
)
def test_rejects_invalid_hyperparameters(
    parameters: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        LeastSquaresRegressor(**parameters)


def test_rejects_invalid_hyperparameters_set_after_construction() -> None:
    model = LeastSquaresRegressor().set_params(learning_rate=-1.0)

    with pytest.raises(ValueError, match="learning_rate"):
        model.fit([[0.0], [1.0]], [0.0, 1.0])


def test_rejects_use_before_fit_and_bad_inputs() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        LeastSquaresRegressor().predict([[1.0]])

    model = LeastSquaresRegressor().fit([[0.0, 1.0], [1.0, 0.0]], [1.0, 2.0])
    with pytest.raises(ValueError, match="must have 2 feature column"):
        model.predict([[1.0]])
    with pytest.raises(ValueError, match="one value per observation"):
        LeastSquaresRegressor().fit([[0.0], [1.0]], [1.0])
    with pytest.raises(ValueError, match="finite"):
        LeastSquaresRegressor().fit([[0.0], [np.nan]], [1.0, 2.0])


def test_works_with_sklearn_pipelines_and_cloning() -> None:
    features, targets = _random_problem()
    model = LeastSquaresRegressor(solver="gradient", l2_penalty=0.1)

    pipeline = make_pipeline(StandardScaler(), model).fit(features, targets)
    copy = clone(model)

    assert pipeline.predict(features).shape == targets.shape
    assert copy.get_params() == model.get_params()
    assert pipeline.score(features, targets) > 0.9


def test_registry_creates_this_estimator() -> None:
    model = create_student_algorithm("least_squares_regression", solver="gradient")

    assert isinstance(model, LeastSquaresRegressor)
    assert model.solver == "gradient"
