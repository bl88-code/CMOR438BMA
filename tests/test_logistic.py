"""Mathematical, comparison, and failure tests for logistic regression."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.logistic import (
    LogisticRegressionClassifier,
    logistic_objective,
    sigmoid,
)


def _binary_problem() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(200, 3))
    scores = features @ np.array([1.5, -2.0, 0.5]) + 0.3
    labels = (rng.random(200) < sigmoid(scores)).astype(int)
    return features, labels


def _three_class_problem() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    centers = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
    labels = np.repeat([0, 1, 2], 60)
    features = centers[labels] + rng.normal(size=(180, 2))
    return features, labels


def test_sigmoid_is_stable_and_symmetric_for_extreme_scores() -> None:
    scores = np.array([-1000.0, -20.0, 0.0, 20.0, 1000.0])

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        values = sigmoid(scores)

    assert values[2] == 0.5
    assert np.all((values >= 0.0) & (values <= 1.0))
    np.testing.assert_allclose(sigmoid(-scores), 1.0 - values, atol=1e-15)


def test_objective_is_finite_for_extreme_scores() -> None:
    features = np.array([[1000.0], [-1000.0]])
    targets = np.array([0.0, 1.0])

    loss, gradient_weights, gradient_bias = logistic_objective(
        features, targets, np.array([1.0]), 0.0, 0.0
    )

    # Both observations are wrong by a score of 1000, so the loss is about 1000.
    assert loss == pytest.approx(1000.0)
    assert np.isfinite(gradient_weights).all()
    assert np.isfinite(gradient_bias)


def test_hand_computed_objective_at_zero_parameters() -> None:
    # Every probability is 0.5 at zero parameters, so the loss is log(2).
    features = np.array([[1.0], [2.0]])
    targets = np.array([0.0, 1.0])

    loss, gradient_weights, gradient_bias = logistic_objective(
        features, targets, np.zeros(1), 0.0, 0.0
    )

    assert loss == pytest.approx(np.log(2.0))
    # Gradient: mean((0.5 - y) * x) = (0.5 * 1 - 0.5 * 2) / 2 = -0.25.
    np.testing.assert_allclose(gradient_weights, [-0.25])
    assert gradient_bias == pytest.approx(0.0)


def test_gradient_matches_finite_differences() -> None:
    features, labels = _binary_problem()
    targets = labels.astype(float)
    weights = np.array([0.3, -0.2, 0.1])
    bias, alpha, step = 0.05, 0.2, 1e-6

    _, gradient_weights, gradient_bias = logistic_objective(
        features, targets, weights, bias, alpha
    )

    def loss_at(w: np.ndarray, b: float) -> float:
        return logistic_objective(features, targets, w, b, alpha)[0]

    for index in range(weights.size):
        shift = np.zeros_like(weights)
        shift[index] = step
        numeric = (loss_at(weights + shift, bias) - loss_at(weights - shift, bias)) / (
            2 * step
        )
        assert gradient_weights[index] == pytest.approx(numeric, abs=1e-7)
    numeric_bias = (loss_at(weights, bias + step) - loss_at(weights, bias - step)) / (
        2 * step
    )
    assert gradient_bias == pytest.approx(numeric_bias, abs=1e-7)


def test_binary_fit_agrees_with_trusted_classifier() -> None:
    features, labels = _binary_problem()
    alpha = 0.05

    model = LogisticRegressionClassifier(l2_penalty=alpha, tolerance=1e-9).fit(
        features, labels
    )
    # scikit-learn minimizes C * sum(loss) + ||w||^2 / 2, so C = 1 / (n * alpha).
    trusted = LogisticRegression(C=1.0 / (len(labels) * alpha), tol=1e-10).fit(
        features, labels
    )

    assert model.converged_
    np.testing.assert_allclose(model.coef_, trusted.coef_, atol=1e-5)
    np.testing.assert_allclose(model.intercept_, trusted.intercept_, atol=1e-5)
    np.testing.assert_allclose(
        model.predict_proba(features), trusted.predict_proba(features), atol=1e-5
    )


def test_three_classes_agree_with_trusted_one_vs_rest() -> None:
    features, labels = _three_class_problem()
    alpha = 0.05

    model = LogisticRegressionClassifier(l2_penalty=alpha, tolerance=1e-9).fit(
        features, labels
    )
    trusted = OneVsRestClassifier(
        LogisticRegression(C=1.0 / (len(labels) * alpha), tol=1e-10)
    ).fit(features, labels)

    assert model.coef_.shape == (3, 2)
    np.testing.assert_allclose(
        model.predict_proba(features), trusted.predict_proba(features), atol=1e-5
    )
    np.testing.assert_array_equal(model.predict(features), trusted.predict(features))


def test_probabilities_follow_class_order_and_sum_to_one() -> None:
    features, labels = _binary_problem()
    names = np.where(labels == 1, "yes", "no")

    model = LogisticRegressionClassifier().fit(features, names)
    probabilities = model.predict_proba(features)

    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(model.predict(features)) <= {"no", "yes"}
    assert np.mean(model.predict(features) == names) > 0.75


def test_threshold_changes_decisions_but_not_probabilities() -> None:
    features, labels = _binary_problem()
    default = LogisticRegressionClassifier().fit(features, labels)
    cautious = LogisticRegressionClassifier(threshold=0.9).fit(features, labels)

    np.testing.assert_allclose(
        default.predict_proba(features), cautious.predict_proba(features)
    )
    assert cautious.predict(features).sum() < default.predict(features).sum()


def test_separable_data_stays_finite_and_reports_no_convergence() -> None:
    features = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    labels = np.array([0, 0, 1, 1])

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        model = LogisticRegressionClassifier(max_iterations=2_000).fit(features, labels)
        probabilities = model.predict_proba([[-1000.0], [1000.0]])

    assert not model.converged_
    np.testing.assert_array_equal(model.predict(features), labels)
    np.testing.assert_allclose(probabilities, [[1.0, 0.0], [0.0, 1.0]], atol=1e-12)


def test_loss_decreases_and_fit_is_repeatable() -> None:
    features, labels = _binary_problem()

    first = LogisticRegressionClassifier().fit(features, labels)
    second = LogisticRegressionClassifier().fit(features, labels)

    assert first.loss_history_[0][0] == pytest.approx(np.log(2.0))
    assert np.all(np.diff(first.loss_history_[0]) <= 1e-12)
    np.testing.assert_array_equal(first.coef_, second.coef_)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"learning_rate": 0.0}, "learning_rate must be greater than 0.0"),
        ({"max_iterations": 0}, "max_iterations must be at least 1"),
        ({"tolerance": -1.0}, "tolerance must be at least 0.0"),
        ({"l2_penalty": -0.1}, "l2_penalty must be at least 0.0"),
        ({"threshold": 0.0}, "threshold must be greater than 0.0"),
        ({"threshold": 1.0}, "threshold must be less than 1.0"),
    ],
)
def test_rejects_invalid_hyperparameters(
    parameters: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        LogisticRegressionClassifier(**parameters)


def test_rejects_bad_labels_and_use_before_fit() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        LogisticRegressionClassifier().predict([[1.0]])
    with pytest.raises(ValueError, match="at least 2 classes"):
        LogisticRegressionClassifier().fit([[0.0], [1.0]], [1, 1])
    with pytest.raises(ValueError, match="missing"):
        LogisticRegressionClassifier().fit([[0.0], [1.0]], [1.0, np.nan])

    model = LogisticRegressionClassifier().fit([[0.0, 1.0], [1.0, 0.0]], [0, 1])
    with pytest.raises(ValueError, match="must have 2 feature column"):
        model.predict([[1.0]])


def test_works_with_sklearn_pipelines_and_cloning() -> None:
    features, labels = _three_class_problem()
    model = LogisticRegressionClassifier(l2_penalty=0.01)

    pipeline = make_pipeline(StandardScaler(), model).fit(features, labels)

    assert clone(model).get_params() == model.get_params()
    assert pipeline.score(features, labels) > 0.85


def test_registry_creates_this_estimator() -> None:
    model = create_student_algorithm("logistic_regression", l2_penalty=0.1)

    assert isinstance(model, LogisticRegressionClassifier)
    assert model.l2_penalty == 0.1
