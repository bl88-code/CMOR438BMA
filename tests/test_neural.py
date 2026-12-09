"""Mathematical, comparison, and failure tests for neural networks."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.neural import (
    NeuralNetworkClassifier,
    NeuralNetworkRegressor,
    _forward,
    _initialize_parameters,
    neural_objective,
    relu,
    relu_derivative,
    softmax,
    tanh_derivative,
)


def _xor_problem():
    features = np.array(
        [
            [-1.0, -1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [1.0, 1.0],
        ]
    )
    targets = np.array([0, 1, 1, 0])
    return features, targets


def _linear_problem():
    features = np.linspace(-2.0, 2.0, 100).reshape(-1, 1)
    targets = 3.0 * features.ravel() + 2.0
    return features, targets


def _multiclass_problem():
    rng = np.random.default_rng(438)

    centers = np.array(
        [
            [-3.0, -2.0],
            [3.0, -2.0],
            [0.0, 3.0],
        ]
    )

    features = np.vstack(
        [center + rng.normal(scale=0.45, size=(60, 2)) for center in centers]
    )

    targets = np.repeat(
        np.array(["a", "b", "c"]),
        60,
    )

    return features, targets


def _nonlinear_regression_problem():
    rng = np.random.default_rng(438)

    features = rng.uniform(-2.0, 2.0, size=(240, 2))

    targets = np.sin(features[:, 0]) + 0.5 * features[:, 1] ** 2

    return features, targets


# ---------------------------------------------------------
# Activation functions and numerical stability
# ---------------------------------------------------------


def test_relu_values():
    values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    np.testing.assert_array_equal(
        relu(values),
        [0.0, 0.0, 0.0, 1.0, 2.0],
    )


def test_relu_derivative_values():
    values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    np.testing.assert_array_equal(
        relu_derivative(values),
        [0.0, 0.0, 0.0, 1.0, 1.0],
    )


def test_tanh_derivative_values():
    values = np.array([-2.0, 0.0, 2.0])

    expected = 1.0 / np.cosh(values) ** 2

    np.testing.assert_allclose(
        tanh_derivative(values),
        expected,
    )


def test_softmax_known_values():
    scores = np.array([[0.0, np.log(2.0)]])

    np.testing.assert_allclose(
        softmax(scores),
        [[1.0 / 3.0, 2.0 / 3.0]],
    )


def test_softmax_extreme_logits():
    scores = np.array(
        [
            [1000.0, 1000.0],
            [1000.0, -1000.0],
            [-1000.0, 1000.0],
        ]
    )

    with np.errstate(over="raise", invalid="raise"):
        probabilities = softmax(scores)

    assert np.isfinite(probabilities).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )

    np.testing.assert_allclose(
        probabilities,
        [
            [0.5, 0.5],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )


def test_softmax_shift_invariance():
    scores = np.array(
        [
            [1.0, 2.0, 3.0],
            [-1.0, 0.0, 1.0],
        ]
    )

    shifts = np.array([[1000.0], [-1000.0]])

    np.testing.assert_allclose(
        softmax(scores),
        softmax(scores + shifts),
    )


# ---------------------------------------------------------
# Initialization and forward propagation
# ---------------------------------------------------------


@pytest.mark.parametrize("activation", ["relu", "tanh"])
def test_parameter_initialization_shapes(activation):
    weights, biases = _initialize_parameters(
        (3, 5, 4, 2),
        activation,
        np.random.default_rng(438),
    )

    assert [weight.shape for weight in weights] == [
        (3, 5),
        (5, 4),
        (4, 2),
    ]

    assert [bias.shape for bias in biases] == [
        (5,),
        (4,),
        (2,),
    ]

    assert all(np.isfinite(weight).all() for weight in weights)
    assert all(np.all(bias == 0.0) for bias in biases)


def test_initialization_reproducibility():
    first_weights, first_biases = _initialize_parameters(
        (2, 4, 3),
        "relu",
        np.random.default_rng(438),
    )

    second_weights, second_biases = _initialize_parameters(
        (2, 4, 3),
        "relu",
        np.random.default_rng(438),
    )

    for first, second in zip(
        first_weights + first_biases,
        second_weights + second_biases,
        strict=True,
    ):
        np.testing.assert_array_equal(first, second)


def test_forward_hand_computed():
    features = np.array([[1.0, 2.0]])

    weights = [
        np.array(
            [
                [1.0, -1.0],
                [2.0, 1.0],
            ]
        ),
        np.array([[2.0], [3.0]]),
    ]

    biases = [
        np.array([0.0, -2.0]),
        np.array([1.0]),
    ]

    activations, preactivations = _forward(
        features,
        weights,
        biases,
        "relu",
    )

    np.testing.assert_allclose(
        preactivations[0],
        [[5.0, -1.0]],
    )

    np.testing.assert_allclose(
        activations[1],
        [[5.0, 0.0]],
    )

    np.testing.assert_allclose(
        activations[-1],
        [[11.0]],
    )


# ---------------------------------------------------------
# Objective and analytical gradients
# ---------------------------------------------------------


def test_regression_objective_hand_computed():
    features = np.array([[1.0], [2.0]])
    targets = np.array([[3.0], [5.0]])

    weights = [np.array([[1.0]])]
    biases = [np.array([0.0])]

    loss, grad_weights, grad_biases = neural_objective(
        features,
        targets,
        weights,
        biases,
        "relu",
        0.2,
        classification=False,
    )

    # Predictions: 1 and 2.
    # Errors: -2 and -3.
    # Half MSE: 3.25.
    # L2 penalty: 0.1.
    assert loss == pytest.approx(3.35)

    np.testing.assert_allclose(
        grad_weights[0],
        [[-3.8]],
    )

    np.testing.assert_allclose(
        grad_biases[0],
        [-2.5],
    )


def test_classification_objective_hand_computed():
    features = np.array([[1.0], [2.0]])
    targets = np.eye(2)

    weights = [np.zeros((1, 2))]
    biases = [np.zeros(2)]

    loss, grad_weights, grad_biases = neural_objective(
        features,
        targets,
        weights,
        biases,
        "relu",
        0.0,
        classification=True,
    )

    assert loss == pytest.approx(np.log(2.0))

    np.testing.assert_allclose(
        grad_weights[0],
        [[0.25, -0.25]],
    )

    np.testing.assert_allclose(
        grad_biases[0],
        [0.0, 0.0],
    )


def test_cross_entropy_extreme_logits():
    features = np.array([[1.0]])
    targets = np.array([[0.0, 1.0]])

    weights = [np.array([[1000.0, -1000.0]])]
    biases = [np.zeros(2)]

    loss, grad_weights, grad_biases = neural_objective(
        features,
        targets,
        weights,
        biases,
        "relu",
        0.0,
        classification=True,
    )

    assert loss == pytest.approx(2000.0)

    assert np.isfinite(grad_weights[0]).all()
    assert np.isfinite(grad_biases[0]).all()


@pytest.mark.parametrize("activation", ["relu", "tanh"])
@pytest.mark.parametrize("classification", [True, False])
def test_finite_difference_gradients(
    activation,
    classification,
):
    rng = np.random.default_rng(438)

    features = rng.normal(size=(6, 3))

    class_targets = np.eye(3)[np.array([0, 1, 2, 0, 1, 2])]

    regression_targets = rng.normal(size=(6, 1))

    targets = class_targets if classification else regression_targets

    weights, biases = _initialize_parameters(
        (3, 4, 3, targets.shape[1]),
        activation,
        np.random.default_rng(438),
    )

    epsilon = 1e-5
    l2_penalty = 0.03

    _, grad_weights, grad_biases = neural_objective(
        features,
        targets,
        weights,
        biases,
        activation,
        l2_penalty,
        classification=classification,
    )

    def objective():
        return neural_objective(
            features,
            targets,
            weights,
            biases,
            activation,
            l2_penalty,
            classification=classification,
        )[0]

    for parameter, analytical in zip(
        weights + biases,
        grad_weights + grad_biases,
        strict=True,
    ):
        numerical = np.zeros_like(parameter)

        for index in np.ndindex(parameter.shape):
            original = parameter[index]

            parameter[index] = original + epsilon
            loss_plus = objective()

            parameter[index] = original - epsilon
            loss_minus = objective()

            parameter[index] = original

            numerical[index] = (loss_plus - loss_minus) / (2.0 * epsilon)

        np.testing.assert_allclose(
            analytical,
            numerical,
            rtol=1e-5,
            atol=1e-7,
        )


@pytest.mark.parametrize("classification", [True, False])
def test_l2_penalizes_weights_not_biases(classification):
    rng = np.random.default_rng(438)

    features = rng.normal(size=(6, 2))

    targets = (
        np.eye(2)[[0, 1, 0, 1, 0, 1]] if classification else rng.normal(size=(6, 1))
    )

    weights, biases = _initialize_parameters(
        (2, 4, targets.shape[1]),
        "tanh",
        rng,
    )

    alpha = 0.25

    unpenalized_loss, unpenalized_w, unpenalized_b = neural_objective(
        features,
        targets,
        weights,
        biases,
        "tanh",
        0.0,
        classification=classification,
    )

    penalized_loss, penalized_w, penalized_b = neural_objective(
        features,
        targets,
        weights,
        biases,
        "tanh",
        alpha,
        classification=classification,
    )

    expected_penalty = 0.5 * alpha * sum(np.sum(weight**2) for weight in weights)

    assert penalized_loss - unpenalized_loss == pytest.approx(expected_penalty)

    for weight, original, penalized in zip(
        weights,
        unpenalized_w,
        penalized_w,
        strict=True,
    ):
        np.testing.assert_allclose(
            penalized - original,
            alpha * weight,
        )

    for original, penalized in zip(
        unpenalized_b,
        penalized_b,
        strict=True,
    ):
        np.testing.assert_allclose(
            original,
            penalized,
        )


# ---------------------------------------------------------
# Training and fitted-state behavior
# ---------------------------------------------------------


def test_xor_classification():
    features, targets = _xor_problem()

    model = NeuralNetworkClassifier(
        hidden_layer_sizes=(8,),
        activation="tanh",
        learning_rate=0.1,
        max_iterations=3000,
        batch_size=4,
        l2_penalty=0.0,
        random_state=438,
    ).fit(features, targets)

    np.testing.assert_array_equal(
        model.predict(features),
        targets,
    )

    assert model.score(features, targets) == 1.0
    assert model.loss_ < 0.01
    assert model.loss_ < model.loss_history_[0]

    np.testing.assert_allclose(
        model.predict_proba(features).sum(axis=1),
        1.0,
    )


def test_analytical_linear_regression():
    features, targets = _linear_problem()

    model = NeuralNetworkRegressor(
        hidden_layer_sizes=(),
        learning_rate=0.05,
        max_iterations=2000,
        tolerance=1e-8,
        batch_size=100,
        l2_penalty=0.0,
        random_state=438,
    ).fit(features, targets)

    np.testing.assert_allclose(
        model.coefs_[0],
        [[3.0]],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        model.intercepts_[0],
        [2.0],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        model.predict(features),
        targets,
        atol=1e-6,
    )

    assert model.converged_
    assert model.gradient_norm_ <= model.tolerance
    assert model.score(features, targets) > 0.999999


def test_multiclass_labels_and_probabilities():
    features, targets = _multiclass_problem()

    model = NeuralNetworkClassifier(
        hidden_layer_sizes=(12,),
        learning_rate=0.05,
        max_iterations=300,
        random_state=438,
    ).fit(features, targets)

    probabilities = model.predict_proba(features)

    np.testing.assert_array_equal(
        model.classes_,
        ["a", "b", "c"],
    )

    assert probabilities.shape == (len(features), 3)

    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0.0)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )

    assert model.score(features, targets) > 0.95


def test_binary_decision_function():
    features, targets = _xor_problem()

    model = NeuralNetworkClassifier(
        hidden_layer_sizes=(4,),
        max_iterations=20,
        random_state=438,
    ).fit(features, targets)

    scores = model.decision_function(features)
    probabilities = model.predict_proba(features)

    assert scores.shape == (len(features),)

    expected = 1.0 / (1.0 + np.exp(-scores))

    np.testing.assert_allclose(
        probabilities[:, 1],
        expected,
    )


def test_multiclass_decision_function():
    features, targets = _multiclass_problem()

    model = NeuralNetworkClassifier(
        max_iterations=10,
        random_state=438,
    ).fit(features, targets)

    scores = model.decision_function(features)

    assert scores.shape == (len(features), 3)

    np.testing.assert_allclose(
        softmax(scores),
        model.predict_proba(features),
    )


@pytest.mark.parametrize(
    "estimator",
    [NeuralNetworkClassifier, NeuralNetworkRegressor],
)
def test_fitted_attributes(estimator):
    features, targets = _xor_problem()

    model = estimator(
        hidden_layer_sizes=(5, 3),
        max_iterations=10,
        random_state=438,
    ).fit(features, targets)

    assert model.n_features_in_ == 2
    assert model.n_layers_ == 4
    assert len(model.coefs_) == 3
    assert len(model.intercepts_) == 3

    assert model.loss_history_.shape == (model.n_iter_ + 1,)

    assert model.loss_ == model.loss_history_[-1]
    assert np.isfinite(model.gradient_norm_)
    assert np.isfinite(model.loss_history_).all()


def test_iteration_limit():
    features, targets = _linear_problem()

    model = NeuralNetworkRegressor(
        hidden_layer_sizes=(),
        max_iterations=1,
        tolerance=0.0,
        random_state=438,
    ).fit(features, targets)

    assert model.n_iter_ == 1
    assert not model.converged_
    assert len(model.loss_history_) == 2


def test_initial_convergence():
    features, targets = _linear_problem()

    model = NeuralNetworkRegressor(
        tolerance=1e10,
        random_state=438,
    ).fit(features, targets)

    assert model.converged_
    assert model.n_iter_ == 0
    assert len(model.loss_history_) == 1


def test_oversized_batch_matches_full_batch():
    features, targets = _xor_problem()

    parameters = {
        "max_iterations": 20,
        "random_state": 438,
    }

    first = NeuralNetworkClassifier(
        batch_size=len(features),
        **parameters,
    ).fit(features, targets)

    second = NeuralNetworkClassifier(
        batch_size=1000,
        **parameters,
    ).fit(features, targets)

    np.testing.assert_allclose(
        first.predict_proba(features),
        second.predict_proba(features),
    )


# ---------------------------------------------------------
# Trusted-library comparisons
# ---------------------------------------------------------


def test_classifier_against_sklearn():
    features, targets = _multiclass_problem()

    train_x, test_x, train_y, test_y = train_test_split(
        features,
        targets,
        test_size=0.25,
        random_state=438,
        stratify=targets,
    )

    student = make_pipeline(
        StandardScaler(),
        NeuralNetworkClassifier(
            hidden_layer_sizes=(12,),
            activation="tanh",
            learning_rate=0.05,
            max_iterations=500,
            batch_size=32,
            l2_penalty=0.0,
            random_state=438,
        ),
    )

    reference = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(12,),
            activation="tanh",
            solver="sgd",
            learning_rate_init=0.05,
            max_iter=500,
            batch_size=32,
            alpha=0.0,
            momentum=0.0,
            random_state=438,
        ),
    )

    student.fit(train_x, train_y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        reference.fit(train_x, train_y)

    student_score = balanced_accuracy_score(
        test_y,
        student.predict(test_x),
    )

    reference_score = balanced_accuracy_score(
        test_y,
        reference.predict(test_x),
    )

    assert student_score >= 0.95
    assert reference_score >= 0.95

    assert abs(student_score - reference_score) <= 0.05


def test_regressor_against_sklearn():
    features, targets = _nonlinear_regression_problem()

    train_x, test_x, train_y, test_y = train_test_split(
        features,
        targets,
        test_size=0.25,
        random_state=438,
    )

    student = make_pipeline(
        StandardScaler(),
        NeuralNetworkRegressor(
            hidden_layer_sizes=(24, 12),
            activation="tanh",
            learning_rate=0.03,
            max_iterations=1500,
            batch_size=32,
            l2_penalty=0.0,
            random_state=438,
        ),
    )

    reference = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(24, 12),
            activation="tanh",
            solver="sgd",
            learning_rate_init=0.03,
            max_iter=1500,
            batch_size=32,
            alpha=0.0,
            momentum=0.0,
            random_state=438,
        ),
    )

    student.fit(train_x, train_y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        reference.fit(train_x, train_y)

    student_rmse = root_mean_squared_error(
        test_y,
        student.predict(test_x),
    )

    reference_rmse = root_mean_squared_error(
        test_y,
        reference.predict(test_x),
    )

    assert student_rmse < 0.20
    assert reference_rmse < 0.20
    assert abs(student_rmse - reference_rmse) < 0.15


# ---------------------------------------------------------
# Reproducibility and estimator compatibility
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "estimator",
    [NeuralNetworkClassifier, NeuralNetworkRegressor],
)
def test_seed_reproducibility(estimator):
    features, targets = _xor_problem()

    parameters = {
        "hidden_layer_sizes": (5,),
        "max_iterations": 30,
        "batch_size": 2,
        "random_state": 438,
    }

    first = estimator(**parameters).fit(features, targets)
    second = estimator(**parameters).fit(features, targets)

    for first_weight, second_weight in zip(
        first.coefs_,
        second.coefs_,
        strict=True,
    ):
        np.testing.assert_array_equal(
            first_weight,
            second_weight,
        )

    np.testing.assert_array_equal(
        first.loss_history_,
        second.loss_history_,
    )


def test_generator_random_state():
    features, targets = _xor_problem()

    model = NeuralNetworkClassifier(
        max_iterations=10,
        random_state=np.random.default_rng(438),
    ).fit(features, targets)

    assert np.isfinite(model.loss_)


def test_random_state_does_not_change_global_rng():
    features, targets = _xor_problem()

    original_state = np.random.get_state()

    NeuralNetworkClassifier(
        max_iterations=10,
        random_state=438,
    ).fit(features, targets)

    final_state = np.random.get_state()

    assert original_state[0] == final_state[0]

    np.testing.assert_array_equal(
        original_state[1],
        final_state[1],
    )

    assert original_state[2:] == final_state[2:]


@pytest.mark.parametrize(
    "estimator",
    [NeuralNetworkClassifier, NeuralNetworkRegressor],
)
def test_estimator_clone(estimator):
    model = estimator(
        hidden_layer_sizes=(5, 3),
        activation="tanh",
        learning_rate=0.05,
        max_iterations=20,
        random_state=438,
    )

    copied = clone(model)

    assert copied is not model
    assert copied.get_params() == model.get_params()


def test_estimator_types():
    assert is_classifier(NeuralNetworkClassifier())
    assert is_regressor(NeuralNetworkRegressor())


def test_pipeline_compatibility():
    features, targets = _xor_problem()

    pipeline = make_pipeline(
        StandardScaler(),
        NeuralNetworkClassifier(
            hidden_layer_sizes=(8,),
            activation="tanh",
            learning_rate=0.1,
            max_iterations=2000,
            random_state=438,
        ),
    )

    pipeline.fit(features, targets)

    np.testing.assert_array_equal(
        pipeline.predict(features),
        targets,
    )


def test_fit_does_not_mutate_inputs():
    features, targets = _xor_problem()

    original_features = features.copy()
    original_targets = targets.copy()

    NeuralNetworkClassifier(
        max_iterations=10,
        random_state=438,
    ).fit(features, targets)

    np.testing.assert_array_equal(
        features,
        original_features,
    )

    np.testing.assert_array_equal(
        targets,
        original_targets,
    )


def test_refitting_resets_parameters():
    features, targets = _xor_problem()

    model = NeuralNetworkClassifier(
        max_iterations=20,
        random_state=438,
    )

    model.fit(features, targets)
    original = model.predict_proba(features).copy()

    model.fit(features, targets)

    np.testing.assert_array_equal(
        model.predict_proba(features),
        original,
    )


# ---------------------------------------------------------
# Invalid parameters and input validation
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "estimator",
    [NeuralNetworkClassifier, NeuralNetworkRegressor],
)
@pytest.mark.parametrize(
    "parameters",
    [
        {"hidden_layer_sizes": (0,)},
        {"hidden_layer_sizes": (-2,)},
        {"hidden_layer_sizes": (2.5,)},
        {"hidden_layer_sizes": (True,)},
        {"hidden_layer_sizes": [4, 2]},
        {"hidden_layer_sizes": None},
        {"activation": "sigmoid"},
        {"activation": None},
        {"learning_rate": 0.0},
        {"learning_rate": -0.1},
        {"learning_rate": np.nan},
        {"learning_rate": np.inf},
        {"max_iterations": 0},
        {"max_iterations": 1.5},
        {"max_iterations": True},
        {"tolerance": -1.0},
        {"tolerance": np.inf},
        {"l2_penalty": -0.1},
        {"l2_penalty": np.nan},
        {"batch_size": 0},
        {"batch_size": 2.5},
        {"batch_size": True},
        {"random_state": -1},
        {"random_state": "seed"},
    ],
)
def test_invalid_hyperparameters(estimator, parameters):
    with pytest.raises(ValueError):
        estimator(**parameters)


@pytest.mark.parametrize(
    "estimator",
    [NeuralNetworkClassifier, NeuralNetworkRegressor],
)
def test_invalid_set_params(estimator):
    features, targets = _xor_problem()

    model = estimator()
    model.set_params(learning_rate=-1.0)

    with pytest.raises(ValueError):
        model.fit(features, targets)


@pytest.mark.parametrize(
    "estimator",
    [NeuralNetworkClassifier, NeuralNetworkRegressor],
)
@pytest.mark.parametrize(
    "features",
    [
        np.array([1.0, 2.0]),
        np.empty((0, 2)),
        np.empty((2, 0)),
        np.array([[1.0, np.nan], [2.0, 3.0]]),
        np.array([[1.0, np.inf], [2.0, 3.0]]),
        np.array([["a", "b"], ["c", "d"]]),
    ],
)
def test_invalid_features(estimator, features):
    with pytest.raises(ValueError):
        estimator().fit(features, [0, 1])


def test_single_class_rejected():
    features, _ = _xor_problem()

    with pytest.raises(ValueError):
        NeuralNetworkClassifier().fit(
            features,
            [0, 0, 0, 0],
        )


@pytest.mark.parametrize(
    "targets",
    [
        [0, 1],
        [0, 1, np.nan, 0],
        [[0], [1], [1], [0]],
    ],
)
def test_invalid_classification_targets(targets):
    features, _ = _xor_problem()

    with pytest.raises(ValueError):
        NeuralNetworkClassifier().fit(
            features,
            targets,
        )


@pytest.mark.parametrize(
    "targets",
    [
        [1.0, 2.0],
        [1.0, 2.0, np.nan, 4.0],
        [1.0, 2.0, np.inf, 4.0],
        [[1.0], [2.0], [3.0], [4.0]],
        ["a", "b", "c", "d"],
    ],
)
def test_invalid_regression_targets(targets):
    features, _ = _xor_problem()

    with pytest.raises(ValueError):
        NeuralNetworkRegressor().fit(
            features,
            targets,
        )


@pytest.mark.parametrize(
    "estimator",
    [NeuralNetworkClassifier, NeuralNetworkRegressor],
)
def test_predict_before_fit(estimator):
    with pytest.raises(RuntimeError):
        estimator().predict([[1.0, 2.0]])


def test_predict_proba_before_fit():
    with pytest.raises(RuntimeError):
        NeuralNetworkClassifier().predict_proba([[1.0, 2.0]])


def test_decision_function_before_fit():
    with pytest.raises(RuntimeError):
        NeuralNetworkClassifier().decision_function([[1.0, 2.0]])


@pytest.mark.parametrize(
    "estimator",
    [NeuralNetworkClassifier, NeuralNetworkRegressor],
)
def test_prediction_feature_mismatch(estimator):
    features, targets = _xor_problem()

    model = estimator(
        max_iterations=5,
        random_state=438,
    ).fit(features, targets)

    with pytest.raises(ValueError):
        model.predict([[1.0, 2.0, 3.0]])


def test_divergent_training_rejected():
    features, targets = _linear_problem()

    model = NeuralNetworkRegressor(
        hidden_layer_sizes=(),
        learning_rate=1e200,
        max_iterations=10,
        random_state=438,
    )

    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(RuntimeError, match="diverged"),
    ):
        model.fit(features, targets)
