"""Student-owned multilayer perceptrons trained by mini-batch gradient descent.

Model
-----
Each layer computes an affine transformation::

    Z_l = A_(l-1) @ W_l + b_l

Hidden layers apply ReLU or tanh. Classification uses a softmax output,
while regression uses a linear output with one target per observation.

Objective
---------
Classification minimizes mean cross-entropy. Regression minimizes half
the mean squared error. Both support L2 regularization::

    L = data_loss + (alpha / 2) * sum(||W_l||_F^2)

Biases are not penalized. Classification loss is calculated using shifted
logits to avoid taking the logarithm of underflowed probabilities.

Optimization
------------
Weights are initialized randomly using He initialization for ReLU hidden
layers and Xavier initialization for tanh and output layers.

Backpropagation calculates analytical gradients using the chain rule.
Mini-batch gradient descent updates parameters::

    W_l = W_l - learning_rate * gradient_W_l
    b_l = b_l - learning_rate * gradient_b_l

Training stops when the full-data gradient norm is at most tolerance
or the maximum number of training epochs is reached.

Limitations
-----------
The objective is nonconvex, so training does not guarantee a global
optimum. Results depend on initialization, feature scaling, architecture,
and learning rate. Scale features before fitting when units differ.

There is no dropout, momentum, adaptive optimizer, sample weighting,
missing-value support, or multi-output regression.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_class_labels,
    validate_features,
    validate_float,
    validate_int,
    validate_random_state,
    validate_regression_targets,
)

FloatArray = NDArray[np.float64]


def relu(values: ArrayLike) -> FloatArray:
    """Return the elementwise rectified linear activation."""

    return np.maximum(np.asarray(values, dtype=float), 0.0)


def relu_derivative(values: ArrayLike) -> FloatArray:
    """Return the ReLU derivative, choosing zero at the origin."""

    return (np.asarray(values, dtype=float) > 0.0).astype(float)


def tanh_derivative(values: ArrayLike) -> FloatArray:
    """Return the elementwise derivative of tanh."""

    return 1.0 - np.tanh(np.asarray(values, dtype=float)) ** 2


def softmax(scores: ArrayLike) -> FloatArray:
    """Return row-wise softmax probabilities using shifted logits."""

    array = np.asarray(scores, dtype=float)
    shifted = array - array.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _activate(values: FloatArray, activation: str) -> FloatArray:
    """Apply the selected hidden-layer activation."""

    if activation == "relu":
        return relu(values)
    if activation == "tanh":
        return np.tanh(values)
    raise ValueError(f"Unsupported activation: {activation!r}")


def _activation_derivative(
    values: FloatArray,
    activation: str,
) -> FloatArray:
    """Return the selected activation derivative."""

    if activation == "relu":
        return relu_derivative(values)
    if activation == "tanh":
        return tanh_derivative(values)
    raise ValueError(f"Unsupported activation: {activation!r}")


def _initialize_parameters(
    layer_sizes: tuple[int, ...],
    activation: str,
    rng: np.random.Generator,
) -> tuple[list[FloatArray], list[FloatArray]]:
    """Initialize independent weight matrices and zero bias vectors."""

    weights: list[FloatArray] = []
    biases: list[FloatArray] = []

    for index, (fan_in, fan_out) in enumerate(
        zip(layer_sizes[:-1], layer_sizes[1:], strict=True)
    ):
        is_output = index == len(layer_sizes) - 2

        if activation == "relu" and not is_output:
            scale = np.sqrt(2.0 / fan_in)
        else:
            scale = np.sqrt(2.0 / (fan_in + fan_out))

        weights.append(
            rng.normal(
                loc=0.0,
                scale=scale,
                size=(fan_in, fan_out),
            )
        )
        biases.append(np.zeros(fan_out, dtype=float))

    return weights, biases


def _forward(
    features: FloatArray,
    weights: list[FloatArray],
    biases: list[FloatArray],
    activation: str,
) -> tuple[list[FloatArray], list[FloatArray]]:
    """Return layer activations and pre-activation values.

    The first activation is the input matrix. The final activation
    contains raw output scores rather than transformed probabilities.
    """

    activations = [features]
    preactivations: list[FloatArray] = []

    for index, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
        scores = activations[-1] @ weight + bias
        preactivations.append(scores)

        if index == len(weights) - 1:
            activations.append(scores)
        else:
            activations.append(_activate(scores, activation))

    return activations, preactivations


def neural_objective(
    features: FloatArray,
    targets: FloatArray,
    weights: list[FloatArray],
    biases: list[FloatArray],
    activation: str,
    l2_penalty: float,
    *,
    classification: bool,
) -> tuple[float, list[FloatArray], list[FloatArray]]:
    """Return the penalized objective and analytical gradients.

    Parameters
    ----------
    features
        Validated feature matrix of shape (n_samples, n_features).
    targets
        One-hot class targets for classification, or a numeric column
        of shape (n_samples, 1) for regression.
    weights
        Weight matrices ordered from input to output.
    biases
        Bias vectors ordered from input to output.
    activation
        Hidden-layer activation, either ``relu`` or ``tanh``.
    l2_penalty
        Nonnegative weight regularization strength.
    classification
        Whether to use softmax cross-entropy or squared error.

    Returns
    -------
    tuple
        Objective value, weight gradients, and bias gradients.
    """

    activations, preactivations = _forward(
        features,
        weights,
        biases,
        activation,
    )

    scores = activations[-1]
    n_samples = features.shape[0]

    if classification:
        shifted = scores - scores.max(axis=1, keepdims=True)
        log_normalizer = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        log_probabilities = shifted - log_normalizer

        loss = -np.sum(targets * log_probabilities) / n_samples
        probabilities = np.exp(log_probabilities)
        delta = (probabilities - targets) / n_samples

    else:
        errors = scores - targets
        loss = 0.5 * np.sum(errors**2) / n_samples
        delta = errors / n_samples

    penalty = 0.5 * l2_penalty * sum(np.sum(weight**2) for weight in weights)
    loss += penalty

    weight_gradients = [np.zeros_like(weight) for weight in weights]
    bias_gradients = [np.zeros_like(bias) for bias in biases]

    for index in range(len(weights) - 1, -1, -1):
        weight_gradients[index] = (
            activations[index].T @ delta + l2_penalty * weights[index]
        )
        bias_gradients[index] = delta.sum(axis=0)

        if index > 0:
            delta = (delta @ weights[index].T) * _activation_derivative(
                preactivations[index - 1],
                activation,
            )

    return float(loss), weight_gradients, bias_gradients


def _gradient_norm(
    weight_gradients: list[FloatArray],
    bias_gradients: list[FloatArray],
) -> float:
    """Return the joint Euclidean norm of all parameter gradients."""

    squared_norm = sum(
        np.sum(gradient**2) for gradient in weight_gradients + bias_gradients
    )
    return float(np.sqrt(squared_norm))


def _check_finite(
    loss: float,
    weight_gradients: list[FloatArray],
    bias_gradients: list[FloatArray],
) -> None:
    """Reject nonfinite objectives or gradients."""

    if not np.isfinite(loss) or not all(
        np.isfinite(gradient).all() for gradient in weight_gradients + bias_gradients
    ):
        raise RuntimeError(
            "gradient descent diverged; use a smaller learning_rate "
            "or scale the features and regression targets"
        )


class _BaseNeuralNetwork(BaseEstimator):
    """Shared parameter validation and training for neural estimators.

    Parameters
    ----------
    hidden_layer_sizes
        Tuple of positive hidden-layer widths. An empty tuple creates
        a model without hidden layers.
    activation
        Hidden-layer activation: ``relu`` or ``tanh``.
    learning_rate
        Positive gradient-descent step size.
    max_iterations
        Maximum number of complete training epochs.
    tolerance
        Nonnegative full-data gradient norm stopping threshold.
    l2_penalty
        Nonnegative L2 regularization strength.
    batch_size
        Positive number of observations per parameter update.
        Values exceeding the sample count use a full-data batch.
    random_state
        Nonnegative integer seed, NumPy Generator, or None.

    Attributes
    ----------
    coefs_ : list of numpy.ndarray
        Weight matrices ordered from input to output.
    intercepts_ : list of numpy.ndarray
        Bias vectors ordered from input to output.
    loss_history_ : numpy.ndarray
        Full-data objective before training and after each epoch.
    loss_ : float
        Final full-data penalized objective.
    gradient_norm_ : float
        Final full-data gradient norm.
    n_iter_ : int
        Number of completed training epochs.
    converged_ : bool
        Whether the gradient norm met tolerance.
    n_features_in_ : int
        Number of input features seen during fit.
    n_layers_ : int
        Total number of layers, including input and output.
    n_outputs_ : int
        Number of output neurons.
    activation_ : str
        Hidden-layer activation used during fitting.
    """

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (24, 12),
        activation: str = "relu",
        learning_rate: float = 0.01,
        max_iterations: int = 3_000,
        tolerance: float = 1e-6,
        l2_penalty: float = 0.0001,
        batch_size: int = 32,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.l2_penalty = l2_penalty
        self.batch_size = batch_size
        self.random_state = random_state

        self._checked_parameters()

    def _checked_parameters(
        self,
    ) -> tuple[tuple[int, ...], str, float, int, float, float, int]:
        """Validate parameters, including changes made by set_params."""

        if not isinstance(self.hidden_layer_sizes, tuple):
            raise ValueError("hidden_layer_sizes must be a tuple")

        hidden_sizes = tuple(
            validate_int(
                size,
                f"hidden_layer_sizes[{index}]",
                minimum=1,
            )
            for index, size in enumerate(self.hidden_layer_sizes)
        )

        if not isinstance(self.activation, str) or self.activation not in (
            "relu",
            "tanh",
        ):
            raise ValueError("activation must be 'relu' or 'tanh'")

        validate_random_state(self.random_state)

        return (
            hidden_sizes,
            self.activation,
            validate_float(
                self.learning_rate,
                "learning_rate",
                minimum=0.0,
                exclusive_minimum=True,
            ),
            validate_int(
                self.max_iterations,
                "max_iterations",
                minimum=1,
            ),
            validate_float(
                self.tolerance,
                "tolerance",
                minimum=0.0,
            ),
            validate_float(
                self.l2_penalty,
                "l2_penalty",
                minimum=0.0,
            ),
            validate_int(
                self.batch_size,
                "batch_size",
                minimum=1,
            ),
        )

    def _fit_network(
        self,
        features: FloatArray,
        targets: FloatArray,
        *,
        classification: bool,
    ) -> None:
        """Train the shared network using shuffled mini-batches."""

        (
            hidden_sizes,
            activation,
            learning_rate,
            max_iterations,
            tolerance,
            l2_penalty,
            batch_size,
        ) = self._checked_parameters()

        rng = validate_random_state(self.random_state)
        n_samples, n_features = features.shape
        n_outputs = targets.shape[1]

        layer_sizes = (
            n_features,
            *hidden_sizes,
            n_outputs,
        )

        weights, biases = _initialize_parameters(
            layer_sizes,
            activation,
            rng,
        )

        batch_size = min(batch_size, n_samples)

        loss, weight_gradients, bias_gradients = neural_objective(
            features,
            targets,
            weights,
            biases,
            activation,
            l2_penalty,
            classification=classification,
        )

        _check_finite(loss, weight_gradients, bias_gradients)

        losses = [loss]
        gradient_norm = _gradient_norm(
            weight_gradients,
            bias_gradients,
        )

        n_iter = 0
        converged = gradient_norm <= tolerance

        for epoch in range(max_iterations):
            if converged:
                break

            order = rng.permutation(n_samples)

            for start in range(0, n_samples, batch_size):
                indices = order[start : start + batch_size]

                batch_loss, weight_gradients, bias_gradients = neural_objective(
                    features[indices],
                    targets[indices],
                    weights,
                    biases,
                    activation,
                    l2_penalty,
                    classification=classification,
                )

                _check_finite(
                    batch_loss,
                    weight_gradients,
                    bias_gradients,
                )

                weights = [
                    weight - learning_rate * gradient
                    for weight, gradient in zip(
                        weights,
                        weight_gradients,
                        strict=True,
                    )
                ]

                biases = [
                    bias - learning_rate * gradient
                    for bias, gradient in zip(
                        biases,
                        bias_gradients,
                        strict=True,
                    )
                ]

            loss, weight_gradients, bias_gradients = neural_objective(
                features,
                targets,
                weights,
                biases,
                activation,
                l2_penalty,
                classification=classification,
            )

            _check_finite(
                loss,
                weight_gradients,
                bias_gradients,
            )

            losses.append(loss)
            n_iter = epoch + 1

            gradient_norm = _gradient_norm(
                weight_gradients,
                bias_gradients,
            )

            converged = gradient_norm <= tolerance

        self.coefs_ = weights
        self.intercepts_ = biases
        self.loss_history_ = np.asarray(losses, dtype=float)
        self.loss_ = float(losses[-1])
        self.gradient_norm_ = gradient_norm
        self.n_iter_ = n_iter
        self.converged_ = converged
        self.n_features_in_ = n_features
        self.n_layers_ = len(layer_sizes)
        self.n_outputs_ = n_outputs
        self.activation_ = activation

    def _predict_scores(self, features: ArrayLike) -> FloatArray:
        """Validate inputs and calculate fitted output scores."""

        check_is_fitted(
            self,
            "coefs_",
            "intercepts_",
            "n_features_in_",
            "activation_",
        )

        array = validate_features(
            features,
            n_features=self.n_features_in_,
        )

        activations, _ = _forward(
            array,
            self.coefs_,
            self.intercepts_,
            self.activation_,
        )

        scores = activations[-1]

        if not np.isfinite(scores).all():
            raise RuntimeError("prediction produced nonfinite output scores")

        return scores


class NeuralNetworkClassifier(ClassifierMixin, _BaseNeuralNetwork):
    """Multilayer perceptron classifier with softmax cross-entropy.

    Supports binary and multiclass classification. Constructor parameters
    and common fitted attributes are documented in _BaseNeuralNetwork.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Sorted class labels corresponding to probability columns.
    coefs_
        Fitted weight matrices.
    intercepts_
        Fitted bias vectors.
    loss_history_
        Full-data penalized cross-entropy throughout training.
    """

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike,
    ) -> Self:
        """Fit the classifier using one-hot encoded class targets."""

        array = validate_features(features)
        labels = validate_class_labels(
            targets,
            array.shape[0],
        )

        classes, encoded = np.unique(
            labels,
            return_inverse=True,
        )

        one_hot = np.zeros(
            (array.shape[0], classes.size),
            dtype=float,
        )
        one_hot[np.arange(array.shape[0]), encoded] = 1.0

        self._fit_network(
            array,
            one_hot,
            classification=True,
        )

        self.classes_ = classes
        return self

    def decision_function(
        self,
        features: ArrayLike,
    ) -> FloatArray:
        """Return binary logit differences or multiclass raw logits."""

        check_is_fitted(self, "classes_")
        scores = self._predict_scores(features)

        if self.classes_.size == 2:
            return scores[:, 1] - scores[:, 0]

        return scores

    def predict_proba(
        self,
        features: ArrayLike,
    ) -> FloatArray:
        """Return class probabilities in classes_ order."""

        check_is_fitted(self, "classes_")
        return softmax(self._predict_scores(features))

    def predict(
        self,
        features: ArrayLike,
    ) -> NDArray[np.generic]:
        """Return the class with the largest predicted probability."""

        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]


class NeuralNetworkRegressor(RegressorMixin, _BaseNeuralNetwork):
    """Multilayer perceptron regressor with a linear output.

    Minimizes half the mean squared error plus optional L2
    regularization. Supports one continuous target per observation.

    Constructor parameters and common fitted attributes are documented
    in _BaseNeuralNetwork.

    Attributes
    ----------
    coefs_
        Fitted weight matrices.
    intercepts_
        Fitted bias vectors.
    loss_history_
        Full-data penalized squared-error objective during training.
    """

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike,
    ) -> Self:
        """Fit the network to finite numeric regression targets."""

        array = validate_features(features)
        target_array = validate_regression_targets(
            targets,
            array.shape[0],
        )

        self._fit_network(
            array,
            target_array.reshape(-1, 1),
            classification=False,
        )

        return self

    def predict(
        self,
        features: ArrayLike,
    ) -> FloatArray:
        """Return one continuous prediction per observation."""

        return self._predict_scores(features).ravel()
