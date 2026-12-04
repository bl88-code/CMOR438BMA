"""Shared input, fitted-state, and hyperparameter checks for student estimators.

Every student estimator receives the same kinds of input, so the checks live
here rather than being rewritten in each algorithm. These helpers enforce only
structural contracts: shapes, finite values, alignment, and fitted state.
Assumptions that belong to one method, such as ``k`` not exceeding the number of
observations, stay in that estimator.

All failures raise ``ValueError`` except use before fitting, which raises
``RuntimeError``. This matches the template's existing estimators. Messages name
the argument and the contract it violated.
"""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


def _as_float_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert numeric input to floats without accepting numeric-looking text."""

    try:
        array = np.asarray(values)
    except ValueError as error:
        raise ValueError(f"{name} must be a rectangular numeric array") from error

    if array.dtype.kind == "O":
        is_numeric = all(item is None or isinstance(item, Real) for item in array.flat)
    else:
        is_numeric = array.dtype.kind in "biuf"
    if not is_numeric:
        raise ValueError(f"{name} must contain only numeric values")

    try:
        return np.asarray(array, dtype=float)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} could not be converted to floats") from error


def _check_length(array: NDArray[Any], n_samples: int, name: str) -> None:
    """Require a one-dimensional array with one value per observation."""

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional with shape ({n_samples},); "
            f"got shape {array.shape}"
        )
    if array.shape[0] != n_samples:
        raise ValueError(
            f"{name} must contain one value per observation: expected "
            f"{n_samples}, got {array.shape[0]}"
        )


def validate_features(
    features: ArrayLike,
    *,
    n_features: int | None = None,
    min_samples: int = 1,
    name: str = "features",
) -> NDArray[np.float64]:
    """Return a validated observation matrix.

    Parameters
    ----------
    features
        Numeric values with shape ``(n_samples, n_features)``.
    n_features
        Required column count. Pass the fitted count when predicting.
    min_samples
        Fewest rows the caller can use.
    name
        Argument name used in error messages.

    Returns
    -------
    numpy.ndarray
        A float array. It may share memory with ``features``, so estimators must
        not modify it in place.

    Raises
    ------
    ValueError
        If the input is not numeric, not two-dimensional, too small, not finite,
        or has the wrong number of columns.
    """

    array = _as_float_array(features, name)
    if array.ndim != 2:
        raise ValueError(
            f"{name} must be two-dimensional with shape (n_samples, n_features); "
            f"got shape {array.shape}"
        )
    if array.shape[0] < min_samples:
        raise ValueError(
            f"{name} must contain at least {min_samples} observation(s); "
            f"got {array.shape[0]}"
        )
    if array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature column")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    if n_features is not None and array.shape[1] != n_features:
        raise ValueError(
            f"{name} must have {n_features} feature column(s); got {array.shape[1]}"
        )
    return array


def validate_regression_targets(
    targets: ArrayLike,
    n_samples: int,
    *,
    name: str = "targets",
) -> NDArray[np.float64]:
    """Return finite numeric targets with one value per observation.

    Raises
    ------
    ValueError
        If the targets are not numeric, not one-dimensional, misaligned with the
        observations, or not finite.
    """

    array = _as_float_array(targets, name)
    _check_length(array, n_samples, name)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def validate_class_labels(
    labels: ArrayLike,
    n_samples: int,
    *,
    min_classes: int = 2,
    name: str = "labels",
) -> NDArray[Any]:
    """Return non-missing class labels with one label per observation.

    Labels may be numbers, strings, or booleans. Encoding them is left to each
    estimator because binary and multiclass methods need different forms.

    Raises
    ------
    ValueError
        If the labels are not one-dimensional, misaligned with the observations,
        missing or infinite, not mutually comparable, or have too few classes.
    """

    try:
        array = np.asarray(labels)
    except ValueError as error:
        raise ValueError(f"{name} must be a one-dimensional array") from error

    _check_length(array, n_samples, name)
    if pd.isna(array).any():
        raise ValueError(f"{name} must not contain missing values")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")

    try:
        class_count = np.unique(array).size
    except TypeError as error:
        raise ValueError(f"{name} must all be of a comparable type") from error
    if class_count < min_classes:
        raise ValueError(
            f"{name} must contain at least {min_classes} classes; got {class_count}"
        )
    return array


def check_is_fitted(estimator: object, *attributes: str) -> None:
    """Raise ``RuntimeError`` unless ``estimator`` has its fitted attributes.

    Parameters
    ----------
    estimator
        The estimator being used.
    *attributes
        Names of attributes that ``fit`` sets, such as ``"coef_"``.
    """

    if not attributes:
        raise ValueError("at least one fitted attribute name is required")
    if not all(hasattr(estimator, attribute) for attribute in attributes):
        raise RuntimeError(
            f"fit must be called before using this {type(estimator).__name__}"
        )


def validate_int(
    value: int,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Return an integer hyperparameter after checking its type and bounds.

    Booleans are rejected even though Python treats them as integers, because
    ``True`` is almost always a mistake for a count.
    """

    if isinstance(value, bool | np.bool_) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer; got {value!r}")
    number = int(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {number}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}; got {number}")
    return number


def validate_float(
    value: float,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
    exclusive_maximum: bool = False,
) -> float:
    """Return a finite float hyperparameter after checking its type and bounds.

    Set ``exclusive_minimum`` or ``exclusive_maximum`` when the bound itself is
    invalid. For example, a learning rate uses ``minimum=0.0`` with
    ``exclusive_minimum=True``.
    """

    if isinstance(value, bool | np.bool_) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number; got {value!r}")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite; got {number}")
    if minimum is not None:
        if exclusive_minimum and number <= minimum:
            raise ValueError(f"{name} must be greater than {minimum}; got {number}")
        if number < minimum:
            raise ValueError(f"{name} must be at least {minimum}; got {number}")
    if maximum is not None:
        if exclusive_maximum and number >= maximum:
            raise ValueError(f"{name} must be less than {maximum}; got {number}")
        if number > maximum:
            raise ValueError(f"{name} must be at most {maximum}; got {number}")
    return number


def validate_random_state(
    random_state: int | np.random.Generator | None,
) -> np.random.Generator:
    """Return a local random generator without touching NumPy's global state.

    Parameters
    ----------
    random_state
        A nonnegative integer seed for repeatable results, an existing generator
        to share (it advances as it is used), or ``None`` for unseeded results.
    """

    if random_state is None or isinstance(random_state, np.random.Generator):
        return np.random.default_rng(random_state)
    seed = validate_int(random_state, "random_state", minimum=0)
    return np.random.default_rng(seed)
