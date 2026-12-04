"""Contract tests for the shared student-estimator validation helpers."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
import pytest
from numpy.typing import ArrayLike, NDArray
from sklearn.utils.validation import check_array

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_class_labels,
    validate_features,
    validate_float,
    validate_int,
    validate_random_state,
    validate_regression_targets,
)


class _CenteringRegressor:
    """Small estimator showing how the helpers combine in fit and predict."""

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        array = validate_features(features)
        target_array = validate_regression_targets(targets, array.shape[0])
        self.mean_ = float(target_array.mean())
        self.n_features_in_ = array.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "mean_", "n_features_in_")
        array = validate_features(features, n_features=self.n_features_in_)
        return np.full(array.shape[0], self.mean_)


def test_validate_features_returns_floats_for_lists_and_dataframes() -> None:
    expected = np.array([[1.0, 2.0], [3.0, 4.0]])

    from_list = validate_features([[1, 2], [3, 4]])
    from_frame = validate_features(pd.DataFrame(expected, columns=["a", "b"]))

    np.testing.assert_array_equal(from_list, expected)
    np.testing.assert_array_equal(from_frame, expected)
    assert from_list.dtype == np.float64


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([1.0, 2.0], "two-dimensional"),
        ([[[1.0]]], "two-dimensional"),
        ([], "two-dimensional"),
        (np.empty((0, 3)), "at least 1 observation"),
        (np.empty((3, 0)), "at least one feature"),
        ([[1.0, np.nan]], "finite"),
        ([[1.0, np.inf]], "finite"),
        ([[1.0, None]], "finite"),
        ([["1.0", "2.0"]], "numeric"),
        (np.array([["a", 1.0]], dtype=object), "numeric"),
        ([[1.0, 2.0], [3.0]], "rectangular"),
        ([[1 + 2j]], "numeric"),
        ([[10**400]], "converted"),
    ],
)
def test_validate_features_names_the_violated_contract(
    features: ArrayLike, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_features(features)


def test_validate_features_enforces_fitted_column_count_and_minimum_rows() -> None:
    with pytest.raises(ValueError, match="must have 3 feature column"):
        validate_features([[1.0, 2.0]], n_features=3)
    with pytest.raises(ValueError, match="at least 2 observation"):
        validate_features([[1.0, 2.0]], min_samples=2)


def test_error_messages_use_the_supplied_argument_name() -> None:
    with pytest.raises(ValueError, match="^query_points must"):
        validate_features([1.0], name="query_points")


@pytest.mark.parametrize(
    "features",
    [
        [[1.0, 2.0], [3.0, 4.0]],
        [1.0, 2.0],
        np.empty((0, 2)),
        [[1.0, np.nan]],
        [[1.0, np.inf]],
    ],
)
def test_validate_features_agrees_with_trusted_library(features: ArrayLike) -> None:
    def accepted(check) -> bool:
        try:
            check(features)
        except ValueError:
            return False
        return True

    assert accepted(validate_features) == accepted(check_array)


def test_validate_regression_targets_accepts_aligned_finite_values() -> None:
    result = validate_regression_targets([1, 2, 3], 3)

    np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])
    assert result.dtype == np.float64


@pytest.mark.parametrize(
    ("targets", "message"),
    [
        ([[1.0], [2.0]], "one-dimensional"),
        ([1.0], "expected 2, got 1"),
        ([1.0, np.nan], "finite"),
        (["1.0", "2.0"], "numeric"),
    ],
)
def test_validate_regression_targets_names_the_violated_contract(
    targets: ArrayLike, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_regression_targets(targets, 2)


@pytest.mark.parametrize(
    "labels",
    [
        [0, 1, 0],
        [True, False, True],
        ["cat", "dog", "cat"],
        pd.Series(["cat", "dog", "cat"], dtype=object),
    ],
)
def test_validate_class_labels_accepts_discrete_label_types(labels: ArrayLike) -> None:
    result = validate_class_labels(labels, 3)

    assert result.shape == (3,)
    assert np.unique(result).size == 2


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ([[0], [1]], "one-dimensional"),
        ([0], "expected 2, got 1"),
        ([0.0, np.nan], "missing"),
        (np.array(["cat", None], dtype=object), "missing"),
        ([0.0, np.inf], "finite"),
        (np.array(["cat", 1], dtype=object), "comparable"),
        ([1, 1], "at least 2 classes"),
    ],
)
def test_validate_class_labels_names_the_violated_contract(
    labels: ArrayLike, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_class_labels(labels, 2)


def test_validate_class_labels_can_allow_a_single_class() -> None:
    np.testing.assert_array_equal(
        validate_class_labels([1, 1], 2, min_classes=1), [1, 1]
    )


def test_check_is_fitted_requires_every_named_attribute() -> None:
    model = _CenteringRegressor()
    with pytest.raises(RuntimeError, match="fit must be called"):
        check_is_fitted(model, "mean_")

    model.mean_ = 1.0
    check_is_fitted(model, "mean_")
    with pytest.raises(RuntimeError, match="_CenteringRegressor"):
        check_is_fitted(model, "mean_", "n_features_in_")


def test_check_is_fitted_requires_attribute_names() -> None:
    with pytest.raises(ValueError, match="attribute name"):
        check_is_fitted(_CenteringRegressor())


def test_validate_int_accepts_python_and_numpy_integers() -> None:
    assert validate_int(3, "k", minimum=1, maximum=3) == 3
    result = validate_int(np.int64(3), "k")
    assert result == 3
    assert type(result) is int


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (True, "must be an integer"),
        (np.True_, "must be an integer"),
        (2.0, "must be an integer"),
        ("2", "must be an integer"),
        (0, "at least 1"),
        (6, "at most 5"),
    ],
)
def test_validate_int_rejects_bad_values(value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_int(value, "k", minimum=1, maximum=5)


def test_validate_float_accepts_numbers_on_inclusive_bounds() -> None:
    assert validate_float(0, "rate", minimum=0.0, maximum=1.0) == 0.0
    assert validate_float(1.0, "rate", minimum=0.0, maximum=1.0) == 1.0
    assert type(validate_float(np.float32(0.5), "rate")) is float


@pytest.mark.parametrize(
    ("value", "bounds", "message"),
    [
        (True, {}, "must be a number"),
        ("0.1", {}, "must be a number"),
        (np.nan, {}, "finite"),
        (np.inf, {}, "finite"),
        (-0.1, {"minimum": 0.0}, "at least 0.0"),
        (1.1, {"maximum": 1.0}, "at most 1.0"),
        (0.0, {"minimum": 0.0, "exclusive_minimum": True}, "greater than 0.0"),
        (1.0, {"maximum": 1.0, "exclusive_maximum": True}, "less than 1.0"),
    ],
)
def test_validate_float_rejects_bad_values(
    value: object, bounds: dict[str, float | bool], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_float(value, "rate", **bounds)


def test_validate_random_state_repeats_results_for_the_same_seed() -> None:
    first = validate_random_state(438).random(5)
    second = validate_random_state(438).random(5)

    np.testing.assert_array_equal(first, second)


def test_validate_random_state_shares_an_existing_generator() -> None:
    generator = np.random.default_rng(438)

    assert validate_random_state(generator) is generator


def test_validate_random_state_leaves_numpy_global_state_unchanged() -> None:
    before = np.random.get_state()[1].copy()

    validate_random_state(438).random(5)
    validate_random_state(None).random(5)

    np.testing.assert_array_equal(np.random.get_state()[1], before)


@pytest.mark.parametrize(
    ("value", "message"),
    [(-1, "at least 0"), (1.5, "must be an integer"), ("seed", "must be an integer")],
)
def test_validate_random_state_rejects_bad_seeds(value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_random_state(value)


def test_helpers_combine_into_a_working_estimator() -> None:
    model = _CenteringRegressor()
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict([[1.0]])

    model.fit([[0.0, 1.0], [2.0, 3.0]], [2.0, 4.0])

    np.testing.assert_allclose(model.predict([[9.0, 9.0]]), [3.0])
    with pytest.raises(ValueError, match="must have 2 feature column"):
        model.predict([[1.0]])
