"""Tests for the student AdaBoost (SAMME) implementation."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.ensemble import AdaBoostClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.boosting import (
    AdaBoostStumpClassifier,
    WeightedStump,
    samme_vote_weight,
)

# ----------------------------------------------------------------- stumps


def test_stump_finds_the_obvious_midpoint_split() -> None:
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    stump = WeightedStump().fit(
        features, np.array([0, 0, 1, 1]), np.full(4, 0.25), n_classes=2
    )
    assert stump.feature_ == 0
    assert stump.threshold_ == pytest.approx(1.5)
    assert (stump.left_class_, stump.right_class_) == (0, 1)
    assert stump.predict_indices(np.array([[1.4], [1.6]])).tolist() == [0, 1]


def test_stump_picks_the_informative_feature() -> None:
    # Column 0 is noise; column 1 separates the classes perfectly.
    features = np.array([[5.0, 0.0], [1.0, 1.0], [4.0, 10.0], [2.0, 11.0]])
    stump = WeightedStump().fit(
        features, np.array([0, 0, 1, 1]), np.full(4, 0.25), n_classes=2
    )
    assert stump.feature_ == 1
    assert stump.threshold_ == pytest.approx(5.5)


def test_stump_on_constant_feature_is_a_majority_leaf() -> None:
    features = np.ones((5, 1))
    stump = WeightedStump().fit(
        features, np.array([1, 1, 1, 0, 0]), np.full(5, 0.2), n_classes=2
    )
    assert stump.feature_ is None
    assert stump.predict_indices(np.array([[0.0], [9.0]])).tolist() == [1, 1]


def test_stump_follows_the_weights() -> None:
    # Uniform weights favour the split at 0.5; heavy weight on point 2 moves it.
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    labels = np.array([0, 1, 0, 1])
    uniform = WeightedStump().fit(features, labels, np.full(4, 0.25), 2)
    reweighted = WeightedStump().fit(features, labels, np.array([1, 1, 3, 1]) / 6, 2)
    assert uniform.threshold_ == pytest.approx(0.5)
    assert reweighted.threshold_ == pytest.approx(2.5)


def test_stump_breaks_exact_class_ties_toward_the_lowest_class() -> None:
    # Best split is at 1.5. The right side holds one point of class 1 and one
    # of class 2, with equal weight, so it must predict the lower index, 1.
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    stump = WeightedStump().fit(features, np.array([0, 0, 2, 1]), np.full(4, 0.25), 3)
    assert stump.threshold_ == pytest.approx(1.5)
    assert (stump.left_class_, stump.right_class_) == (0, 1)


# ---------------------------------------------------------- vote weights


@pytest.mark.parametrize(
    ("error", "n_classes", "learning_rate", "expected"),
    [
        (0.25, 2, 1.0, np.log(3.0)),
        (0.5, 2, 1.0, 0.0),
        (2.0 / 3.0, 3, 1.0, 0.0),
        (0.25, 3, 1.0, np.log(3.0) + np.log(2.0)),
        (0.25, 2, 0.5, 0.5 * np.log(3.0)),
    ],
)
def test_samme_vote_weight_matches_formula(
    error: float, n_classes: int, learning_rate: float, expected: float
) -> None:
    assert samme_vote_weight(error, n_classes, learning_rate) == pytest.approx(expected)


# ------------------------------------------------------ analytic examples


def test_two_rounds_worked_by_hand() -> None:
    # Round 1 (uniform weights): split at 0.5 misclassifies x=2, so error 1/4
    # and alpha = log 3. Point 2's weight triples, giving weights (1,1,3,1)/6.
    # Round 2: split at 2.5 misclassifies only x=1, so error 1/6, alpha = log 5.
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    model = AdaBoostStumpClassifier(n_estimators=2).fit(features, [0, 1, 0, 1])

    np.testing.assert_allclose(model.estimator_errors_, [1 / 4, 1 / 6])
    np.testing.assert_allclose(model.estimator_weights_, [np.log(3), np.log(5)])
    assert [stump.threshold_ for stump in model.estimators_] == [0.5, 2.5]
    # x=1: stump 1 says 1 (vote log 3), stump 2 says 0 (vote log 5) -> 0.
    assert model.predict(features).tolist() == [0, 0, 0, 1]


def test_perfect_first_stump_stops_boosting() -> None:
    model = AdaBoostStumpClassifier(n_estimators=50).fit(
        [[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1]
    )
    assert len(model.estimators_) == 1
    assert model.estimator_weights_.tolist() == [1.0]
    assert model.estimator_errors_.tolist() == [0.0]


def test_useless_first_stump_raises() -> None:
    with pytest.raises(ValueError, match="no better than random"):
        AdaBoostStumpClassifier().fit(np.ones((4, 1)), [0, 0, 1, 1])


def test_boosting_beats_one_stump_on_a_diagonal_boundary() -> None:
    # One stump can only cut along an axis; many stumps approximate a diagonal.
    rng = np.random.default_rng(0)
    features = rng.uniform(-1, 1, size=(400, 2))
    labels = (features.sum(axis=1) > 0).astype(int)
    one = AdaBoostStumpClassifier(n_estimators=1).fit(features, labels)
    many = AdaBoostStumpClassifier(n_estimators=200).fit(features, labels)
    assert one.score(features, labels) < 0.85
    assert many.score(features, labels) > 0.95


def test_every_kept_stump_beats_random_guessing() -> None:
    features, labels = make_classification(
        n_samples=300, n_classes=3, n_informative=4, random_state=1
    )
    model = AdaBoostStumpClassifier(n_estimators=40).fit(features, labels)
    assert (model.estimator_errors_ < 1 - 1 / 3).all()
    assert (model.estimator_weights_ > 0).all()


def test_learning_rate_scales_the_first_vote() -> None:
    features, labels = make_classification(n_samples=200, random_state=2)
    full = AdaBoostStumpClassifier(n_estimators=3, learning_rate=1.0)
    half = AdaBoostStumpClassifier(n_estimators=3, learning_rate=0.5)
    full.fit(features, labels)
    half.fit(features, labels)
    assert half.estimator_weights_[0] == pytest.approx(0.5 * full.estimator_weights_[0])


# ------------------------------------------- trusted-library comparison


def _trusted(n_estimators: int, learning_rate: float = 1.0) -> AdaBoostClassifier:
    # scikit-learn's default weak learner is a depth-1 decision tree.
    return AdaBoostClassifier(
        n_estimators=n_estimators, learning_rate=learning_rate, random_state=0
    )


@pytest.mark.parametrize(
    ("n_classes", "learning_rate"), [(2, 1.0), (2, 0.5), (3, 1.0), (4, 0.8)]
)
def test_matches_scikit_learn_on_synthetic_data(
    n_classes: int, learning_rate: float
) -> None:
    features, labels = make_classification(
        n_samples=300,
        n_features=6,
        n_informative=4,
        n_classes=n_classes,
        random_state=n_classes,
    )
    ours = AdaBoostStumpClassifier(n_estimators=30, learning_rate=learning_rate)
    trusted = _trusted(30, learning_rate)
    ours.fit(features, labels)
    trusted.fit(features, labels)

    fitted = len(ours.estimators_)
    assert fitted == len(trusted.estimators_)
    np.testing.assert_allclose(
        ours.estimator_weights_, trusted.estimator_weights_[:fitted], rtol=1e-6
    )
    np.testing.assert_allclose(
        ours.estimator_errors_, trusted.estimator_errors_[:fitted], rtol=1e-6
    )
    np.testing.assert_array_equal(ours.predict(features), trusted.predict(features))
    np.testing.assert_allclose(
        ours.predict_proba(features), trusted.predict_proba(features), atol=1e-6
    )
    np.testing.assert_allclose(
        ours.decision_function(features),
        trusted.decision_function(features),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        ours.feature_importances_, trusted.feature_importances_, atol=1e-6
    )


def test_matches_scikit_learn_on_breast_cancer_data() -> None:
    bunch = load_breast_cancer()
    ours = AdaBoostStumpClassifier(n_estimators=50).fit(bunch.data, bunch.target)
    trusted = _trusted(50).fit(bunch.data, bunch.target)
    np.testing.assert_array_equal(ours.predict(bunch.data), trusted.predict(bunch.data))
    np.testing.assert_allclose(
        ours.estimator_weights_, trusted.estimator_weights_, rtol=1e-6
    )


# ------------------------------------------- shapes, labels, determinism


def test_output_shapes_and_probability_rules() -> None:
    features, labels = make_classification(
        n_samples=150, n_classes=3, n_informative=3, random_state=3
    )
    model = AdaBoostStumpClassifier(n_estimators=20).fit(features, labels)
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (150, 3)
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert model.decision_function(features).shape == (150, 3)
    np.testing.assert_array_equal(
        model.predict(features), model.classes_[probabilities.argmax(axis=1)]
    )
    assert model.feature_importances_.shape == (features.shape[1],)
    assert model.feature_importances_.sum() == pytest.approx(1.0)


def test_binary_decision_function_is_one_dimensional() -> None:
    features, labels = make_classification(n_samples=100, random_state=4)
    model = AdaBoostStumpClassifier(n_estimators=10).fit(features, labels)
    scores = model.decision_function(features)
    assert scores.shape == (100,)
    np.testing.assert_array_equal(model.predict(features), (scores > 0).astype(int))


def test_text_labels_are_returned_unchanged() -> None:
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    model = AdaBoostStumpClassifier().fit(features, ["benign"] * 2 + ["malignant"] * 2)
    assert model.predict([[0.5], [2.5]]).tolist() == ["benign", "malignant"]


def test_staged_predict_ends_at_predict() -> None:
    features, labels = make_classification(n_samples=120, random_state=5)
    model = AdaBoostStumpClassifier(n_estimators=15).fit(features, labels)
    stages = list(model.staged_predict(features))
    assert len(stages) == len(model.estimators_)
    np.testing.assert_array_equal(stages[-1], model.predict(features))


def test_fitting_twice_gives_identical_models() -> None:
    features, labels = make_classification(n_samples=200, random_state=6)
    first = AdaBoostStumpClassifier(n_estimators=25).fit(features, labels)
    second = AdaBoostStumpClassifier(n_estimators=25).fit(features, labels)
    np.testing.assert_array_equal(first.estimator_weights_, second.estimator_weights_)
    np.testing.assert_array_equal(
        first.predict_proba(features), second.predict_proba(features)
    )


def test_fit_does_not_modify_inputs() -> None:
    features, labels = make_classification(n_samples=80, random_state=7)
    features_before, labels_before = features.copy(), labels.copy()
    AdaBoostStumpClassifier(n_estimators=5).fit(features, labels)
    np.testing.assert_array_equal(features, features_before)
    np.testing.assert_array_equal(labels, labels_before)


# ------------------------------------------------- invalid input, unfitted


@pytest.mark.parametrize("n_estimators", [0, -1, 2.5, "10", True])
def test_invalid_n_estimators_is_rejected(n_estimators: object) -> None:
    with pytest.raises(ValueError, match="n_estimators"):
        AdaBoostStumpClassifier(n_estimators=n_estimators)


@pytest.mark.parametrize("learning_rate", [0.0, -0.5, float("nan"), "1", True])
def test_invalid_learning_rate_is_rejected(learning_rate: object) -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        AdaBoostStumpClassifier(learning_rate=learning_rate)


def test_bad_parameters_set_after_construction_are_caught_by_fit() -> None:
    model = AdaBoostStumpClassifier().set_params(n_estimators=0)
    with pytest.raises(ValueError, match="n_estimators"):
        model.fit([[0.0], [1.0]], [0, 1])


@pytest.mark.parametrize(
    ("features", "labels"),
    [
        (np.array([1.0, 2.0, 3.0]), [0, 1, 0]),
        (np.array([[1.0], [np.nan]]), [0, 1]),
        (np.array([[1.0], [2.0]]), [0, 1, 1]),
        (np.array([[1.0], [2.0]]), [1, 1]),
    ],
    ids=["one-dimensional", "nan", "length-mismatch", "one-class"],
)
def test_invalid_training_data_is_rejected(features: object, labels: object) -> None:
    with pytest.raises(ValueError):
        AdaBoostStumpClassifier().fit(features, labels)


@pytest.mark.parametrize(
    "method", ["predict", "predict_proba", "decision_function", "staged_predict"]
)
def test_use_before_fit_raises_runtime_error(method: str) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        result = getattr(AdaBoostStumpClassifier(), method)([[0.0]])
        list(result)  # staged_predict is lazy; consume it


def test_predict_rejects_wrong_number_of_features() -> None:
    model = AdaBoostStumpClassifier().fit([[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1])
    with pytest.raises(ValueError, match="feature column"):
        model.predict(np.zeros((2, 3)))


# ------------------------------------------- scikit-learn compatibility


def test_works_with_clone_get_params_and_pipelines() -> None:
    model = AdaBoostStumpClassifier(n_estimators=12, learning_rate=0.3)
    assert model.get_params() == {"n_estimators": 12, "learning_rate": 0.3}
    assert not hasattr(clone(model), "estimators_")

    features, labels = make_classification(n_samples=120, random_state=8)
    pipeline = make_pipeline(StandardScaler(), model).fit(features, labels)
    assert pipeline.score(features, labels) > 0.8


def test_registered_as_adaboost() -> None:
    model = create_student_algorithm("adaboost", n_estimators=5)
    assert isinstance(model, AdaBoostStumpClassifier)
