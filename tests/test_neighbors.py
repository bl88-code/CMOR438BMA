"""Mathematical, comparison, and failure tests for k-nearest neighbors."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier as SklearnClassifier
from sklearn.neighbors import KNeighborsRegressor as SklearnRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student import neighbors
from dsm_project.algorithms.student.neighbors import KNNClassifier, KNNRegressor

# One-dimensional training set used by the hand examples. For a query at 1.4 the
# distances are 1.4, 0.4, 0.6 and 8.6, so the neighbors from nearest to farthest
# are the points at 1.0, 2.0, 0.0 and 10.0.
HAND_FEATURES = [[0.0], [1.0], [2.0], [10.0]]


def _classification_problem(seed: int = 0, rows: int = 150):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 4))
    labels = (features[:, 0] + features[:, 1] > 0).astype(int)
    labels = labels + (features[:, 2] > 1)  # three classes: 0, 1, 2
    return features, labels


def _regression_problem(seed: int = 0, rows: int = 150):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 3))
    targets = features @ np.array([1.0, -2.0, 0.5]) + rng.normal(size=rows)
    return features, targets


# ---------------------------------------------------------------------------
# Hand-checkable examples
# ---------------------------------------------------------------------------


def test_one_dimensional_neighbors_by_hand() -> None:
    model = KNNClassifier(n_neighbors=3).fit(HAND_FEATURES, [0, 0, 1, 1])

    distances, indices = model.kneighbors([[1.4]])

    np.testing.assert_allclose(distances, [[0.4, 0.6, 1.4]])
    np.testing.assert_array_equal(indices, [[1, 2, 0]])


def test_classifier_votes_by_hand() -> None:
    model = KNNClassifier(n_neighbors=3).fit(HAND_FEATURES, [0, 0, 1, 1])

    # Neighbors of 1.4 have labels 0, 1, 0: class 0 gets 2 of 3 votes.
    np.testing.assert_allclose(model.predict_proba([[1.4]]), [[2 / 3, 1 / 3]])
    np.testing.assert_array_equal(model.predict([[1.4]]), [0])
    # Far to the right the nearest three are 10, 2 and 1: labels 1, 1, 0.
    np.testing.assert_array_equal(model.predict([[11.0]]), [1])


def test_distance_weights_by_hand() -> None:
    model = KNNClassifier(n_neighbors=3, weights="distance").fit(
        HAND_FEATURES, [0, 0, 1, 1]
    )

    # Weights are 1/0.4 = 2.5 (label 0), 1/0.6 (label 1) and 1/1.4 (label 0).
    votes = np.array([2.5 + 1 / 1.4, 1 / 0.6])
    np.testing.assert_allclose(model.predict_proba([[1.4]]), [votes / votes.sum()])


def test_regressor_uniform_and_distance_means_by_hand() -> None:
    targets = [0.0, 1.0, 4.0, 9.0]
    uniform = KNNRegressor(n_neighbors=2).fit(HAND_FEATURES, targets)
    weighted = KNNRegressor(n_neighbors=2, weights="distance").fit(
        HAND_FEATURES, targets
    )

    # Nearest two of 1.4 are at 1.0 (y=1, d=0.4) and 2.0 (y=4, d=0.6).
    assert uniform.predict([[1.4]])[0] == pytest.approx((1.0 + 4.0) / 2)
    expected = (1.0 / 0.4 + 4.0 / 0.6) / (1 / 0.4 + 1 / 0.6)
    assert weighted.predict([[1.4]])[0] == pytest.approx(expected)
    assert expected == pytest.approx(2.2)


def test_k_equal_one_reproduces_the_training_data() -> None:
    features, labels = _classification_problem()
    features_r, targets = _regression_problem()

    classifier = KNNClassifier(n_neighbors=1).fit(features, labels)
    regressor = KNNRegressor(n_neighbors=1).fit(features_r, targets)

    np.testing.assert_array_equal(classifier.predict(features), labels)
    np.testing.assert_allclose(regressor.predict(features_r), targets)


def test_k_equal_n_predicts_the_global_majority_and_mean() -> None:
    labels = [0, 0, 1, 0]
    targets = [0.0, 1.0, 4.0, 9.0]
    classifier = KNNClassifier(n_neighbors=4).fit(HAND_FEATURES, labels)
    regressor = KNNRegressor(n_neighbors=4).fit(HAND_FEATURES, targets)

    np.testing.assert_array_equal(classifier.predict([[-50.0], [50.0]]), [0, 0])
    np.testing.assert_allclose(regressor.predict([[-50.0], [50.0]]), [3.5, 3.5])


# ---------------------------------------------------------------------------
# Exact matches and ties
# ---------------------------------------------------------------------------


def test_an_exact_match_decides_alone_under_distance_weights() -> None:
    classifier = KNNClassifier(n_neighbors=3, weights="distance").fit(
        HAND_FEATURES, [0, 0, 1, 1]
    )
    regressor = KNNRegressor(n_neighbors=3, weights="distance").fit(
        HAND_FEATURES, [0.0, 1.0, 4.0, 9.0]
    )

    # The query sits exactly on the training point at 2.0, so only it counts.
    np.testing.assert_allclose(classifier.predict_proba([[2.0]]), [[0.0, 1.0]])
    assert regressor.predict([[2.0]])[0] == 4.0
    # Uniform weights treat it as one neighbor among three.
    uniform = KNNRegressor(n_neighbors=3).fit(HAND_FEATURES, [0.0, 1.0, 4.0, 9.0])
    assert uniform.predict([[2.0]])[0] == pytest.approx((4.0 + 1.0 + 0.0) / 3)


def test_two_exact_matches_share_the_weight_equally() -> None:
    model = KNNClassifier(n_neighbors=3, weights="distance").fit(
        [[0.0], [0.0], [1.0]], [0, 1, 1]
    )

    np.testing.assert_allclose(model.predict_proba([[0.0]]), [[0.5, 0.5]])
    # Exactly tied votes go to the class that sorts first.
    np.testing.assert_array_equal(model.predict([[0.0]]), [0])


def test_equally_far_neighbors_keep_training_order() -> None:
    # The query at 1.0 is exactly 1.0 from both training points.
    model = KNNClassifier(n_neighbors=1).fit([[0.0], [2.0]], [1, 0])

    _, indices = model.kneighbors([[1.0]])

    np.testing.assert_array_equal(indices, [[0]])
    np.testing.assert_array_equal(model.predict([[1.0]]), [1])


def test_a_tie_for_the_last_place_keeps_the_earlier_training_point() -> None:
    # Points at 0 and 2 tie for second place from a query at 1 when k = 2 and a
    # closer point at 1.0 is first. The earlier point (index 0) wins the tie.
    model = KNNRegressor(n_neighbors=2).fit([[0.0], [2.0], [1.0]], [10.0, 20.0, 30.0])

    _, indices = model.kneighbors([[1.0]])

    np.testing.assert_array_equal(indices, [[2, 0]])


def test_tied_votes_go_to_the_first_class() -> None:
    model = KNNClassifier(n_neighbors=2).fit([[0.0], [1.0]], ["b", "a"])

    # One vote each: the class that sorts first ("a") wins.
    np.testing.assert_array_equal(model.predict([[0.4]]), ["a"])


# ---------------------------------------------------------------------------
# Neighbor search
# ---------------------------------------------------------------------------


def test_kneighbors_matches_a_brute_force_search() -> None:
    features, labels = _classification_problem(rows=60)
    queries = np.random.default_rng(9).normal(size=(10, 4))
    model = KNNClassifier(n_neighbors=5).fit(features, labels)

    distances, indices = model.kneighbors(queries)

    for query, row_distances, row_indices in zip(
        queries, distances, indices, strict=True
    ):
        everything = np.sqrt(((features - query) ** 2).sum(axis=1))
        np.testing.assert_array_equal(row_indices, np.argsort(everything)[:5])
        np.testing.assert_allclose(row_distances, np.sort(everything)[:5])
    assert np.all(np.diff(distances, axis=1) >= 0)  # nearest first


def test_kneighbors_options_and_shapes() -> None:
    features, labels = _classification_problem(rows=40)
    model = KNNClassifier(n_neighbors=5).fit(features, labels)

    distances, indices = model.kneighbors(features[:3], n_neighbors=2)
    only_indices = model.kneighbors(features[:3], return_distance=False)

    assert distances.shape == indices.shape == (3, 2)
    assert only_indices.shape == (3, 5)
    np.testing.assert_array_equal(indices[:, 0], [0, 1, 2])  # nearest is itself
    np.testing.assert_allclose(distances[:, 0], 0.0)


def test_distances_are_accurate_far_from_the_origin() -> None:
    # Points a distance 1 apart but 1e8 from the origin: the expanded formula
    # |q|^2 - 2 q.x + |x|^2 loses every digit here, direct differences do not.
    model = KNNRegressor(n_neighbors=1).fit([[1e8], [1e8 + 1.0]], [0.0, 1.0])

    distances, indices = model.kneighbors([[1e8 + 0.9]])

    assert distances[0, 0] == pytest.approx(0.1, rel=1e-6)
    assert indices[0, 0] == 1


def test_large_inputs_are_processed_in_blocks_with_the_same_answer(monkeypatch) -> None:
    features, labels = _classification_problem()
    queries = np.random.default_rng(4).normal(size=(37, 4))
    model = KNNClassifier(n_neighbors=5).fit(features, labels)
    expected = model.kneighbors(queries)

    monkeypatch.setattr(neighbors, "_MAX_ELEMENTS", 700)  # forces tiny blocks
    actual = model.kneighbors(queries)

    np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_allclose(actual[0], expected[0])


# ---------------------------------------------------------------------------
# Comparison with a trusted library
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("n_neighbors", [1, 3, 7, 25])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_classifier_matches_scikit_learn(weights, n_neighbors, seed) -> None:
    features, labels = _classification_problem(seed)
    queries = np.random.default_rng(seed + 100).normal(size=(40, 4))

    ours = KNNClassifier(n_neighbors=n_neighbors, weights=weights).fit(features, labels)
    trusted = SklearnClassifier(
        n_neighbors=n_neighbors, weights=weights, algorithm="brute"
    ).fit(features, labels)

    np.testing.assert_array_equal(ours.predict(queries), trusted.predict(queries))
    np.testing.assert_allclose(
        ours.predict_proba(queries), trusted.predict_proba(queries), atol=1e-12
    )
    our_distances, our_indices = ours.kneighbors(queries)
    their_distances, their_indices = trusted.kneighbors(queries)
    np.testing.assert_array_equal(our_indices, their_indices)
    np.testing.assert_allclose(our_distances, their_distances, atol=1e-12)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("n_neighbors", [1, 3, 7, 25])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_regressor_matches_scikit_learn(weights, n_neighbors, seed) -> None:
    features, targets = _regression_problem(seed)
    queries = np.random.default_rng(seed + 100).normal(size=(40, 3))

    ours = KNNRegressor(n_neighbors=n_neighbors, weights=weights).fit(features, targets)
    trusted = SklearnRegressor(
        n_neighbors=n_neighbors, weights=weights, algorithm="brute"
    ).fit(features, targets)

    np.testing.assert_allclose(
        ours.predict(queries), trusted.predict(queries), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_exact_match_queries_agree_with_scikit_learn(weights) -> None:
    features, labels = _classification_problem()
    ours = KNNClassifier(n_neighbors=5, weights=weights).fit(features, labels)
    trusted = SklearnClassifier(n_neighbors=5, weights=weights, algorithm="brute").fit(
        features, labels
    )

    # Querying the training points themselves puts a zero distance in every row.
    # scikit-learn's expanded distance formula returns about 1e-8 instead of 0 for
    # these, so its "exact match" rule does not fire and its probabilities carry
    # tiny leftovers. Ours are exactly 0 or 1, so we compare to a loose tolerance.
    np.testing.assert_array_equal(ours.predict(features), trusted.predict(features))
    np.testing.assert_allclose(
        ours.predict_proba(features), trusted.predict_proba(features), atol=1e-6
    )
    if weights == "distance":
        np.testing.assert_array_equal(
            ours.predict_proba(features).max(axis=1), np.ones(len(features))
        )


# ---------------------------------------------------------------------------
# Output contracts
# ---------------------------------------------------------------------------


def test_string_labels_probabilities_and_shapes() -> None:
    features, labels = _classification_problem()
    names = np.array(["low", "mid", "high"])[labels]

    model = KNNClassifier(n_neighbors=5, weights="distance").fit(features, names)
    probabilities = model.predict_proba(features[:11])

    np.testing.assert_array_equal(model.classes_, ["high", "low", "mid"])
    assert probabilities.shape == (11, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(model.predict(features)) <= {"low", "mid", "high"}
    assert model.n_features_in_ == 4
    assert model.n_samples_fit_ == 150


def test_a_single_class_is_allowed() -> None:
    model = KNNClassifier(n_neighbors=2).fit([[0.0], [1.0], [2.0]], ["only"] * 3)

    np.testing.assert_array_equal(model.predict([[5.0]]), ["only"])
    np.testing.assert_allclose(model.predict_proba([[5.0]]), [[1.0]])


def test_regressor_output_is_a_float_vector_and_scores_come_from_mixins() -> None:
    features, targets = _regression_problem()
    labels = _classification_problem()[1]

    regressor = KNNRegressor(n_neighbors=1).fit(features, targets)
    classifier = KNNClassifier(n_neighbors=1).fit(features, labels)

    predictions = regressor.predict(features[:7])
    assert predictions.shape == (7,)
    assert predictions.dtype == np.float64
    assert regressor.score(features, targets) == pytest.approx(1.0)
    assert classifier.score(features, _classification_problem()[1]) == 1.0


def test_fit_does_not_change_inputs_and_keeps_its_own_copy() -> None:
    features, labels = _classification_problem()
    features_before, labels_before = features.copy(), labels.copy()

    model = KNNClassifier(n_neighbors=3).fit(features, labels)
    np.testing.assert_array_equal(features, features_before)
    np.testing.assert_array_equal(labels, labels_before)

    # Changing the caller's array afterwards must not change the fitted model.
    expected = model.predict(features[:10])
    features[:] = 1e6
    np.testing.assert_array_equal(model.predict(features_before[:10]), expected)


def test_repeated_fits_give_identical_models() -> None:
    features, labels = _classification_problem()
    queries = np.random.default_rng(2).normal(size=(20, 4))
    model = KNNClassifier(n_neighbors=5, weights="distance")

    first = model.fit(features, labels).predict_proba(queries)
    second = model.fit(features, labels).predict_proba(queries)

    np.testing.assert_array_equal(first, second)


def test_unscaled_features_let_one_large_feature_dominate() -> None:
    rng = np.random.default_rng(0)
    signal = rng.normal(size=300)
    labels = (signal > 0).astype(int)
    features = np.column_stack([signal, 1000.0 * rng.normal(size=300)])  # noise x1000
    train, test = slice(0, 200), slice(200, 300)

    plain = KNNClassifier(n_neighbors=5).fit(features[train], labels[train])
    scaled = make_pipeline(StandardScaler(), KNNClassifier(n_neighbors=5)).fit(
        features[train], labels[train]
    )

    plain_accuracy = plain.score(features[test], labels[test])
    scaled_accuracy = scaled.score(features[test], labels[test])
    assert scaled_accuracy > plain_accuracy + 0.2
    assert scaled_accuracy > 0.8


# ---------------------------------------------------------------------------
# Invalid input, unfitted use, and sklearn compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_class", [KNNClassifier, KNNRegressor])
@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"n_neighbors": 0}, "n_neighbors must be at least 1"),
        ({"n_neighbors": -3}, "n_neighbors must be at least 1"),
        ({"n_neighbors": 2.5}, "n_neighbors must be an integer"),
        ({"n_neighbors": True}, "n_neighbors must be an integer"),
        ({"weights": "gaussian"}, "weights must be 'uniform' or 'distance'"),
        ({"weights": None}, "weights must be 'uniform' or 'distance'"),
    ],
)
def test_rejects_invalid_hyperparameters(model_class, parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        model_class(**parameters)


def test_hyperparameters_changed_after_construction_are_caught_at_fit() -> None:
    model = KNNClassifier().set_params(n_neighbors=-1)
    with pytest.raises(ValueError, match="n_neighbors must be at least 1"):
        model.fit([[0.0], [1.0]], [0, 1])


@pytest.mark.parametrize("model_class", [KNNClassifier, KNNRegressor])
def test_k_larger_than_the_training_set_is_rejected(model_class) -> None:
    with pytest.raises(ValueError, match="at most the number of training"):
        model_class(n_neighbors=5).fit([[0.0], [1.0], [2.0]], [0, 1, 0])
    # k equal to the number of observations is fine.
    model_class(n_neighbors=3).fit([[0.0], [1.0], [2.0]], [0, 1, 0])


def test_kneighbors_rejects_k_outside_the_training_set() -> None:
    model = KNNClassifier(n_neighbors=2).fit([[0.0], [1.0], [2.0]], [0, 1, 0])
    with pytest.raises(ValueError, match="n_neighbors must be at most 3"):
        model.kneighbors([[0.5]], n_neighbors=4)
    with pytest.raises(ValueError, match="n_neighbors must be at least 1"):
        model.kneighbors([[0.5]], n_neighbors=0)


def test_rejects_bad_training_data() -> None:
    with pytest.raises(ValueError, match="finite"):
        KNNClassifier(n_neighbors=1).fit([[np.nan], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="two-dimensional"):
        KNNClassifier(n_neighbors=1).fit([1.0, 2.0], [0, 1])
    with pytest.raises(ValueError, match="one value per observation"):
        KNNClassifier(n_neighbors=1).fit([[0.0], [1.0]], [0, 1, 1])
    with pytest.raises(ValueError, match="missing"):
        KNNClassifier(n_neighbors=1).fit([[0.0], [1.0]], [1.0, np.nan])
    with pytest.raises(ValueError, match="numeric"):
        KNNRegressor(n_neighbors=1).fit([[0.0], [1.0]], ["a", "b"])
    with pytest.raises(ValueError, match="finite"):
        KNNRegressor(n_neighbors=1).fit([[0.0], [1.0]], [1.0, np.inf])
    with pytest.raises(ValueError, match="at least 1 observation"):
        KNNClassifier(n_neighbors=1).fit(np.empty((0, 2)), [])


@pytest.mark.parametrize("model_class", [KNNClassifier, KNNRegressor])
def test_use_before_fit_raises_runtime_error(model_class) -> None:
    model = model_class()
    for method in ("predict", "kneighbors"):
        with pytest.raises(RuntimeError, match="fit must be called"):
            getattr(model, method)([[1.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        KNNClassifier().predict_proba([[1.0]])


def test_predict_rejects_wrong_columns_and_bad_values() -> None:
    model = KNNClassifier(n_neighbors=1).fit([[0.0, 1.0], [1.0, 0.0]], [0, 1])
    with pytest.raises(ValueError, match="must have 2 feature column"):
        model.predict([[1.0]])
    with pytest.raises(ValueError, match="finite"):
        model.predict([[1.0, np.nan]])
    with pytest.raises(ValueError, match="at least 1 observation"):
        model.predict(np.empty((0, 2)))


def test_works_with_sklearn_cloning_and_pipelines() -> None:
    features, labels = _classification_problem()
    model = KNNClassifier(n_neighbors=7, weights="distance")

    assert clone(model).get_params() == model.get_params()
    pipeline = make_pipeline(StandardScaler(), model).fit(features, labels)
    assert pipeline.score(features, labels) > 0.8


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_creates_these_estimators() -> None:
    classifier = create_student_algorithm("knn_classifier", n_neighbors=3)
    regressor = create_student_algorithm("knn_regressor", weights="distance")

    assert isinstance(classifier, KNNClassifier)
    assert classifier.n_neighbors == 3
    assert isinstance(regressor, KNNRegressor)
    assert regressor.weights == "distance"
