"""Mathematical, comparison, integration, and failure tests for K-Means."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.kmeans import (
    KMeansClustering,
    _assign_clusters,
    _initialize_centers,
    _squared_distances,
    _update_centers,
)


def _simple_problem() -> np.ndarray:
    return np.array([[0.0], [2.0], [10.0], [12.0]])


def _three_cluster_problem() -> np.ndarray:
    rng = np.random.default_rng(438)

    return np.vstack(
        [
            rng.normal([0.0, 0.0], 0.3, size=(50, 2)),
            rng.normal([5.0, 5.0], 0.3, size=(50, 2)),
            rng.normal([-5.0, 5.0], 0.3, size=(50, 2)),
        ]
    )


# Mathematical correctness


def test_squared_distances():
    queries = np.array([[0.0, 0.0], [3.0, 4.0]])
    centers = np.array([[0.0, 0.0], [1.0, 1.0]])

    expected = np.array([[0.0, 2.0], [25.0, 13.0]])

    np.testing.assert_allclose(_squared_distances(queries, centers), expected)


def test_nearest_center_assignment():
    features = _simple_problem()
    centers = np.array([[1.0], [11.0]])

    labels, distances = _assign_clusters(features, centers)

    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    np.testing.assert_allclose(distances, [1.0, 1.0, 1.0, 1.0])


def test_centroid_updates():
    features = _simple_problem()
    labels = np.array([0, 0, 1, 1])
    distances = np.ones(4)

    centers = _update_centers(features, labels, distances, 2)

    np.testing.assert_allclose(centers, [[1.0], [11.0]])


def test_hand_computed_centers():
    model = KMeansClustering(n_clusters=2, random_state=438).fit(_simple_problem())

    np.testing.assert_allclose(
        np.sort(model.cluster_centers_.ravel()),
        [1.0, 11.0],
    )


def test_hand_computed_inertia():
    model = KMeansClustering(n_clusters=2, random_state=438).fit(_simple_problem())

    assert model.inertia_ == pytest.approx(4.0)


def test_single_cluster_equals_global_mean():
    features = _three_cluster_problem()

    model = KMeansClustering(n_clusters=1, random_state=438).fit(features)

    np.testing.assert_allclose(model.cluster_centers_[0], features.mean(axis=0))

    np.testing.assert_array_equal(model.labels_, np.zeros(len(features), dtype=int))


def test_one_cluster_per_distinct_observation():
    features = _simple_problem()

    model = KMeansClustering(n_clusters=len(features), random_state=438).fit(features)

    assert model.inertia_ == pytest.approx(0.0)
    assert model.n_occupied_clusters_ == len(features)


def test_inertia_matches_manual_calculation():
    features = _three_cluster_problem()

    model = KMeansClustering(n_clusters=3, random_state=438).fit(features)

    residuals = features - model.cluster_centers_[model.labels_]
    expected = np.sum(residuals**2)

    assert model.inertia_ == pytest.approx(expected)


def test_centers_equal_assigned_observation_means():
    features = _three_cluster_problem()

    model = KMeansClustering(n_clusters=3, random_state=438).fit(features)

    for cluster in range(3):
        members = features[model.labels_ == cluster]

        np.testing.assert_allclose(
            model.cluster_centers_[cluster],
            members.mean(axis=0),
        )


# Initialization and convergence


def test_kmeans_plus_plus_selects_observations():
    features = _simple_problem()

    centers = _initialize_centers(features, 3, np.random.default_rng(438))

    assert centers.shape == (3, 1)
    assert np.unique(centers, axis=0).shape[0] == 3

    for center in centers:
        assert np.any(np.all(features == center, axis=1))


def test_kmeans_plus_plus_handles_constant_data():
    features = np.ones((10, 2))

    centers = _initialize_centers(features, 4, np.random.default_rng(438))

    np.testing.assert_allclose(centers, np.ones((4, 2)))


def test_empty_cluster_reinitialization():
    features = _simple_problem()
    labels = np.array([0, 0, 0, 0])
    distances = np.array([1.0, 2.0, 3.0, 10.0])

    centers = _update_centers(features, labels, distances, 2)

    np.testing.assert_allclose(centers[0], [6.0])
    np.testing.assert_allclose(centers[1], [12.0])


def test_fixed_seed_is_reproducible():
    features = _three_cluster_problem()

    first = KMeansClustering(n_clusters=3, random_state=438).fit(features)

    second = KMeansClustering(n_clusters=3, random_state=438).fit(features)

    np.testing.assert_array_equal(first.labels_, second.labels_)

    np.testing.assert_allclose(first.cluster_centers_, second.cluster_centers_)

    assert first.inertia_ == pytest.approx(second.inertia_)


def test_generator_random_state():
    model = KMeansClustering(
        n_clusters=2,
        random_state=np.random.default_rng(438),
    ).fit(_simple_problem())

    assert model.inertia_ == pytest.approx(4.0)


def test_multiple_initializations_do_not_worsen_inertia():
    rng = np.random.default_rng(438)
    features = rng.normal(size=(100, 3))

    single = KMeansClustering(
        n_clusters=5,
        n_init=1,
        random_state=438,
    ).fit(features)

    multiple = KMeansClustering(
        n_clusters=5,
        n_init=10,
        random_state=438,
    ).fit(features)

    assert multiple.inertia_ <= single.inertia_ + 1e-10


def test_convergence_on_simple_problem():
    model = KMeansClustering(
        n_clusters=2,
        max_iter=300,
        random_state=438,
    ).fit(_simple_problem())

    assert model.converged_
    assert 1 <= model.n_iter_ <= 300


def test_maximum_iteration_limit():
    model = KMeansClustering(
        n_clusters=2,
        max_iter=1,
        n_init=1,
        tol=0.0,
        random_state=438,
    ).fit(_simple_problem())

    assert model.n_iter_ == 1
    assert not model.converged_


def test_final_labels_match_predictions_after_early_stop():
    features = _three_cluster_problem()

    model = KMeansClustering(
        n_clusters=3,
        max_iter=1,
        random_state=438,
    ).fit(features)

    np.testing.assert_array_equal(model.labels_, model.predict(features))


# Comparison with scikit-learn


@pytest.mark.parametrize("n_clusters", [1, 2, 3])
def test_inertia_matches_sklearn(n_clusters):
    features = _three_cluster_problem()

    student = KMeansClustering(
        n_clusters=n_clusters,
        n_init=20,
        random_state=438,
    ).fit(features)

    reference = KMeans(
        n_clusters=n_clusters,
        n_init=20,
        random_state=438,
    ).fit(features)

    assert student.inertia_ == pytest.approx(reference.inertia_, rel=1e-5, abs=1e-8)


def test_cluster_assignments_match_sklearn():
    features = _three_cluster_problem()

    student = KMeansClustering(
        n_clusters=3,
        n_init=20,
        random_state=438,
    ).fit_predict(features)

    reference = KMeans(
        n_clusters=3,
        n_init=20,
        random_state=438,
    ).fit_predict(features)

    assert adjusted_rand_score(reference, student) == pytest.approx(1.0)


# Prediction, transformation, and scoring


def test_predict_new_observations():
    model = KMeansClustering(n_clusters=2, random_state=438).fit(_simple_problem())

    predictions = model.predict([[1.0], [11.0]])

    np.testing.assert_allclose(
        model.cluster_centers_[predictions],
        [[1.0], [11.0]],
    )


def test_transform_returns_euclidean_distances():
    model = KMeansClustering(n_clusters=2, random_state=438).fit(_simple_problem())

    features = np.array([[1.0], [6.0], [11.0]])
    transformed = model.transform(features)

    expected = np.abs(features - model.cluster_centers_.T)

    assert transformed.shape == (3, 2)
    np.testing.assert_allclose(transformed, expected)


def test_score_equals_negative_inertia():
    features = _simple_problem()

    model = KMeansClustering(n_clusters=2, random_state=438).fit(features)

    assert model.score(features) == pytest.approx(-model.inertia_)


def test_fit_predict_returns_training_labels():
    model = KMeansClustering(n_clusters=2, random_state=438)

    labels = model.fit_predict(_simple_problem())

    np.testing.assert_array_equal(labels, model.labels_)


def test_prediction_does_not_modify_centers():
    model = KMeansClustering(n_clusters=2, random_state=438).fit(_simple_problem())

    original = model.cluster_centers_.copy()

    model.predict([[100.0], [-100.0]])

    np.testing.assert_array_equal(model.cluster_centers_, original)


# Edge cases


def test_constant_observations():
    features = np.ones((10, 3))

    model = KMeansClustering(n_clusters=4, random_state=438).fit(features)

    assert model.inertia_ == pytest.approx(0.0)
    assert model.n_occupied_clusters_ == 1

    np.testing.assert_allclose(model.cluster_centers_, np.ones((4, 3)))


def test_duplicate_observations():
    features = np.array([[0.0], [0.0], [5.0], [5.0], [10.0], [10.0]])

    model = KMeansClustering(n_clusters=3, random_state=438).fit(features)

    assert model.inertia_ == pytest.approx(0.0)
    assert model.n_occupied_clusters_ == 3


def test_single_observation():
    model = KMeansClustering(n_clusters=1, random_state=438).fit([[3.0, 4.0]])

    np.testing.assert_allclose(model.cluster_centers_, [[3.0, 4.0]])

    assert model.inertia_ == pytest.approx(0.0)


def test_more_features_than_observations():
    features = np.arange(20.0).reshape(4, 5)

    model = KMeansClustering(n_clusters=2, random_state=438).fit(features)

    assert model.cluster_centers_.shape == (2, 5)
    assert model.labels_.shape == (4,)


def test_input_is_not_modified():
    features = _three_cluster_problem()
    original = features.copy()

    KMeansClustering(n_clusters=3, random_state=438).fit(features)

    np.testing.assert_array_equal(features, original)


def test_targets_are_ignored():
    features = _simple_problem()

    first = KMeansClustering(n_clusters=2, random_state=438).fit(features)

    second = KMeansClustering(n_clusters=2, random_state=438).fit(
        features, [0, 1, 0, 1]
    )

    np.testing.assert_array_equal(first.labels_, second.labels_)


# Invalid hyperparameters


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_clusters": 0},
        {"n_clusters": -1},
        {"n_clusters": 2.5},
        {"n_clusters": True},
        {"max_iter": 0},
        {"max_iter": 1.5},
        {"n_init": 0},
        {"n_init": False},
        {"tol": -0.1},
        {"tol": np.nan},
        {"tol": np.inf},
        {"random_state": -1},
        {"random_state": 2.5},
        {"random_state": True},
    ],
)
def test_invalid_hyperparameters(parameters):
    with pytest.raises(ValueError):
        KMeansClustering(**parameters)


def test_clusters_cannot_exceed_observations():
    with pytest.raises(ValueError, match="n_clusters"):
        KMeansClustering(n_clusters=5).fit(_simple_problem())


def test_invalid_parameters_after_set_params():
    model = KMeansClustering(n_clusters=2)
    model.set_params(n_clusters=0)

    with pytest.raises(ValueError, match="n_clusters"):
        model.fit(_simple_problem())


# Invalid features and fitted-state checks


@pytest.mark.parametrize(
    "features",
    [
        [],
        [1.0, 2.0],
        np.empty((0, 2)),
        np.empty((3, 0)),
        [[1.0], [np.nan]],
        [[1.0], [np.inf]],
        [["a"], ["b"]],
        [["1"], ["2"]],
        [[1.0, 2.0], [3.0]],
    ],
)
def test_invalid_training_features(features):
    with pytest.raises(ValueError):
        KMeansClustering(n_clusters=1).fit(features)


@pytest.mark.parametrize("method", ["predict", "transform", "score"])
def test_methods_before_fit(method):
    model = KMeansClustering(n_clusters=2)

    with pytest.raises(RuntimeError, match="fit"):
        getattr(model, method)(_simple_problem())


@pytest.mark.parametrize("method", ["predict", "transform", "score"])
def test_incompatible_feature_dimensions(method):
    model = KMeansClustering(n_clusters=2, random_state=438).fit(_simple_problem())

    with pytest.raises(ValueError, match="feature"):
        getattr(model, method)([[1.0, 2.0]])


def test_refitting_replaces_fitted_state():
    model = KMeansClustering(n_clusters=2, random_state=438).fit(_simple_problem())

    model.set_params(n_clusters=3)
    model.fit(_three_cluster_problem())

    assert model.n_clusters_ == 3
    assert model.n_features_in_ == 2
    assert model.cluster_centers_.shape == (3, 2)
    assert model.labels_.shape == (150,)


# Integration


def test_estimator_cloning():
    model = KMeansClustering(
        n_clusters=3,
        n_init=5,
        max_iter=100,
        tol=1e-5,
        random_state=438,
    )

    copied = clone(model)

    assert copied.get_params() == model.get_params()
    assert not hasattr(copied, "cluster_centers_")


def test_pipeline_compatibility():
    features = _three_cluster_problem()

    pipeline = make_pipeline(
        StandardScaler(),
        KMeansClustering(n_clusters=3, random_state=438),
    )

    labels = pipeline.fit_predict(features)

    assert labels.shape == (150,)
    assert np.unique(labels).size == 3

    np.testing.assert_array_equal(labels, pipeline.predict(features))


def test_registry_integration():
    model = create_student_algorithm(
        "kmeans",
        n_clusters=2,
        random_state=438,
    )

    assert isinstance(model, KMeansClustering)

    model.fit(_simple_problem())

    assert model.inertia_ == pytest.approx(4.0)
