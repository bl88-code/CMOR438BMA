"""Tests for the student DBSCAN implementation."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student import dbscan as dbscan_module
from dsm_project.algorithms.student.dbscan import (
    NOISE,
    DBSCANClustering,
    pairwise_distances_to,
    radius_neighbors,
)

# Two tight squares far apart, plus one isolated point. With eps=1.5 every
# square corner reaches the other three corners (side 1, diagonal ~1.41).
SQUARES_AND_OUTLIER = np.array(
    [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [10.0, 10.0],
        [10.0, 11.0],
        [11.0, 10.0],
        [11.0, 11.0],
        [5.0, 20.0],
    ]
)


# ------------------------------------------------------- core computations


def test_pairwise_distances_match_hand_computation() -> None:
    queries = np.array([[0.0, 0.0], [3.0, 4.0]])
    references = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]])
    expected = np.array([[0.0, 3.0, 5.0], [5.0, 4.0, 0.0]])
    np.testing.assert_allclose(pairwise_distances_to(queries, references), expected)


def test_radius_neighbors_include_self_and_boundary() -> None:
    points = np.array([[0.0], [1.0], [2.5]])
    neighborhoods = radius_neighbors(points, points, eps=1.0)
    assert [found.tolist() for found in neighborhoods] == [[0, 1], [0, 1], [2]]


def test_blocked_neighbor_search_matches_unblocked(monkeypatch) -> None:
    points, _ = make_blobs(n_samples=60, centers=3, random_state=0)
    full = radius_neighbors(points, points, eps=1.0)
    monkeypatch.setattr(dbscan_module, "_MAX_BLOCK_ELEMENTS", 7)
    blocked = radius_neighbors(points, points, eps=1.0)
    assert all(np.array_equal(a, b) for a, b in zip(full, blocked, strict=True))


# -------------------------------------------------------- analytic examples


def test_hand_example_finds_two_clusters_and_one_noise_point() -> None:
    model = DBSCANClustering(eps=1.5, min_samples=3).fit(SQUARES_AND_OUTLIER)
    assert model.labels_.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, NOISE]
    assert model.n_clusters_ == 2
    assert model.n_noise_ == 1
    assert model.core_sample_indices_.tolist() == list(range(8))


def test_core_and_border_points_on_a_line() -> None:
    # Point 1 has three neighbors within eps=1 (0, 1, 2), so it is core.
    # Points 0 and 2 have only two, so they are border points of its cluster.
    points = np.array([[0.0], [1.0], [2.0]])
    model = DBSCANClustering(eps=1.0, min_samples=3).fit(points)
    assert model.labels_.tolist() == [0, 0, 0]
    assert model.core_sample_indices_.tolist() == [1]
    np.testing.assert_array_equal(model.components_, [[1.0]])


def test_points_exactly_eps_apart_are_neighbors() -> None:
    points = np.array([[0.0, 0.0], [3.0, 4.0]])  # distance exactly 5
    at_boundary = DBSCANClustering(eps=5.0, min_samples=2).fit_predict(points)
    just_inside = DBSCANClustering(eps=4.999, min_samples=2).fit_predict(points)
    assert at_boundary.tolist() == [0, 0]
    assert just_inside.tolist() == [NOISE, NOISE]


def test_border_point_joins_first_discovered_cluster() -> None:
    # Point 4 (at 1.12) is within eps of one core point in each group but has
    # only 3 neighbors itself, so it is a border point. The left group is
    # found first, so the border point joins cluster 0.
    points = np.array(
        [[0.0], [0.05], [0.1], [0.15], [1.12], [2.1], [2.15], [2.2], [2.25]]
    )
    model = DBSCANClustering(eps=1.0, min_samples=4).fit(points)
    assert model.core_sample_indices_.tolist() == [0, 1, 2, 3, 5, 6, 7, 8]
    assert model.labels_.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1]
    np.testing.assert_array_equal(
        model.labels_, DBSCAN(eps=1.0, min_samples=4).fit_predict(points)
    )


def test_tiny_eps_makes_everything_noise() -> None:
    model = DBSCANClustering(eps=1e-6, min_samples=2).fit(SQUARES_AND_OUTLIER)
    assert (model.labels_ == NOISE).all()
    assert model.n_clusters_ == 0
    assert model.core_sample_indices_.size == 0
    assert model.components_.shape == (0, 2)


def test_huge_eps_makes_one_cluster() -> None:
    model = DBSCANClustering(eps=1e6, min_samples=2).fit(SQUARES_AND_OUTLIER)
    assert (model.labels_ == 0).all()
    assert model.n_clusters_ == 1
    assert model.n_noise_ == 0


def test_min_samples_one_makes_every_point_core() -> None:
    model = DBSCANClustering(eps=0.1, min_samples=1).fit(SQUARES_AND_OUTLIER)
    assert model.core_sample_indices_.size == len(SQUARES_AND_OUTLIER)
    assert model.n_noise_ == 0
    assert model.n_clusters_ == len(SQUARES_AND_OUTLIER)


def test_duplicate_points_count_toward_density() -> None:
    points = np.array([[2.0, 2.0]] * 4 + [[9.0, 9.0]])
    model = DBSCANClustering(eps=0.5, min_samples=4).fit(points)
    assert model.labels_.tolist() == [0, 0, 0, 0, NOISE]


# ------------------------------------------- trusted-library comparison


@pytest.mark.parametrize(
    ("eps", "min_samples"), [(0.3, 5), (0.5, 3), (0.8, 10), (0.2, 4)]
)
def test_labels_match_scikit_learn_exactly_on_blobs_with_noise(
    eps: float, min_samples: int
) -> None:
    blobs, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.4, random_state=7)
    noise = np.random.default_rng(7).uniform(-12, 12, size=(30, 2))
    points = np.vstack([blobs, noise])

    ours = DBSCANClustering(eps=eps, min_samples=min_samples).fit(points)
    trusted = DBSCAN(eps=eps, min_samples=min_samples).fit(points)

    np.testing.assert_array_equal(ours.labels_, trusted.labels_)
    np.testing.assert_array_equal(
        ours.core_sample_indices_, trusted.core_sample_indices_
    )
    np.testing.assert_array_equal(ours.components_, trusted.components_)


def test_matches_scikit_learn_on_moons_where_k_means_would_fail() -> None:
    points, truth = make_moons(n_samples=400, noise=0.05, random_state=0)
    ours = DBSCANClustering(eps=0.2, min_samples=5).fit_predict(points)
    trusted = DBSCAN(eps=0.2, min_samples=5).fit_predict(points)
    np.testing.assert_array_equal(ours, trusted)
    # The two crescents are recovered exactly, which a round-cluster method
    # like k-means cannot do.
    assert adjusted_rand_score(truth, ours) == pytest.approx(1.0)


def test_matches_scikit_learn_when_blocks_are_small(monkeypatch) -> None:
    points, _ = make_blobs(n_samples=150, centers=4, random_state=3)
    monkeypatch.setattr(dbscan_module, "_MAX_BLOCK_ELEMENTS", 50)
    ours = DBSCANClustering(eps=0.9, min_samples=4).fit_predict(points)
    trusted = DBSCAN(eps=0.9, min_samples=4).fit_predict(points)
    np.testing.assert_array_equal(ours, trusted)


# ----------------------------------------------- shapes and determinism


def test_output_shapes_types_and_label_range() -> None:
    points, _ = make_blobs(n_samples=80, centers=2, random_state=1)
    model = DBSCANClustering(eps=1.0, min_samples=4).fit(points)
    assert model.labels_.shape == (80,)
    assert np.issubdtype(model.labels_.dtype, np.integer)
    assert set(np.unique(model.labels_)) <= set(range(-1, model.n_clusters_))
    assert model.components_.shape == (model.core_sample_indices_.size, 2)
    assert model.n_features_in_ == 2
    assert model.n_noise_ == int(np.sum(model.labels_ == NOISE))


def test_fitting_twice_gives_identical_results() -> None:
    points, _ = make_blobs(n_samples=120, centers=3, random_state=5)
    first = DBSCANClustering(eps=0.7, min_samples=5).fit(points)
    second = DBSCANClustering(eps=0.7, min_samples=5).fit(points)
    np.testing.assert_array_equal(first.labels_, second.labels_)
    np.testing.assert_array_equal(
        first.core_sample_indices_, second.core_sample_indices_
    )


def test_fit_does_not_modify_input() -> None:
    points = SQUARES_AND_OUTLIER.copy()
    DBSCANClustering(eps=1.5, min_samples=3).fit(points)
    np.testing.assert_array_equal(points, SQUARES_AND_OUTLIER)


# ---------------------------------------------------------------- predict


def test_predict_uses_nearest_core_point_within_eps() -> None:
    model = DBSCANClustering(eps=1.5, min_samples=3).fit(SQUARES_AND_OUTLIER)
    new_points = np.array([[0.5, 0.5], [10.5, 11.8], [5.0, 5.0], [5.0, 20.0]])
    # The old outlier location is still noise: it was never a core point.
    assert model.predict(new_points).tolist() == [0, 1, NOISE, NOISE]


def test_predict_on_training_core_points_reproduces_their_labels() -> None:
    points, _ = make_blobs(n_samples=100, centers=3, random_state=2)
    model = DBSCANClustering(eps=0.8, min_samples=4).fit(points)
    cores = model.core_sample_indices_
    np.testing.assert_array_equal(model.predict(points[cores]), model.labels_[cores])


def test_predict_ignores_eps_changed_after_fit() -> None:
    model = DBSCANClustering(eps=1.5, min_samples=3).fit(SQUARES_AND_OUTLIER)
    model.set_params(eps=100.0)
    assert model.predict([[5.0, 5.0]]).tolist() == [NOISE]


def test_predict_with_no_core_points_returns_noise() -> None:
    model = DBSCANClustering(eps=1e-6, min_samples=2).fit(SQUARES_AND_OUTLIER)
    assert model.predict([[0.0, 0.0], [1.0, 1.0]]).tolist() == [NOISE, NOISE]


# ------------------------------------------------- invalid input, unfitted


@pytest.mark.parametrize("eps", [0.0, -1.0, float("nan"), float("inf"), "0.5", True])
def test_invalid_eps_is_rejected(eps: object) -> None:
    with pytest.raises(ValueError, match="eps"):
        DBSCANClustering(eps=eps)


@pytest.mark.parametrize("min_samples", [0, -3, 2.5, "5", True])
def test_invalid_min_samples_is_rejected(min_samples: object) -> None:
    with pytest.raises(ValueError, match="min_samples"):
        DBSCANClustering(min_samples=min_samples)


def test_bad_parameters_set_after_construction_are_caught_by_fit() -> None:
    model = DBSCANClustering().set_params(eps=-1.0)
    with pytest.raises(ValueError, match="eps"):
        model.fit(SQUARES_AND_OUTLIER)


@pytest.mark.parametrize(
    "features",
    [
        np.array([1.0, 2.0, 3.0]),
        np.empty((0, 2)),
        np.array([[1.0, np.nan], [0.0, 0.0]]),
        np.array([[1.0, np.inf]]),
        [["a", "b"], ["c", "d"]],
    ],
    ids=["one-dimensional", "empty", "nan", "inf", "text"],
)
def test_invalid_features_are_rejected(features: object) -> None:
    with pytest.raises(ValueError):
        DBSCANClustering().fit(features)


def test_predict_before_fit_raises_runtime_error() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        DBSCANClustering().predict(SQUARES_AND_OUTLIER)


def test_predict_rejects_wrong_number_of_features() -> None:
    model = DBSCANClustering(eps=1.5, min_samples=3).fit(SQUARES_AND_OUTLIER)
    with pytest.raises(ValueError, match="feature column"):
        model.predict(np.zeros((2, 3)))


# ------------------------------------------- scikit-learn compatibility


def test_works_with_clone_get_params_and_pipelines() -> None:
    model = DBSCANClustering(eps=0.4, min_samples=6)
    assert model.get_params() == {"eps": 0.4, "min_samples": 6}
    copy = clone(model)
    assert copy.get_params() == model.get_params()
    assert not hasattr(copy, "labels_")

    points, _ = make_blobs(n_samples=90, centers=3, random_state=4)
    pipeline = make_pipeline(StandardScaler(), DBSCANClustering(eps=0.3))
    labels = pipeline.fit_predict(points)
    assert labels.shape == (90,)


def test_fit_accepts_and_ignores_targets() -> None:
    with_targets = DBSCANClustering(eps=1.5, min_samples=3).fit(
        SQUARES_AND_OUTLIER, np.arange(9)
    )
    without = DBSCANClustering(eps=1.5, min_samples=3).fit(SQUARES_AND_OUTLIER)
    np.testing.assert_array_equal(with_targets.labels_, without.labels_)


def test_registered_as_dbscan() -> None:
    model = create_student_algorithm("dbscan", eps=1.5, min_samples=3)
    assert isinstance(model, DBSCANClustering)
