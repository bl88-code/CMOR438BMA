"""Mathematical, comparison, and failure tests for the random forests."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier as SklearnClassifier
from sklearn.ensemble import RandomForestRegressor as SklearnRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.forest import (
    ForestClassifier,
    ForestRegressor,
)
from dsm_project.algorithms.student.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)

SEED_BOUND = int(np.iinfo(np.int32).max)


def _classification_problem(seed: int = 0, rows: int = 120, noise: float = 0.5):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 5))
    signal = features[:, 0] + features[:, 1] - features[:, 2] * features[:, 3]
    labels = (signal + rng.normal(scale=noise, size=rows) > 0).astype(int)
    return features, labels


def _regression_problem(seed: int = 0, rows: int = 120, noise: float = 0.5):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 4))
    signal = 2.0 * features[:, 0] + np.sin(2.0 * features[:, 1])
    return features, signal + features[:, 2] * features[:, 3] + rng.normal(
        scale=noise, size=rows
    )


def _bootstrap_rows(seed: int, rows: int) -> np.ndarray:
    """Re-derive a tree's bootstrap sample from its documented seed."""

    return np.random.default_rng(int(seed)).integers(0, rows, size=rows)


# ---------------------------------------------------------------------------
# A forest is built from CART trees
# ---------------------------------------------------------------------------


def _same_tree(first, second) -> bool:
    return (
        np.array_equal(first.feature_, second.feature_)
        and np.array_equal(first.children_left_, second.children_left_)
        and np.array_equal(first.children_right_, second.children_right_)
        and np.array_equal(first.threshold_, second.threshold_, equal_nan=True)
        and np.array_equal(first.value_, second.value_)
    )


def test_one_tree_without_bootstrap_or_subsampling_is_a_single_cart_tree() -> None:
    features, labels = _classification_problem()
    features_r, targets = _regression_problem()

    forest = ForestClassifier(
        n_estimators=1, bootstrap=False, max_features=None, random_state=3
    ).fit(features, labels)
    single = DecisionTreeClassifier().fit(features, labels)
    forest_r = ForestRegressor(n_estimators=1, bootstrap=False, random_state=3).fit(
        features_r, targets
    )
    single_r = DecisionTreeRegressor().fit(features_r, targets)

    assert _same_tree(forest.estimators_[0], single)
    np.testing.assert_array_equal(forest.predict(features), single.predict(features))
    np.testing.assert_allclose(
        forest.predict_proba(features), single.predict_proba(features)
    )
    assert _same_tree(forest_r.estimators_[0], single_r)
    np.testing.assert_allclose(
        forest_r.predict(features_r), single_r.predict(features_r)
    )
    np.testing.assert_allclose(forest.feature_importances_, single.feature_importances_)


def test_without_bootstrap_or_subsampling_every_tree_is_identical() -> None:
    features, labels = _classification_problem()

    forest = ForestClassifier(
        n_estimators=5, bootstrap=False, max_features=None, random_state=1
    ).fit(features, labels)

    for tree in forest.estimators_[1:]:
        assert _same_tree(tree, forest.estimators_[0])


def test_forest_settings_reach_every_tree() -> None:
    features, labels = _classification_problem()

    forest = ForestClassifier(
        n_estimators=6,
        criterion="entropy",
        max_depth=3,
        min_samples_leaf=4,
        min_samples_split=9,
        min_impurity_decrease=0.001,
        max_features=2,
        random_state=0,
    ).fit(features, labels)

    assert len(forest.estimators_) == 6
    for tree in forest.estimators_:
        assert isinstance(tree, DecisionTreeClassifier)
        assert (tree.criterion, tree.max_depth, tree.max_features) == (
            "entropy",
            3,
            2,
        )
        assert tree.min_samples_leaf == 4
        assert tree.min_samples_split == 9
        assert tree.min_impurity_decrease == 0.001
        assert tree.depth_ <= 3
        leaves = tree.children_left_ == -1
        assert tree.n_node_samples_[leaves].min() >= 4


# ---------------------------------------------------------------------------
# Bootstrap samples and seeds
# ---------------------------------------------------------------------------


def test_each_tree_trains_on_its_own_documented_bootstrap_sample() -> None:
    features, labels = _classification_problem(rows=80)
    features_r, targets = _regression_problem(rows=80)

    forest = ForestClassifier(n_estimators=8, random_state=5).fit(features, labels)
    forest_r = ForestRegressor(n_estimators=8, random_state=5).fit(features_r, targets)

    for tree, seed in zip(forest.estimators_, forest.estimator_seeds_, strict=True):
        rows = _bootstrap_rows(seed, 80)
        np.testing.assert_array_equal(
            tree.value_[0], np.bincount(labels[rows], minlength=2)[tree.classes_]
        )
        assert tree.n_node_samples_[0] == 80
    for tree, seed in zip(forest_r.estimators_, forest_r.estimator_seeds_, strict=True):
        rows = _bootstrap_rows(seed, 80)
        assert tree.value_[0, 0] == pytest.approx(targets[rows].mean())


def test_bootstrap_samples_repeat_rows_and_differ_between_trees() -> None:
    forest = ForestClassifier(n_estimators=6, random_state=2).fit(
        *_classification_problem(rows=80)
    )

    samples = [_bootstrap_rows(seed, 80) for seed in forest.estimator_seeds_]

    assert all(np.unique(rows).size < 80 for rows in samples)  # draws repeat rows
    assert all(0.5 < np.unique(rows).size / 80 < 0.8 for rows in samples)  # ~63%
    assert len({tuple(rows) for rows in samples}) == 6


def test_tree_seeds_come_from_one_generator() -> None:
    features, labels = _classification_problem()

    forest = ForestClassifier(n_estimators=7, random_state=11).fit(features, labels)

    expected = np.random.default_rng(11).integers(0, SEED_BOUND, size=7)
    np.testing.assert_array_equal(forest.estimator_seeds_, expected)
    assert len(set(forest.estimator_seeds_.tolist())) == 7


def test_without_bootstrap_every_tree_sees_every_row() -> None:
    features, labels = _classification_problem()

    forest = ForestClassifier(n_estimators=4, bootstrap=False, random_state=0).fit(
        features, labels
    )

    for tree in forest.estimators_:
        np.testing.assert_array_equal(tree.value_[0], np.bincount(labels))


def test_a_tree_that_misses_a_class_is_aligned_to_the_forest_classes() -> None:
    features = np.linspace(0.0, 1.0, 40).reshape(-1, 1)
    labels = np.array([0] * 19 + [1] * 20 + [2])  # class 2 has a single row

    forest = ForestClassifier(n_estimators=30, max_features=None, random_state=0).fit(
        features, labels
    )
    probabilities = forest.predict_proba(features)

    assert any(tree.classes_.size < 3 for tree in forest.estimators_)
    assert probabilities.shape == (40, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(forest.classes_, [0, 1, 2])


# ---------------------------------------------------------------------------
# Randomness
# ---------------------------------------------------------------------------


def test_same_seed_gives_identical_forests_and_different_seeds_differ() -> None:
    features, labels = _classification_problem()
    queries = np.random.default_rng(8).normal(size=(30, 5))

    first = ForestClassifier(n_estimators=15, random_state=4).fit(features, labels)
    again = ForestClassifier(n_estimators=15, random_state=4).fit(features, labels)
    other = ForestClassifier(n_estimators=15, random_state=5).fit(features, labels)

    np.testing.assert_array_equal(
        first.predict_proba(queries), again.predict_proba(queries)
    )
    np.testing.assert_array_equal(
        first.feature_importances_, again.feature_importances_
    )
    assert not np.array_equal(
        first.predict_proba(queries), other.predict_proba(queries)
    )
    assert not np.array_equal(first.estimator_seeds_, other.estimator_seeds_)


def test_regressor_same_seed_identical_and_different_seeds_differ() -> None:
    features, targets = _regression_problem()
    queries = np.random.default_rng(8).normal(size=(30, 4))

    first = ForestRegressor(n_estimators=10, random_state=4).fit(features, targets)
    again = ForestRegressor(n_estimators=10, random_state=4).fit(features, targets)
    other = ForestRegressor(n_estimators=10, random_state=5).fit(features, targets)

    np.testing.assert_array_equal(first.predict(queries), again.predict(queries))
    assert not np.array_equal(first.predict(queries), other.predict(queries))


def test_repeated_fits_with_one_seed_are_identical() -> None:
    features, labels = _classification_problem()
    model = ForestClassifier(n_estimators=10, random_state=6)

    first = model.fit(features, labels).predict_proba(features)
    second = model.fit(features, labels).predict_proba(features)

    np.testing.assert_array_equal(first, second)


def test_a_shared_generator_advances_between_fits() -> None:
    features, labels = _classification_problem()
    generator = np.random.default_rng(0)

    first = ForestClassifier(n_estimators=5, random_state=generator).fit(
        features, labels
    )
    second = ForestClassifier(n_estimators=5, random_state=generator).fit(
        features, labels
    )

    assert not np.array_equal(first.estimator_seeds_, second.estimator_seeds_)


def test_fitting_never_touches_numpy_global_random_state() -> None:
    features, labels = _classification_problem()
    np.random.seed(21)
    before = np.random.get_state()[1].copy()

    ForestClassifier(n_estimators=5).fit(features, labels)
    ForestRegressor(n_estimators=5).fit(features, labels.astype(float))

    np.testing.assert_array_equal(np.random.get_state()[1], before)


# ---------------------------------------------------------------------------
# Averaging, importances, and the out-of-bag score
# ---------------------------------------------------------------------------


def test_classifier_probabilities_are_the_average_of_the_trees() -> None:
    features, labels = _classification_problem()
    queries = np.random.default_rng(1).normal(size=(25, 5))
    forest = ForestClassifier(n_estimators=9, random_state=0).fit(features, labels)

    manual = np.zeros((25, 2))
    for tree in forest.estimators_:
        manual[:, tree.classes_] += tree.predict_proba(queries)
    manual /= 9

    np.testing.assert_allclose(forest.predict_proba(queries), manual)
    np.testing.assert_array_equal(
        forest.predict(queries), forest.classes_[np.argmax(manual, axis=1)]
    )


def test_regressor_predictions_are_the_average_of_the_trees() -> None:
    features, targets = _regression_problem()
    queries = np.random.default_rng(1).normal(size=(25, 4))
    forest = ForestRegressor(n_estimators=9, random_state=0).fit(features, targets)

    manual = np.mean([tree.predict(queries) for tree in forest.estimators_], axis=0)

    np.testing.assert_allclose(forest.predict(queries), manual)


def test_feature_importances_are_the_normalized_tree_average() -> None:
    features, labels = _classification_problem()
    forest = ForestClassifier(n_estimators=12, random_state=0).fit(features, labels)

    mean = np.mean([tree.feature_importances_ for tree in forest.estimators_], axis=0)

    np.testing.assert_allclose(forest.feature_importances_, mean / mean.sum())
    assert forest.feature_importances_.sum() == pytest.approx(1.0)
    assert forest.feature_importances_.shape == (5,)


def test_an_informative_feature_dominates_the_importances() -> None:
    rng = np.random.default_rng(3)
    informative = rng.normal(size=(200, 1))
    features = np.hstack([informative, rng.normal(size=(200, 3))])
    labels = (informative[:, 0] > 0).astype(int)
    targets = 3.0 * informative[:, 0]

    classifier = ForestClassifier(n_estimators=20, random_state=0).fit(features, labels)
    regressor = ForestRegressor(n_estimators=20, random_state=0).fit(features, targets)

    assert classifier.feature_importances_[0] > 0.6
    assert regressor.feature_importances_[0] > 0.6


def test_out_of_bag_accuracy_matches_a_manual_calculation() -> None:
    features, labels = _classification_problem(rows=90)
    forest = ForestClassifier(n_estimators=25, oob_score=True, random_state=7).fit(
        features, labels
    )

    votes = np.zeros((90, 2))
    counts = np.zeros(90)
    for tree, seed in zip(forest.estimators_, forest.estimator_seeds_, strict=True):
        seen = np.zeros(90, dtype=bool)
        seen[_bootstrap_rows(seed, 90)] = True
        votes[~seen] += tree.predict_proba(features[~seen])
        counts[~seen] += 1
    covered = counts > 0
    expected = np.mean(np.argmax(votes[covered], axis=1) == labels[covered])

    assert forest.oob_score_ == pytest.approx(expected)
    assert 0.5 < forest.oob_score_ <= 1.0


def test_out_of_bag_r_squared_matches_a_manual_calculation() -> None:
    features, targets = _regression_problem(rows=90)
    forest = ForestRegressor(n_estimators=25, oob_score=True, random_state=7).fit(
        features, targets
    )

    sums, counts = np.zeros(90), np.zeros(90)
    for tree, seed in zip(forest.estimators_, forest.estimator_seeds_, strict=True):
        seen = np.zeros(90, dtype=bool)
        seen[_bootstrap_rows(seed, 90)] = True
        sums[~seen] += tree.predict(features[~seen])
        counts[~seen] += 1
    covered = counts > 0
    residual = np.sum((targets[covered] - sums[covered] / counts[covered]) ** 2)
    spread = np.sum((targets[covered] - targets[covered].mean()) ** 2)

    assert forest.oob_score_ == pytest.approx(1.0 - residual / spread)


def test_out_of_bag_score_is_absent_unless_requested() -> None:
    features, labels = _classification_problem()

    assert not hasattr(
        ForestClassifier(n_estimators=3).fit(features, labels), "oob_score_"
    )


def test_out_of_bag_needs_at_least_one_left_out_row() -> None:
    # With a single training row every bootstrap sample contains it.
    with pytest.raises(ValueError, match="no training row was left out"):
        ForestClassifier(n_estimators=3, oob_score=True).fit([[1.0]], [0])
    with pytest.raises(ValueError, match="no training row was left out"):
        ForestRegressor(n_estimators=3, oob_score=True).fit([[1.0]], [2.0])


# ---------------------------------------------------------------------------
# Comparison with a trusted library and with a single tree
# ---------------------------------------------------------------------------


def _noisy_classification(seed: int):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(600, 6))
    signal = features[:, 0] + features[:, 1] - features[:, 2] * features[:, 3]
    labels = (signal + rng.normal(scale=1.5, size=600) > 0).astype(int)
    return features[:300], features[300:], labels[:300], labels[300:]


def _noisy_regression(seed: int):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(400, 5))
    targets = (
        2.0 * features[:, 0]
        + np.sin(2.0 * features[:, 1])
        + features[:, 2] * features[:, 3]
        + rng.normal(scale=1.0, size=400)
    )
    return features[:250], features[250:], targets[:250], targets[250:]


def test_forest_beats_a_single_tree_on_a_noisy_classification_problem() -> None:
    gains = []
    for seed in range(4):
        train, test, train_y, test_y = _noisy_classification(seed)
        forest = ForestClassifier(n_estimators=50, random_state=seed).fit(
            train, train_y
        )
        tree = DecisionTreeClassifier().fit(train, train_y)
        gains.append(forest.score(test, test_y) - tree.score(test, test_y))

    assert min(gains) > 0.0
    assert np.mean(gains) > 0.05


def test_forest_beats_a_single_tree_on_a_noisy_regression_problem() -> None:
    for seed in range(4):
        train, test, train_y, test_y = _noisy_regression(seed)
        forest = ForestRegressor(n_estimators=30, random_state=seed).fit(train, train_y)
        tree = DecisionTreeRegressor().fit(train, train_y)
        assert forest.score(test, test_y) > tree.score(test, test_y) + 0.1


# Our forest and scikit-learn's draw different random trees, so exact agreement is
# impossible. Across seeds the test accuracy and R squared should agree closely:
# measured gaps stayed within +-0.03, so the limits below leave some headroom.


def test_accuracy_is_close_to_scikit_learn_random_forest() -> None:
    gaps = []
    for seed in range(4):
        train, test, train_y, test_y = _noisy_classification(seed)
        ours = ForestClassifier(n_estimators=50, random_state=seed).fit(train, train_y)
        trusted = SklearnClassifier(n_estimators=50, random_state=seed).fit(
            train, train_y
        )
        gaps.append(ours.score(test, test_y) - trusted.score(test, test_y))

    assert max(abs(gap) for gap in gaps) < 0.06
    assert abs(np.mean(gaps)) < 0.025


def test_r_squared_is_close_to_scikit_learn_random_forest() -> None:
    gaps = []
    for seed in range(4):
        train, test, train_y, test_y = _noisy_regression(seed)
        ours = ForestRegressor(n_estimators=30, random_state=seed).fit(train, train_y)
        trusted = SklearnRegressor(n_estimators=30, random_state=seed).fit(
            train, train_y
        )
        gaps.append(ours.score(test, test_y) - trusted.score(test, test_y))

    assert max(abs(gap) for gap in gaps) < 0.06
    assert abs(np.mean(gaps)) < 0.025


def test_feature_importance_ranking_agrees_with_scikit_learn() -> None:
    train, _, train_y, _ = _noisy_classification(0)

    ours = ForestClassifier(n_estimators=50, random_state=0).fit(train, train_y)
    trusted = SklearnClassifier(n_estimators=50, random_state=0).fit(train, train_y)

    # The same three features carry the signal in both models.
    assert set(np.argsort(ours.feature_importances_)[-3:]) == set(
        np.argsort(trusted.feature_importances_)[-3:]
    )


# ---------------------------------------------------------------------------
# Output contracts
# ---------------------------------------------------------------------------


def test_string_labels_probabilities_and_shapes() -> None:
    features, labels = _classification_problem()
    names = np.array(["no", "yes"])[labels]

    forest = ForestClassifier(n_estimators=8, random_state=0).fit(features, names)
    probabilities = forest.predict_proba(features[:9])

    np.testing.assert_array_equal(forest.classes_, ["no", "yes"])
    assert probabilities.shape == (9, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(forest.predict(features)) <= {"no", "yes"}
    assert forest.n_features_in_ == 5


def test_a_single_class_is_allowed() -> None:
    forest = ForestClassifier(n_estimators=3, random_state=0).fit(
        [[0.0], [1.0], [2.0]], ["only"] * 3
    )

    np.testing.assert_array_equal(forest.predict([[5.0]]), ["only"])
    np.testing.assert_allclose(forest.predict_proba([[5.0]]), [[1.0]])


def test_regressor_output_is_a_float_vector_and_scores_use_the_mixins() -> None:
    features, targets = _regression_problem()
    labels = _classification_problem()[1]

    regressor = ForestRegressor(n_estimators=8, random_state=0).fit(features, targets)
    classifier = ForestClassifier(n_estimators=8, random_state=0).fit(features, labels)

    predictions = regressor.predict(features[:7])
    assert predictions.shape == (7,)
    assert predictions.dtype == np.float64
    assert regressor.score(features, targets) > 0.5
    assert classifier.score(features, labels) > 0.8


def test_fit_does_not_change_its_inputs() -> None:
    features, labels = _classification_problem()
    features_before, labels_before = features.copy(), labels.copy()

    ForestClassifier(n_estimators=5, random_state=0).fit(features, labels)

    np.testing.assert_array_equal(features, features_before)
    np.testing.assert_array_equal(labels, labels_before)


# ---------------------------------------------------------------------------
# Invalid input, unfitted use, and sklearn compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_class", [ForestClassifier, ForestRegressor])
@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"n_estimators": 0}, "n_estimators must be at least 1"),
        ({"n_estimators": 2.5}, "n_estimators must be an integer"),
        ({"n_estimators": True}, "n_estimators must be an integer"),
        ({"bootstrap": "yes"}, "bootstrap must be True or False"),
        ({"oob_score": 1}, "oob_score must be True or False"),
        ({"bootstrap": False, "oob_score": True}, "oob_score needs bootstrap=True"),
        ({"max_depth": 0}, "max_depth must be at least 1"),
        ({"min_samples_split": 1}, "min_samples_split must be at least 2"),
        ({"min_samples_leaf": 0}, "min_samples_leaf must be at least 1"),
        ({"min_impurity_decrease": -1.0}, "min_impurity_decrease must be at least"),
        ({"max_features": "all"}, "max_features must be None"),
        ({"max_features": 0}, "max_features must be at least 1"),
    ],
)
def test_rejects_invalid_hyperparameters(model_class, parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        model_class(**parameters)


def test_classifier_rejects_an_unknown_criterion() -> None:
    with pytest.raises(ValueError, match="criterion must be one of"):
        ForestClassifier(criterion="mse")


def test_hyperparameters_changed_after_construction_are_caught_at_fit() -> None:
    features, labels = _classification_problem()
    with pytest.raises(ValueError, match="n_estimators must be at least 1"):
        ForestClassifier().set_params(n_estimators=-1).fit(features, labels)
    with pytest.raises(ValueError, match="max_depth must be at least 1"):
        ForestClassifier(n_estimators=2).set_params(max_depth=-3).fit(features, labels)


def test_max_features_larger_than_the_data_is_rejected_at_fit() -> None:
    features, labels = _classification_problem()
    with pytest.raises(ValueError, match="max_features must be at most"):
        ForestClassifier(n_estimators=2, max_features=99).fit(features, labels)


def test_rejects_bad_training_data() -> None:
    with pytest.raises(ValueError, match="finite"):
        ForestClassifier(n_estimators=2).fit([[np.nan], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="two-dimensional"):
        ForestClassifier(n_estimators=2).fit([1.0, 2.0], [0, 1])
    with pytest.raises(ValueError, match="one value per observation"):
        ForestClassifier(n_estimators=2).fit([[0.0], [1.0]], [0, 1, 1])
    with pytest.raises(ValueError, match="missing"):
        ForestClassifier(n_estimators=2).fit([[0.0], [1.0]], [1.0, np.nan])
    with pytest.raises(ValueError, match="numeric"):
        ForestRegressor(n_estimators=2).fit([[0.0], [1.0]], ["a", "b"])
    with pytest.raises(ValueError, match="finite"):
        ForestRegressor(n_estimators=2).fit([[0.0], [1.0]], [1.0, np.inf])
    with pytest.raises(ValueError, match="at least 1 observation"):
        ForestClassifier(n_estimators=2).fit(np.empty((0, 2)), [])


@pytest.mark.parametrize("model_class", [ForestClassifier, ForestRegressor])
def test_use_before_fit_raises_runtime_error(model_class) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        model_class().predict([[1.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        ForestClassifier().predict_proba([[1.0]])


def test_predict_rejects_wrong_columns_and_bad_values() -> None:
    forest = ForestClassifier(n_estimators=3, random_state=0).fit(
        [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]], [0, 1, 0]
    )
    with pytest.raises(ValueError, match="must have 2 feature column"):
        forest.predict([[1.0]])
    with pytest.raises(ValueError, match="finite"):
        forest.predict([[1.0, np.nan]])


def test_works_with_sklearn_cloning_and_pipelines() -> None:
    features, labels = _classification_problem()
    model = ForestClassifier(n_estimators=10, max_depth=4, random_state=1)

    assert clone(model).get_params() == model.get_params()
    pipeline = make_pipeline(StandardScaler(), model).fit(features, labels)
    assert pipeline.score(features, labels) > 0.8


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_creates_these_estimators() -> None:
    classifier = create_student_algorithm("random_forest_classifier", n_estimators=7)
    regressor = create_student_algorithm("random_forest_regressor", max_depth=3)

    assert isinstance(classifier, ForestClassifier)
    assert classifier.n_estimators == 7
    assert isinstance(regressor, ForestRegressor)
    assert regressor.max_depth == 3
