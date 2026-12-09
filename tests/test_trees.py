"""Mathematical, comparison, and failure tests for the CART decision trees."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier as SklearnClassifier
from sklearn.tree import DecisionTreeRegressor as SklearnRegressor

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.trees import (
    LEAF,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)

# scikit-learn stores features as 32-bit floats, so thresholds and tie-breaking
# only agree with a 64-bit implementation on values that 32 bits hold exactly.
# These helpers build such data. Every exact comparison below uses them.


def _float32_exact(values: np.ndarray) -> np.ndarray:
    return values.astype(np.float32).astype(np.float64)


def _classification_problem(seed: int = 0, rows: int = 300):
    rng = np.random.default_rng(seed)
    features = _float32_exact(rng.normal(size=(rows, 5)))
    noise = rng.normal(size=rows)
    labels = (features[:, 0] + features[:, 1] ** 2 + noise > 1).astype(int)
    labels = labels + (features[:, 2] > 1)  # three classes: 0, 1, 2
    return features, labels


def _regression_problem(seed: int = 0, rows: int = 300):
    rng = np.random.default_rng(seed)
    features = _float32_exact(rng.normal(size=(rows, 5)))
    targets = features @ np.array([1.0, -2.0, 0.5, 0.0, 0.0])
    return features, _float32_exact(targets + rng.normal(size=rows))


def _gini(counts: np.ndarray) -> float:
    shares = counts / counts.sum()
    return float(1.0 - np.sum(shares**2))


# ---------------------------------------------------------------------------
# Hand-checkable examples
# ---------------------------------------------------------------------------


def test_classifier_single_clean_split_by_hand() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [2.0], [3.0], [4.0]], [0, 0, 1, 1])

    # The best question is x <= 2.5, the midpoint of 2 and 3.
    assert model.node_count_ == 3
    assert model.feature_[0] == 0
    assert model.threshold_[0] == 2.5
    # Root gini = 1 - (0.5^2 + 0.5^2) = 0.5. Both children are pure.
    np.testing.assert_allclose(model.impurity_, [0.5, 0.0, 0.0])
    np.testing.assert_array_equal(model.value_, [[2, 2], [2, 0], [0, 2]])
    np.testing.assert_allclose(model.feature_importances_, [1.0])
    np.testing.assert_array_equal(model.predict([[0.0], [2.5], [2.6]]), [0, 0, 1])


def test_gini_and_entropy_values_by_hand() -> None:
    features = [[1.0], [2.0], [3.0], [4.0]]
    labels = [0, 0, 0, 1]

    gini = DecisionTreeClassifier(criterion="gini").fit(features, labels)
    entropy = DecisionTreeClassifier(criterion="entropy").fit(features, labels)

    # Gini = 1 - (0.75^2 + 0.25^2) = 0.375.
    assert gini.impurity_[0] == pytest.approx(0.375)
    # Entropy = -(0.75 log2 0.75 + 0.25 log2 0.25), in bits.
    expected = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    assert entropy.impurity_[0] == pytest.approx(expected)
    # Isolating the single class-1 row at x <= 3.5 makes both children pure.
    assert gini.threshold_[0] == 3.5
    assert entropy.threshold_[0] == 3.5


def test_regressor_split_and_leaf_means_by_hand() -> None:
    model = DecisionTreeRegressor().fit(
        [[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]], [1.0, 1.0, 1.0, 5.0, 5.0, 5.0]
    )

    # Root variance: mean 3, deviations of +-2 everywhere, so variance 4.
    assert model.impurity_[0] == pytest.approx(4.0)
    assert model.threshold_[0] == 6.5  # midpoint of 3 and 10
    np.testing.assert_allclose(model.value_[:, 0], [3.0, 1.0, 5.0])
    np.testing.assert_allclose(model.predict([[0.0], [6.5], [6.6]]), [1.0, 1.0, 5.0])


def test_xor_needs_a_split_that_does_not_reduce_impurity() -> None:
    features = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    labels = np.array([0, 1, 1, 0])

    model = DecisionTreeClassifier().fit(features, labels)

    # No single question helps (impurity stays 0.5), yet two questions solve it.
    assert model.depth_ == 2
    np.testing.assert_array_equal(model.predict(features), labels)


def test_thresholds_fall_between_distinct_values_only() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [1.0], [2.0], [2.0]], [0, 0, 1, 1])
    assert model.threshold_[0] == 1.5

    # No feature varies, so no question exists: the tree is one leaf.
    constant = DecisionTreeClassifier().fit([[3.0], [3.0], [3.0]], [0, 1, 0])
    assert constant.node_count_ == 1
    np.testing.assert_array_equal(constant.predict([[3.0]]), [0])


def test_a_single_class_is_one_leaf_that_always_predicts_it() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [2.0]], ["only", "only"])

    assert model.node_count_ == 1
    np.testing.assert_array_equal(model.predict([[5.0]]), ["only"])
    np.testing.assert_allclose(model.predict_proba([[5.0]]), [[1.0]])


def test_a_leaf_value_is_a_mean_and_ties_go_to_the_first_class() -> None:
    # Two classes with equal counts in the one leaf: the first class wins.
    model = DecisionTreeClassifier(max_depth=1).fit([[1.0], [1.0]], [1, 0])
    np.testing.assert_array_equal(model.predict([[1.0]]), [0])

    mean_model = DecisionTreeRegressor(max_depth=1).fit([[1.0], [1.0]], [2.0, 4.0])
    np.testing.assert_allclose(mean_model.predict([[1.0]]), [3.0])


# ---------------------------------------------------------------------------
# Core computations: independent brute-force check of every split
# ---------------------------------------------------------------------------


def _best_weighted_gini(rows: np.ndarray, labels: np.ndarray, min_leaf: int) -> float:
    """Brute force: try every feature and every midpoint, return the best score."""

    best = np.inf
    n_classes = labels.max() + 1
    for feature in range(rows.shape[1]):
        values = np.unique(rows[:, feature])
        for low, high in zip(values[:-1], values[1:], strict=True):
            left = rows[:, feature] <= (low + high) / 2.0
            if left.sum() < min_leaf or (~left).sum() < min_leaf:
                continue
            score = sum(
                side.sum() * _gini(np.bincount(labels[side], minlength=n_classes))
                for side in (left, ~left)
            )
            best = min(best, score / len(labels))
    return float(best)


def _check_every_split_is_optimal(
    model: DecisionTreeClassifier, features: np.ndarray, labels: np.ndarray, min_leaf
) -> int:
    """Walk the tree; assert each internal node's split is the best possible."""

    checked = 0
    stack = [(0, np.arange(len(labels)))]
    while stack:
        node, rows = stack.pop()
        if model.children_left_[node] == LEAF:
            continue
        feature, threshold = model.feature_[node], model.threshold_[node]
        left = features[rows, feature] <= threshold
        sides = (left, ~left)
        counts = [np.bincount(labels[rows[side]], minlength=3) for side in sides]
        chosen = (
            sum(side.sum() * _gini(c) for side, c in zip(sides, counts, strict=True))
            / rows.size
        )
        best = _best_weighted_gini(features[rows], labels[rows], min_leaf)
        assert chosen == pytest.approx(best, abs=1e-12)
        checked += 1
        stack.append((model.children_left_[node], rows[left]))
        stack.append((model.children_right_[node], rows[~left]))
    return checked


@pytest.mark.parametrize("min_leaf", [1, 5])
def test_every_split_of_a_fully_grown_tree_is_optimal(min_leaf: int) -> None:
    features, labels = _classification_problem(seed=3, rows=70)
    model = DecisionTreeClassifier(min_samples_leaf=min_leaf).fit(features, labels)

    assert _check_every_split_is_optimal(model, features, labels, min_leaf) > 5


def test_tree_arrays_are_consistent() -> None:
    features, labels = _classification_problem(seed=1)
    model = DecisionTreeClassifier(max_depth=4).fit(features, labels)

    internal = model.children_left_ != LEAF
    assert model.node_count_ == model.value_.shape[0] == model.feature_.size
    assert model.n_leaves_ == int(np.sum(~internal))
    # A binary tree has one more leaf than internal nodes.
    assert model.n_leaves_ == int(np.sum(internal)) + 1
    assert model.n_node_samples_[0] == len(labels)
    # Samples are conserved: children split their parent's rows exactly.
    left, right = model.children_left_[internal], model.children_right_[internal]
    np.testing.assert_array_equal(
        model.n_node_samples_[internal],
        model.n_node_samples_[left] + model.n_node_samples_[right],
    )
    np.testing.assert_array_equal(model.value_.sum(axis=1), model.n_node_samples_)
    # Depth-first numbering: a left child directly follows its parent.
    np.testing.assert_array_equal(left, np.flatnonzero(internal) + 1)
    assert model.get_depth() == model.depth_ <= 4


def test_importances_sum_to_one_and_ignore_unused_features() -> None:
    rng = np.random.default_rng(2)
    informative = rng.normal(size=(200, 1))
    features = np.hstack([informative, rng.normal(size=(200, 2))])
    labels = (informative[:, 0] > 0).astype(int)

    model = DecisionTreeClassifier(max_depth=1).fit(features, labels)

    np.testing.assert_allclose(model.feature_importances_, [1.0, 0.0, 0.0])
    assert model.feature_importances_.sum() == pytest.approx(1.0)
    # A one-leaf tree never splits, so there is no importance to share.
    stump = DecisionTreeClassifier().fit([[1.0], [1.0]], [0, 1])
    np.testing.assert_array_equal(stump.feature_importances_, [0.0])


def test_apply_returns_leaves_and_matches_manual_traversal() -> None:
    features, labels = _classification_problem()
    model = DecisionTreeClassifier(max_depth=3).fit(features, labels)

    leaves = model.apply(features)

    assert np.all(model.children_left_[leaves] == LEAF)
    for row in range(10):
        node = 0
        while model.children_left_[node] != LEAF:
            go_left = features[row, model.feature_[node]] <= model.threshold_[node]
            node = (
                model.children_left_[node] if go_left else model.children_right_[node]
            )
        assert leaves[row] == node


# ---------------------------------------------------------------------------
# Hyperparameter behaviour
# ---------------------------------------------------------------------------


def test_max_depth_limits_depth_and_unlimited_memorizes() -> None:
    features, labels = _classification_problem()

    shallow = DecisionTreeClassifier(max_depth=2).fit(features, labels)
    full = DecisionTreeClassifier().fit(features, labels)

    assert shallow.depth_ <= 2
    assert full.depth_ > shallow.depth_
    # Distinct continuous rows can be separated completely.
    assert np.mean(full.predict(features) == labels) == 1.0
    assert np.mean(shallow.predict(features) == labels) < 1.0


def test_min_samples_leaf_and_split_are_respected() -> None:
    features, labels = _classification_problem()

    leafy = DecisionTreeClassifier(min_samples_leaf=20).fit(features, labels)
    leaves = leafy.children_left_ == LEAF
    assert leafy.n_node_samples_[leaves].min() >= 20

    split = DecisionTreeClassifier(min_samples_split=50).fit(features, labels)
    internal = split.children_left_ != LEAF
    assert split.n_node_samples_[internal].min() >= 50


def test_min_impurity_decrease_can_prevent_all_splits() -> None:
    features, labels = _classification_problem()

    huge = DecisionTreeClassifier(min_impurity_decrease=10.0).fit(features, labels)
    small = DecisionTreeClassifier(min_impurity_decrease=0.01).fit(features, labels)
    plain = DecisionTreeClassifier().fit(features, labels)

    assert huge.node_count_ == 1
    assert 1 < small.node_count_ < plain.node_count_


def test_regression_hyperparameters_limit_the_tree() -> None:
    features, targets = _regression_problem()

    assert DecisionTreeRegressor(max_depth=3).fit(features, targets).depth_ <= 3
    leafy = DecisionTreeRegressor(min_samples_leaf=15).fit(features, targets)
    assert leafy.n_node_samples_[leafy.children_left_ == LEAF].min() >= 15
    full = DecisionTreeRegressor().fit(features, targets)
    np.testing.assert_allclose(full.predict(features), targets)


# ---------------------------------------------------------------------------
# Comparison with a trusted library
# ---------------------------------------------------------------------------


def _same_structure(ours, trusted) -> bool:
    tree = trusted.tree_
    internal = tree.feature >= 0
    return (
        ours.node_count_ == tree.node_count
        and np.array_equal(ours.feature_[internal], tree.feature[internal])
        and np.array_equal(ours.children_left_, tree.children_left)
        and np.array_equal(ours.children_right_, tree.children_right)
        and np.array_equal(ours.threshold_[internal], tree.threshold[internal])
        and np.array_equal(ours.n_node_samples_, tree.n_node_samples)
    )


# Shallow trees on continuous data have a unique best split at every node, so the
# whole tree must match exactly. Deep trees end in tiny nodes where two features can
# separate the same rows equally well; scikit-learn then breaks the tie with a
# random feature order and we choose the lowest index, so only the optimality test
# above (not an exact match) applies to them.


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("depth", [1, 2])
def test_classifier_matches_scikit_learn_exactly(
    criterion: str, seed: int, depth: int
) -> None:
    features, labels = _classification_problem(seed)

    ours = DecisionTreeClassifier(criterion=criterion, max_depth=depth).fit(
        features, labels
    )
    trusted = SklearnClassifier(
        criterion=criterion, max_depth=depth, random_state=0
    ).fit(features, labels)

    assert _same_structure(ours, trusted)
    np.testing.assert_allclose(ours.impurity_, trusted.tree_.impurity, atol=1e-12)
    np.testing.assert_array_equal(ours.predict(features), trusted.predict(features))
    np.testing.assert_allclose(
        ours.predict_proba(features), trusted.predict_proba(features), atol=1e-12
    )
    np.testing.assert_allclose(
        ours.feature_importances_, trusted.feature_importances_, atol=1e-12
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("settings", [{"max_depth": 3}, {"min_samples_leaf": 20}])
def test_regressor_matches_scikit_learn_exactly(seed: int, settings: dict) -> None:
    features, targets = _regression_problem(seed)

    ours = DecisionTreeRegressor(**settings).fit(features, targets)
    trusted = SklearnRegressor(random_state=0, **settings).fit(features, targets)

    assert _same_structure(ours, trusted)
    np.testing.assert_allclose(ours.value_[:, 0], trusted.tree_.value[:, 0, 0])
    np.testing.assert_allclose(ours.impurity_, trusted.tree_.impurity, atol=1e-10)
    np.testing.assert_allclose(
        ours.predict(features), trusted.predict(features), atol=1e-10
    )
    np.testing.assert_allclose(
        ours.feature_importances_, trusted.feature_importances_, atol=1e-10
    )


def test_fully_grown_trees_agree_with_scikit_learn_on_training_data() -> None:
    features, labels = _classification_problem()
    _, targets = _regression_problem()

    ours = DecisionTreeClassifier().fit(features, labels)
    trusted = SklearnClassifier(random_state=0).fit(features, labels)
    regressor = DecisionTreeRegressor().fit(features, targets)

    # Both memorize the training data, so they agree there even if tiny ties
    # make the trees differ in shape.
    np.testing.assert_array_equal(ours.predict(features), trusted.predict(features))
    assert ours.impurity_[0] == pytest.approx(trusted.tree_.impurity[0])
    np.testing.assert_allclose(regressor.predict(features), targets)


# ---------------------------------------------------------------------------
# Output contracts
# ---------------------------------------------------------------------------


def test_string_labels_probabilities_and_shapes() -> None:
    features, labels = _classification_problem()
    names = np.array(["low", "mid", "high"])[labels]

    model = DecisionTreeClassifier(max_depth=3).fit(features, names)
    probabilities = model.predict_proba(features)

    np.testing.assert_array_equal(model.classes_, ["high", "low", "mid"])
    assert probabilities.shape == (len(names), 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert model.predict(features).shape == names.shape
    assert set(model.predict(features)) <= {"low", "mid", "high"}
    assert model.n_features_in_ == 5


def test_regressor_output_is_a_float_vector() -> None:
    features, targets = _regression_problem()

    predictions = (
        DecisionTreeRegressor(max_depth=3).fit(features, targets).predict(features[:7])
    )

    assert predictions.shape == (7,)
    assert predictions.dtype == np.float64


def test_scores_come_from_the_scikit_learn_mixins() -> None:
    features, labels = _classification_problem()
    features_r, targets = _regression_problem()

    assert DecisionTreeClassifier().fit(features, labels).score(features, labels) == 1.0
    assert DecisionTreeRegressor().fit(features_r, targets).score(
        features_r, targets
    ) == pytest.approx(1.0)


def test_fit_does_not_change_its_inputs() -> None:
    features, labels = _classification_problem()
    features_before, labels_before = features.copy(), labels.copy()

    DecisionTreeClassifier().fit(features, labels)

    np.testing.assert_array_equal(features, features_before)
    np.testing.assert_array_equal(labels, labels_before)


def test_trees_ignore_feature_scaling() -> None:
    features, labels = _classification_problem()

    plain = DecisionTreeClassifier(max_depth=3).fit(features, labels)
    scaled = make_pipeline(StandardScaler(), DecisionTreeClassifier(max_depth=3)).fit(
        features, labels
    )

    np.testing.assert_array_equal(plain.predict(features), scaled.predict(features))


# ---------------------------------------------------------------------------
# Randomness
# ---------------------------------------------------------------------------


def _wide_problem():
    rng = np.random.default_rng(5)
    features = rng.normal(size=(200, 8))
    labels = (features[:, 0] + features[:, 4] - features[:, 6] > 0).astype(int)
    return features, labels


def test_without_max_features_there_is_no_randomness() -> None:
    features, labels = _classification_problem()

    first = DecisionTreeClassifier(random_state=1).fit(features, labels)
    second = DecisionTreeClassifier(random_state=2).fit(features, labels)

    np.testing.assert_array_equal(first.feature_, second.feature_)
    np.testing.assert_array_equal(first.threshold_, second.threshold_)


def test_same_seed_gives_the_same_tree_with_feature_subsampling() -> None:
    features, labels = _wide_problem()

    first = DecisionTreeClassifier(max_features=2, random_state=7).fit(features, labels)
    second = DecisionTreeClassifier(max_features=2, random_state=7).fit(
        features, labels
    )
    other = DecisionTreeClassifier(max_features=2, random_state=8).fit(features, labels)

    np.testing.assert_array_equal(first.feature_, second.feature_)
    np.testing.assert_array_equal(first.threshold_, second.threshold_)
    assert not np.array_equal(first.feature_, other.feature_)


def test_repeated_fits_with_one_seed_are_identical() -> None:
    features, labels = _wide_problem()
    model = DecisionTreeClassifier(max_features="sqrt", random_state=4)

    first = model.fit(features, labels).feature_.copy()
    second = model.fit(features, labels).feature_.copy()

    np.testing.assert_array_equal(first, second)


def test_fitting_never_touches_numpy_global_random_state() -> None:
    features, labels = _wide_problem()
    np.random.seed(11)
    before = np.random.get_state()[1].copy()

    DecisionTreeClassifier(max_features=2).fit(features, labels)

    np.testing.assert_array_equal(np.random.get_state()[1], before)


@pytest.mark.parametrize(
    ("setting", "expected"), [(None, 8), ("sqrt", 2), ("log2", 3), (4, 4)]
)
def test_max_features_choices_limit_every_split_search(setting, expected) -> None:
    model = DecisionTreeClassifier()
    assert model._resolve_max_features(setting, 8) == expected


def test_max_features_larger_than_the_data_is_rejected_at_fit() -> None:
    features, labels = _wide_problem()
    with pytest.raises(ValueError, match="max_features must be at most"):
        DecisionTreeClassifier(max_features=99).fit(features, labels)


# ---------------------------------------------------------------------------
# Invalid input, unfitted use, and sklearn compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"criterion": "mse"}, "criterion must be one of"),
        ({"max_depth": 0}, "max_depth must be at least 1"),
        ({"max_depth": 2.5}, "max_depth must be an integer"),
        ({"max_depth": True}, "max_depth must be an integer"),
        ({"min_samples_split": 1}, "min_samples_split must be at least 2"),
        ({"min_samples_leaf": 0}, "min_samples_leaf must be at least 1"),
        ({"min_impurity_decrease": -0.1}, "min_impurity_decrease must be at least"),
        ({"max_features": "all"}, "max_features must be None"),
        ({"max_features": 0}, "max_features must be at least 1"),
    ],
)
def test_classifier_rejects_invalid_hyperparameters(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        DecisionTreeClassifier(**parameters)


def test_regressor_rejects_classification_criteria() -> None:
    with pytest.raises(ValueError, match="criterion must be one of"):
        DecisionTreeRegressor(criterion="gini")


def test_hyperparameters_changed_after_construction_are_caught_at_fit() -> None:
    model = DecisionTreeClassifier().set_params(max_depth=-3)
    with pytest.raises(ValueError, match="max_depth must be at least 1"):
        model.fit([[0.0], [1.0]], [0, 1])


def test_rejects_bad_training_data() -> None:
    with pytest.raises(ValueError, match="finite"):
        DecisionTreeClassifier().fit([[np.nan], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="two-dimensional"):
        DecisionTreeClassifier().fit([1.0, 2.0], [0, 1])
    with pytest.raises(ValueError, match="one value per observation"):
        DecisionTreeClassifier().fit([[0.0], [1.0]], [0, 1, 1])
    with pytest.raises(ValueError, match="missing"):
        DecisionTreeClassifier().fit([[0.0], [1.0]], [1.0, np.nan])
    with pytest.raises(ValueError, match="numeric"):
        DecisionTreeRegressor().fit([[0.0], [1.0]], ["a", "b"])
    with pytest.raises(ValueError, match="finite"):
        DecisionTreeRegressor().fit([[0.0], [1.0]], [1.0, np.inf])
    with pytest.raises(ValueError, match="at least 1 observation"):
        DecisionTreeClassifier().fit(np.empty((0, 2)), [])


@pytest.mark.parametrize("model_class", [DecisionTreeClassifier, DecisionTreeRegressor])
def test_use_before_fit_raises_runtime_error(model_class) -> None:
    model = model_class()
    for method in ("predict", "apply"):
        with pytest.raises(RuntimeError, match="fit must be called"):
            getattr(model, method)([[1.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.get_depth()
    with pytest.raises(RuntimeError, match="fit must be called"):
        DecisionTreeClassifier().predict_proba([[1.0]])


def test_predict_rejects_the_wrong_number_of_columns() -> None:
    model = DecisionTreeClassifier().fit([[0.0, 1.0], [1.0, 0.0]], [0, 1])
    with pytest.raises(ValueError, match="must have 2 feature column"):
        model.predict([[1.0]])
    with pytest.raises(ValueError, match="finite"):
        model.predict([[1.0, np.nan]])


def test_works_with_sklearn_cloning_and_pipelines() -> None:
    features, labels = _classification_problem()
    model = DecisionTreeClassifier(max_depth=3, random_state=1)

    assert clone(model).get_params() == model.get_params()
    pipeline = make_pipeline(StandardScaler(), model).fit(features, labels)
    assert pipeline.score(features, labels) > 0.7


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_creates_these_estimators() -> None:
    classifier = create_student_algorithm("decision_tree_classifier", max_depth=2)
    regressor = create_student_algorithm("decision_tree_regressor", min_samples_leaf=3)

    assert isinstance(classifier, DecisionTreeClassifier)
    assert classifier.max_depth == 2
    assert isinstance(regressor, DecisionTreeRegressor)
    assert regressor.min_samples_leaf == 3
