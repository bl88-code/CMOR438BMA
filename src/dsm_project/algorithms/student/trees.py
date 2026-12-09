"""CART decision trees for classification and regression.

Idea
----
A tree repeatedly asks one yes/no question about one feature, such as
``x[3] <= 2.5``, and sends each observation left (yes) or right (no). It stops
asking after some questions and stores a prediction in each final node, called
a **leaf**. This module implements CART (Breiman et al., 1984): binary splits
on a single feature chosen greedily to make the children as *pure* as possible.

Impurity
--------
Let a node hold ``n`` observations.

Classification. With ``p_k`` the share of the node's observations in class
``k``::

    gini     = 1 - sum_k p_k^2
    entropy  = -sum_k p_k * log2(p_k)       (bits, with 0 log 0 = 0)

Regression. With ``y_bar`` the node's mean target::

    squared_error = (1 / n) * sum_i (y_i - y_bar)^2     (the node's variance)

Splitting
---------
For a candidate split into a left child (``n_L`` rows) and a right child
(``n_R`` rows), the weighted child impurity is::

    (n_L * impurity_L + n_R * impurity_R) / n

The tree takes the split with the smallest weighted child impurity, which is
the largest impurity decrease. Candidate thresholds for a feature are the
midpoints between neighboring *distinct* sorted values, and the rule is
``x[feature] <= threshold`` goes left. Ties between equally good splits go to
the lowest feature index and then the lowest threshold. A split that does not
reduce impurity is still taken when it is the best valid one, because it can
enable later splits (an XOR pattern needs this).

A node becomes a leaf when any of these holds: it is pure (impurity at most
machine epsilon); it is at ``max_depth``; it has fewer than
``min_samples_split`` rows or fewer than ``2 * min_samples_leaf`` rows; or no
valid split decreases the impurity by at least ``min_impurity_decrease``. That
decrease is measured on the whole training set::

    (n / N) * (impurity - weighted_child_impurity)        N = all training rows

Leaves and prediction
---------------------
A classification leaf stores class counts. ``predict_proba`` returns the
counts as shares and ``predict`` returns the most common class, with ties going
to the first class in ``classes_`` order. A regression leaf stores the mean
target. Nodes are numbered in depth-first order (root 0, left subtree before
right subtree) and stored in flat arrays, as in scikit-learn.

Feature importance
------------------
``feature_importances_[j]`` is the total weighted impurity decrease of every
split on feature ``j``, scaled to sum to 1 (all zeros if the tree never
splits).

Randomness
----------
Plain CART is deterministic. Randomness enters only when ``max_features`` is
smaller than the number of features, as a random forest needs: every node then
looks at a random subset of features, driven by ``random_state``. At each node
the features are visited in a random order, and the search stops once
``max_features`` non-constant features have been examined.

Limitations
-----------
Unpruned trees can memorize the training data, so limit ``max_depth`` or raise
``min_samples_leaf``. Splits are axis-aligned, so diagonal boundaries need many
splits. Predictions are piecewise constant, so a regression tree cannot
extrapolate beyond the training targets. Small changes in the data can change
the tree a lot. Thresholds only separate values that differ exactly, so
features that differ by rounding error can create meaningless splits. There is
no cost-complexity pruning, sample weights, or missing-value support.
"""

from __future__ import annotations

from typing import Any, Self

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

LEAF = -1
"""Marker stored in ``children_left_``, ``children_right_`` and ``feature_``."""

_EPSILON = float(np.finfo(np.float64).eps)
"""A node whose impurity is at most this is treated as pure."""

_CLASSIFICATION_CRITERIA = ("gini", "entropy")
_REGRESSION_CRITERIA = ("squared_error",)
_MAX_FEATURES_WORDS = ("sqrt", "log2")


# ---------------------------------------------------------------------------
# Impurity criteria
# ---------------------------------------------------------------------------


class _ClassificationCriterion:
    """Gini or entropy impurity computed from class counts.

    A node's "statistics" are the one-hot rows of its observations. Summing
    them gives the class counts, so every candidate split of a sorted feature
    is scored from cumulative sums.
    """

    def __init__(self, name: str, targets: NDArray[np.intp], n_classes: int) -> None:
        self.name = name
        self.n_classes = n_classes
        self._one_hot = np.zeros((targets.size, n_classes))
        self._one_hot[np.arange(targets.size), targets] = 1.0

    def statistics(self, rows: NDArray[np.intp]) -> NDArray[np.float64]:
        """Return the ``(len(rows), n_classes)`` one-hot rows."""

        return self._one_hot[rows]

    def impurity(
        self, sums: NDArray[np.float64], counts: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the impurity of each group from its class counts.

        ``sums`` has shape ``(groups, n_classes)`` and ``counts`` has shape
        ``(groups,)``.
        """

        shares = sums / counts[:, np.newaxis]
        if self.name == "gini":
            return 1.0 - np.sum(shares * shares, axis=1)
        positive = shares > 0.0
        logs = np.log2(np.where(positive, shares, 1.0))
        return -np.sum(np.where(positive, shares * logs, 0.0), axis=1)

    def leaf_value(
        self, rows: NDArray[np.intp], statistics: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the class counts of a leaf."""

        return statistics.sum(axis=0)


class _RegressionCriterion:
    """Squared-error (variance) impurity computed from running sums.

    Each node's statistics are the centered targets ``y - mean`` and their
    squares. Centering before summing keeps the variance accurate when the
    targets are large compared with their spread.
    """

    name = "squared_error"

    def __init__(self, targets: NDArray[np.float64]) -> None:
        self._targets = targets

    def statistics(self, rows: NDArray[np.intp]) -> NDArray[np.float64]:
        """Return ``(len(rows), 2)`` rows of ``[y - mean, (y - mean)^2]``."""

        centered = self._targets[rows] - self._targets[rows].mean()
        return np.column_stack([centered, centered * centered])

    def impurity(
        self, sums: NDArray[np.float64], counts: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the variance of each group from its sums of ``y`` and ``y^2``."""

        mean = sums[:, 0] / counts
        return np.maximum(sums[:, 1] / counts - mean * mean, 0.0)

    def leaf_value(
        self, rows: NDArray[np.intp], statistics: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the mean target of a leaf, as a length-1 array."""

        return np.array([self._targets[rows].mean()])


# ---------------------------------------------------------------------------
# Tree growing
# ---------------------------------------------------------------------------


def _best_split_for_feature(
    values: NDArray[np.float64],
    statistics: NDArray[np.float64],
    criterion: _ClassificationCriterion | _RegressionCriterion,
    min_samples_leaf: int,
) -> tuple[float, float] | None:
    """Return ``(weighted_child_impurity, threshold)`` for the best split.

    Returns ``None`` when the feature offers no valid split, meaning every
    value is the same or ``min_samples_leaf`` cannot be met.
    """

    n = values.size
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    left_sums = np.cumsum(statistics[order], axis=0)[:-1]
    right_sums = statistics.sum(axis=0) - left_sums
    left_counts = np.arange(1, n, dtype=float)
    right_counts = n - left_counts

    valid = (
        (sorted_values[:-1] < sorted_values[1:])
        & (left_counts >= min_samples_leaf)
        & (right_counts >= min_samples_leaf)
    )
    if not valid.any():
        return None

    scores = (
        left_counts * criterion.impurity(left_sums, left_counts)
        + right_counts * criterion.impurity(right_sums, right_counts)
    ) / n
    scores = np.where(valid, scores, np.inf)
    position = int(np.argmin(scores))  # first minimum: the lowest threshold

    low, high = sorted_values[position], sorted_values[position + 1]
    threshold = low + (high - low) / 2.0
    if threshold >= high:  # neighbors are adjacent floats; stay left of `high`
        threshold = low
    return float(scores[position]), float(threshold)


class _TreeArrays:
    """Growable lists that become the fitted tree's flat arrays."""

    def __init__(self) -> None:
        self.left: list[int] = []
        self.right: list[int] = []
        self.feature: list[int] = []
        self.threshold: list[float] = []
        self.value: list[NDArray[np.float64]] = []
        self.impurity: list[float] = []
        self.n_samples: list[int] = []
        self.depth: list[int] = []

    def add(
        self,
        value: NDArray[np.float64],
        impurity: float,
        n_samples: int,
        depth: int,
    ) -> int:
        """Append a leaf-like node and return its index."""

        self.left.append(LEAF)
        self.right.append(LEAF)
        self.feature.append(LEAF)
        self.threshold.append(np.nan)
        self.value.append(value)
        self.impurity.append(impurity)
        self.n_samples.append(n_samples)
        self.depth.append(depth)
        return len(self.left) - 1


def _grow_tree(
    features: NDArray[np.float64],
    criterion: _ClassificationCriterion | _RegressionCriterion,
    *,
    max_depth: int | None,
    min_samples_split: int,
    min_samples_leaf: int,
    min_impurity_decrease: float,
    max_features: int,
    rng: np.random.Generator,
) -> _TreeArrays:
    """Grow a tree depth-first and return its node arrays."""

    n_total, n_features = features.shape
    tree = _TreeArrays()
    # Each stack entry: (rows, depth, parent index, side). Pushing the right
    # child first means the left child is popped first, so nodes are numbered
    # in depth-first order.
    stack: list[tuple[NDArray[np.intp], int, int, str]] = [
        (np.arange(n_total), 0, -1, "")
    ]
    while stack:
        rows, depth, parent, side = stack.pop()
        statistics = criterion.statistics(rows)
        n = rows.size
        impurity = float(
            criterion.impurity(
                statistics.sum(axis=0, keepdims=True), np.array([float(n)])
            )[0]
        )
        node = tree.add(criterion.leaf_value(rows, statistics), impurity, n, depth)
        if parent >= 0:
            (tree.left if side == "left" else tree.right)[parent] = node

        can_split = (
            impurity > _EPSILON
            and n >= min_samples_split
            and n >= 2 * min_samples_leaf
            and (max_depth is None or depth < max_depth)
        )
        if not can_split:
            continue

        best = _search_splits(
            features[rows],
            statistics,
            criterion,
            min_samples_leaf,
            max_features,
            n_features,
            rng,
        )
        if best is None:
            continue
        child_impurity, threshold, feature = best
        decrease = (n / n_total) * (impurity - child_impurity)
        if decrease < min_impurity_decrease:
            continue

        goes_left = features[rows, feature] <= threshold
        tree.feature[node] = feature
        tree.threshold[node] = threshold
        stack.append((rows[~goes_left], depth + 1, node, "right"))
        stack.append((rows[goes_left], depth + 1, node, "left"))
    return tree


def _search_splits(
    node_features: NDArray[np.float64],
    statistics: NDArray[np.float64],
    criterion: _ClassificationCriterion | _RegressionCriterion,
    min_samples_leaf: int,
    max_features: int,
    n_features: int,
    rng: np.random.Generator,
) -> tuple[float, float, int] | None:
    """Return ``(child_impurity, threshold, feature)`` of the best split.

    With ``max_features == n_features`` every feature is scanned in index
    order. Otherwise features are visited in a random order until
    ``max_features`` non-constant ones have been scanned.
    """

    if max_features >= n_features:
        order = np.arange(n_features)
    else:
        order = rng.permutation(n_features)

    best: tuple[float, float, int] | None = None
    scanned = 0
    for feature in order:
        column = node_features[:, feature]
        if column.min() == column.max():
            continue  # constant at this node: cannot split, does not count
        scanned += 1
        found = _best_split_for_feature(column, statistics, criterion, min_samples_leaf)
        if found is not None and (best is None or found[0] < best[0]):
            best = (found[0], found[1], int(feature))
        if scanned >= max_features:
            break
    return best


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------


class _BaseDecisionTree(BaseEstimator):
    """Hyperparameters, fitted arrays and traversal shared by both trees."""

    _criteria: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        criterion: str,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | str | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.random_state = random_state
        self._checked_parameters()

    def _checked_parameters(self) -> tuple[Any, ...]:
        """Validate hyperparameters, including any changed by ``set_params``."""

        if self.criterion not in self._criteria:
            choices = ", ".join(repr(name) for name in self._criteria)
            raise ValueError(
                f"criterion must be one of {choices}; got {self.criterion!r}"
            )
        max_depth = (
            None
            if self.max_depth is None
            else validate_int(self.max_depth, "max_depth", minimum=1)
        )
        max_features = self.max_features
        if max_features is not None and not isinstance(max_features, str):
            max_features = validate_int(max_features, "max_features", minimum=1)
        elif isinstance(max_features, str) and max_features not in _MAX_FEATURES_WORDS:
            raise ValueError(
                "max_features must be None, a positive integer, 'sqrt' or 'log2'; "
                f"got {max_features!r}"
            )
        return (
            max_depth,
            validate_int(self.min_samples_split, "min_samples_split", minimum=2),
            validate_int(self.min_samples_leaf, "min_samples_leaf", minimum=1),
            validate_float(
                self.min_impurity_decrease, "min_impurity_decrease", minimum=0.0
            ),
            max_features,
        )

    def _resolve_max_features(self, setting: int | str | None, n_features: int) -> int:
        """Turn the ``max_features`` setting into a count for this data."""

        if setting is None:
            return n_features
        if setting == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if setting == "log2":
            return max(1, int(np.log2(n_features)))
        count = int(setting)
        if count > n_features:
            raise ValueError(
                f"max_features must be at most the number of features "
                f"({n_features}); got {count}"
            )
        return count

    def _fit_tree(
        self,
        features: NDArray[np.float64],
        criterion: _ClassificationCriterion | _RegressionCriterion,
    ) -> None:
        """Grow the tree and store its arrays and summary attributes."""

        max_depth, min_split, min_leaf, min_decrease, max_features = (
            self._checked_parameters()
        )
        rng = validate_random_state(self.random_state)
        tree = _grow_tree(
            features,
            criterion,
            max_depth=max_depth,
            min_samples_split=min_split,
            min_samples_leaf=min_leaf,
            min_impurity_decrease=min_decrease,
            max_features=self._resolve_max_features(max_features, features.shape[1]),
            rng=rng,
        )
        self.children_left_ = np.array(tree.left, dtype=np.intp)
        self.children_right_ = np.array(tree.right, dtype=np.intp)
        self.feature_ = np.array(tree.feature, dtype=np.intp)
        self.threshold_ = np.array(tree.threshold, dtype=np.float64)
        self.value_ = np.array(tree.value, dtype=np.float64)
        self.impurity_ = np.array(tree.impurity, dtype=np.float64)
        self.n_node_samples_ = np.array(tree.n_samples, dtype=np.intp)
        self.node_count_ = len(tree.left)
        self.n_leaves_ = int(np.sum(self.children_left_ == LEAF))
        self.depth_ = max(tree.depth)
        self.n_features_in_ = features.shape[1]
        self.feature_importances_ = self._importances()

    def _importances(self) -> NDArray[np.float64]:
        """Return total weighted impurity decrease per feature, summing to 1."""

        totals = np.zeros(self.n_features_in_)
        for node in np.flatnonzero(self.children_left_ != LEAF):
            left, right = self.children_left_[node], self.children_right_[node]
            totals[self.feature_[node]] += (
                self.n_node_samples_[node] * self.impurity_[node]
                - self.n_node_samples_[left] * self.impurity_[left]
                - self.n_node_samples_[right] * self.impurity_[right]
            )
        total = totals.sum()
        return totals / total if total > 0.0 else totals

    def apply(self, features: ArrayLike) -> NDArray[np.intp]:
        """Return the index of the leaf each row ends in.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        ValueError
            If the features are invalid or have the wrong number of columns.
        """

        check_is_fitted(
            self, "children_left_", "feature_", "threshold_", "n_features_in_"
        )
        array = validate_features(features, n_features=self.n_features_in_)
        nodes = np.zeros(array.shape[0], dtype=np.intp)
        active = np.flatnonzero(self.children_left_[nodes] != LEAF)
        while active.size:
            current = nodes[active]
            goes_left = (
                array[active, self.feature_[current]] <= self.threshold_[current]
            )
            nodes[active] = np.where(
                goes_left, self.children_left_[current], self.children_right_[current]
            )
            active = active[self.children_left_[nodes[active]] != LEAF]
        return nodes

    def get_depth(self) -> int:
        """Return the depth of the deepest leaf (a single-leaf tree has depth 0)."""

        check_is_fitted(self, "depth_")
        return int(self.depth_)


class DecisionTreeClassifier(ClassifierMixin, _BaseDecisionTree):
    """CART classification tree.

    Parameters
    ----------
    criterion
        ``"gini"`` or ``"entropy"``.
    max_depth
        ``None`` for no limit, or a positive depth limit. The root has depth 0.
    min_samples_split
        At least 2. Nodes with fewer rows become leaves.
    min_samples_leaf
        At least 1. Every leaf keeps at least this many training rows.
    min_impurity_decrease
        Nonnegative. A split must lower the weighted impurity by at least this
        much, measured on the whole training set.
    max_features
        ``None`` (all features), a positive integer, ``"sqrt"`` or ``"log2"``:
        how many features each node may examine. Smaller values are random.
    random_state
        Seed (nonnegative integer), shared ``numpy.random.Generator`` or
        ``None``. Used only when ``max_features`` is smaller than the number of
        features.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Sorted class labels.
    children_left_, children_right_ : numpy.ndarray of shape (node_count_,)
        Child node indices, or ``-1`` for a leaf.
    feature_ : numpy.ndarray of shape (node_count_,)
        Feature tested at each node, or ``-1`` for a leaf.
    threshold_ : numpy.ndarray of shape (node_count_,)
        Split threshold: ``x[feature] <= threshold`` goes left. ``nan`` at leaves.
    value_ : numpy.ndarray of shape (node_count_, n_classes)
        Training class counts at every node.
    impurity_ : numpy.ndarray of shape (node_count_,)
        Impurity of every node.
    n_node_samples_ : numpy.ndarray of shape (node_count_,)
        Training rows reaching every node.
    node_count_, n_leaves_, depth_ : int
        Tree size summaries.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Normalized total impurity decrease per feature.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> tree = DecisionTreeClassifier().fit([[1.0], [2.0], [3.0], [4.0]], [0, 0, 1, 1])
    >>> float(tree.threshold_[0])
    2.5
    >>> tree.predict([[1.5], [3.5]]).tolist()
    [0, 1]
    """

    _criteria = _CLASSIFICATION_CRITERIA

    def __init__(
        self,
        *,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | str | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=min_impurity_decrease,
            max_features=max_features,
            random_state=random_state,
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow the tree on ``features`` and class ``targets``.

        A single class is allowed: the tree is then one leaf that always
        predicts it.

        Raises
        ------
        ValueError
            If the inputs or hyperparameters are invalid.
        """

        self._checked_parameters()
        array = validate_features(features)
        labels = validate_class_labels(targets, array.shape[0], min_classes=1)
        classes, encoded = np.unique(labels, return_inverse=True)
        self._fit_tree(
            array,
            _ClassificationCriterion(
                self.criterion, encoded.astype(np.intp), classes.size
            ),
        )
        self.classes_ = classes
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return each leaf's class shares, columns in ``classes_`` order."""

        check_is_fitted(self, "value_", "classes_")
        counts = self.value_[self.apply(features)]
        return counts / counts.sum(axis=1, keepdims=True)

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return the most common class of each row's leaf."""

        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]


class DecisionTreeRegressor(RegressorMixin, _BaseDecisionTree):
    """CART regression tree with squared-error impurity.

    Parameters
    ----------
    criterion
        Only ``"squared_error"``.
    max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease
        As for :class:`DecisionTreeClassifier`.
    max_features, random_state
        As for :class:`DecisionTreeClassifier`.

    Attributes
    ----------
    value_ : numpy.ndarray of shape (node_count_, 1)
        Mean training target at every node. All other fitted attributes match
        :class:`DecisionTreeClassifier`, except there is no ``classes_``.

    Examples
    --------
    >>> tree = DecisionTreeRegressor(max_depth=1).fit(
    ...     [[1.0], [2.0], [10.0], [11.0]], [1.0, 1.0, 5.0, 5.0]
    ... )
    >>> tree.predict([[0.0], [20.0]]).tolist()
    [1.0, 5.0]
    """

    _criteria = _REGRESSION_CRITERIA

    def __init__(
        self,
        *,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | str | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=min_impurity_decrease,
            max_features=max_features,
            random_state=random_state,
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow the tree on ``features`` and numeric ``targets``.

        Raises
        ------
        ValueError
            If the inputs or hyperparameters are invalid.
        """

        self._checked_parameters()
        array = validate_features(features)
        values = validate_regression_targets(targets, array.shape[0])
        self._fit_tree(array, _RegressionCriterion(values))
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the mean target of each row's leaf."""

        check_is_fitted(self, "value_")
        return self.value_[self.apply(features), 0]
