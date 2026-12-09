"""Random forests of CART trees for classification and regression.

Idea
----
One deep decision tree fits its training data very closely but changes a lot
when the data change (high variance). A random forest trains many trees that
each see a slightly different version of the problem, then averages them.
Averaging many noisy but unbiased-ish trees cancels much of the noise.

Two sources of difference between trees
---------------------------------------
Bagging (``bootstrap=True``). Each tree trains on a *bootstrap sample*: ``n``
rows drawn **with replacement** from the ``n`` training rows. About 63% of the
distinct rows appear in a given sample; the rest are that tree's
*out-of-bag* rows.

Feature subsampling (``max_features``). At every split, a tree looks at only a
random subset of the features instead of all of them (see ``trees.py``). This
keeps the trees from all choosing the same strong feature first, so they are
less alike and averaging helps more.

Prediction
----------
Classification. Each tree gives class shares for a row (the class counts in the
leaf it lands in, scaled to sum to 1). The forest averages the shares over the
``T`` trees::

    P(class c | x) = (1 / T) * sum_t P_t(class c | x)

and ``predict`` returns the class with the largest average, with exact ties
going to the first class in ``classes_`` order.

Regression. The forest prediction is the average of the trees' predictions::

    y_hat(x) = (1 / T) * sum_t y_hat_t(x)

Feature importance
------------------
``feature_importances_`` is the average of the trees' impurity-based importances
(see ``trees.py``), rescaled to sum to 1. Impurity importances favor features
with many distinct values and can mislead when features are correlated; treat
them as a rough guide.

Out-of-bag estimate
-------------------
With ``bootstrap=True`` and ``oob_score=True``, every training row is predicted
using only the trees that did *not* see it in their bootstrap sample. Scoring
those predictions (accuracy for classification, R squared for regression) gives
a validation-style estimate without holding out any data. Rows that every tree
happened to see are left out of the score.

Randomness
----------
``random_state`` (a nonnegative integer or a ``numpy.random.Generator``) seeds
one generator. From it the forest first draws one seed per tree. Tree ``i``
then builds its own generator ``numpy.random.default_rng(estimator_seeds_[i])``
and uses it, in this order, for (1) its bootstrap sample, which is
``rng_i.integers(0, n, size=n)``, and (2) the same generator is handed to the
tree for its feature subsampling. A fixed ``random_state`` therefore always
gives the same forest. With ``bootstrap=False`` and ``max_features=None`` there
is no randomness left, so every tree is identical to a single CART tree.

Limitations
-----------
Hundreds of deep trees take more time and memory than one tree, and a forest is
much harder to read than a single tree. Averaging trees cannot predict outside
the range of the training targets (regression). Impurity importances are biased
as described above. There is no sample weighting, class weighting, or
missing-value support.
"""

from __future__ import annotations

from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)
from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_class_labels,
    validate_features,
    validate_int,
    validate_random_state,
    validate_regression_targets,
)

_MAX_SEED = int(np.iinfo(np.int32).max)
"""Tree seeds are drawn below this bound."""


def _check_bool(value: object, name: str) -> bool:
    """Return ``value`` if it is a real ``bool``, otherwise raise ``ValueError``."""

    if not isinstance(value, bool | np.bool_):
        raise ValueError(f"{name} must be True or False; got {value!r}")
    return bool(value)


class _BaseForest(BaseEstimator):
    """Hyperparameters and tree-growing loop shared by both forests."""

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | str | None = None,
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state

    def _new_tree(self, random_state: int | np.random.Generator | None) -> Any:
        """Return an unfitted tree with the forest's settings."""

        raise NotImplementedError

    def _checked_parameters(self) -> int:
        """Validate hyperparameters, including any changed by ``set_params``.

        The tree settings are checked by building a probe tree, so the forest
        reports the same errors a single tree would.
        """

        n_estimators = validate_int(self.n_estimators, "n_estimators", minimum=1)
        bootstrap = _check_bool(self.bootstrap, "bootstrap")
        oob_score = _check_bool(self.oob_score, "oob_score")
        if oob_score and not bootstrap:
            raise ValueError(
                "oob_score needs bootstrap=True, because without resampling "
                "every tree sees every row"
            )
        self._new_tree(None)
        return n_estimators

    def _grow_forest(
        self,
        features: NDArray[np.float64],
        targets: NDArray[Any],
        on_out_of_bag: Any,
    ) -> None:
        """Fit every tree on its own sample and store the forest.

        ``on_out_of_bag(tree, rows_mask)`` is called for each tree when
        ``oob_score`` is on, with a boolean mask of the rows the tree never saw.
        """

        n_estimators = self._checked_parameters()
        generator = validate_random_state(self.random_state)
        seeds = generator.integers(0, _MAX_SEED, size=n_estimators)
        n_rows = features.shape[0]

        trees = []
        for seed in seeds:
            tree_generator = np.random.default_rng(int(seed))
            if self.bootstrap:
                rows = tree_generator.integers(0, n_rows, size=n_rows)
            else:
                rows = np.arange(n_rows)
            tree = self._new_tree(tree_generator).fit(features[rows], targets[rows])
            trees.append(tree)
            if self.oob_score:
                out_of_bag = np.ones(n_rows, dtype=bool)
                out_of_bag[rows] = False
                if out_of_bag.any():  # a sample can happen to contain every row
                    on_out_of_bag(tree, out_of_bag)

        self.estimators_ = trees
        self.estimator_seeds_ = seeds.astype(np.int64)
        self.n_features_in_ = features.shape[1]
        importances = np.mean([tree.feature_importances_ for tree in trees], axis=0)
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0.0 else importances

    def _validated_queries(self, features: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "estimators_", "n_features_in_")
        return validate_features(features, n_features=self.n_features_in_)


class ForestClassifier(ClassifierMixin, _BaseForest):
    """Random forest classifier built from :class:`DecisionTreeClassifier`.

    Parameters
    ----------
    n_estimators
        Number of trees, at least 1.
    criterion
        ``"gini"`` or ``"entropy"``, passed to every tree.
    max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease
        Tree stopping rules, passed to every tree (see
        :class:`~dsm_project.algorithms.student.trees.DecisionTreeClassifier`).
    max_features
        Features each split may examine: ``"sqrt"`` (default), ``"log2"``,
        a positive integer, or ``None`` for all features.
    bootstrap
        Train each tree on a bootstrap sample (``True``) or on all rows.
    oob_score
        Also compute ``oob_score_`` (requires ``bootstrap=True``).
    random_state
        Seed (nonnegative integer), shared ``numpy.random.Generator`` or
        ``None`` (unseeded).

    Attributes
    ----------
    estimators_ : list of DecisionTreeClassifier
        The fitted trees.
    classes_ : numpy.ndarray
        Sorted class labels.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Mean tree importance, summing to 1.
    estimator_seeds_ : numpy.ndarray of shape (n_estimators,)
        The seed each tree's generator was built from.
    oob_score_ : float
        Out-of-bag accuracy. Only present when ``oob_score=True``.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(60, 3))
    >>> y = (X[:, 0] > 0).astype(int)
    >>> forest = ForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    >>> forest.predict(X[:3]).shape
    (3,)
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | str | None = "sqrt",
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=min_impurity_decrease,
            max_features=max_features,
            bootstrap=bootstrap,
            oob_score=oob_score,
            random_state=random_state,
        )
        self.criterion = criterion
        self._checked_parameters()

    def _new_tree(
        self, random_state: int | np.random.Generator | None
    ) -> DecisionTreeClassifier:
        return DecisionTreeClassifier(
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_impurity_decrease=self.min_impurity_decrease,
            max_features=self.max_features,
            random_state=random_state,
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow the forest on ``features`` and class ``targets``.

        A single class is allowed: every tree is then one leaf.

        Raises
        ------
        ValueError
            If the inputs or hyperparameters are invalid, or ``oob_score`` is on
            and no row was left out of any tree's sample.
        """

        self._checked_parameters()
        array = validate_features(features)
        labels = validate_class_labels(targets, array.shape[0], min_classes=1)
        classes, encoded = np.unique(labels, return_inverse=True)
        encoded = encoded.astype(np.intp)
        n_rows = array.shape[0]
        votes = np.zeros((n_rows, classes.size))
        counts = np.zeros(n_rows)

        def collect(tree: DecisionTreeClassifier, left_out: NDArray[np.bool_]) -> None:
            votes[left_out] += self._tree_probabilities(
                tree, array[left_out], classes.size
            )
            counts[left_out] += 1

        self._grow_forest(array, encoded, collect)
        self.classes_ = classes
        if self.oob_score:
            covered = counts > 0
            if not covered.any():
                raise ValueError(
                    "no training row was left out of any bootstrap sample; "
                    "increase n_estimators to compute oob_score_"
                )
            predicted = np.argmax(votes[covered], axis=1)
            self.oob_score_ = float(np.mean(predicted == encoded[covered]))
        return self

    @staticmethod
    def _tree_probabilities(
        tree: DecisionTreeClassifier, features: NDArray[np.float64], n_classes: int
    ) -> NDArray[np.float64]:
        """Return a tree's class shares on the forest's full class list.

        A tree trained on a bootstrap sample may never have seen some class, so
        its own ``classes_`` can be a subset. Missing classes get share 0.
        """

        shares = np.zeros((features.shape[0], n_classes))
        shares[:, tree.classes_] = tree.predict_proba(features)
        return shares

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the trees' class shares averaged, in ``classes_`` order."""

        check_is_fitted(self, "classes_")
        array = self._validated_queries(features)
        total = np.zeros((array.shape[0], self.classes_.size))
        for tree in self.estimators_:
            total += self._tree_probabilities(tree, array, self.classes_.size)
        return total / len(self.estimators_)

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return the class with the largest average share."""

        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]


class ForestRegressor(RegressorMixin, _BaseForest):
    """Random forest regressor built from :class:`DecisionTreeRegressor`.

    Parameters
    ----------
    n_estimators, max_depth, min_samples_split, min_samples_leaf,
    min_impurity_decrease, bootstrap, oob_score, random_state
        As for :class:`ForestClassifier`.
    max_features
        Features each split may examine: ``None`` (default, all features),
        ``"sqrt"``, ``"log2"`` or a positive integer.

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
        The fitted trees.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Mean tree importance, summing to 1.
    estimator_seeds_ : numpy.ndarray of shape (n_estimators,)
        The seed each tree's generator was built from.
    oob_score_ : float
        Out-of-bag R squared. Only present when ``oob_score=True``.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(60, 3))
    >>> y = 2.0 * X[:, 0]
    >>> forest = ForestRegressor(n_estimators=10, random_state=0).fit(X, y)
    >>> forest.predict(X[:3]).shape
    (3,)
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | str | None = None,
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=min_impurity_decrease,
            max_features=max_features,
            bootstrap=bootstrap,
            oob_score=oob_score,
            random_state=random_state,
        )
        self._checked_parameters()

    def _new_tree(
        self, random_state: int | np.random.Generator | None
    ) -> DecisionTreeRegressor:
        return DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_impurity_decrease=self.min_impurity_decrease,
            max_features=self.max_features,
            random_state=random_state,
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow the forest on ``features`` and numeric ``targets``.

        Raises
        ------
        ValueError
            If the inputs or hyperparameters are invalid, or ``oob_score`` is on
            and no row was left out of any tree's sample.
        """

        self._checked_parameters()
        array = validate_features(features)
        values = validate_regression_targets(targets, array.shape[0])
        n_rows = array.shape[0]
        sums = np.zeros(n_rows)
        counts = np.zeros(n_rows)

        def collect(tree: DecisionTreeRegressor, left_out: NDArray[np.bool_]) -> None:
            sums[left_out] += tree.predict(array[left_out])
            counts[left_out] += 1

        self._grow_forest(array, values, collect)
        if self.oob_score:
            covered = counts > 0
            if not covered.any():
                raise ValueError(
                    "no training row was left out of any bootstrap sample; "
                    "increase n_estimators to compute oob_score_"
                )
            actual = values[covered]
            residual = float(np.sum((actual - sums[covered] / counts[covered]) ** 2))
            spread = float(np.sum((actual - actual.mean()) ** 2))
            if spread > 0.0:
                self.oob_score_ = 1.0 - residual / spread
            else:  # constant targets: R squared is 1 for a perfect fit, else 0
                self.oob_score_ = 1.0 if residual == 0.0 else 0.0
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the average of the trees' predictions."""

        array = self._validated_queries(features)
        total = np.zeros(array.shape[0])
        for tree in self.estimators_:
            total += tree.predict(array)
        return total / len(self.estimators_)
