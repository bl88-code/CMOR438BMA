"""AdaBoost (SAMME) built from weighted one-split decision stumps.

Idea
----
Boosting trains many weak models one after another. Each new model
concentrates on the training points the earlier models got wrong. The final
prediction is a weighted vote, where more accurate models get bigger votes.

Weak learner: the decision stump
--------------------------------
A stump asks one yes/no question, ``x_j <= t``, and predicts one class on
each side. Given sample weights ``w``, it tries every feature ``j`` and every
threshold ``t`` halfway between neighboring distinct values. It keeps the
split with the lowest weighted Gini impurity::

    G(side) = 1 - sum_k (W_k / W)^2
    cost    = W_left * G(left) + W_right * G(right)

Here ``W_k`` is the total weight of class ``k`` on that side and ``W`` the
side's total weight. Each side predicts the class with the largest weight.
Gini is the criterion scikit-learn's depth-1 tree uses, so our stumps can be
checked against it exactly.

Boosting rule (SAMME, Zhu, Zou, Rosset and Hastie, 2009)
--------------------------------------------------------
With ``K`` classes and ``n`` points, start with ``w_i = 1 / n``. For round
``m = 1..M``:

1. Fit stump ``h_m`` with weights ``w``.
2. Weighted error: ``err_m = sum_i w_i * [h_m(x_i) != y_i] / sum_i w_i``.
3. Vote weight: ``alpha_m = eta * (log((1 - err_m) / err_m) + log(K - 1))``,
   where ``eta`` is ``learning_rate``. The ``log(K - 1)`` term keeps
   ``alpha_m`` positive whenever the stump beats random guessing
   (``err_m < 1 - 1 / K``).
4. Reweight: ``w_i <- w_i * exp(alpha_m * [h_m(x_i) != y_i])``, then
   normalize to sum to 1. Misclassified points gain weight.

Stopping: a perfect stump (``err_m = 0``) gets ``alpha_m = 1`` and boosting
stops, because nothing is left to correct. A stump no better than random
guessing (``err_m >= 1 - 1/K``) is discarded and boosting stops. If that
happens in round 1, ``fit`` raises ``ValueError``.

Prediction
----------
Each stump votes ``alpha_m`` for the class it predicts and
``-alpha_m / (K - 1)`` for every other class. Votes are summed and divided
by ``sum_m alpha_m`` to give ``f_k(x)``. ``predict`` returns the class with
the largest ``f_k``. ``predict_proba`` returns ``softmax(f(x) / (K - 1))``,
eq. (15) of Zhu et al.

These rules match scikit-learn's ``AdaBoostClassifier`` with depth-1 trees,
including its stopping rules and the weight floor described in ``fit``.

Randomness
----------
None. The best split is found by exhaustive search, and ties go to the
lowest feature index, then the lowest threshold. So there is no
``random_state``: the same data always gives the same model.

Limitations
-----------
Sensitive to label noise and outliers, because misclassified points gain
weight every round. Stumps capture one feature at a time, so interactions
between features need many rounds. Each round takes
``O(n * p * (log n + K))``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_class_labels,
    validate_features,
    validate_float,
    validate_int,
)

_SAME_VALUE_TOLERANCE = 1e-7
"""Neighboring sorted values closer than this are not split between."""


class WeightedStump:
    """A one-question classifier fitted to weighted, integer-coded labels.

    It is a building block for ``AdaBoostStumpClassifier``. It works on class
    indices ``0..n_classes-1`` rather than original labels, and it is not a
    scikit-learn estimator.

    Attributes
    ----------
    feature_ : int or None
        Column used for the split. ``None`` means the stump is a single leaf
        that predicts ``left_class_`` everywhere.
    threshold_ : float
        Points with ``x[feature_] <= threshold_`` go left.
    left_class_, right_class_ : int
        Class index predicted on each side.
    """

    def __init__(self) -> None:
        self.feature_: int | None = None
        self.threshold_ = 0.0
        self.left_class_ = 0
        self.right_class_ = 0

    def fit(
        self,
        features: NDArray[np.float64],
        class_indices: NDArray[np.intp],
        weights: NDArray[np.float64],
        n_classes: int,
    ) -> Self:
        """Choose the split with the lowest weighted Gini impurity."""

        one_hot = np.zeros((class_indices.size, n_classes))
        one_hot[np.arange(class_indices.size), class_indices] = 1.0
        weighted = one_hot * weights[:, np.newaxis]
        totals = weighted.sum(axis=0)
        self.feature_ = None
        self.left_class_ = self.right_class_ = int(np.argmax(totals))

        # A pure node (one class carries all the weight) cannot be improved.
        if np.count_nonzero(totals) <= 1 or class_indices.size < 2:
            return self

        best_score = -np.inf
        for column in range(features.shape[1]):
            order = np.argsort(features[:, column], kind="stable")
            values = features[order, column]
            left_counts = np.cumsum(weighted[order], axis=0)[:-1]
            right_counts = totals - left_counts
            left_weight = left_counts.sum(axis=1)
            right_weight = right_counts.sum(axis=1)
            valid = (values[1:] > values[:-1] + _SAME_VALUE_TOLERANCE) & (
                (left_weight > 0) & (right_weight > 0)
            )
            if not valid.any():
                continue
            # Minimizing W_L*G_L + W_R*G_R is the same as maximizing this score.
            with np.errstate(divide="ignore", invalid="ignore"):
                score = (left_counts**2).sum(axis=1) / left_weight + (
                    right_counts**2
                ).sum(axis=1) / right_weight
            score = np.where(valid, score, -np.inf)
            position = int(np.argmax(score))
            if score[position] > best_score:
                best_score = score[position]
                lower, upper = values[position], values[position + 1]
                threshold = lower / 2.0 + upper / 2.0
                # Guard against rounding that would put `upper` on the left.
                if threshold == upper or not np.isfinite(threshold):
                    threshold = lower
                self.feature_ = column
                self.threshold_ = float(threshold)

        if self.feature_ is not None:
            # Sum each side directly (not total minus left) so exact ties stay
            # exact and go to the lowest class index, as in scikit-learn.
            left = features[:, self.feature_] <= self.threshold_
            left_totals = np.bincount(
                class_indices[left], weights=weights[left], minlength=n_classes
            )
            right_totals = np.bincount(
                class_indices[~left], weights=weights[~left], minlength=n_classes
            )
            self.left_class_ = int(np.argmax(left_totals))
            self.right_class_ = int(np.argmax(right_totals))
        return self

    def predict_indices(self, features: NDArray[np.float64]) -> NDArray[np.intp]:
        """Return the predicted class index for each row."""

        if self.feature_ is None:
            return np.full(features.shape[0], self.left_class_, dtype=np.intp)
        goes_left = features[:, self.feature_] <= self.threshold_
        return np.where(goes_left, self.left_class_, self.right_class_).astype(np.intp)


def samme_vote_weight(error: float, n_classes: int, learning_rate: float) -> float:
    """Return ``learning_rate * (log((1 - error) / error) + log(K - 1))``.

    Parameters
    ----------
    error
        Weighted error strictly between 0 and ``1 - 1 / n_classes``.
    n_classes
        Number of classes ``K``, at least 2.
    learning_rate
        Positive shrinkage factor ``eta``.
    """

    return learning_rate * (np.log((1.0 - error) / error) + np.log(n_classes - 1.0))


class AdaBoostStumpClassifier(ClassifierMixin, BaseEstimator):
    """AdaBoost (SAMME) with weighted decision stumps as weak learners.

    Parameters
    ----------
    n_estimators
        Positive maximum number of boosting rounds. Fewer may be used if
        boosting stops early.
    learning_rate
        Positive factor that shrinks each stump's vote. Smaller values need
        more rounds but often generalize better.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Sorted class labels.
    n_classes_ : int
        Number of classes.
    estimators_ : list of WeightedStump
        Fitted stumps, in boosting order.
    estimator_weights_ : numpy.ndarray of shape (n_fitted,)
        Vote weight ``alpha_m`` of each fitted stump.
    estimator_errors_ : numpy.ndarray of shape (n_fitted,)
        Weighted training error ``err_m`` of each fitted stump.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Share of the total vote weight given to stumps that split on each
        feature. It sums to 1 unless no stump split at all.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> AdaBoostStumpClassifier(n_estimators=5).fit(X, [0, 0, 1, 1]).predict(X)
    array([0, 0, 1, 1])
    """

    def __init__(self, *, n_estimators: int = 50, learning_rate: float = 1.0) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self._checked_parameters()

    def _checked_parameters(self) -> tuple[int, float]:
        """Validate hyperparameters, including any changed by ``set_params``."""

        return (
            validate_int(self.n_estimators, "n_estimators", minimum=1),
            validate_float(
                self.learning_rate,
                "learning_rate",
                minimum=0.0,
                exclusive_minimum=True,
            ),
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Run up to ``n_estimators`` rounds of SAMME boosting.

        Before each round, weights are floored at machine epsilon (about
        ``2.2e-16``) so no point's weight underflows to exactly zero.
        scikit-learn does the same.

        Raises
        ------
        ValueError
            If the inputs or hyperparameters are invalid, there is only one
            class, or the first stump is no better than random guessing.
        """

        n_estimators, learning_rate = self._checked_parameters()
        array = validate_features(features)
        labels = validate_class_labels(targets, array.shape[0])
        classes, class_indices = np.unique(labels, return_inverse=True)
        n_classes = classes.size

        weights = np.full(array.shape[0], 1.0 / array.shape[0])
        floor = np.finfo(np.float64).eps
        stumps: list[WeightedStump] = []
        vote_weights: list[float] = []
        errors: list[float] = []

        for round_index in range(n_estimators):
            weights = np.clip(weights, floor, None)
            stump = WeightedStump().fit(array, class_indices, weights, n_classes)
            wrong = stump.predict_indices(array) != class_indices
            error = float(np.average(wrong, weights=weights))

            if error <= 0.0:
                # Perfect stump: give it a unit vote and stop.
                stumps.append(stump)
                vote_weights.append(1.0)
                errors.append(0.0)
                break
            if error >= 1.0 - 1.0 / n_classes:
                if not stumps:
                    raise ValueError(
                        "the first stump is no better than random guessing, so "
                        "AdaBoost cannot be fit; check that the features carry "
                        "information about the classes"
                    )
                break

            alpha = samme_vote_weight(error, n_classes, learning_rate)
            stumps.append(stump)
            vote_weights.append(alpha)
            errors.append(error)
            if round_index < n_estimators - 1:
                # Misclassified points gain weight; log space avoids overflow.
                weights = np.exp(np.log(weights) + alpha * wrong)
                weights /= weights.sum()

        self.classes_ = classes
        self.n_classes_ = int(n_classes)
        self.estimators_ = stumps
        self.estimator_weights_ = np.asarray(vote_weights)
        self.estimator_errors_ = np.asarray(errors)
        self.n_features_in_ = array.shape[1]
        self.feature_importances_ = self._importances(array.shape[1])
        return self

    def _importances(self, n_features: int) -> NDArray[np.float64]:
        """Share of total vote weight held by stumps splitting on each feature."""

        importances = np.zeros(n_features)
        for stump, alpha in zip(self.estimators_, self.estimator_weights_, strict=True):
            if stump.feature_ is not None:
                importances[stump.feature_] += alpha
        total = importances.sum()
        return importances / total if total > 0 else importances

    def _staged_votes(
        self, features: ArrayLike
    ) -> Iterator[tuple[NDArray[np.float64], float]]:
        """Yield the running vote matrix and running total of vote weights."""

        check_is_fitted(self, "estimators_", "estimator_weights_", "classes_")
        array = validate_features(features, n_features=self.n_features_in_)
        k = self.n_classes_
        votes = np.zeros((array.shape[0], k))
        total = 0.0
        for stump, alpha in zip(self.estimators_, self.estimator_weights_, strict=True):
            predicted = stump.predict_indices(array)
            votes -= alpha / (k - 1)
            votes[np.arange(array.shape[0]), predicted] += alpha + alpha / (k - 1)
            total += alpha
            yield votes, total

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return normalized class votes ``f_k(x)``.

        Returns
        -------
        numpy.ndarray
            Shape ``(n,)`` for two classes, where positive favors
            ``classes_[1]``. Shape ``(n, n_classes)`` otherwise.
        """

        votes, total = self._final_votes(features)
        scores = votes / total
        if self.n_classes_ == 2:
            return scores[:, 1] - scores[:, 0]
        return scores

    def _final_votes(self, features: ArrayLike) -> tuple[NDArray[np.float64], float]:
        """Return the vote matrix and total weight after every stump."""

        *_, last = self._staged_votes(features)  # fit keeps at least one stump
        return last

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return ``softmax(f(x) / (K - 1))``, columns in ``classes_`` order."""

        votes, total = self._final_votes(features)
        return _softmax(votes / total / (self.n_classes_ - 1))

    def predict(self, features: ArrayLike) -> NDArray:
        """Return the class with the largest weighted vote."""

        votes, _ = self._final_votes(features)
        return self.classes_[np.argmax(votes, axis=1)]

    def staged_predict(self, features: ArrayLike) -> Iterator[NDArray]:
        """Yield predictions after 1, 2, ... stumps, for learning curves."""

        for votes, _ in self._staged_votes(features):
            yield self.classes_[np.argmax(votes, axis=1)]


def _softmax(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Row-wise softmax, shifted by the row maximum so ``exp`` cannot overflow."""

    shifted = np.exp(scores - scores.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)
