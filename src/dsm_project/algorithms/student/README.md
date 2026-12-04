# Student-owned implementations

Write the project's course algorithms in this package. Use one module per
coherent family, for example `logistic.py`, `neighbors.py`, or `trees.py`.

Do not paste a complete implementation into a notebook and do not satisfy this
boundary with a thin wrapper around scikit-learn. Trusted libraries belong in
the reference and differential-comparison path.

Every public estimator must document its mathematics and fitted attributes,
validate inputs, reject use before fitting, control randomness, and have tests.
Register it in `../registry.py` only after its minimum contract passes.

## Where each algorithm goes

Using one file per algorithm keeps teammates from editing the same file.

| Module | Algorithm | Test file | Owner |
| --- | --- | --- | --- |
| `validation.py` | Shared input checks | `tests/test_validation.py` | Brendan |
| `linear_regression.py` | Linear regression | `tests/test_linear_regression.py` | Brendan |
| `logistic.py` | Logistic regression | `tests/test_logistic.py` | Brendan |
| `dbscan.py` | DBSCAN clustering | `tests/test_dbscan.py` | Brendan |
| `boosting.py` | AdaBoost (additional ensemble) | `tests/test_boosting.py` | Brendan |
| `trees.py` | Classification and regression trees (CART) | `tests/test_trees.py` | Alex |
| `forest.py` | Random forest | `tests/test_forest.py` | Alex |
| `neighbors.py` | K-nearest neighbors | `tests/test_neighbors.py` | Alex |
| `neural.py` | Neural network | `tests/test_neural.py` | MJ |
| `kmeans.py` | K-means clustering | `tests/test_kmeans.py` | MJ |
| `pca.py` | Principal component analysis | `tests/test_pca.py` | MJ |

A linear SVM (`svm.py`, Brendan) is optional extra work and is added only
after every required algorithm is merged.

## Shared validation

Use `validation.py` instead of rewriting input checks. It covers structure only,
so checks specific to one method stay in that estimator.

| Helper | Use it for |
| --- | --- |
| `validate_features` | The observation matrix in `fit`, `predict`, and `transform` |
| `validate_regression_targets` | Numeric targets |
| `validate_class_labels` | Class labels |
| `check_is_fitted` | Rejecting use before `fit` |
| `validate_int`, `validate_float` | Hyperparameters |
| `validate_random_state` | A local random generator |

Errors are `ValueError`, except use before fitting, which is `RuntimeError`.

```python
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student.validation import (
    check_is_fitted,
    validate_features,
    validate_float,
    validate_regression_targets,
)


class ExampleRegressor:
    """Show where each helper belongs."""

    def __init__(self, *, learning_rate: float = 0.01) -> None:
        self.learning_rate = validate_float(
            learning_rate, "learning_rate", minimum=0.0, exclusive_minimum=True
        )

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
```
