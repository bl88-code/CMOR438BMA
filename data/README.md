# Data

This project uses two public datasets that ship inside scikit-learn. You don't need to download anything: they are installed with the project's locked dependencies (`uv sync --locked`).

| Dataset | Load it with | License | Used in |
| --- | --- | --- | --- |
| Diabetes progression (Efron et al., 2004) | `load_diabetes_progression()` | Not stated by the source; used for coursework with citation | Notebook 01 |
| Breast Cancer Wisconsin (Diagnostic), UCI, [doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B) | `load_breast_cancer_diagnosis()` | CC BY 4.0 | Notebooks 02 and 03 |

```python
from dsm_project.data.project_datasets import (
    load_breast_cancer_diagnosis,
    split_train_validation_test,
)

dataset = load_breast_cancer_diagnosis()
parts = split_train_validation_test(
    dataset.observations, target="malignant", stratify=True
)
```

Every notebook uses the same split: 60% train, 20% validation, 20% test, with `random_state=438`.

- Fit preprocessing, such as scaling, on the training part only.
- Use the validation part to compare models.
- Use the test part once, at the end.

Full provenance, column meanings, licensing and limitations are in [`docs/DATASET_CARD.md`](../docs/DATASET_CARD.md).

## Folder rules

- `data/local/` is ignored by Git. Nothing in this project needs it. Never commit private or downloaded data.
- `data/fixtures/` is reserved for small public samples used in CI. This project needs none, because both datasets load offline.
