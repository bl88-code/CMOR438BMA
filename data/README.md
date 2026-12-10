# Data

The project notebooks use **MLB Statcast** data from the 2023, 2024 and 2025 regular seasons. The repository holds two small, seeded samples of it. The full file is too large for Git and stays on your own machine.

| Table | Rows | One row is | Config | Used in |
| --- | --- | --- | --- | --- |
| [`statcast/batted_balls.csv`](statcast/batted_balls.csv) | 30,000 (10,000 per season) | A ball put in play | [`configs/statcast_batted_balls.toml`](../configs/statcast_batted_balls.toml) | Notebooks 01–06 |
| [`statcast/pitches.csv`](statcast/pitches.csv) | 30,000 (10,000 per season) | A pitch of one of the nine common types | [`configs/statcast_pitches.toml`](../configs/statcast_pitches.toml) | Notebooks 07–08 |

Source, permission, column meanings, sampling and limitations are in [`docs/DATASET_CARD.md`](../docs/DATASET_CARD.md).

## Loading a table

Load the tables through the package, never with a bare file path. The CSV adapter checks the identifier, features and targets declared in the config:

```python
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset

dataset = load_project_dataset(load_config("configs/statcast_batted_balls.toml"))
task = dataset.tasks["classification"]  # target "hit"; "regression" has "distance"
frame = dataset.observations
```

## Splitting

Every notebook splits by season, not at random:

| Part | Season | Use |
| --- | --- | --- |
| Train | 2023 | Fit models and preprocessing, such as scaling |
| Validation | 2024 | Compare models and choose hyperparameters |
| Test | 2025 | Report once, at the end |

Splitting by season keeps every ball from a game on the same side and tests the model on a season it has never seen. The package's `evaluate_supervised_estimator` helper splits at random, so the notebooks don't use it for their main evaluation.

## Rebuilding the tables

You only need this to check or change the samples. The notebooks and CI use the committed tables.

1. Get the full Statcast file for 2023–2025, regular season, all pitches. The team's copy was scraped from Baseball Savant with the R package `baseballr` (`statcast_search`), one week at a time. Ask Brendan for the file, or scrape it again the same way.
2. Save it as `data/local/statcast_data.csv`. Git ignores that folder.
3. From the repository root, run:

   ```
   uv run python scripts/build_statcast_tables.py
   ```

4. Run `git status`. With the same input file, the rebuilt tables are byte-identical to the committed ones, so Git shows no change.

`tests/test_statcast_data.py` checks the committed tables, and the build logic on small hand-made rows.

## Other datasets in the package

`dsm_project.data.project_datasets` also loads two datasets that ship with scikit-learn: diabetes progression (`load_diabetes_progression()`) and Breast Cancer Wisconsin (`load_breast_cancer_diagnosis()`). They were the team's first choice, before the switch to Statcast. They are still tested, and documented at the end of the dataset card, but no notebook uses them.

## Folder rules

- `data/local/` is ignored by Git. Keep the full Statcast file and any other downloaded data there. Never commit it.
- `data/statcast/` holds only the two sampled tables. Change them only by rerunning the build script.
- `data/fixtures/` is reserved for small CI samples. This project needs none.
