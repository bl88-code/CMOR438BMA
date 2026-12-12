# Dataset card

The project notebooks use **MLB Statcast** pitch-tracking data from the 2023, 2024 and 2025 regular seasons. The repository holds two seeded samples, built from the full data by `scripts/build_statcast_tables.py`:

| | Batted balls | Pitches |
| --- | --- | --- |
| File | `data/statcast/batted_balls.csv` | `data/statcast/pitches.csv` |
| Config | `configs/statcast_batted_balls.toml` | `configs/statcast_pitches.toml` |
| Rows | 30,000 (10,000 per season) | 30,000 (10,000 per season) |
| One row | A regular-season ball put in play | A regular-season pitch of one of nine common types |
| Features | `launch_speed`, `launch_angle`, `pull_angle` | `release_speed`, `spin_rate`, `arm_side_break`, `induced_vertical_break` |
| Targets | `hit` (classification), `distance` (regression) | None (unsupervised). `pitch_type` is kept only to evaluate clusters. |
| Used in | Notebooks 01–06 | Notebooks 07–08 |

Two scikit-learn datasets from the team's first plan are still in the package but unused by the notebooks. They are described at the end.

## Identity and provenance

- **Dataset name:** MLB Statcast pitch-level data, 2023–2025 regular seasons.
- **Source owner:** Major League Baseball (MLB Advanced Media). Statcast measures every pitch and batted ball in MLB parks; the data is published through Baseball Savant, <https://baseballsavant.mlb.com>.
- **Retrieval method:** Brendan scraped every regular-season pitch from Baseball Savant's Statcast search with the R package `baseballr` (`statcast_search`), one week at a time, with retries. The combined file has 1,993,150 rows and 120 columns, one of them a row number added by R (about 1.4 GB). It was saved on 2026-02-20.
- **License or access agreement:** used with permission. Permission granted by MLB Advanced Media, March 2nd 2026. Statcast data remains the property of MLB Advanced Media. We use it for this course project only.
- **Immutable version:** the committed tables are fixed files. Rebuilding them from the same full file with `scripts/build_statcast_tables.py` gives byte-identical output (seed 438, `uv.lock` versions). Baseball Savant can revise past data, so a fresh scrape may differ slightly.

## Observation and sampling

- **Population:** all regular-season MLB pitches, 2023–2025. The full file has 666,773 pitches in 2023, 662,933 in 2024 and 663,444 in 2025, from 7,276 games, 1,292 pitchers and 910 batters. Spring training and postseason games are excluded.
- **Batted balls:** of 348,107 balls in play in the full file, 0.4% lack exit velocity, launch angle, distance or landing coordinates and are dropped. 10,000 of the rest are drawn at random from each season.
- **Pitches:** pitches of the nine types with at least 30,000 pitches across the three seasons are kept: four-seam fastball (FF), sinker (SI), cutter (FC), slider (SL), sweeper (ST), curveball (CU), knuckle curve (KC), changeup (CH) and splitter (FS). Rarer types are dropped. So are the under 1% of pitches missing velocity, spin or movement. 10,000 are drawn at random from each season.
- **Sampling:** simple random sampling within each season with seed 438. Each sample is about 9% of a season's eligible batted balls and 1.5% of its pitches, so the samples represent each season as a whole but not any one player in detail.
- **Dependence:** rows from the same game, batter or pitcher are related. Notebooks split by season (train 2023, validate 2024, test 2025), so no game appears on both sides of a split.
- **Boundaries:** every pitch feature is measured at release, and exit velocity and launch angle are measured at contact. `spray_angle` and `pull_angle` are the exception: they come from the hit coordinates (`hc_x`, `hc_y`), where the ball was fielded or landed, so they are known only after the play. Batted-ball models that use `pull_angle` are retrospective.

## Schema and measurement

### Batted balls (`data/statcast/batted_balls.csv`)

| Column | Meaning and units | Built from (raw Statcast column) |
| --- | --- | --- |
| `batted_ball_id` | Row number, 1–30,000 | Added by the build script |
| `season` | 2023, 2024 or 2025 | `game_year` |
| `game_pk` | MLB game ID | `game_pk` |
| `batter`, `pitcher` | MLB player IDs. Never used as features. | `batter`, `pitcher` |
| `batter_side`, `pitcher_throws` | `L` or `R` | `stand`, `p_throws` |
| `launch_speed` | Exit velocity off the bat, mph | `launch_speed` |
| `launch_angle` | Vertical angle off the bat, degrees; negative means into the ground | `launch_angle` |
| `spray_angle` | Horizontal direction, degrees: 0 is straight up the middle, positive is toward right field | `hc_x`, `hc_y` (landing or fielding coordinates) |
| `pull_angle` | `spray_angle` flipped for right-handed batters, so positive always means pulled | `spray_angle`, `stand` |
| `hit` | **Target.** 1 if the ball became a single, double, triple or home run, else 0 | `events` |
| `distance` | **Target.** Projected distance, feet | `hit_distance_sc` |

Spray angles beyond ±45° belong to balls caught in foul territory, such as pop-ups behind home plate. They are real, not errors.

### Pitches (`data/statcast/pitches.csv`)

| Column | Meaning and units | Built from |
| --- | --- | --- |
| `pitch_id` | Row number, 1–30,000 | Added by the build script |
| `season`, `game_pk`, `pitcher`, `pitcher_throws` | As above | As above |
| `pitch_type` | MLB's pitch classification (one of the nine types above). **Held out:** used only to evaluate clusters after fitting. | `pitch_type` |
| `release_speed` | Speed out of the hand, mph | `release_speed` |
| `spin_rate` | Spin at release, rpm | `release_spin_rate` |
| `arm_side_break` | Horizontal movement compared with a spinless pitch, inches. Positive means toward the pitcher's arm side, for both hands. | `pfx_x` (feet, catcher's view), times 12, sign flipped for right-handers |
| `induced_vertical_break` | Vertical movement compared with a spinless pitch, inches. Positive means it drops less than gravity alone would make it. | `pfx_z` (feet), times 12 |

- **Missing values:** none in either table; rows with missing values are dropped before sampling.
- **Leakage risk:** the raw data includes the outcome and MLB's own estimates of it: `events`, `des`, `description`, `bb_type`, `estimated_ba_using_speedangle`, `estimated_woba_using_speedangle`, `estimated_slg_using_speedangle`, `woba_value`, `babip_value`, `iso_value`, `delta_run_exp` and `delta_home_win_exp`. The build script never copies them, and `tests/test_statcast_data.py` checks that they are absent. `distance` is never a feature for the `hit` task, because it is measured with the outcome.

## Data access and privacy

- **Committed:** only the two sampled tables (about 1.8 MB and 1.5 MB) and the configs. CI and the notebooks use these, so no download or credentials are needed.
- **Not committed:** the full Statcast file. It belongs in `data/local/`, which Git ignores. `data/README.md` explains how to get it and rebuild the tables.
- **Privacy:** the data describes on-field events in public games involving public figures. Player IDs are MLB's public IDs. The tables hold no personal information beyond that, and we don't link them to other data about players.

## Representativeness and limitations

- **Three seasons of one league.** Results describe MLB in 2023–2025, after the 2023 rule changes (pitch clock, shift limits, bigger bases). They may not carry over to earlier seasons, other leagues or amateur baseball.
- **Season drift.** The hit rate on balls in play is 33.2% in the 2023 sample, 31.6% in 2024 and 31.9% in 2025. Models fitted on 2023 face a slightly different 2024 and 2025.
- **Class balance.** About 32% of balls in play are hits, so accuracy alone is a weak metric. Notebooks report log loss, ROC AUC and calibration.
- **What the features leave out.** Hits also depend on fielders, positioning, park dimensions, weather and batter speed, none of which are in the batted-ball table. A model of `hit` from contact alone measures contact quality, not a player's skill or worth.
- **Measurement.** Statcast values come from tracking systems and MLB's own processing. MLB's `pitch_type` labels are model-assisted classifications, not ground truth, so disagreement between a cluster and a label doesn't prove the cluster wrong.
- **Mirroring.** `arm_side_break` puts left- and right-handers on one scale. It assumes the two sides are mirror images, which holds closely for common pitches (for example, sinkers average about +15 inches for both).
- **Sampling.** 10,000 rows per season is enough for the methods taught here but too few to model individual players reliably.

## Unused datasets kept in the package

`dsm_project.data.project_datasets` still loads two datasets that ship with scikit-learn. They are tested by `tests/test_project_datasets.py` but not used by any notebook.

- **Diabetes progression:** 442 patients, 10 baseline measurements, and a disease-progression score one year later. Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least Angle Regression. *Annals of Statistics*, 32(2), 407–499. No license is stated by the source pages, the paper or scikit-learn's documentation (checked 2026-12-03). Load with `load_diabetes_progression()`.
- **Breast Cancer Wisconsin (Diagnostic):** 569 breast masses, 30 cell-nucleus image features, and a malignant or benign diagnosis. Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993), UCI Machine Learning Repository, <https://doi.org/10.24432/C5DW2B>, licensed CC BY 4.0. Load with `load_breast_cancer_diagnosis()`.

Both are medical teaching datasets and must not be used to diagnose or treat anyone.
