"""Tests for the Statcast tables, their configs and the script that builds them."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.contracts import TaskKind
from dsm_project.data import load_project_dataset

ROOT = Path(__file__).parents[1]
BATTED_CONFIG = ROOT / "configs/statcast_batted_balls.toml"
PITCH_CONFIG = ROOT / "configs/statcast_pitches.toml"

# Raw Statcast columns that record or estimate the outcome. None may reach the
# committed tables, or a model could read the answer it is meant to predict.
LEAKY_COLUMNS = {
    "events",
    "des",
    "description",
    "bb_type",
    "estimated_ba_using_speedangle",
    "estimated_woba_using_speedangle",
    "estimated_slg_using_speedangle",
    "woba_value",
    "babip_value",
    "iso_value",
    "delta_run_exp",
    "delta_home_win_exp",
}


def _load_build_script():
    """Import scripts/build_statcast_tables.py, which is not a package module."""

    path = ROOT / "scripts/build_statcast_tables.py"
    spec = importlib.util.spec_from_file_location("build_statcast_tables", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load_build_script()


@pytest.fixture(scope="module")
def batted_balls():
    return load_project_dataset(load_config(BATTED_CONFIG))


@pytest.fixture(scope="module")
def pitches():
    return load_project_dataset(load_config(PITCH_CONFIG))


# --- The committed tables, loaded through the package's CSV adapter ---------


def test_batted_ball_tasks_match_the_notebook_plan(batted_balls) -> None:
    tasks = batted_balls.tasks
    assert set(tasks) == {"classification", "regression"}
    assert tasks["classification"].kind is TaskKind.CLASSIFICATION
    assert tasks["classification"].target_column == "hit"
    assert tasks["regression"].kind is TaskKind.REGRESSION
    assert tasks["regression"].target_column == "distance"
    for task in tasks.values():
        assert task.feature_columns == ("launch_speed", "launch_angle", "pull_angle")


def test_pitch_task_keeps_pitch_type_out_of_the_features(pitches) -> None:
    task = pitches.tasks["unsupervised"]
    assert task.kind is TaskKind.UNSUPERVISED
    assert task.target_column is None
    assert task.feature_columns == (
        "release_speed",
        "spin_rate",
        "arm_side_break",
        "induced_vertical_break",
    )
    assert "pitch_type" not in task.feature_columns


@pytest.mark.parametrize("fixture_name", ["batted_balls", "pitches"])
def test_each_season_has_the_same_number_of_rows(fixture_name, request) -> None:
    frame = request.getfixturevalue(fixture_name).observations
    counts = frame["season"].value_counts().sort_index()
    assert counts.to_dict() == dict.fromkeys(build.SEASONS, build.ROWS_PER_SEASON)


@pytest.mark.parametrize("fixture_name", ["batted_balls", "pitches"])
def test_tables_have_no_missing_values_or_leaky_columns(fixture_name, request) -> None:
    frame = request.getfixturevalue(fixture_name).observations
    assert not frame.isna().any().any()
    assert LEAKY_COLUMNS.isdisjoint(frame.columns)


def test_batted_ball_values_are_physically_plausible(batted_balls) -> None:
    frame = batted_balls.observations
    assert set(frame["hit"].unique()) == {0, 1}
    assert frame["launch_speed"].between(0, 125).all()  # mph
    assert frame["launch_angle"].between(-90, 90).all()  # degrees
    assert frame["distance"].between(0, 550).all()  # feet
    assert set(frame["batter_side"]) == {"L", "R"}
    # About a third of balls in play become hits in modern MLB.
    assert 0.28 < frame["hit"].mean() < 0.36


def test_pitch_values_are_physically_plausible(pitches) -> None:
    frame = pitches.observations
    assert set(frame["pitch_type"]) == set(build.PITCH_TYPES)
    # Position players pitching in blowouts throw as slow as the 30s (mph).
    assert frame["release_speed"].between(30, 106).all()
    assert frame["spin_rate"].between(0, 4000).all()  # rpm
    assert frame["arm_side_break"].abs().le(36).all()  # inches
    assert frame["induced_vertical_break"].abs().le(36).all()  # inches


def test_mirroring_lines_up_left_and_right_handed_sinkers(pitches) -> None:
    frame = pitches.observations
    sinkers = frame[frame["pitch_type"] == "SI"]
    means = sinkers.groupby("pitcher_throws")["arm_side_break"].mean()
    # Sinkers run toward the arm side for both hands after mirroring.
    assert means["L"] > 10 and means["R"] > 10
    assert abs(means["L"] - means["R"]) < 3


# --- The build script, on a tiny hand-made raw file -------------------------


def _ball(
    season,
    game_pk,
    *,
    game_type="R",
    kind="X",
    stand="R",
    event=None,
    speed=90.0,
    dx=0.0,
    dy=100.0,
):
    """One raw Statcast row; ``dx``/``dy`` are steps right of and out from home."""

    return {
        "game_type": game_type,
        "game_year": season,
        "game_pk": game_pk,
        "batter": 10 + game_pk,
        "pitcher": 20 + game_pk,
        "stand": stand,
        "p_throws": "R",
        "type": kind,
        "events": event,
        "launch_speed": speed,
        "launch_angle": 15.0,
        "hit_distance_sc": 250.0,
        "hc_x": build.HOME_X + dx,
        "hc_y": build.HOME_Y - dy,
    }


def _raw_batted_balls() -> pd.DataFrame:
    """Two balls in play per season, plus rows the script must drop."""

    rows = []
    for season in build.SEASONS:
        rows += [
            # Right-handed batter, straight up the middle, a single.
            _ball(season, 1, event="single"),
            # Left-handed batter, toward right field, an out.
            _ball(season, 2, stand="L", event="field_out", dx=100.0),
            # Dropped: a called strike, not a ball in play.
            _ball(season, 3, kind="S"),
            # Dropped: a spring-training game.
            _ball(season, 4, game_type="S", event="double"),
            # Dropped: missing exit velocity.
            _ball(season, 5, event="single", speed=np.nan),
        ]
    return pd.DataFrame(rows, columns=build.BATTED_BALL_SOURCE_COLUMNS)


def test_build_batted_balls_filters_labels_and_measures_angles() -> None:
    table = build.build_batted_balls(_raw_batted_balls(), rows_per_season=2)

    assert len(table) == 6
    assert table["batted_ball_id"].tolist() == list(range(1, 7))
    assert set(table["game_pk"]) == {1, 2}  # strikes, spring games, gaps dropped
    assert LEAKY_COLUMNS.isdisjoint(table.columns)

    middle = table[table["game_pk"] == 1].iloc[0]
    assert middle["hit"] == 1
    assert middle["spray_angle"] == pytest.approx(0.0)

    # Equal steps right and up from home plate is 45 degrees toward right
    # field, which a left-handed batter has pulled.
    pulled = table[table["game_pk"] == 2].iloc[0]
    assert pulled["hit"] == 0
    assert pulled["spray_angle"] == pytest.approx(45.0)
    assert pulled["pull_angle"] == pytest.approx(45.0)


def test_pull_angle_flips_for_right_handed_batters() -> None:
    raw = _raw_batted_balls()
    raw.loc[raw["game_pk"] == 2, "stand"] = "R"
    table = build.build_batted_balls(raw, rows_per_season=2)
    opposite = table[table["game_pk"] == 2].iloc[0]
    assert opposite["spray_angle"] == pytest.approx(45.0)
    assert opposite["pull_angle"] == pytest.approx(-45.0)


def test_build_pitches_mirrors_right_handers_and_converts_to_inches() -> None:
    rows = []
    for season in build.SEASONS:
        rows += [
            ["R", season, 1, 30, "R", "SI", 94.0, 2200.0, -1.25, 0.5],
            ["R", season, 2, 31, "L", "SI", 92.0, 2100.0, 1.25, 0.5],
            ["R", season, 3, 32, "R", "EP", 50.0, 1000.0, 0.0, 0.0],  # rare type
        ]
    raw = pd.DataFrame(rows, columns=build.PITCH_SOURCE_COLUMNS)

    table = build.build_pitches(raw, rows_per_season=2)

    assert len(table) == 6
    assert set(table["pitch_type"]) == {"SI"}
    # 1.25 feet of arm-side run is 15 inches for either hand.
    assert table["arm_side_break"].tolist() == [15.0] * 6
    assert table["induced_vertical_break"].tolist() == [6.0] * 6


def test_sampling_is_reproducible_and_rejects_short_seasons() -> None:
    raw = _raw_batted_balls()
    first = build.build_batted_balls(raw, rows_per_season=1)
    second = build.build_batted_balls(raw, rows_per_season=1)
    pd.testing.assert_frame_equal(first, second)

    with pytest.raises(ValueError, match="eligible rows"):
        build.build_batted_balls(raw, rows_per_season=3)
