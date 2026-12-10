"""Build the two small Statcast tables that the project notebooks load.

The full 2023-2025 Statcast pitch file (about 1.4 GB, scraped from Baseball
Savant) stays out of Git in ``data/local/``. This script reads it and writes
two seeded samples, 10,000 rows per season each, to ``data/statcast/``:

- ``batted_balls.csv``: one row per ball put in play, for the supervised
  notebooks (whether it became a hit, and how far it went).
- ``pitches.csv``: one row per pitch, for the clustering notebooks.

Run it from the repository root:

    uv run python scripts/build_statcast_tables.py

The same input always gives byte-identical output, so a rebuild can be checked
against the committed files with ``git status``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 438
SEASONS = (2023, 2024, 2025)
ROWS_PER_SEASON = 10_000
DEFAULT_SOURCE = Path("data/local/statcast_data.csv")
DEFAULT_OUTPUT = Path("data/statcast")

# Outcomes of a ball in play that count as a hit.
HITS = ("single", "double", "triple", "home_run")

# Pitch types with at least 30,000 pitches across 2023-2025. Rarer types
# (eephus, knuckleball, slurve, pitch-outs and so on) are dropped.
PITCH_TYPES = ("FF", "SI", "FC", "SL", "ST", "CU", "KC", "CH", "FS")

# Home plate in Statcast's hit-coordinate system (hc_x, hc_y).
HOME_X = 125.42
HOME_Y = 198.27

BATTED_BALL_SOURCE_COLUMNS = [
    "game_type",
    "game_year",
    "game_pk",
    "batter",
    "pitcher",
    "stand",
    "p_throws",
    "type",
    "events",
    "launch_speed",
    "launch_angle",
    "hit_distance_sc",
    "hc_x",
    "hc_y",
]
PITCH_SOURCE_COLUMNS = [
    "game_type",
    "game_year",
    "game_pk",
    "pitcher",
    "p_throws",
    "pitch_type",
    "release_speed",
    "release_spin_rate",
    "pfx_x",
    "pfx_z",
]


def sample_by_season(frame: pd.DataFrame, rows_per_season: int) -> pd.DataFrame:
    """Draw the same number of rows from each season with a fixed seed.

    Raises
    ------
    ValueError
        If a season has fewer eligible rows than requested.
    """

    parts = []
    for season in SEASONS:
        eligible = frame[frame["game_year"] == season]
        if len(eligible) < rows_per_season:
            raise ValueError(
                f"Season {season} has {len(eligible)} eligible rows; "
                f"{rows_per_season} were requested"
            )
        parts.append(eligible.sample(n=rows_per_season, random_state=SEED))
    return pd.concat(parts).sort_values(["game_year", "game_pk"], kind="stable")


def build_batted_balls(
    raw: pd.DataFrame, rows_per_season: int = ROWS_PER_SEASON
) -> pd.DataFrame:
    """Return one row per regular-season ball in play.

    Only measurements known at the moment of contact become features. The
    outcome columns (``hit`` and ``distance``) are targets, and Statcast's own
    estimates, such as ``estimated_ba_using_speedangle``, are never read.
    """

    balls = raw[(raw["game_type"] == "R") & (raw["type"] == "X")]
    balls = balls.dropna(
        subset=["launch_speed", "launch_angle", "hit_distance_sc", "hc_x", "hc_y"]
    )
    balls = sample_by_season(balls, rows_per_season)

    # Spray angle in degrees: 0 is straight up the middle and positive is toward
    # right field. Pull angle flips it for right-handed batters, so a positive
    # value always means the ball was pulled.
    spray = np.degrees(np.arctan2(balls["hc_x"] - HOME_X, HOME_Y - balls["hc_y"]))
    pull = np.where(balls["stand"] == "L", spray, -spray)

    table = pd.DataFrame(
        {
            "season": balls["game_year"].astype(int),
            "game_pk": balls["game_pk"].astype(int),
            "batter": balls["batter"].astype(int),
            "pitcher": balls["pitcher"].astype(int),
            "batter_side": balls["stand"],
            "pitcher_throws": balls["p_throws"],
            "launch_speed": balls["launch_speed"].round(1),
            "launch_angle": balls["launch_angle"].round(0).astype(int),
            "spray_angle": np.round(spray, 1),
            "pull_angle": np.round(pull, 1),
            "hit": balls["events"].isin(HITS).astype(int),
            "distance": balls["hit_distance_sc"].round(0).astype(int),
        }
    )
    table.insert(0, "batted_ball_id", np.arange(1, len(table) + 1))
    return table.reset_index(drop=True)


def build_pitches(
    raw: pd.DataFrame, rows_per_season: int = ROWS_PER_SEASON
) -> pd.DataFrame:
    """Return one row per regular-season pitch of the nine common types.

    ``pitch_type`` is kept only so clusters can be checked after fitting; it is
    not one of the configured features.
    """

    pitches = raw[(raw["game_type"] == "R") & raw["pitch_type"].isin(PITCH_TYPES)]
    pitches = pitches.dropna(
        subset=["release_speed", "release_spin_rate", "pfx_x", "pfx_z"]
    )
    pitches = sample_by_season(pitches, rows_per_season)

    # pfx_x is measured from the catcher's view, so a right-hander's arm-side
    # movement is negative. Flipping right-handers makes positive mean "arm side"
    # for every pitcher, so left- and right-handers share one feature space.
    # Statcast reports movement in feet; the table uses inches.
    throws_right = pitches["p_throws"] == "R"
    arm_side = np.where(throws_right, -pitches["pfx_x"], pitches["pfx_x"]) * 12

    table = pd.DataFrame(
        {
            "season": pitches["game_year"].astype(int),
            "game_pk": pitches["game_pk"].astype(int),
            "pitcher": pitches["pitcher"].astype(int),
            "pitcher_throws": pitches["p_throws"],
            "pitch_type": pitches["pitch_type"],
            "release_speed": pitches["release_speed"].round(1),
            "spin_rate": pitches["release_spin_rate"].round(0).astype(int),
            "arm_side_break": np.round(arm_side, 1),
            "induced_vertical_break": (pitches["pfx_z"] * 12).round(1),
        }
    )
    table.insert(0, "pitch_id", np.arange(1, len(table) + 1))
    return table.reset_index(drop=True)


def write_table(table: pd.DataFrame, path: Path) -> str:
    """Write a CSV with Unix line endings and return its SHA-256 digest."""

    table.to_csv(path, index=False, lineterminator="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Read the full Statcast file and write both sampled tables."""

    parser = argparse.ArgumentParser(description="Build the Statcast tables.")
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"Full Statcast CSV for 2023-2025 (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Folder for the two tables (default: {DEFAULT_OUTPUT})",
    )
    arguments = parser.parse_args()
    if not arguments.source.is_file():
        raise SystemExit(
            f"Statcast file not found: {arguments.source}. "
            "See data/README.md for how to obtain it."
        )
    arguments.output.mkdir(parents=True, exist_ok=True)

    builders = (
        ("batted_balls.csv", build_batted_balls, BATTED_BALL_SOURCE_COLUMNS),
        ("pitches.csv", build_pitches, PITCH_SOURCE_COLUMNS),
    )
    for name, builder, columns in builders:
        raw = pd.read_csv(arguments.source, usecols=columns, low_memory=False)
        table = builder(raw)
        path = arguments.output / name
        digest = write_table(table, path)
        print(f"wrote {path.as_posix()}: {len(table):,} rows, sha256 {digest[:16]}")


if __name__ == "__main__":
    main()
