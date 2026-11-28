"""Build the player-week panel that every later step reads.

NO LOOKAHEAD. Every feature on a row for season S week W is computable from data
that exists on the Monday after week W's games -- the morning waiver claims are
entered. Concretely: usage features use weeks 1..W inclusive (week W's box score
is known Monday), the availability proxy uses weeks 1..W-1 (it asks whether the
player was rosterable going *into* the week), and the only forward-looking column
is `fwd3`, the training target, which is naturally missing for the current week.

Nothing here may be recomputed with hindsight. If a feature ever needs a value
from week W+1 or later, it does not belong in this file.

Two documented judgement calls, both stated here rather than buried:

1. The empirical Bayes beta priors are fit per position on the pooled
   season-to-date rate distribution across all seasons in the build. That is a
   position-level constant, not a player-level one, so it cannot leak a specific
   player's future -- but it is technically fit on data that includes seasons
   later than a given row. Refitting the prior per week costs a lot of
   complexity for a prior that barely moves; the choice is called out here so it
   is a decision rather than an oversight.

   `eb_tgt_share` and `eb_car_share` are the ONLY two columns this file produces
   that depend on which other seasons are in the build. Every other column is
   computed within a single (player, season) or (season, position, week) group,
   so a row for season S is bit-identical whether the build covers S alone or S
   through 2025 -- `tests/test_features.py::test_only_eb_columns_cross_seasons`
   asserts exactly that rather than leaving it to be believed. For live weekly
   scoring the shared prior is contemporaneous and harmless. For a walk-forward
   replay of a past season it is a genuine leak, so `build(seasons,
   prior_seasons=...)` restricts the rows the prior is fitted on; see
   `outputs/backtests/01_season_replay.py`.

2. `snap_jump` and the CUSUM reference window look back over prior *appearances*,
   not prior week numbers: a bye produces no snap row, and "the last two weeks he
   played" is the meaningful comparison for a role change. `fwd3` instead aligns
   on week *numbers*, since "the next three weeks" is calendar-forward. A week in
   that span where the player's team played but he did not appear scores 0.0 --
   claiming someone who then sits is worth nothing, and dropping those weeks
   would quietly grade every pickup on his good games only. Team byes are
   excluded from the average rather than scored 0, since a bye says nothing
   about the player. `fwd3_played`, the games-played-only alternative, is kept
   alongside it because the choice between them moves measured input importance
   materially -- see outputs/backtests/results_input_importance.txt.

3. The depth chart columns (`dc_*`) for week W come from the chart **in force
   going into week W's games**. nflverse ships two formats: 2013-2024 files are
   week-labelled club submissions, used as labelled; 2025+ files are timestamped
   snapshots with no week column, aligned here by taking, per club, the last
   snapshot strictly before 00:00 UTC on the week's first scheduled game day --
   league-wide first game day, not the club's own, so a Thursday or
   international kickoff anywhere in the league tightens the cutoff for
   everyone. That costs Sunday teams their Friday/Saturday chart updates and
   buys the guarantee that no snapshot taken after any of the week's games can
   describe it. Either way the chart predates the row's own game, which is
   stricter than this file's contract requires -- the Monday after week W would
   allow week W's outcome, and the chart does not even contain that.

Usage:
    python -m src.features                 # default seasons
    python -m src.features 2022 2023       # specific seasons
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PANEL_PATH = PROCESSED_DIR / "panel.csv"

DEFAULT_SEASONS = range(2022, 2027)
POSITIONS = ["QB", "RB", "WR", "TE"]

# 12 teams x 15-man rosters, split by how deep each position is actually rostered.
# A player ranked below this in season-to-date scoring is treated as wire-available.
ROSTER_DEPTH = {"QB": 18, "RB": 46, "WR": 60, "TE": 18}

# Franchise relocations, keyed by the code the *source file* uses.
#
# The three nflverse feeds do not agree on team codes before 2020, and the
# disagreement is silent because every code involved is a valid team somewhere.
# `stats_player_week_{y}.csv` uses the modern franchise code in every season --
# a 2013 Rams row says `LA` -- while `snap_counts_{y}.csv` and `games.csv` use
# the code in force at the time (`STL`). Two things break as a result, and
# neither raises:
#
#   1. The stats-to-snaps merge below joins on `team`, so every player on a
#      relocated franchise fails to match and is dropped by the `matched`
#      filter. In 2013 that is three franchises and 12.1% of stat rows against
#      a ~2.5% baseline.
#   2. `forward_three` asks whether `(season, week, team)` played a game, with
#      `team` from the stats side and the schedule keyed the period-correct way.
#      It never finds one, so `fwd3` -- the training target -- is NaN for every
#      one of those players.
#
# Normalising to the modern code makes all three feeds agree. This is a no-op
# from 2020 on (the last move was Oakland to Las Vegas in 2020), so it cannot
# change anything the shipped 2022-2026 pipeline produces; it is what makes a
# pre-2020 build correct rather than quietly short three teams.
RELOCATIONS = {"STL": "LA", "SD": "LAC", "OAK": "LV"}


def normalize_teams(teams: pd.Series) -> pd.Series:
    """Historical team codes mapped to the modern franchise code."""
    return teams.replace(RELOCATIONS)


# Neutral script: plays where the possession team's pre-snap win probability
# is in this range. Outside it, one side is already playing from ahead or
# behind, and volume stops describing the player and starts describing the
# scoreboard -- garbage-time targets and clock-killing carries both count the
# same as meaningful ones unless this filter excludes them.
NEUTRAL_WP = (0.20, 0.80)

# Kalman local-level filter on the snap series.
KALMAN_Q = 0.010
KALMAN_R = 0.020

# Upward CUSUM on standardized snap share.
CUSUM_K = 0.5
CUSUM_H = 3.0
CUSUM_WARMUP = 3
CUSUM_SD_FLOOR = 0.05


def join_key(names: pd.Series) -> pd.Series:
    """Lowercased name with periods and apostrophes stripped."""
    return (
        names.astype("string")
        .str.lower()
        .str.replace(".", "", regex=False)
        .str.replace("'", "", regex=False)
        .str.strip()
        # snap files often drop the suffix the stats files keep ("brian thomas" vs "brian thomas jr")
        .str.replace(r"\s+(jr|sr|ii|iii|iv|v)$", "", regex=True)
        .str.strip()
    )


def require_rows(frame: pd.DataFrame, path: Path) -> None:
    """Fail loudly on a source file that parsed but carries no data rows."""
    if frame.empty:
        raise SystemExit(
            f"{path.name} has zero data rows. The file exists and parsed, so a "
            "fetch-succeeded check passes and the season would contribute "
            "nothing to the panel without ever failing. nflverse publishes "
            "header-only assets for seasons it does not cover -- snap counts "
            "begin in 2013 -- so this most likely means the season is out of "
            "range for this source rather than that the download broke."
        )


def load_season(year: int) -> pd.DataFrame | None:
    """Weekly stats joined to snap share for one season, or None if not fetched."""
    stats_path = RAW_DIR / f"stats_player_week_{year}.csv"
    snaps_path = RAW_DIR / f"snap_counts_{year}.csv"
    if not stats_path.exists() or not snaps_path.exists():
        print(f"{year}: source files missing, skipping")
        return None

    stats = pd.read_csv(stats_path, low_memory=False)
    # A season asset can exist, return HTTP 200 and contain nothing but a header
    # row -- `snap_counts_2012.csv` is exactly that, 154 bytes of column names.
    # An availability check passes, the frame reads back empty, and the season
    # silently contributes no rows to the panel instead of failing. Assert on
    # the contents, not on the fetch.
    require_rows(stats, stats_path)
    stats = stats[
        (stats["season_type"] == "REG") & (stats["position"].isin(POSITIONS))
    ].copy()

    snaps = pd.read_csv(snaps_path, low_memory=False)
    require_rows(snaps, snaps_path)
    snaps = snaps[snaps["game_type"] == "REG"].copy()

    stats["season"] = year
    snaps["season"] = year
    # snap_counts uses the period-correct code, stats uses the modern one; see
    # RELOCATIONS. Without this the merge below drops three franchises in 2013.
    snaps["team"] = normalize_teams(snaps["team"])
    merged = attach_snaps(stats, snaps)
    pts = merged.get("fantasy_points_ppr")
    if pts is not None:
        coverage_gate(stats, merged, year)
    print(f"{year}: {len(stats):,} stat rows, {len(merged):,} matched to snaps ({len(merged) / max(len(stats), 1):.1%}), "
          f"{len(stats) - len(merged):,} dropped")
    return merged


def last_key(names: pd.Series) -> pd.Series:
    """Last word of the join key (suffixes already removed)."""
    return join_key(names).str.split().str[-1]


def attach_snaps(stats: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """Join stats to offensive snap share by name, team, and week; unmatched rows fall back to a
    last-name match within the same team-week when exactly one snap row has that last name
    (nicknames: "Gabe Davis" against "Gabriel Davis")."""
    keys = ["team", "week", "season"]
    st = stats.copy()
    sn = snaps.copy()
    st["join_key"] = join_key(st["player_display_name"])
    sn["join_key"] = join_key(sn["player"])
    # One snap row per player-team-week: a player can appear twice in a game file,
    # and max() keeps the real offensive workload rather than diluting it.
    sn = sn.groupby(["join_key"] + keys, as_index=False)["offense_pct"].max().rename(columns={"offense_pct": "snap"})
    merged = st.merge(sn, on=["join_key"] + keys, how="left")
    hit = merged["snap"].notna()
    left = merged[~hit].drop(columns=["snap"]).copy()
    if len(left):
        sn["last"] = last_key(sn["join_key"])
        used = set(zip(merged.loc[hit, "join_key"], *[merged.loc[hit, k] for k in keys]))
        free = sn[[(j, *r) not in used for j, *r in zip(sn["join_key"], *[sn[k] for k in keys])]]
        uniq = free.groupby(["last"] + keys).filter(lambda g: len(g) == 1)
        left["last"] = last_key(left["join_key"])
        st_uniq = left.groupby(["last"] + keys)["join_key"].transform("size") == 1
        fb = left[st_uniq].merge(uniq[["last"] + keys + ["snap"]], on=["last"] + keys, how="inner").drop(columns=["last"])
        merged = pd.concat([merged[hit], fb], ignore_index=True)
    else:
        merged = merged[hit]
    return merged.reset_index(drop=True)


MAX_MISSING_POINTS = 0.01  # review check, Nov 28, 2026


def coverage_gate(stats: pd.DataFrame, merged: pd.DataFrame, year: int) -> None:
    """Fail the build if the snap join drops more than 1% of a season's skill-position fantasy points."""
    total = stats["fantasy_points_ppr"].abs().sum()
    kept = merged["fantasy_points_ppr"].abs().sum()
    share = 1 - kept / total if total else 0.0
    if share > MAX_MISSING_POINTS:
        raise ValueError(f"{year}: the snap join drops {share:.2%} of fantasy points (limit {MAX_MISSING_POINTS:.0%})")


def league_points(frame: pd.DataFrame) -> pd.Series:
    """Half PPR, full PPR for tight ends."""
    return pd.Series(
        np.where(
            frame["position"] == "TE",
            frame["fantasy_points_ppr"],
            (frame["fantasy_points"] + frame["fantasy_points_ppr"]) / 2,
        ),
        index=frame.index,
    )


def fit_beta_prior(rates: pd.Series) -> tuple[float, float]:
    """Method-of-moments beta prior. Falls back to uniform when overdispersed."""
    rates = rates.dropna()
    rates = rates[(rates >= 0) & (rates <= 1)]
    if len(rates) < 2:
        return 1.0, 1.0
    mean = float(rates.mean())
    var = float(rates.var(ddof=1))
    if var <= 0 or var >= mean * (1 - mean):
        return 1.0, 1.0
    c = mean * (1 - mean) / var - 1
    if c <= 0:
        return 1.0, 1.0
    return mean * c, (1 - mean) * c


def empirical_bayes_share(
    panel: pd.DataFrame, successes: str, trials: str, out: str,
    prior_mask: pd.Series | None = None,
) -> pd.Series:
    """Shrink each player's season-to-date share toward a per-position beta prior.

    Season-to-date is cumulative through the current week inclusive -- week W's
    box score is known on the Monday the claim is made.

    `prior_mask` selects the rows the beta prior is *fitted* on; the shrinkage is
    applied to every row either way. Default (None) fits on every row in the
    build, which is the documented judgement call at the top of this file: the
    prior is a position-level constant, so it cannot leak a specific player's
    future, but it is technically fitted on rows from seasons later than the row
    it is applied to. For live weekly scoring that is contemporaneous and
    harmless. For a walk-forward replay of a past season it is not -- a 2023
    replay must not see a prior shaped by 2024 and 2025 -- so
    `outputs/backtests/01_season_replay.py` passes a mask restricted to that
    replay's training seasons. See the module docstring of that file.
    """
    group = panel.groupby(["player_id", "season"], sort=False)
    cum_successes = group[successes].cumsum()
    cum_trials = group[trials].cumsum()

    raw_rate = np.where(cum_trials > 0, cum_successes / cum_trials.replace(0, np.nan), np.nan)
    raw_rate = pd.Series(raw_rate, index=panel.index)

    result = pd.Series(np.nan, index=panel.index, dtype=float)
    for position, idx in panel.groupby("position", sort=False).groups.items():
        fit_on = raw_rate.loc[idx]
        if prior_mask is not None:
            fit_on = fit_on[prior_mask.loc[idx].to_numpy()]
        alpha, beta = fit_beta_prior(fit_on)
        result.loc[idx] = (cum_successes.loc[idx] + alpha) / (
            cum_trials.loc[idx] + alpha + beta
        )
        print(
            f"  {out} prior {position}: alpha={alpha:.3f} beta={beta:.3f} "
            f"(fitted on {len(fit_on.dropna()):,} rows)"
        )
    return result


def kalman_local_level(series: np.ndarray) -> np.ndarray:
    """1-D local-level filter, initialized at the first observation."""
    out = np.empty(len(series), dtype=float)
    if len(series) == 0:
        return out
    x = float(series[0])
    p = KALMAN_R
    out[0] = x
    for i in range(1, len(series)):
        p += KALMAN_Q
        k = p / (p + KALMAN_R)
        x = x + k * (float(series[i]) - x)
        p = (1 - k) * p
        out[i] = x
    return out


def upward_cusum(series: np.ndarray) -> np.ndarray:
    """Upward CUSUM against the player's own prior mean and sd, reset on signal."""
    n = len(series)
    out = np.zeros(n, dtype=float)
    s = 0.0
    for i in range(n):
        if i < CUSUM_WARMUP:
            continue
        prior = series[:i]
        mean = float(np.mean(prior))
        sd = max(float(np.std(prior, ddof=1)) if len(prior) > 1 else 0.0, CUSUM_SD_FLOOR)
        z = (float(series[i]) - mean) / sd
        s = max(0.0, s + z - CUSUM_K)
        out[i] = s
        if s > CUSUM_H:
            s = 0.0
    return out


# The one offensive personnel group the 2025+ depth chart feed publishes.
# Older seasons label the whole offense as one formation instead.
DC_OFFENSE_POS_GRP = "3WR 1TE"


def _dc_week_cutoffs(season: int, games: pd.DataFrame) -> pd.Series:
    """00:00 UTC on each week's first scheduled game day, indexed by week.

    The alignment cutoff for the timestamped depth chart format. League-wide
    first game day, not the club's own: a Thursday or international kickoff
    anywhere tightens the cutoff for every club that week, which loses Sunday
    teams their Friday and Saturday chart updates and guarantees that no
    snapshot taken after any of the week's games can be assigned to it.

    The date boundary rather than kickoff time keeps the comparison in one
    clock. `dt` is UTC; `gameday` in nfldata is anchored to US/Eastern (the
    2026 Melbourne opener is recorded under its Eastern date, not its
    Friday-local one), so 00:00 UTC on a gameday is 7-8pm Eastern the evening
    before, and every kickoff -- London and Melbourne included -- lands hours
    after it. Checked against the schedule rather than assumed: across every
    regular-season game in games.csv (2000-2026), no kickoff precedes its own
    gameday's midnight UTC; the closest margin is about 13 hours.
    """
    rows = games[(games["season"] == season) & (games["game_type"] == "REG")]
    first = rows.groupby("week")["gameday"].min()
    return pd.to_datetime(first, utc=True)


def _dc_ranks_weekly(frame: pd.DataFrame) -> pd.DataFrame:
    """The 2013-2024 format: week-labelled club submissions, `depth_team` rank.

    A club lists up to three slots per position (LWR/RWR/SWR each carry their
    own 1-2-3), so a player's rank at his position is the best rank across his
    offense listings. `depth_team` never exceeds 3 in this format -- a player
    deeper than third string is simply absent, so NaN downstream means "not on
    the chart", which in this era is itself roughly "fourth string or worse".
    """
    rows = frame[
        (frame["game_type"] == "REG")
        & (frame["formation"] == "Offense")
        & frame["position"].isin(POSITIONS)
        & frame["gsis_id"].notna()
        & frame["week"].notna()
    ].copy()
    rows["team"] = normalize_teams(rows["club_code"])
    rows["week"] = rows["week"].astype(int)
    rows["dc_rank"] = pd.to_numeric(rows["depth_team"], errors="coerce")
    rows = rows[rows["dc_rank"].notna()]
    return rows.groupby(["gsis_id", "week", "team"], as_index=False)["dc_rank"].min()


def _dc_ranks_snapshots(frame: pd.DataFrame, cutoffs: pd.Series) -> pd.DataFrame:
    """The 2025+ format: timestamped snapshots, no week column.

    Per club and week, the last snapshot strictly before that week's cutoff --
    see `_dc_week_cutoffs` for what the cutoff is and why. `pos_rank` is the
    rank within a slot (the three starting receiver slots each carry their own
    1..N), so a player's rank at his position is again the best rank across his
    listings. This format lists a full roster's depth where the older one stops
    at 3, so ranks here run past 10; the walk-forward validation treats that
    era break as the old format's charts simply being shallower.
    """
    rows = frame[
        (frame["pos_grp"] == DC_OFFENSE_POS_GRP)
        & frame["pos_abb"].isin(POSITIONS)
        & frame["gsis_id"].notna()
    ].copy()
    rows["dt"] = pd.to_datetime(rows["dt"], utc=True)
    rows["team"] = normalize_teams(rows["team"])
    out = []
    for week, cutoff in cutoffs.items():
        eligible = rows[rows["dt"] < cutoff]
        if eligible.empty:
            continue
        latest = eligible.groupby("team")["dt"].transform("max")
        ranks = (
            eligible[eligible["dt"] == latest]
            .groupby(["gsis_id", "team"], as_index=False)["pos_rank"].min()
            .rename(columns={"pos_rank": "dc_rank"})
        )
        ranks["week"] = int(week)
        out.append(ranks)
    if not out:
        return pd.DataFrame(columns=["gsis_id", "week", "team", "dc_rank"])
    return pd.concat(out, ignore_index=True)


def load_depth_charts(
    seasons, games_path: Path | str | None = None
) -> tuple[pd.DataFrame, list[int]]:
    """Depth chart rank going into each week, per (player, season, week, team).

    Returns the frame and the seasons actually covered, so a season whose file
    has not been fetched stays NaN in the panel rather than being reported as
    "not on the chart". Columns: `player_id` (the GSIS id both the stats feed
    and the depth charts carry), `season`, `week`, `team` (modern franchise
    code -- the raw files use the period-correct one, see RELOCATIONS),
    `dc_rank`, and `dc_rank_prev`, the same player's rank going into the
    previous week. `dc_rank_prev` is player-level rather than player-team so a
    mid-season trade still has a defined "where did he sit last week".

    The weekly-format files carry one phantom REG-labelled submission past
    each season's final week (all 32 clubs file a week-18 chart in a 17-week
    season). Those rows survive here and are harmless: the panel has no
    week-18 rows for such a season to join them to, and `dc_rank_prev` for a
    real week only ever looks one week back, never forward.
    """
    games = None
    frames = []
    covered: list[int] = []
    for year in seasons:
        path = RAW_DIR / f"depth_charts_{year}.csv"
        if not path.exists():
            print(f"{year}: depth_charts missing, dc_* not computed for this season")
            continue
        dc = pd.read_csv(path, low_memory=False)
        require_rows(dc, path)
        if "dt" in dc.columns:
            if games is None:
                games_file = Path(games_path or (RAW_DIR / "games.csv"))
                games = pd.read_csv(games_file, low_memory=False)
                require_rows(games, games_file)
            ranks = _dc_ranks_snapshots(dc, _dc_week_cutoffs(year, games))
        else:
            ranks = _dc_ranks_weekly(dc)
        ranks["season"] = year
        frames.append(ranks)
        covered.append(year)

    if not frames:
        empty = pd.DataFrame(
            columns=["player_id", "season", "week", "team", "dc_rank", "dc_rank_prev"]
        )
        return empty, covered

    ranks = pd.concat(frames, ignore_index=True)
    by_player = ranks.groupby(["gsis_id", "season", "week"], as_index=False)[
        "dc_rank"
    ].min()
    prev = by_player.assign(week=by_player["week"] + 1).rename(
        columns={"dc_rank": "dc_rank_prev"}
    )
    ranks = ranks.merge(prev, on=["gsis_id", "season", "week"], how="left")
    return ranks.rename(columns={"gsis_id": "player_id"}), covered


PBP_COLUMNS = [
    "season", "week", "season_type", "wp", "pass_attempt", "rush_attempt",
    "receiver_player_id", "rusher_player_id",
]


def load_neutral_opp(seasons) -> tuple[pd.DataFrame, list[int]]:
    """Targets plus carries on neutral-script plays, per player-week.

    Read straight from play_by_play_{year}.csv.gz -- `wp` is the possession
    team's pre-snap win probability, so it is known before the play and
    carries no lookahead. A season whose pbp file has not been fetched is
    skipped and reported, not silently zeroed, so the caller can tell "no
    neutral volume" from "not covered by this build".
    """
    frames = []
    covered: list[int] = []
    for year in seasons:
        path = RAW_DIR / f"play_by_play_{year}.csv.gz"
        if not path.exists():
            print(f"{year}: play_by_play missing, neutral_opp not computed for this season")
            continue

        pbp = pd.read_csv(path, low_memory=False, usecols=PBP_COLUMNS)
        pbp = pbp[
            (pbp["season_type"] == "REG") & pbp["wp"].between(*NEUTRAL_WP)
        ]

        targets = (
            pbp[(pbp["pass_attempt"] == 1) & pbp["receiver_player_id"].notna()]
            .groupby(["week", "receiver_player_id"])
            .size()
        )
        targets.index = targets.index.set_names(["week", "player_id"])

        carries = (
            pbp[(pbp["rush_attempt"] == 1) & pbp["rusher_player_id"].notna()]
            .groupby(["week", "rusher_player_id"])
            .size()
        )
        carries.index = carries.index.set_names(["week", "player_id"])

        combined = pd.concat(
            [targets.rename("t"), carries.rename("c")], axis=1
        ).fillna(0.0)
        combined["neutral_opp"] = combined["t"] + combined["c"]
        combined = combined.reset_index()
        combined["season"] = year
        frames.append(combined[["player_id", "season", "week", "neutral_opp"]])
        covered.append(year)

    if not frames:
        return pd.DataFrame(columns=["player_id", "season", "week", "neutral_opp"]), covered
    return pd.concat(frames, ignore_index=True), covered


def load_schedule(
    games_path: Path | str | None = None,
) -> tuple[set[tuple[int, int, str]], dict[int, int]]:
    """(season, week, team) triples that had a regular-season game, and each
    season's final regular-season week. Used to tell a bye from a healthy scratch.

    `games_path` defaults to the downloaded schedule; tests point it at the
    committed fixture so they do not depend on `make data` having run.
    """
    games = pd.read_csv(games_path or (RAW_DIR / "games.csv"), low_memory=False)
    require_rows(games, Path(games_path or (RAW_DIR / "games.csv")))
    games = games[games["game_type"] == "REG"]
    # games.csv is period-correct (`STL` in 2013); the panel carries the modern
    # code from the stats feed. Normalise or every relocated-franchise player
    # looks like he had a bye every week and his fwd3 comes back NaN.
    for column in ("home_team", "away_team"):
        games[column] = normalize_teams(games[column])
    played = set(
        zip(games["season"], games["week"], games["away_team"])
    ) | set(zip(games["season"], games["week"], games["home_team"]))
    last_week = games.groupby("season")["week"].max().to_dict()
    return played, last_week


def forward_three(panel: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Mean points over weeks W+1..W+3, under both defensible definitions.

    `fwd3` (the training target) scores a week his team played but he did not
    appear in as 0.0 -- that is what the claim actually returned, and it is
    defined across the whole wire universe.

    `fwd3_played` averages only the games he actually played. It grades the
    player rather than the claim, and is undefined for someone who never plays
    again, so it silently drops the busts that matter most.

    Both are kept because they are not interchangeable: the choice moves
    measured input importance materially (see outputs/backtests). A team bye is
    excluded from both, since a bye says nothing about the player.
    """
    played, last_week = load_schedule()
    claimed = pd.Series(np.nan, index=panel.index, dtype=float)
    playing = pd.Series(np.nan, index=panel.index, dtype=float)
    for (_, season), group in panel.groupby(["player_id", "season"], sort=False):
        by_week = dict(zip(group["week"], group["pts"]))
        final = last_week.get(season, 18)
        for idx, week, team in zip(group.index, group["week"], group["team"]):
            span = [
                w
                for w in (week + 1, week + 2, week + 3)
                if w <= final and (season, w, team) in played
            ]
            if span:
                claimed.loc[idx] = float(np.mean([by_week.get(w, 0.0) for w in span]))
            appeared = [by_week[w] for w in span if w in by_week]
            if appeared:
                playing.loc[idx] = float(np.mean(appeared))
    return claimed, playing


def build(seasons, prior_seasons=None) -> pd.DataFrame:
    """The panel over `seasons`.

    `prior_seasons`, when given, restricts the seasons the empirical Bayes beta
    priors are *fitted* on -- the one quantity in this file computed across the
    whole build rather than per season. Default None fits them on everything,
    which is the shipped behaviour. Every other column here is computed within a
    single (player, season) or (season, position, week) group and is therefore
    bit-identical whether or not later seasons are in the build; that is
    asserted in tests/test_features.py rather than asserted in prose.
    """
    frames = [f for f in (load_season(y) for y in seasons) if f is not None]
    if not frames:
        raise SystemExit("no seasons available -- run `make data` first")

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["player_id", "season", "week"]).reset_index(drop=True)

    panel["pts"] = league_points(panel)

    # --- team context -------------------------------------------------------
    team_totals = panel.groupby(["season", "team", "week"])[["targets", "carries"]].transform("sum")
    panel["team_tgt"] = team_totals["targets"]
    panel["team_car"] = team_totals["carries"]
    panel["tgt_share"] = panel["targets"] / panel["team_tgt"].replace(0, np.nan)
    panel["carry_share"] = panel["carries"] / panel["team_car"].replace(0, np.nan)
    panel["wopr_opp"] = panel["carries"] + 2.5 * panel["targets"]

    by_player = panel.groupby(["player_id", "season"], sort=False)

    # --- role trajectory ----------------------------------------------------
    prior_two = by_player["snap"].transform(
        lambda s: s.shift(1).rolling(2, min_periods=1).mean()
    )
    panel["snap_jump"] = panel["snap"] - prior_two

    if prior_seasons is None:
        prior_mask = None
        print("empirical bayes priors (fitted on every season in the build):")
    else:
        prior_mask = panel["season"].isin(list(prior_seasons))
        print(f"empirical bayes priors (fitted on {sorted(prior_seasons)} only):")
    panel["eb_tgt_share"] = empirical_bayes_share(
        panel, "targets", "team_tgt", "eb_tgt_share", prior_mask
    )
    panel["eb_car_share"] = empirical_bayes_share(
        panel, "carries", "team_car", "eb_car_share", prior_mask
    )

    panel["kal_role"] = by_player["snap"].transform(
        lambda s: kalman_local_level(s.to_numpy())
    )
    panel["cusum"] = by_player["snap"].transform(lambda s: upward_cusum(s.to_numpy()))

    panel["pts_lag1"] = by_player["pts"].shift(1)

    # --- target -------------------------------------------------------------
    panel["fwd3"], panel["fwd3_played"] = forward_three(panel)

    # --- neutral-script opportunity -------------------------------------
    neutral, covered_seasons = load_neutral_opp(seasons)
    if covered_seasons:
        panel = panel.merge(neutral, on=["player_id", "season", "week"], how="left")
        covered = panel["season"].isin(covered_seasons)
        # A row in a covered season with no merge match had zero neutral-script
        # plays that week -- a real zero. A row in an uncovered season is
        # genuinely unknown and stays NaN rather than being reported as zero.
        panel.loc[covered, "neutral_opp"] = panel.loc[covered, "neutral_opp"].fillna(0.0)
    else:
        panel["neutral_opp"] = np.nan

    # --- depth chart role ---------------------------------------------------
    # The chart in force going into week W's games -- documented judgement call
    # 3 at the top of this file. Joined on the GSIS id both feeds carry, plus
    # the modern team code, so a player is read off his own club's chart. A row
    # in a covered season with no match means the player was not on his club's
    # offense chart at QB/RB/WR/TE that week -- informative in itself (the
    # 2013-2024 format stops at third string) -- and stays NaN rather than
    # being given a sentinel depth. An uncovered season is genuinely unknown
    # and is also NaN; the coverage print below is what tells them apart.
    dc, dc_covered = load_depth_charts(seasons)
    if dc_covered:
        panel = panel.merge(
            dc,
            on=["player_id", "season", "week", "team"],
            how="left",
            validate="many_to_one",
        )
    else:
        panel["dc_rank"] = np.nan
        panel["dc_rank_prev"] = np.nan
    listed = panel["dc_rank"].notna()
    panel["dc_is_starter"] = np.where(listed, (panel["dc_rank"] == 1.0).astype(float), np.nan)
    panel["dc_top2"] = np.where(listed, (panel["dc_rank"] <= 2.0).astype(float), np.nan)
    # Positive = moved up the chart since last week. Kept, with dc_rank_prev,
    # so the null on chart *movement* stays reproducible next to the level.
    panel["dc_improve"] = panel["dc_rank_prev"] - panel["dc_rank"]
    for year in dc_covered:
        in_season = panel["season"] == year
        rate = listed[in_season].mean() if in_season.any() else float("nan")
        print(f"  depth charts {year}: {rate:.1%} of panel rows carry a chart rank")

    # --- waiver availability proxy -----------------------------------------
    # Strictly *before* this week: it asks whether the player was rosterable
    # going into the week, which is what determines whether he sat on the wire.
    panel["cum_before"] = by_player["pts"].transform(lambda s: s.shift(1).cumsum().fillna(0.0))
    panel["rank_before"] = panel.groupby(["season", "position", "week"])["cum_before"].rank(
        ascending=False, method="min"
    )
    panel["on_wire"] = panel["rank_before"] > panel["position"].map(ROSTER_DEPTH)

    keep = [
        "player_id", "player_display_name", "position", "team", "season", "week",
        "snap", "snap_jump", "targets", "carries", "receptions", "air_yards_share",
        "team_tgt", "team_car", "tgt_share", "carry_share", "wopr_opp",
        "eb_tgt_share", "eb_car_share", "kal_role", "cusum",
        "dc_rank", "dc_rank_prev", "dc_is_starter", "dc_top2", "dc_improve",
        "pts", "pts_lag1", "fwd3", "fwd3_played", "neutral_opp",
        "cum_before", "rank_before", "on_wire",
    ]
    return panel[keep]


def main(argv: list[str]) -> int:
    seasons = [int(a) for a in argv] if argv else list(DEFAULT_SEASONS)
    panel = build(seasons)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_PATH, index=False)

    print(f"\nwrote {PANEL_PATH.relative_to(ROOT)}")
    print(f"rows: {len(panel):,}")
    print(f"seasons: {sorted(panel['season'].unique().tolist())}")
    print(f"positions: {panel['position'].value_counts().to_dict()}")
    print(f"on_wire rows: {int(panel['on_wire'].sum()):,}")
    print(f"rows with fwd3: {int(panel['fwd3'].notna().sum()):,}")
    print(f"rows with fwd3_played: {int(panel['fwd3_played'].notna().sum()):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
