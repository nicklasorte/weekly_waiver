"""Keeper-set rule backtest (registered in docs/rules/keeper_set.md).

    .venv/bin/python -I scripts/keeper_set_backtest.py count   # data counts only -> outputs/draft/keeper_set_counts.json
    .venv/bin/python -I scripts/keeper_set_backtest.py run     # the registered test -> outputs/draft/keeper_set_backtest.json

For each keeper decision (2024, 2025, 2026), every fit uses only data from before that season. Realized 2026
values use Weeks 1-11, scaled to 17 weeks (the registered choice).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import draft as D  # noqa: E402

DECISIONS = (2024, 2025, 2026)
PARTIAL = {2026: 11}          # last complete 2026 week in the realized numbers (registered)
B = 1000                       # bootstrap draws for S (flags, intervals)
B_TEAM = 2000                  # team-season bootstrap draws for the pass rule
OUT = D.OUT


def load():
    ids = D.ids()
    espn = ids.dropna(subset=["espn_id"]).drop_duplicates("espn_id").set_index("espn_id")
    fp = ids.dropna(subset=["fantasypros_id"]).drop_duplicates("fantasypros_id").set_index("fantasypros_id")
    st, _ = D.starters()
    rv = D.realized_vor(D.stats_weeks(), st, PARTIAL)
    rv["vor0"] = rv["vor"].clip(lower=0)
    e = pd.read_parquet(D.require(D.FPECR), columns=["fp_page", "ecr_type", "scrape_date", "player", "id", "pos", "ecr"])
    dy = D.november_dynasty(e)
    dy["id"] = dy["id"].astype(str)
    dy["espn_id"] = dy["id"].map(fp["espn_id"])
    dy["gsis_id"] = dy["id"].map(fp["gsis_id"])
    dy["birthdate"] = dy["id"].map(fp["birthdate"])
    dr = pd.read_csv(D.LEAGUE / "drafts.csv", dtype={"espn_player_id": str})
    picks = D.league_picks()
    ros = pd.read_csv(D.LEAGUE / "rosters_weekly.csv", dtype={"espn_player_id": str})
    return dict(ids=ids, espn=espn, rv=rv, dy=dy, dr=dr, picks=picks, ros=ros, starters=st)


def realized_lookup(L):
    """(gsis_id, season) -> max(0, VOR); a mapped player with no stats row that season scored 0 -> VOR0 = 0."""
    return L["rv"].set_index(["player_id", "season"])["vor0"].to_dict()


def pairs(L, before: int) -> pd.DataFrame:
    """Dynasty rank -> realized max(0, VOR) pairs for seasons before `before` (complete seasons only)."""
    rl = realized_lookup(L)
    x = L["dy"][(L["dy"]["season"] < before) & (L["dy"]["season"] <= D.LAST_COMPLETE)
                & (L["dy"]["season"] >= 2021)].copy()
    x = x[x["gsis_id"].notna()]
    x["vor0"] = [rl.get((g, s), 0.0) for g, s in zip(x["gsis_id"], x["season"])]
    return x


def pick_vor0(L, seasons) -> pd.DataFrame:
    """Non-keeper league skill picks in `seasons`, with realized max(0, VOR) in their season."""
    rl = realized_lookup(L)
    p = L["picks"][(L["picks"]["keeper"] == 0) & L["picks"]["pos"].isin(D.POOL) & L["picks"]["season"].isin(seasons)].copy()
    p["gsis_id"] = p["espn_player_id"].map(L["espn"]["gsis_id"])
    p["vor0"] = [rl.get((g, s), 0.0) if isinstance(g, str) else np.nan for g, s in zip(p["gsis_id"], p["season"])]
    return p


def candidates(L, s: int) -> pd.DataFrame:
    """Every team's eligible skill players for the season-`s` keeper decision: final (period 18) roster of s-1,
    not kept in s-1; cost round = s-1 draft round (None if undrafted); November s-1 dynasty rank."""
    r = L["ros"][(L["ros"]["season"] == s - 1) & (L["ros"]["scoring_period"] == 18)][["team_id", "espn_player_id"]].copy()
    prev = L["dr"][L["dr"]["season"] == s - 1].set_index("espn_player_id")
    r["kept_prev"] = r["espn_player_id"].map(prev["keeper"]).fillna(0).astype(int) == 1
    r["cost"] = r["espn_player_id"].map(prev["round"])
    dy = L["dy"][L["dy"]["season"] == s].dropna(subset=["espn_id"]).drop_duplicates("espn_id").set_index("espn_id")
    r["pos"] = r["espn_player_id"].map(dy["pos"]).fillna(r["espn_player_id"].map(L["espn"]["position"]))
    r["pos_rank"] = r["espn_player_id"].map(dy["pos_rank"])
    r["birthdate"] = r["espn_player_id"].map(L["espn"]["birthdate"])
    r["gsis_id"] = r["espn_player_id"].map(L["espn"]["gsis_id"])
    n_listed = L["dy"][L["dy"]["season"] == s].groupby("pos").size()
    r["listed"] = r["pos_rank"].notna()
    r["pos_rank"] = r["pos_rank"].fillna(r["pos"].map(n_listed + 1))
    cur = L["dr"][(L["dr"]["season"] == s) & (L["dr"]["keeper"] == 1)]
    r = r.merge(cur[["team_id", "espn_player_id"]].assign(actual=True), on=["team_id", "espn_player_id"], how="left")
    r["actual"] = r["actual"].fillna(False).astype(bool)
    r["season"] = s
    r = r[r["pos"].isin(D.POOL) & ~r["kept_prev"]].copy()
    rl = realized_lookup(L)
    r["real_vor0"] = [rl.get((g, s), 0.0) if isinstance(g, str) else np.nan for g in r["gsis_id"]]
    r["cost"] = r["cost"].astype("Int64")
    return r.reset_index(drop=True)


def count() -> dict:
    L = load()
    out = {"seasons": {}}
    for s in DECISIONS:
        c = candidates(L, s)
        cur = L["dr"][(L["dr"]["season"] == s) & (L["dr"]["keeper"] == 1)]
        k = cur.groupby("team_id").size()
        on = c[c["actual"]]
        unm = c["gsis_id"].isna()
        bad_team = c[unm & c["actual"]]["team_id"].unique()
        pp = pairs(L, s)
        pk = pick_vor0(L, range(2023, s))
        dy_s = L["dy"][L["dy"]["season"] == s]
        in_pool = dy_s[dy_s["pos_rank"] <= dy_s["pos"].map(D.POOL)]
        out["seasons"][s] = dict(
            teams_keeping=int(len(k)), keepers=int(k.sum()), keepers_found_eligible=int(len(on)),
            eligible_players=int(len(c)), eligible_unmatched_to_stats=int(unm.sum()),
            eligible_unmatched_share=round(float(unm.mean()), 4), teams_with_unmatched_keeper=int(len(bad_team)),
            eligible_listed_in_dynasty=int(c["listed"].sum()),
            fit_pairs=int(len(pp)), fit_pair_seasons=sorted(int(x) for x in pp["season"].unique()),
            dynasty_pool_unmapped_share=round(float(in_pool["gsis_id"].isna().mean()), 4),
            slot_picks=int(pk["vor0"].notna().sum()), slot_picks_unmatched=int(pk["vor0"].isna().sum()),
            slot_picks_by_round={int(a): int(b) for a, b in pk.groupby("round").size().items()},
            keeper_count_hist={int(a): int(b) for a, b in k.value_counts().sort_index().items()})
        out["seasons"][s]["feasible_team_seasons"] = int(len(k)) - int(len(bad_team))
    out["feasible_team_seasons"] = sum(v["feasible_team_seasons"] for v in out["seasons"].values())
    out["realized_2026_weeks"] = PARTIAL[2026]
    (OUT / "keeper_set_counts.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "count"
    if cmd == "count":
        print(json.dumps(count(), indent=1))
    else:
        print(json.dumps(run(), indent=1))
