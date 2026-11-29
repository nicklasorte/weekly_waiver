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


def v2_replica(L, d, s: int) -> dict:
    """P(surplus > 0) by espn_id for season s's candidates, the v2 rule rebuilt on data before s."""
    st = L["starters"]
    dy = L["dy"][L["dy"]["season"] == s].copy()
    proj = {}
    for pos in D.POOL:
        tr = d[(d["season"] < s) & (d["season"] <= D.LAST_COMPLETE) & (d["pos"] == pos) & d["in_pool"]]
        te = dy[dy["pos"] == pos].assign(log_pos_rank=lambda x: np.log(x["pos_rank"]))
        if len(tr) and len(te):
            proj.update(dict(zip(te.index, D._iso(tr, te))))
    dy["proj"] = pd.Series(proj)
    rep = D.replacement_levels(dy, st)
    dy["vor"] = dy["proj"] - dy["pos"].map(rep)
    rows = []
    for ps in range(2023, s):
        dd = d.copy()
        m = dd["season"] == ps
        dd.loc[m, "A"] = D.project(dd, ps, "A")[m]
        b = D.board(dd, ps)
        b["espn_id"] = dd.loc[b.index, "espn_id"]
        x = L["picks"][(L["picks"]["season"] == ps) & (L["picks"]["keeper"] == 0) & L["picks"]["pos"].isin(D.POOL)].merge(
            b[["espn_id", "vor"]], left_on="espn_player_id", right_on="espn_id", how="inner")
        rows.append(x[["pick", "vor"]])
    curve = D.pick_value_curve(pd.concat(rows, ignore_index=True))
    d1r = pd.read_csv(OUT / "d1_rows.csv.gz")
    d1r = d1r[d1r["season"] < s]
    resid = {p: (g["y"] - g["A"]).to_numpy() for p, g in d1r.groupby("pos")}
    vor = dy.dropna(subset=["espn_id"]).drop_duplicates("espn_id").set_index("espn_id")[["vor", "pos"]]
    c = candidates(L, s)
    out = {}
    for r in c.itertuples():
        if r.espn_player_id not in vor.index or np.isnan(vor.loc[r.espn_player_id, "vor"]):
            continue
        rnd = 15 if pd.isna(r.cost) else int(r.cost)
        sv = curve((rnd - 1) * D.N_TEAMS + 6.5)
        out[r.espn_player_id] = D.p_surplus(float(vor.loc[r.espn_player_id, "vor"]), sv, resid[r.pos])
    return out


def run() -> dict:
    L = load()
    d = D.frame()
    rl = realized_lookup(L)
    rows = []
    for s in DECISIONS:
        c = candidates(L, s)
        f = D.iso_value(pairs(L, s))
        slot = D.slot_means(pick_vor0(L, range(2023, s)))
        real_slot = D.slot_means(pick_vor0(L, [s]))
        p2 = v2_replica(L, d, s)
        cur = L["dr"][(L["dr"]["season"] == s) & (L["dr"]["keeper"] == 1)]
        for team, g in c.groupby("team_id"):
            act = cur[cur["team_id"] == team]
            k = len(act)
            if k == 0:
                continue
            value = {r.espn_player_id: f(r.pos, r.pos_rank) for r in g.itertuples()}
            cost = {r.espn_player_id: (None if pd.isna(r.cost) else int(r.cost)) for r in g.itertuples()}
            real = dict(zip(g["espn_player_id"], g["real_vor0"]))
            rule = D.best_keeper_set(value, cost, slot, k)
            v2 = D.v2_choice({p: v for p, v in p2.items() if p in cost}, k)
            a_ids = tuple(act["espn_player_id"])
            a_real = {p: rl.get((L["espn"].loc[p, "gsis_id"], s), 0.0) for p in a_ids}
            a_cost = dict(zip(act["espn_player_id"], act["round"].astype(int)))
            rows.append(dict(
                season=s, team_id=int(team), k=k, n_eligible=int(len(g)),
                rule=D.set_value(rule, real, cost, real_slot), actual=D.set_value(a_ids, a_real, a_cost, real_slot),
                v2=D.set_value(v2, real, cost, real_slot),
                rule_set=";".join(L["espn"].loc[list(rule), "name"]) if rule else "",
                actual_set=";".join(L["espn"].loc[list(a_ids), "name"]),
                v2_set=";".join(L["espn"].loc[list(v2), "name"]) if v2 else "",
                rule_n=len(rule), v2_n=len(v2), rule_eq_actual=set(rule) == set(a_ids), rule_eq_v2=set(rule) == set(v2)))
    t = pd.DataFrame(rows)
    t.round(2).to_csv(OUT / "keeper_set_backtest_rows.csv", index=False)

    def compare(x, a):
        diff = (x["rule"] - x[a]).to_numpy()
        idx = np.random.default_rng(0).integers(0, len(diff), (B_TEAM, len(diff)))
        b = diff[idx].sum(1)
        return dict(total=round(float(diff.sum()), 1), ci=[round(float(v), 1) for v in np.percentile(b, [2.5, 97.5])],
                    by_season={int(k): round(float(v), 1) for k, v in (x["rule"] - x[a]).groupby(x["season"]).sum().items()},
                    team_seasons_better=int((diff > 1e-9).sum()), worse=int((diff < -1e-9).sum()),
                    same=int((np.abs(diff) <= 1e-9).sum()))

    res = dict(team_seasons=int(len(t)), keepers=int(t["k"].sum()),
               totals={a: round(float(t[a].sum()), 1) for a in ("rule", "actual", "v2")},
               totals_by_season={a: {int(k): round(float(v), 1) for k, v in t.groupby("season")[a].sum().items()}
                                 for a in ("rule", "actual", "v2")},
               rule_vs_actual=compare(t, "actual"), rule_vs_v2=compare(t, "v2"),
               complete_seasons_only={a: compare(t[t["season"] < 2026], a) for a in ("actual", "v2")},
               players_kept={a: int(t[f"{a}_n"].sum()) if a != "actual" else int(t["k"].sum()) for a in ("rule", "v2", "actual")},
               rule_same_set_as_actual=int(t["rule_eq_actual"].sum()), rule_same_set_as_v2=int(t["rule_eq_v2"].sum()),
               realized_2026_weeks=PARTIAL[2026])
    ok = {a: res[f"rule_vs_{a}"]["total"] > 0 and res[f"rule_vs_{a}"]["ci"][0] > 0 for a in ("actual", "v2")}
    res["outcome"] = ("pass" if all(ok.values()) else "fail against both" if not any(ok.values())
                      else "fail against actual" if not ok["actual"] else "fail against v2")
    res["passes"] = bool(all(ok.values()))
    (OUT / "keeper_set_backtest.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "count"
    if cmd == "count":
        print(json.dumps(count(), indent=1))
    else:
        print(json.dumps(run(), indent=1))
