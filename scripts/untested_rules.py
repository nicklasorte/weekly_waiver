"""Tests of three rules the live tools use without evidence (registered in docs/rules/untested_rules.md).

    .venv/bin/python scripts/untested_rules.py count     # the data counts written into the registration
    .venv/bin/python scripts/untested_rules.py run       # run the registered tests, write results
    .venv/bin/python scripts/untested_rules.py render    # rewrite the results section from results.json

A. P_FLAG (src/edge.py): flag "might sit" below 0.85 chance to play, against 0.75 and 0.95.
B. Insurance-board order (src/playoffs.py risk_weighted): (1 - p_play_next) x weighted_loss against weighted_loss alone.
C. Acting before Friday on Wednesday practice status: needs a Wednesday status; the injuries file has one per week.

Results go to outputs/experiments/untested_rules/ and the results section of docs/rules/untested_rules.md.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.q_calib as qc  # noqa: E402
from src.availability import STATUS_CAP  # noqa: E402
from src.round3 import AV_F, INJ  # noqa: E402

OUT = ROOT / "outputs" / "experiments" / "untested_rules"
DOC = ROOT / "docs" / "rules" / "untested_rules.md"
SEASONS = (2023, 2024, 2025, 2026)
THRESH = (0.75, 0.85, 0.95)
B_SEASONS = (2023, 2024, 2025)
B_WEEKS = [14, 15, 16, 17]
B_DECISION = 13
B_WEIGHTS = {14: 1.0, 15: 1.0, 16: 0.75, 17: 0.75}  # live default: p_final 0.75 on the final's weeks
N_BOOT = 4000
REPORT_F = [c for c in AV_F if c.startswith(("st_", "pr_"))]


# --------------------------------------------------------------------------
# chance-to-play rows, scored the way the live tool scores them
# --------------------------------------------------------------------------

def rows() -> pd.DataFrame:
    a = qc.combine_rows([pd.read_csv(f) for f in sorted(qc.OUT.glob("avail_rows_*.csv.gz"))])
    inj = pd.read_csv(INJ, usecols=["gsis_id", "season", "week", "team", "game_type"], low_memory=False)
    inj = inj[inj["game_type"] == "REG"].drop_duplicates(["gsis_id", "season", "week"], keep="last")
    a = a.merge(inj.rename(columns={"gsis_id": "player_id", "week": "t"})[["player_id", "season", "t", "team"]],
                on=["player_id", "season", "t"], how="left")
    return a


def live_p(a: pd.DataFrame) -> pd.Series:
    """Walk-forward p_model, Questionable rows recalibrated walk-forward (improvement #1), status caps (Doubtful 0.01,
    Out 0) -- the steps src.availability.play_probability applies live."""
    p = a["p_model"].copy()
    for s in SEASONS:
        c = qc.calibrated(a[a["p_model"].notna()], s)
        p.loc[c.index] = c
    for st, cap in STATUS_CAP.items():
        m = a["report_status"] == st
        p[m] = np.minimum(p[m], cap)
    return p


def tuesday_p(a: pd.DataFrame, seasons) -> pd.Series:
    """Walk-forward classifier (same settings as round-3 E2) scored with no injury report for the target week:
    what the live board sees on Tuesday, before Wednesday's report."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from src.points_lab import POSITIONS
    p = pd.Series(np.nan, index=a.index)
    X0 = a[AV_F].copy()
    X0[REPORT_F] = 0
    for s in seasons:
        for pos in POSITIONS:
            tr, te = (a["season"] < s) & (a["position"] == pos), (a["season"] == s) & (a["position"] == pos)
            if not te.any():
                continue
            clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=40, random_state=0)
            clf.fit(a.loc[tr, AV_F], a.loc[tr, "played"])
            p[te] = clf.predict_proba(X0[te])[:, 1]
    return p


def rostered_keys() -> set:
    from src.grade import LeagueData
    d = LeagueData.load()
    rp = d.roster_points.merge(d.idmap[["espn_player_id", "player_id"]], on="espn_player_id", how="left")
    return set(zip(rp["player_id"], rp["season"], rp["scoring_period"]))


# --------------------------------------------------------------------------
# A: P_FLAG
# --------------------------------------------------------------------------

def youden(p: np.ndarray, played: np.ndarray, th: float) -> float:
    flag = p < th
    sat = played == 0
    tpr = (flag & sat).sum() / max(sat.sum(), 1)
    fpr = (flag & ~sat).sum() / max((~sat).sum(), 1)
    return float(tpr - fpr)


def a_frame() -> pd.DataFrame:
    a = rows()
    a = a[a["p_model"].notna()].copy()
    a["p_live"] = live_p(a)
    a = a[a["season"].isin(SEASONS)]
    ros = rostered_keys()
    a["rostered"] = [k in ros for k in zip(a["player_id"], a["season"], a["t"])]
    return a[a["rostered"]].reset_index(drop=True)


def run_a(a: pd.DataFrame) -> dict:
    p, y = a["p_live"].to_numpy(), a["played"].to_numpy()
    out = dict(n_rows=int(len(a)), n_dnp=int((y == 0).sum()), n_players=int(a["player_id"].nunique()), thresholds={})
    for th in THRESH:
        f = p < th
        out["thresholds"][str(th)] = dict(
            J=youden(p, y, th), flagged=int(f.sum()), recall=float((f & (y == 0)).sum() / (y == 0).sum()),
            precision=float((f & (y == 0)).sum() / max(f.sum(), 1)),
            by_season={int(s): youden(g["p_live"].to_numpy(), g["played"].to_numpy(), th) for s, g in a.groupby("season")})
    # player-cluster bootstrap of J(alt) - J(0.85)
    players = a["player_id"].unique()
    idx = {pl: np.flatnonzero(a["player_id"].to_numpy() == pl) for pl in players}
    rng = np.random.default_rng(0)
    diffs = {str(t): [] for t in THRESH if t != 0.85}
    for _ in range(N_BOOT // 2):
        pick = np.concatenate([idx[pl] for pl in rng.choice(players, len(players))])
        pb, yb = p[pick], y[pick]
        j85 = youden(pb, yb, 0.85)
        for t in diffs:
            diffs[t].append(youden(pb, yb, float(t)) - j85)
    out["vs_085"] = {}
    for t, v in diffs.items():
        d = out["thresholds"][t]["J"] - out["thresholds"]["0.85"]["J"]
        seasons_better = sum(out["thresholds"][t]["by_season"][s] > out["thresholds"]["0.85"]["by_season"][s] for s in SEASONS)
        lo, hi = np.percentile(v, [2.5, 97.5])
        out["vs_085"][t] = dict(dJ=d, lo=float(lo), hi=float(hi), seasons_better=int(seasons_better),
                                passes=bool(d > 0 and lo > 0 and seasons_better >= 3))
    passing = [t for t, v in out["vs_085"].items() if v["passes"]]
    out["decision"] = (f"change P_FLAG to {max(passing, key=lambda t: out['vs_085'][t]['dJ'])}" if passing
                       else "keep 0.85")
    return out


# --------------------------------------------------------------------------
# B: insurance-board order
# --------------------------------------------------------------------------

def b_boards(a_all: pd.DataFrame) -> pd.DataFrame:
    """One row per board starter (every team, 2023-2025, board built after Week 13): weighted_loss as the live board
    computes it, p_play_next (Tuesday and with the Week 14 report), and the loss realized from the weeks he missed."""
    from src.grade import LeagueData
    from src.playoffs import add_projections, games_by_week, insurance_board, lineup_points_by_week, player_rates
    d = LeagueData.load()
    panel = pd.read_csv(ROOT / "data" / "processed" / "panel.csv", low_memory=False)
    games = pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False)
    t14 = a_all[a_all["t"] == B_DECISION + 1]
    if t14.duplicated(["player_id", "season"]).any():
        raise ValueError("more than one availability row per player for the target week")
    t14 = t14.set_index(["player_id", "season"])
    out = []
    for s in B_SEASONS:
        rates = player_rates(panel, s, B_DECISION)
        wk = panel[(panel["season"] == s) & (panel["week"] == B_DECISION)]
        gbw = games_by_week(games, s, B_WEEKS)
        wg = pd.Series({t: sum(gbw.get((t, w), 0) for w in B_WEEKS) for t, _ in gbw})
        rates = add_projections(rates, wk[wk["on_wire"]]["player_id"].unique(), wg)
        played13 = set(wk["player_id"])
        pl = panel[(panel["season"] == s) & panel["week"].isin(B_WEEKS)]
        appeared = set(zip(pl["player_id"], pl["week"]))
        rw = d.rosters_weekly
        for team in sorted(rw["team_id"].unique()):
            r = rw[(rw["season"] == s) & (rw["scoring_period"] == B_DECISION) & (rw["team_id"] == team)]
            r = r.merge(d.idmap, on="espn_player_id", how="left")
            r = r[r["position"].isin(["QB", "RB", "WR", "TE"]) & r["player_id"].isin(rates.index)]
            lu = pd.DataFrame(dict(name=r["player_id"].to_numpy(), position=r["position"].to_numpy(),
                                   team=rates.loc[r["player_id"], "team"].to_numpy(),
                                   ppg=rates.loc[r["player_id"], "shrunk_ppg"].to_numpy()))
            ins = insurance_board(None, lu, games, s, B_WEEKS, B_WEIGHTS, pd.DataFrame())
            base = lineup_points_by_week(lu, gbw, B_WEEKS)
            for x in ins.itertuples():
                tm = lu.loc[lu["name"] == x.starter, "team"].iloc[0]
                missed = [w for w in B_WEEKS if gbw.get((tm, w), 0) > 0 and (x.starter, w) not in appeared]
                hurt = lu.copy()
                for w in B_WEEKS:
                    hurt[f"avail_{w}"] = np.where((hurt["name"] == x.starter) & (w in missed), 0.0, 1.0)
                pts = lineup_points_by_week(hurt, gbw, B_WEEKS)
                key = (x.starter, s)
                out.append(dict(season=s, team=int(team), player_id=x.starter, position=x.position,
                                weighted_loss=x.weighted_loss, played_wk13=x.starter in played13,
                                has_row=key in t14.index, team_plays_14=gbw.get((tm, B_DECISION + 1), 0) > 0,
                                p_tue=t14["p_tue"].get(key, np.nan), p_report=t14["p_live"].get(key, np.nan),
                                n_missed=len(missed), realized=sum(B_WEIGHTS[w] * (base[w] - pts[w]) for w in B_WEEKS)))
    return pd.DataFrame(out)


def b_compare(b: pd.DataFrame, pcol: str, k: int = 1, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Per board: realized loss of the top-k starters by risk order minus by weighted loss alone."""
    from src.playoffs import risk_weighted
    rows_ = []
    for (s, t), g in b.groupby(["season", "team"]):
        ins = g.rename(columns={"player_id": "starter"}).assign(p_play_next=g[pcol].to_numpy(), team_plays=g["team_plays_14"].to_numpy())
        rk = risk_weighted(ins).head(k)
        wl = ins.sort_values("weighted_loss", ascending=False).head(k)
        rows_.append(dict(season=s, team=t, risk=float(rk["realized"].sum()), wl=float(wl["realized"].sum()),
                          same=set(rk["starter"]) == set(wl["starter"])))
    r = pd.DataFrame(rows_)
    dif = (r["risk"] - r["wl"]).to_numpy()
    rng = np.random.default_rng(seed)
    bs = dif[rng.integers(0, len(dif), (n_boot, len(dif)))].mean(1)
    by = r.assign(d=dif).groupby("season")["d"].mean()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(k=k, boards=int(len(r)), boards_differ=int((~r["same"]).sum()), mean_diff=float(dif.mean()),
                lo=float(lo), hi=float(hi), by_season={int(s): float(v) for s, v in by.items()},
                risk_total=float(r["risk"].sum()), wl_total=float(r["wl"].sum()))


def b_verdict(c: dict) -> str:
    pos = sum(v > 0 for v in c["by_season"].values())
    neg = sum(v < 0 for v in c["by_season"].values())
    if c["lo"] > 0 and pos >= 2:
        return "risk order better: keep"
    if c["hi"] < 0 and neg >= 2:
        return "weighted loss better: change the checklist line"
    return "no difference shown: no change"


def b_power(b: pd.DataFrame, pcol: str, hazard: float, n_sim: int = 200, seed: int = 1) -> float:
    """Share of simulated seasons in which the registered rule says 'risk order better' when p_play_next is right:
    a starter misses Week 14 with chance 1 - p, then each later week (once out, out for the rest) with chance `hazard`;
    realized loss = weighted_loss x the share of window weight he misses."""
    rng = np.random.default_rng(seed)
    g = b[b["has_row"]].copy()
    p = g[pcol].fillna(1.0).where(g["team_plays_14"], 1.0).to_numpy()
    w = np.array([B_WEIGHTS[x] for x in B_WEEKS])
    hits = 0
    for _ in range(n_sim):
        out_from = np.full(len(g), len(B_WEEKS))
        out_from[rng.random(len(g)) < 1 - p] = 0
        for i in range(1, len(B_WEEKS)):
            new = (out_from == len(B_WEEKS)) & (rng.random(len(g)) < hazard)
            out_from[new] = i
        share = np.array([w[o:].sum() for o in out_from]) / w.sum()
        sim = g.assign(realized=g["weighted_loss"].to_numpy() * share)
        c = b_compare(sim, pcol, k=1, n_boot=1000, seed=int(rng.integers(1e9)))
        hits += b_verdict(c).startswith("risk order better")
    return hits / n_sim


# --------------------------------------------------------------------------
# C: Wednesday practice status
# --------------------------------------------------------------------------

def c_counts() -> dict:
    i = pd.read_csv(INJ, low_memory=False)
    cols = list(i.columns)
    return dict(rows=int(len(i)), columns=cols,
                duplicate_player_weeks=int(i.duplicated(["gsis_id", "season", "week"]).sum()),
                day_columns=[c for c in cols if re.search(r"wed|thu|fri|day|date", c, re.I)],
                practice_values=i["practice_status"].value_counts().to_dict())


# --------------------------------------------------------------------------

def write_section(body: str) -> None:
    t = DOC.read_text()
    DOC.write_text(re.sub(r"<!-- results:start -->.*<!-- results:end -->",
                          "<!-- results:start -->\n" + body.replace("\\", "\\\\") + "<!-- results:end -->", t, flags=re.S))


def main(argv: list[str]) -> int:
    mode = argv[0] if argv else "run"
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "render":  # rewrite the doc section from the saved result file
        body = render(json.loads((OUT / "results.json").read_text()))
        write_section(body)
        print(body)
        return 0
    if mode == "count":
        a = a_frame()
        print("A rows (league-rostered, 2023-2026, walk-forward p):", len(a), "didn't play:", int((a["played"] == 0).sum()),
              "players:", a["player_id"].nunique(), "by season:", a.groupby("season").size().to_dict())
        a_all = rows()
        a_all = a_all[a_all["p_model"].notna()].copy()
        a_all["p_live"] = live_p(a_all)
        a_all["p_tue"] = np.nan
        b = b_boards(a_all)
        print("B boards:", b.groupby(["season", "team"]).ngroups, "starters:", len(b), "played Week 13:", int(b["played_wk13"].sum()),
              "with a Week 14 row:", int(b["has_row"].sum()), "missed >= 1 playoff week:", int((b["n_missed"] > 0).sum()),
              "of those played Week 13:", int(((b["n_missed"] > 0) & b["played_wk13"]).sum()))
        print("C:", json.dumps(c_counts(), default=str))
        return 0
    a = a_frame()
    ra = run_a(a)
    a_all = rows()
    a_all = a_all[a_all["p_model"].notna() | a_all["season"].isin(B_SEASONS)].copy()
    a_all["p_live"] = np.nan
    m = a_all["p_model"].notna()
    a_all.loc[m, "p_live"] = live_p(a_all[m])
    a_all["p_tue"] = tuesday_p(a_all, B_SEASONS)
    b = b_boards(a_all)
    b.to_csv(OUT / "b_board_rows.csv", index=False)
    prim = b[b["played_wk13"] & b["has_row"]]
    sec = b[b["has_row"]]
    rb = dict(primary=b_compare(prim, "p_tue"), primary_k2=b_compare(prim, "p_tue", k=2),
              secondary_report=b_compare(sec, "p_report"), secondary_tue_all=b_compare(sec, "p_tue"))
    for v in rb.values():
        v["verdict"] = b_verdict(v)
    hz = float(((prim["n_missed"] > 0)).mean())
    rb["hazard_used"] = 0.05
    rb["power_primary_h05"] = b_power(prim, "p_tue", 0.05)
    rb["share_primary_missed_any"] = hz
    rc = c_counts()
    res = dict(A=ra, B=rb, C=rc)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str))
    write_section(render(res))
    print(render(res))
    return 0


def render(r: dict) -> str:
    A, B, C = r["A"], r["B"], r["C"]
    f = lambda v: f"{v:+.3f}"
    L = ["Generated by `scripts/untested_rules.py run` from `outputs/experiments/untested_rules/results.json`.", "",
         "### A. P_FLAG", "",
         f"League-rostered rows {A['n_rows']}, didn't play {A['n_dnp']}, players {A['n_players']}.", "",
         "| Threshold | J | Flagged | Recall | Precision | J by season (2023/24/25/26) |", "|---|---|---|---|---|---|"]
    for t, v in A["thresholds"].items():
        L += [f"| {t} | {v['J']:.3f} | {v['flagged']} | {v['recall']:.3f} | {v['precision']:.3f} | "
              + " / ".join(f"{v['by_season'][str(s)] if str(s) in v['by_season'] else v['by_season'][s]:.3f}" for s in SEASONS) + " |"]
    L += [""]
    for t, v in A["vs_085"].items():
        L += [f"- {t} against 0.85: J difference {f(v['dJ'])} (interval {f(v['lo'])} to {f(v['hi'])}), better in "
              f"{v['seasons_better']} of 4 seasons: {'passes' if v['passes'] else 'fails'}."]
    L += [f"- **Decision: {A['decision']}.**", "", "### B. Insurance-board order", ""]
    names = dict(primary="Primary (played Week 13, Tuesday chance to play), top 1", primary_k2="Primary, top 2",
                 secondary_report="Secondary (all with a Week 14 row, chance with the Week 14 report), top 1",
                 secondary_tue_all="Secondary (all with a Week 14 row, Tuesday chance), top 1")
    L += ["| Comparison | Boards | Boards where the order differs | Realized loss, risk order | Realized loss, weighted loss | "
          "Difference per board (interval) | By season | Verdict |", "|---|---|---|---|---|---|---|---|"]
    for k, nm in names.items():
        v = B[k]
        L += [f"| {nm} | {v['boards']} | {v['boards_differ']} | {v['risk_total']:.1f} | {v['wl_total']:.1f} | "
              f"{v['mean_diff']:+.2f} ({v['lo']:+.3f} to {v['hi']:+.3f}) | "
              + " / ".join(f"{x:+.2f}" for x in v["by_season"].values()) + f" | {v['verdict']} |"]
    L += ["", f"- Power check: with Tuesday chances taken as true and a 0.05 weekly new-injury chance after Week 14, the rule "
          f"says 'risk order better' in {B['power_primary_h05']:.0%} of 200 simulated sets of seasons, so this test can't "
          "detect an order effect of the size a correct chance to play would produce. "
          f"Share of primary starters who missed at least one playoff week: {B['share_primary_missed_any']:.3f}.",
          "- The secondary rows don't decide. The Week 14 report comes out after a Tuesday board is built, and players "
          "already out keep their full weighted loss here, where the live board cuts it with return weights; both favour "
          "the risk order.",
          f"- **Decision: {B['primary']['verdict']}** (primary).", "",
          "### C. Wednesday practice status", "",
          f"- Injuries file: {C['rows']} rows, {C['duplicate_player_weeks']} duplicate player-weeks, columns "
          f"{', '.join(C['columns'])}; day or date columns: {', '.join(C['day_columns']) or 'none'}.",
          "- **Not testable:** one practice status per player-week (the week's final one), so a Wednesday DNP can't be "
          "told apart from a Friday one."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
