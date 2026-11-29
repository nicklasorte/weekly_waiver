"""Playoff ranges v2 (docs/rules/playoff_ranges_v2.md): one widening factor on the all-week tier
offsets, fit on non-fringe Week 14+ rows of earlier seasons (2015-2022 replication frame plus main 2024 on).

    python scripts/playoff_ranges_v2.py            # run, write the result file, fill the doc's results
    python scripts/playoff_ranges_v2.py --results  # only rewrite the doc's results section
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "outputs" / "experiments" / "improve" / "playoff_ranges_v2.json"
DOC = ROOT / "docs" / "rules" / "playoff_ranges_v2.md"
LEVEL = 0.8
TEST_SEASONS = (2024, 2025)
LIVE_SEASON = 2026
REP_SEASONS = tuple(range(2015, 2023))
EXPECTED_TEST_ROWS = 572


def needed_scale(e: pd.Series, lo: pd.Series, hi: pd.Series) -> pd.Series:
    """Smallest factor c with lo*c <= e <= hi*c, row by row (lo < 0 < hi)."""
    if (lo >= 0).any() or (hi <= 0).any():
        raise ValueError("base offsets must satisfy lo < 0 < hi")
    return pd.Series(np.where(e >= 0, e / hi, e / lo), index=e.index)


def widen_factor(scores: pd.Series, level: float = LEVEL) -> float:
    return float(np.percentile(scores.to_numpy(dtype=float), 100 * level))


def verdict(cov: float, by_pos: dict) -> str:
    if cov < 0.77:
        return "FAIL, low"
    if cov > 0.83:
        return "FAIL, high"
    if any(v["n"] >= 50 and v["cov"] < 0.70 for v in by_pos.values()):
        return "FAIL, position"
    return "PASS"


def _attach(t: pd.DataFrame, lo: pd.Series, hi: pd.Series) -> pd.DataFrame:
    k = list(zip(t["position"], t["tier"]))
    return t.assign(lo=[lo.get(x, np.nan) for x in k], hi=[hi.get(x, np.nan) for x in k])


def calib_rows(lab, d, p, ev, seasons, frame: str) -> pd.DataFrame:
    """Non-fringe Week 14+ rows of each season, with base offsets fit on that frame's earlier seasons."""
    out = []
    for s in seasons:
        lo, hi, tier = lab.tier_quantiles(d, p, ev & p.notna() & (d["season"] < s), LEVEL)
        m = ev & p.notna() & (d["season"] == s) & (d["y_week"] >= 14) & (tier != "fringe")
        t = d.loc[m, ["player_id", "season", "week", "y_week", "position", "y"]].assign(pred=p[m], tier=tier[m], frame=frame)
        out.append(_attach(t, lo, hi))
    r = pd.concat(out, ignore_index=True)
    if r[["lo", "hi"]].isna().any().any():
        raise SystemExit(f"{frame}: calibration rows without base offsets")
    return r.assign(e=r["y"] - r["pred"])


def run() -> dict:
    sys.path.insert(0, str(ROOT))
    import src.points_lab as lab
    d = lab.build_frame()
    p = lab._load_pred(d, lab.DEFAULT_PROJECTION)
    ev = lab.eval_mask(d)
    rep = pd.read_pickle(ROOT / "data" / "processed" / "lab_frame_replication_2014_2022.pkl")
    rp = rep[lab.KEY].merge(pd.read_csv(ROOT / "outputs/experiments/replication_2014_2022/preds" /
                                         f"{lab.DEFAULT_PROJECTION}.csv.gz"), on=lab.KEY, how="left")["pred"].set_axis(rep.index)
    rev = rep["y"].notna() & (rep["g"] >= lab.MIN_GAMES) & rep["season"].between(2014, 2022)
    cal = pd.concat([calib_rows(lab, rep, rp, rev, REP_SEASONS, "replication"),
                     calib_rows(lab, d, p, ev, range(2024, LIVE_SEASON), "main")], ignore_index=True)
    cal["score"] = needed_scale(cal["e"], cal["lo"], cal["hi"])

    def factor(s):
        c = cal[(cal["frame"] == "replication") | (cal["season"] < s)]
        return widen_factor(c["score"]), int(len(c))

    # Test rows: rule #14's rows (scripts/gap_rule14.py): league-started, non-fringe, target week 14+.
    e1 = pd.read_csv(ROOT / "outputs" / "experiments" / "round3" / "e1_rows.csv.gz")
    st = e1[~e1["lineup_slot_id"].isin([20, 21])]
    started = set(zip(st["player_id"], st["season"], st["week"]))
    tier = lab.projection_tier(d, p)
    rows, cs = [], {}
    for s in TEST_SEASONS:
        c, n = factor(s)
        cs[s] = dict(c=c, calibration_rows=n,
                     calibration_coverage=float((cal.loc[(cal["frame"] == "replication") | (cal["season"] < s), "score"] <= c).mean()))
        lo, hi, _ = lab.tier_quantiles(d, p, ev & p.notna() & (d["season"] < s), LEVEL)
        te = ev & p.notna() & (d["season"] == s) & (d["y_week"] >= 14)
        t = d[te].assign(pred=p[te], tier=tier[te])
        keep = np.array([k in started for k in zip(t["player_id"], t["season"], t["y_week"])], dtype=bool) \
            & (t["tier"] != "fringe").to_numpy(dtype=bool)
        t = _attach(t[keep], lo, hi)
        e = t["y"] - t["pred"]
        t["in_current"] = ((e >= t["lo"]) & (e <= t["hi"])).astype(float)
        t["in_v2"] = ((e >= c * t["lo"]) & (e <= c * t["hi"])).astype(float)
        t["w_current"], t["w_v2"] = t["hi"] - t["lo"], c * (t["hi"] - t["lo"])
        rows.append(t)
    a = pd.concat(rows)
    if len(a) != EXPECTED_TEST_ROWS:
        raise SystemExit(f"test rows {len(a)} != registered {EXPECTED_TEST_ROWS}")
    cov = float(a["in_v2"].mean())
    by_pos = {pos: dict(n=int(len(g)), cov=float(g["in_v2"].mean()), current=float(g["in_current"].mean()),
                        width_v2=float(g["w_v2"].mean()), width_current=float(g["w_current"].mean()))
              for pos, g in a.groupby("position")}
    live_c, live_n = factor(LIVE_SEASON)
    out = dict(
        test_rows=int(len(a)),
        coverage_v2=cov, coverage_current=float(a["in_current"].mean()),
        width_v2=float(a["w_v2"].mean()), width_current=float(a["w_current"].mean()),
        by_position=by_pos,
        by_season={int(s): dict(n=int(len(g)), cov=float(g["in_v2"].mean()), current=float(g["in_current"].mean()))
                   for s, g in a.groupby("season")},
        by_tier={t: dict(n=int(len(g)), cov=float(g["in_v2"].mean()), current=float(g["in_current"].mean()))
                 for t, g in a.groupby("tier")},
        factor_by_test_season={int(k): v for k, v in cs.items()},
        calibration_rows_by_frame=cal.groupby("frame").size().astype(int).to_dict(),
        outcome=verdict(cov, by_pos),
    )
    out["passes"] = out["outcome"] == "PASS"
    # Added after the run (descriptive, not part of the rule): coverage of the current, unscaled offsets
    # (c = 1) on every non-fringe Week 14+ calibration row, by frame and season.
    out["posthoc_unscaled_coverage_nonfringe_wk14"] = {
        f"{f} {int(s)}": dict(n=int(len(g)), cov=float((g["score"] <= 1.0).mean()))
        for (f, s), g in cal.groupby(["frame", "season"])}
    out["live"] = {str(LIVE_SEASON): dict(c=live_c, calibration_rows=live_n)}
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def write_results() -> None:
    r = json.loads(RESULT.read_text())
    action = {"PASS": "`ranges` scales the next-game q10 and q90 offsets by c for target weeks 14 and later.",
              "FAIL, low": "No change; playoff ranges still run narrow.",
              "FAIL, high": "No change; this method runs too wide.",
              "FAIL, position": "No change; a position stays under 0.70."}[r["outcome"]]
    lines = [
        "Written by `scripts/playoff_ranges_v2.py` from `outputs/experiments/improve/playoff_ranges_v2.json`.",
        "",
        f"- **Test rows:** {r['test_rows']}.",
        f"- **Pooled coverage (decides):** {r['coverage_v2']:.3f} (current method {r['coverage_current']:.3f}).",
        f"- **Outcome:** **{r['outcome']}.** {action}",
        "",
        "| Position | Rows | v2 coverage | Current | v2 mean width | Current width |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines += [f"| {k} | {v['n']} | {v['cov']:.3f} | {v['current']:.3f} | {v['width_v2']:.1f} | {v['width_current']:.1f} |"
              for k, v in r["by_position"].items()]
    lines += ["", "Reported alongside, not deciding:", ""]
    lines += [f"- Factor for {k}: c = {v['c']:.3f} from {v['calibration_rows']} calibration rows "
              f"(they cover {v['calibration_coverage']:.3f} at c)." for k, v in r["factor_by_test_season"].items()]
    lines += [f"- Factor for live {k}: c = {v['c']:.3f} from {v['calibration_rows']} rows." for k, v in r["live"].items()]
    lines += [f"- {k}: {v['cov']:.3f} on {v['n']} rows (current {v['current']:.3f})." for k, v in r["by_season"].items()]
    lines += [f"- Tier {k}: {v['cov']:.3f} on {v['n']} rows (current {v['current']:.3f})." for k, v in r["by_tier"].items()]
    lines += [f"- Mean width: {r['width_v2']:.1f} points against {r['width_current']:.1f}."]
    lines += ["", "Added after the run (descriptive, not part of the rule): the current offsets (c = 1) on every "
              "non-fringe Week 14+ row, started or not:", ""]
    lines += [f"- {k}: {v['cov']:.3f} on {v['n']} rows." for k, v in r["posthoc_unscaled_coverage_nonfringe_wk14"].items()]
    body = "\n".join(lines)
    t = DOC.read_text()
    DOC.write_text(re.sub(r"<!-- results:start -->.*<!-- results:end -->",
                          lambda _: f"<!-- results:start -->\n{body}\n<!-- results:end -->", t, flags=re.S))


if __name__ == "__main__":
    if "--results" not in sys.argv:
        run()
    write_results()
