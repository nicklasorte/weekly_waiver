"""E3 pooled retest (docs/rules/e3_pooled.md): wire_ppg against shrunk_ppg on pickups,
late window (decide Weeks 10-13, score 14-17) 2015-2025 plus a mid window (decide 4-7, score 8-11) 2015-2026.

    python scripts/e3_pooled.py            # refit the wire model (amendment 1), score, fill the doc's results
    python scripts/e3_pooled.py --results  # only rewrite the doc's results section from the result file
    python scripts/e3_pooled.py --refit main|rep   # (internal) refit one frame's wire predictions
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "experiments" / "e3_pooled"
DOC = ROOT / "docs" / "rules" / "e3_pooled.md"
A, B = "wire_ppg", "shrunk_ppg"
PICKS, WEEKS = 3, 4
WINDOWS = {"late": ((10, 11, 12, 13), (14, 15, 16, 17)), "mid": ((4, 5, 6, 7), (8, 9, 10, 11))}


def cluster_diffs(cells: pd.DataFrame, a: str = A, b: str = B) -> pd.Series:
    """Mean (a - b) per pick per week over every decision week of every window, by (season, position)."""
    w = cells[cells["method"].isin([a, b])].pivot_table(
        index=["season", "position", "window", "decision_week"], columns="method", values="topk_actual")
    if a not in w or b not in w or w[[a, b]].isna().any().any():
        raise ValueError("every cell needs both methods")
    diff = (w[a] - w[b]) / PICKS / WEEKS
    return diff.groupby(level=["season", "position"]).mean()


def outcome(mean: float, lo: float) -> str:
    if mean > 0 and lo > 0:
        return "PASS"
    return "FAIL, positive" if mean > 0 else "FAIL, not positive"


def pooled(d: pd.Series, n_boot: int = 4000, seed: int = 0) -> dict:
    x = d.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    mean = float(x.mean())
    return dict(mean=mean, ci_lo=float(lo), ci_hi=float(hi), clusters=int(len(x)), positive=int((x > 0).sum()),
                outcome=outcome(mean, float(lo)))


def unmatched_share(pool: pd.DataFrame, preds: pd.DataFrame) -> float:
    """Share of pool player-weeks (player_id, season, week) with no prediction row."""
    k = ["player_id", "season", "week"]
    have = pool[k].merge(preds[k].drop_duplicates(), on=k, how="left", indicator=True)["_merge"] == "both"
    return float(1 - have.mean())


PREDS_DIR = OUT / "preds"
FRAMES = {
    "main": dict(env={}, panel="data/processed/panel.csv", saved="outputs/experiments/round3/e3_cells.csv",
                 late=[2023, 2024, 2025], mid=[2023, 2024, 2025, 2026]),
    "rep": dict(env=dict(LAB_PANEL="data/processed/panel_2013_2022.csv", LAB_TAG="replication_2014_2022",
                         LAB_TEST_SEASONS=",".join(map(str, range(2014, 2023)))),
                panel="data/processed/panel_2013_2022.csv",
                saved="outputs/experiments/replication_2014_2022/round3/e3_cells.csv",
                late=list(range(2015, 2023)), mid=list(range(2015, 2023))),
}


def refit(name: str) -> None:
    """Run in a process whose LAB_* env vars select the frame (src.points_lab reads them at import)."""
    sys.path.insert(0, str(ROOT))
    from src.points_lab import TEST_SEASONS, build_frame
    from src.round3 import fit_wire
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    fit_wire(build_frame(), TEST_SEASONS).to_csv(PREDS_DIR / f"wire_fwd3_{name}.csv.gz", index=False)


def _pool(panel, seasons, dws):
    sk = ("QB", "RB", "WR", "TE")
    p = panel[panel["season"].isin(seasons) & panel["week"].isin(dws) & panel["on_wire"].astype(bool)
              & panel["snap"].notna() & panel["position"].isin(sk)]
    return p[["player_id", "season", "week"]].drop_duplicates()


def _run_window(panel, games, seasons, wire, window):
    import src.playoffs as po
    dws, win = WINDOWS[window]
    old = po.BT_DECISION_WEEKS, po.BT_WINDOW
    po.BT_DECISION_WEEKS, po.BT_WINDOW = dws, win
    try:
        bt = po.backtest(panel, games, seasons, None, extra={"wire_ppg": wire})
    finally:
        po.BT_DECISION_WEEKS, po.BT_WINDOW = old
    bt = bt[bt["method"].isin([A, B])].assign(window=window)
    return bt


def run() -> dict:
    import os
    import subprocess
    sys.path.insert(0, str(ROOT))
    for name, f in FRAMES.items():
        subprocess.run([sys.executable, __file__, "--refit", name], check=True, cwd=ROOT, env={**os.environ, **f["env"]})
    from src.playoffs import GAMES_PATH
    games = pd.read_csv(GAMES_PATH, low_memory=False)
    cells, diff_saved, unmatched = [], {}, {}
    for name, f in FRAMES.items():
        panel = pd.read_csv(ROOT / f["panel"], low_memory=False)
        wire = pd.read_csv(PREDS_DIR / f"wire_fwd3_{name}.csv.gz")
        for window in WINDOWS:
            pool = _pool(panel, f[window], WINDOWS[window][0])
            unmatched[f"{name}_{window}"] = dict(pool_player_weeks=int(len(pool)), share=unmatched_share(pool, wire))
            if unmatched[f"{name}_{window}"]["share"] > 0.01:
                raise SystemExit(f"more than 1% of pool player-weeks lack a wire prediction: {unmatched}")
        late = _run_window(panel, games, f["late"], wire, "late")
        s = pd.read_csv(ROOT / f["saved"])
        s = s[s["method"].isin([A, B])]
        j = late.merge(s, on=["season", "decision_week", "position", "method"], how="left", suffixes=("", "_saved"))
        diff_saved[name] = dict(cells=int(len(j)), differ=int(((j["topk_actual"] - j["topk_actual_saved"]).abs() > 1e-9).sum()))
        cells += [late, _run_window(panel, games, f["mid"], wire, "mid")]
    c = pd.concat(cells, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    c.to_csv(OUT / "cells.csv", index=False)
    d = cluster_diffs(c)
    d.rename("diff").reset_index().to_csv(OUT / "clusters.csv", index=False)
    res = dict(
        late_cells_differing_from_round3=diff_saved,
        pool_without_wire_prediction=unmatched,
        decision_weeks=int(c[["season", "position", "window", "decision_week"]].drop_duplicates().shape[0]),
        pooled=pooled(d),
        late_only=pooled(cluster_diffs(c[c["window"] == "late"])),
        mid_only=pooled(cluster_diffs(c[c["window"] == "mid"])),
        mid_2026_only=pooled(cluster_diffs(c[(c["window"] == "mid") & (c["season"] == 2026)])),
        by_position={p: pooled(g) for p, g in d.groupby(level="position")},
    )
    (OUT / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def _fmt(r: dict) -> str:
    return (f"{r['mean']:+.2f} points per pick per week (95% interval {r['ci_lo']:+.2f} to {r['ci_hi']:+.2f}), "
            f"positive in {r['positive']} of {r['clusters']} clusters")


def write_results() -> None:
    r = json.loads((OUT / "result.json").read_text())
    p = r["pooled"]
    verdict = {"PASS": "**PASS.** `wire_ppg` becomes the pickup default in `src/playoffs.py`.",
               "FAIL, positive": "**FAIL, positive.** `shrunk_ppg` stays the default; `wire_ppg` stays an option; no code changes.",
               "FAIL, not positive": "**FAIL, not positive.** `shrunk_ppg` stays the default; no code changes."}[p["outcome"]]
    chk = "; ".join(f"{k}: {v['differ']} of {v['cells']}" for k, v in r["late_cells_differing_from_round3"].items())
    um = "; ".join(f"{k}: {v['share']:.2%} of {v['pool_player_weeks']}" for k, v in r["pool_without_wire_prediction"].items())
    lines = [
        f"Written by `scripts/e3_pooled.py` from `outputs/experiments/e3_pooled/result.json`.",
        "",
        f"- **Late-window cells that differ from the saved round-3 cells** (current panels, refit model): {chk}.",
        f"- **Pool player-weeks with no refit wire prediction:** {um}.",
        f"- **Decision weeks scored:** {r['decision_weeks']} (season × position × window × week).",
        f"- **Pooled (decides):** {_fmt(p)}.",
        f"- **Outcome:** {verdict}",
        "",
        "Reported alongside, not deciding:",
        "",
        f"- Late window only (2015–2025): {_fmt(r['late_only'])}.",
        f"- Mid window only (2015–2026): {_fmt(r['mid_only'])}.",
        f"- Mid window, 2026 only: {_fmt(r['mid_2026_only'])}.",
    ]
    lines += [f"- {pos}: {_fmt(v)}." for pos, v in r["by_position"].items()]
    body = "\n".join(lines)
    t = DOC.read_text()
    t = re.sub(r"<!-- results:start -->.*<!-- results:end -->",
               lambda _: f"<!-- results:start -->\n{body}\n<!-- results:end -->", t, flags=re.S)
    DOC.write_text(t)


if __name__ == "__main__":
    if "--refit" in sys.argv:
        refit(sys.argv[sys.argv.index("--refit") + 1])
        sys.exit(0)
    if "--results" not in sys.argv:
        run()
    write_results()
