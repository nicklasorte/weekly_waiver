"""Improvement #11 (rule in docs/improvements.md): search trades that raise your Weeks 14-17 lineup points.

A trade is listed only if, in every injury case given and on both our projections and ESPN's:
  - my lineup points over the playoff weeks rise by more than the noise: the projection spread of the players
    moved (improvement #9's bagged spread), combined over the players and multiplied by the weeks, since one
    projection is reused every week; and
  - the partner's lineup points don't fall.
Players count as 0 in a week their NFL team is on bye (`bye_weeks`), and Out, Doubtful, injured-reserve and
suspended players count as 0 throughout. ESPN's view uses `proj_espn` where given, and ours where it isn't
(`espn_missing` counts moved players without an ESPN number). `gives_keeper` marks a trade that gives away a
player the keeper rule keeps or that sits within 0.05 of its 0.70 cutoff; `keeper_change` is the change in my
best three keepers' option values. Fixes: review 5 and the red team review of Nov 28, 2026
(reviews/red-team/2026-11-28-framework.md). Proposals only: you send every offer.

    python -m src.trades --rosters <csv: team,player,pos,proj,spread[,proj_espn,nfl_team,keeper,injury_status]>
        --me 7 [--season 2026] [--case "Player=proj;Player=proj"] ...
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.draft import SLOTS

ROOT = Path(__file__).resolve().parents[1]
SKILL = ("QB", "RB", "WR", "TE")
PLAYOFF_WEEKS = (14, 15, 16, 17)
ZERO_STATUS = {"OUT", "DOUBTFUL", "INJURY_RESERVE", "SUSPENSION"}
STATUS_ALIASES = {"IR": "INJURY_RESERVE", "INJURED_RESERVE": "INJURY_RESERVE", "SUSPENDED": "SUSPENSION"}
KEEP_CUTOFF, KEEP_MARGIN = 0.70, 0.05


def effective_proj(r: pd.DataFrame, col: str = "proj") -> pd.Series:
    """Projection with Out, Doubtful, IR and suspended players at 0. Questionable stays (p_play handles it)."""
    if "injury_status" not in r:
        return r[col].astype(float)
    s = r["injury_status"].astype(str).str.strip().str.upper().str.replace(" ", "_")
    s = s.replace(STATUS_ALIASES)
    return r[col].astype(float).where(~s.isin(ZERO_STATUS), 0.0)


def keeper_flags(records: list[dict], cutoff: float = KEEP_CUTOFF, margin: float = KEEP_MARGIN) -> set:
    """Players the keeper rule keeps, or whose P(surplus) is within `margin` of the cutoff (about two
    standard errors of the estimate, red team RT-19)."""
    return {k["player"] for k in records if k.get("keep") or float(k.get("p_surplus", 0)) >= cutoff - margin}


def keeper_change(mine: pd.Series, give: list, incoming: pd.Series, k: int = 1) -> float:
    """Change in the sum of my best `k` keepers' option values."""
    def top(s):
        return float(s.sort_values(ascending=False).head(k).sum()) if len(s) else 0.0
    return top(pd.concat([mine.drop(give), incoming])) - top(mine)


def _lineup(pos: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Best lineup (QB, 2 RB, 3 WR, TE, FLEX from RB/WR/TE) for every column of v (players x columns).
    Same rule as src.draft.lineup_points, vectorized over columns."""
    tot = np.zeros(v.shape[1])
    flex = np.full(v.shape[1], -np.inf)
    for p, k in SLOTS.items():
        sub = v[pos == p]
        if not len(sub):
            continue
        s = -np.sort(-sub, axis=0)
        tot += s[:k].sum(axis=0)
        if p != "QB" and len(s) > k:
            flex = np.maximum(flex, s[k])
    return tot + np.where(np.isfinite(flex), flex, 0.0)


def add_byes(r: pd.DataFrame, games: pd.DataFrame, season: int, weeks=PLAYOFF_WEEKS) -> pd.DataFrame:
    """`bye_weeks`: the playoff weeks each player's NFL team (`nfl_team`) doesn't play."""
    g = games[(games["season"] == season) & (games["game_type"] == "REG")]
    plays = {w: set(g.loc[g["week"] == w, "home_team"]) | set(g.loc[g["week"] == w, "away_team"]) for w in weeks}
    r = r.copy()
    r["bye_weeks"] = [tuple(w for w in weeks if t not in plays[w]) if isinstance(t, str) else () for t in r["nfl_team"]]
    return r


def search(r: pd.DataFrame, me: int, weeks=4, max_size: int = 2, rb_cap: int = 5,
           scenarios: list[dict] | None = None) -> pd.DataFrame:
    """`weeks`: a list of playoff weeks, or a count starting at Week 14. `scenarios`: {player: projection}
    overrides (applied to both views); a trade must pass as given and in every one."""
    weeks = list(PLAYOFF_WEEKS[:weeks]) if isinstance(weeks, int) else list(weeks)
    r = r[r["pos"].isin(SKILL)].reset_index(drop=True).copy()
    if r["spread"].isna().any():
        raise ValueError("missing spread for: " + ", ".join(r.loc[r["spread"].isna(), "player"]))
    for c, default in (("keeper", 0.0), ("keep", False)):
        if c not in r:
            r[c] = default
    if "bye_weeks" not in r:
        r["bye_weeks"] = [()] * len(r)
    espn_cols = [c for c in r.columns if c == "proj_espn" or c.startswith("proj_espn_w")]
    has_espn = r[espn_cols].notna().any(axis=1).to_numpy() if espn_cols else np.zeros(len(r), dtype=bool)
    r["proj_espn"] = r["proj_espn"].fillna(r["proj"]) if "proj_espn" in r else r["proj"]
    ours, espn = effective_proj(r), effective_proj(r, "proj_espn")
    scen = scenarios or [{}]
    unknown = sorted({n for ov in scen for n in ov} - set(r["player"]))
    if unknown:
        raise ValueError("case names not on any roster: " + ", ".join(unknown))
    # columns: case x view (ours, espn) x week
    cols = []
    # ESPN's own weekly projections (`proj_espn_w<week>`) replace `proj_espn` for that week where given
    espn_wk = {w: effective_proj(r.assign(_e=r[f"proj_espn_w{w}"].fillna(r["proj_espn"])), "_e")
               for w in weeks if f"proj_espn_w{w}" in r}
    for ov in scen:
        for view in ("ours", "espn"):
            for w in weeks:
                v = (ours if view == "ours" else espn_wk.get(w, espn)).copy()
                for name, val in ov.items():
                    v[r["player"] == name] = float(val)
                cols.append(v.to_numpy() * np.array([w not in b for b in r["bye_weeks"]], dtype=float))
    V = np.column_stack(cols)                        # players x (cases * 2 * weeks)
    n_c, n_w = len(scen), len(weeks)
    pos = r["pos"].to_numpy()

    def gains(idx_new, base):                        # -> (cases, views) summed over weeks
        return (_lineup(pos[idx_new], V[idx_new]) - base).reshape(n_c, 2, n_w).sum(axis=2)

    mine = np.flatnonzero(r["team"].to_numpy() == me)
    mk = r.loc[mine].set_index("player")["keeper"]
    base_me = _lineup(pos[mine], V[mine])
    spread2 = r["spread"].to_numpy() ** 2
    is_rb = pos == "RB"
    out = []
    for other in sorted(set(r["team"]) - {me}):
        theirs = np.flatnonzero(r["team"].to_numpy() == other)
        base_th = _lineup(pos[theirs], V[theirs])
        for n_give in range(1, max_size + 1):
            for give in itertools.combinations(mine, n_give):
                keep_me = np.setdiff1d(mine, give)
                for n_get in range(1, max_size + 1):
                    for get in itertools.combinations(theirs, n_get):
                        new_me = np.concatenate([keep_me, get])
                        new_th = np.concatenate([np.setdiff1d(theirs, get), give])
                        if is_rb[new_me].sum() > rb_cap or is_rb[new_th].sum() > rb_cap:
                            continue
                        moved = list(give) + list(get)
                        noise = float(np.sqrt(spread2[moved].sum()) * n_w)
                        g_me = gains(new_me, base_me)
                        if g_me.min() <= noise:
                            continue
                        g_th = gains(new_th, base_th)
                        if g_th.min() < 0:
                            continue
                        kc = keeper_change(mk, list(r.loc[list(give), "player"]),
                                           r.loc[list(get)].set_index("player")["keeper"], k=3)
                        out.append(dict(team=other, give=", ".join(r.loc[list(give), "player"]),
                                        get=", ".join(r.loc[list(get), "player"]),
                                        my_gain=round(g_me[0, 0], 1), my_gain_espn=round(g_me[0, 1], 1),
                                        min_gain=round(g_me.min(), 1),
                                        their_gain=round(g_th[0, 0], 1), their_gain_espn=round(g_th[0, 1], 1),
                                        noise=round(noise, 1), espn_missing=int((~has_espn[moved]).sum()),
                                        keeper_change=round(kc, 1),
                                        gives_keeper=bool(r.loc[list(give), "keep"].astype(bool).any())))
    cols_out = ["team", "give", "get", "my_gain", "my_gain_espn", "min_gain", "their_gain", "their_gain_espn",
                "noise", "espn_missing", "keeper_change", "gives_keeper"]
    return pd.DataFrame(out, columns=cols_out).sort_values(["min_gain", "their_gain_espn"], ascending=False) \
        .reset_index(drop=True)


def parse_cases(args: list[str]) -> list[dict]:
    """`--case "Player=proj;Player=proj"` strings -> scenarios, with the as-given case first."""
    return [{}] + [{k.strip(): float(v) for k, v in (x.split("=") for x in c.split(";") if x)} for c in args]


def main(argv=None) -> int:
    import argparse
    import json
    a = argparse.ArgumentParser()
    a.add_argument("--rosters", required=True)
    a.add_argument("--me", type=int, default=7)
    a.add_argument("--weeks", type=int, default=4, help="playoff weeks from Week 14")
    a.add_argument("--season", type=int, help="with an nfl_team column: zero players in their bye weeks")
    a.add_argument("--keepers", default=str(ROOT / "outputs" / "draft" / "keepers_v2.json"))
    a.add_argument("--case", action="append", default=[],
                   help='an injury case, "Player=proj;Player=proj"; a trade must pass as given and in every case')
    o = a.parse_args(argv)
    r = pd.read_csv(o.rosters)
    try:
        flags = keeper_flags(json.load(open(o.keepers))["keepers"])
    except FileNotFoundError:
        print(f"warning: no keeper file at {o.keepers}; gives_keeper is False everywhere", file=sys.stderr)
        flags = set()
    r["keep"] = (r["team"] == o.me) & r["player"].isin(flags)
    if o.season and "nfl_team" in r:
        r = add_byes(r, pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False), o.season,
                     PLAYOFF_WEEKS[:o.weeks])
    cases = parse_cases(o.case)
    with pd.option_context("display.width", 200):
        print(search(r, o.me, o.weeks, scenarios=cases).head(15).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
