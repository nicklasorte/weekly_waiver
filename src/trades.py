"""Improvement #11 (rule in docs/improvements.md): search trades that raise your Weeks 14-17 lineup points.

A trade is listed only if it raises your projected lineup points by more than the projection spread of the
players moved (improvement #9's bagged spread, combined over the players and multiplied by the weeks, since one
projection is reused every week), and doesn't lower the other team's, in every scenario given. OUT, DOUBTFUL and
injured-reserve players count as 0 (review 5, Nov 28, 2026). `gives_keeper` marks a trade that gives away a player
the registered keeper rule (#8, keepers_v2.json) says to keep. Proposals only: you send every offer.

    python -m src.trades --rosters <csv: team,player,pos,proj,spread> --me 7
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

from src.draft import lineup_points

SKILL = ("QB", "RB", "WR", "TE")
ZERO_STATUS = {"OUT", "DOUBTFUL", "INJURY_RESERVE", "SUSPENSION"}


def effective_proj(r: pd.DataFrame) -> pd.Series:
    """Projection with OUT, DOUBTFUL, IR and suspended players at 0. Questionable stays (p_play handles it)."""
    if "injury_status" not in r:
        return r["proj"].astype(float)
    z = r["injury_status"].astype(str).str.upper().isin(ZERO_STATUS)
    return r["proj"].astype(float).where(~z, 0.0)


def keeper_change(mine: pd.Series, give: list, incoming: pd.Series) -> float:
    """Change in my best 2027 keeper's option value (one keeper is free, so the best one is what counts)."""
    before = float(mine.max()) if len(mine) else 0.0
    after = pd.concat([mine.drop(give), incoming])
    return float((after.max() if len(after) else 0.0) - before)


def _lp(r: pd.DataFrame) -> float:
    return lineup_points(r, "proj")


def search(r: pd.DataFrame, me: int, weeks: int = 4, max_size: int = 2, rb_cap: int = 5,
           scenarios: list[dict] | None = None) -> pd.DataFrame:
    """`scenarios`: list of {player: projection} overrides; a trade must pass in every one. Default: as given."""
    r = r[r["pos"].isin(SKILL)].copy()
    r["proj"] = effective_proj(r)
    if "keeper" not in r:
        r["keeper"] = 0.0
    if "keep" not in r:
        r["keep"] = False
    scen = scenarios or [{}]
    cols_s = []
    for i, ov in enumerate(scen):
        c = f"proj_s{i}"
        r[c] = r["proj"]
        for name, v in ov.items():
            r.loc[r["player"] == name, c] = float(v)
        cols_s.append(c)
    mine = r[r["team"] == me]
    mk = mine.set_index("player")["keeper"]
    base_me = [lineup_points(mine, c) for c in cols_s]
    out = []
    for other, theirs in r[r["team"] != me].groupby("team"):
        base_th = [lineup_points(theirs, c) for c in cols_s]
        for n_give in range(1, max_size + 1):
            for n_get in range(1, max_size + 1):
                for give in itertools.combinations(mine.index, n_give):
                    for get in itertools.combinations(theirs.index, n_get):
                        new_me = pd.concat([mine.drop(list(give)), theirs.loc[list(get)]])
                        new_th = pd.concat([theirs.drop(list(get)), mine.loc[list(give)]])
                        if (new_me["pos"] == "RB").sum() > rb_cap or (new_th["pos"] == "RB").sum() > rb_cap:
                            continue
                        moved = pd.concat([mine.loc[list(give)], theirs.loc[list(get)]])
                        noise = float(np.sqrt((moved["spread"] ** 2).sum()) * weeks)
                        g_me = [(lineup_points(new_me, c) - b) * weeks for c, b in zip(cols_s, base_me)]
                        g_th = [(lineup_points(new_th, c) - b) * weeks for c, b in zip(cols_s, base_th)]
                        if min(g_me) > noise and min(g_th) >= 0:
                            kc = keeper_change(mk, list(mine.loc[list(give), "player"]),
                                               theirs.loc[list(get)].set_index("player")["keeper"])
                            out.append(dict(team=other, give=", ".join(mine.loc[list(give), "player"]),
                                            get=", ".join(theirs.loc[list(get), "player"]),
                                            my_gain=round(g_me[0], 1), min_gain=round(min(g_me), 1),
                                            their_gain=round(g_th[0], 1), noise=round(noise, 1),
                                            keeper_change=round(kc, 1),
                                            gives_keeper=bool(mine.loc[list(give), "keep"].astype(bool).any())))
    cols = ["team", "give", "get", "my_gain", "min_gain", "their_gain", "noise", "keeper_change", "gives_keeper"]
    return pd.DataFrame(out, columns=cols).sort_values(["min_gain", "their_gain"], ascending=False).reset_index(drop=True)


def main(argv=None) -> int:
    import argparse
    import json
    a = argparse.ArgumentParser()
    a.add_argument("--rosters", required=True, help="csv: team, player, pos, proj, spread[, keeper, injury_status]")
    a.add_argument("--me", type=int, default=7)
    a.add_argument("--weeks", type=int, default=4)
    a.add_argument("--keepers", default="outputs/draft/keepers_v2.json", help="marks my players the #8 rule keeps")
    a.add_argument("--case", action="append", default=[],
                   help='an injury case, "Player=proj;Player=proj"; a trade must pass as given and in every case')
    o = a.parse_args(argv)
    r = pd.read_csv(o.rosters)
    try:
        keep = {k["player"] for k in json.load(open(o.keepers))["keepers"] if k.get("keep")}
    except FileNotFoundError:
        keep = set()
    r["keep"] = (r["team"] == o.me) & r["player"].isin(keep)
    cases = [{}] + [{k.strip(): float(v) for k, v in (x.split("=") for x in c.split(";") if x)} for c in o.case]
    print(search(r, o.me, o.weeks, scenarios=cases).head(15).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
