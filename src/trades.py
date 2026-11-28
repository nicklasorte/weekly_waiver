"""Improvement #11 (rule in docs/improvements.md): search trades that raise your Weeks 14-17 lineup points.

A trade is listed only if it raises your projected lineup points by more than the projection spread of the
players moved (improvement #9's bagged spread, combined over the players and the weeks), and doesn't lower the
other team's. Proposals only: you send every offer.

    python -m src.trades --rosters <csv: team,player,pos,proj,spread> --me 7
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

from src.draft import lineup_points

SKILL = ("QB", "RB", "WR", "TE")


def keeper_change(mine: pd.Series, give: list, incoming: pd.Series) -> float:
    """Change in my best 2027 keeper's option value (one keeper is free, so the best one is what counts)."""
    before = float(mine.max()) if len(mine) else 0.0
    after = pd.concat([mine.drop(give), incoming])
    return float((after.max() if len(after) else 0.0) - before)


def _lp(r: pd.DataFrame) -> float:
    return lineup_points(r, "proj")


def search(r: pd.DataFrame, me: int, weeks: int = 4, max_size: int = 2, rb_cap: int = 5) -> pd.DataFrame:
    r = r[r["pos"].isin(SKILL)].copy()
    if "keeper" not in r:
        r["keeper"] = 0.0
    mine = r[r["team"] == me]
    mk = mine.set_index("player")["keeper"]
    base_me = _lp(mine)
    out = []
    for other, theirs in r[r["team"] != me].groupby("team"):
        base_th = _lp(theirs)
        for n_give in range(1, max_size + 1):
            for n_get in range(1, max_size + 1):
                for give in itertools.combinations(mine.index, n_give):
                    for get in itertools.combinations(theirs.index, n_get):
                        new_me = pd.concat([mine.drop(list(give)), theirs.loc[list(get)]])
                        new_th = pd.concat([theirs.drop(list(get)), mine.loc[list(give)]])
                        if (new_me["pos"] == "RB").sum() > rb_cap or (new_th["pos"] == "RB").sum() > rb_cap:
                            continue
                        g_me = (_lp(new_me) - base_me) * weeks
                        g_th = (_lp(new_th) - base_th) * weeks
                        moved = pd.concat([mine.loc[list(give)], theirs.loc[list(get)]])
                        noise = float(np.sqrt((moved["spread"] ** 2).sum()) * np.sqrt(weeks))
                        if g_me > noise and g_th >= 0:
                            kc = keeper_change(mk, list(mine.loc[list(give), "player"]),
                                               theirs.loc[list(get)].set_index("player")["keeper"])
                            out.append(dict(team=other, give=", ".join(mine.loc[list(give), "player"]),
                                            get=", ".join(theirs.loc[list(get), "player"]),
                                            my_gain=round(g_me, 1), their_gain=round(g_th, 1), noise=round(noise, 1),
                                            keeper_change=round(kc, 1)))
    cols = ["team", "give", "get", "my_gain", "their_gain", "noise", "keeper_change"]
    return pd.DataFrame(out, columns=cols).sort_values(["my_gain", "their_gain"], ascending=False).reset_index(drop=True)


def main(argv=None) -> int:
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("--rosters", required=True)
    a.add_argument("--me", type=int, default=7)
    a.add_argument("--weeks", type=int, default=4)
    o = a.parse_args(argv)
    print(search(pd.read_csv(o.rosters), o.me, o.weeks).head(15).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
