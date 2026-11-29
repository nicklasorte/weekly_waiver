"""Count backup-lookup cases, 2023-2025 (QB, RB, TE). Count only; no match rate."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import pandas as pd
from src.features import _dc_week_cutoffs, normalize_teams
from src.playoffs import name_key
ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]; RAW = str(ROOT / "data" / "raw") + "/"
POS = ["QB", "RB", "TE"]
games = pd.read_csv(RAW + "games.csv", low_memory=False)
inj = pd.read_csv(ROOT / "data/history/nfl/injuries_2013_2026.csv")
for y in (2023, 2024, 2025):
    dc = pd.read_csv(RAW + f"depth_charts_{y}.csv", low_memory=False)
    if "dt" in dc:
        dc = dc[(dc.pos_grp == "3WR 1TE") & dc.pos_abb.isin(POS) & dc.gsis_id.notna()].copy()
        dc["dt"] = pd.to_datetime(dc.dt, utc=True); dc["team"] = normalize_teams(dc.team)
        out = []
        for w, c in _dc_week_cutoffs(y, games).items():
            e = dc[dc.dt < c]
            e = e[e.dt == e.groupby("team").dt.transform("max")]
            out.append(e.groupby(["gsis_id", "team", "pos_abb"], as_index=False).agg(pos_rank=("pos_rank","min"), name=("player_name","first")).assign(week=int(w)))
        r = pd.concat(out).rename(columns={"pos_abb": "position", "pos_rank": "rank"})
    else:
        d = dc[(dc.game_type == "REG") & (dc.formation == "Offense") & dc.position.isin(POS) & dc.gsis_id.notna()].copy()
        d["team"] = normalize_teams(d.club_code); d["week"] = d.week.astype(int)
        d["rank"] = pd.to_numeric(d.depth_team, errors="coerce")
        r = d.groupby(["gsis_id", "team", "position", "week"], as_index=False).agg(rank=("rank","min"), name=("full_name","first"))
    i = inj[(inj.season == y) & (inj.game_type == "REG") & (inj.report_status == "Out") & inj.position.isin(POS)].copy()
    i["team"] = normalize_teams(i.team)
    prev = r[r["rank"] == 1].assign(week=lambda x: x.week + 1)
    cases = i.merge(prev, on=["gsis_id", "team", "position", "week"])
    cases = cases[cases.week.between(2, 17)]
    sc = pd.read_csv(RAW + f"snap_counts_{y}.csv"); sc = sc[(sc.game_type == "REG") & sc.position.isin(POS)].copy()
    sc["team"] = normalize_teams(sc.team); sc["k"] = name_key(sc.player).values
    cases["ik"] = name_key(cases.full_name).values
    r["k"] = name_key(r.name).values
    nojoin = ceil = 0
    for c in cases.itertuples():
        s = sc[(sc.team == c.team) & (sc.week == c.week) & (sc.position == c.position) & (sc.k != c.ik)]
        if s.empty: nojoin += 1; continue
        lead = s.sort_values("offense_snaps").k.iloc[-1]
        ch = r[(r.team == c.team) & (r.week == c.week) & (r.position == c.position) & (r.gsis_id != c.gsis_id)]
        ceil += lead in set(ch.k)
    print(y, "no snap join:", nojoin, "| ceiling (leader on chart):", ceil, "of", len(cases) - nojoin)
    print(y, "Out QB/RB/TE:", len(i), "| starters the week before:", len(cases), cases.position.value_counts().to_dict())
