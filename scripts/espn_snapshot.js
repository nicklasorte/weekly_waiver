// ESPN status snapshot for the news layer (docs/news_plan.md, step 1).
// Run in the built-in browser on a fantasy.espn.com tab that is signed in to league 1693524206
// (javascript_tool). It reads every roster in the league for the current scoring period and returns
// {season, week, rows, sum, csv}: one row per rostered player with lineup slot, ESPN injury status,
// ESPN's projection for the week, and his NFL game's kickoff. Save it with:
//   python -m src.news save --season <season> --week <week> --rows <rows> --sum <sum> --file <csv file>
// `sum` is the sum of espn_player_id, so a copy error is caught before the file is kept.
(async () => {
  const LEAGUE = 1693524206, SEASON = 2026;
  const base = `https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/${SEASON}`;
  const get = (u) => fetch(u, { credentials: "include" }).then((r) => r.json());
  const lg = await get(`${base}/segments/0/leagues/${LEAGUE}?view=mRoster&view=mTeam`);
  const week = lg.scoringPeriodId;
  const sched = await get(`${base}?view=proTeamSchedules_wl`);
  const kick = {}, abbr = {};
  for (const t of sched.settings.proTeams) {
    abbr[t.id] = t.abbrev;
    const g = (t.proGamesByScoringPeriod || {})[week];
    if (g && g.length) kick[t.id] = [g[0].date, g[0].id];
  }
  const POS = { 1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "D/ST" };
  const rows = [];
  for (const t of lg.teams) {
    for (const e of t.roster.entries) {
      const p = e.playerPoolEntry.player;
      const st = (p.stats || []).find((s) => s.statSourceId === 1 && s.statSplitTypeId === 1 && s.scoringPeriodId === week);
      const k = kick[p.proTeamId] || ["", ""];
      rows.push([t.id, String(p.fullName).replace(/,/g, ""), p.id, POS[p.defaultPositionId] || "", abbr[p.proTeamId] || "",
                 e.lineupSlotId, p.injuryStatus || "ACTIVE", st ? Math.round(st.appliedTotal * 100) / 100 : "", k[0], k[1]]);
    }
  }
  const head = "team_id,player,espn_player_id,pos,pro_team,slot,status,proj,kickoff_ms,game_id";
  return { season: SEASON, week, rows: rows.length, sum: rows.reduce((a, r) => a + Number(r[2]), 0),
           csv: head + "\n" + rows.map((r) => r.join(",")).join("\n") };
})();
