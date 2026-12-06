// Run in a signed-in browser tab on lm-api-reads.fantasy.espn.com (REPL semantics:
// the last expression is returned). Returns one JSON string: a snapshot for upd13.py.
// Save it as snapshots/<UTC timestamp>Z.json.
const L = 'https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/2026/segments/0/leagues/1693524206';
const SB = 'https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week=13&dates=2026';
const bust = '&_=' + Date.now();
const [d, s, pl, ms] = await Promise.all([
  fetch(L + '?view=mRoster&view=mTeam&scoringPeriodId=13' + bust).then(r => r.json()),
  fetch(SB + bust).then(r => r.json()),
  fetch(L + '?view=mPlays&scoringPeriodId=13' + bust).then(r => r.json()),
  fetch(L + '?view=mMatchupScore&scoringPeriodId=13' + bust).then(r => r.json()),
]);
const g = {}; const games = [];
for (const e of s.events) {
  const c = e.competitions[0];
  games.push({ id: e.id, kickoff_utc: e.date, state: c.status.type.name.replace('STATUS_', ''),
    period: c.status.period, clock: c.status.displayClock,
    teams: c.competitors.map(t => t.team.abbreviation + ' ' + t.score).join(' v ') });
  for (const t of c.competitors) g[t.team.id] = { abbr: t.team.abbreviation, game_id: e.id,
    state: c.status.type.name.replace('STATUS_', ''), period: c.status.period, clock: c.status.displayClock, kick: e.date };
}
const slot = { 0: 'QB', 2: 'RB', 4: 'WR', 6: 'TE', 16: 'D/ST', 17: 'K', 23: 'FLEX', 20: 'BE', 21: 'IR' };
const snap = { pulled: new Date().toISOString(), games, rows: [], plays: [], espn_win_prob: {}, espn_live: {}, espn_proj_live: {} };
for (const t of d.teams) {
  const r = t.record.overall;
  for (const e of t.roster.entries) {
    const p = e.playerPoolEntry.player, st = p.stats || [];
    const a = st.find(x => x.scoringPeriodId == 13 && x.statSourceId == 0 && x.statSplitTypeId == 1);
    const pr = st.find(x => x.scoringPeriodId == 13 && x.statSourceId == 1 && x.statSplitTypeId == 1);
    const gm = g[p.proTeamId] || { abbr: 'BYE', state: 'BYE', period: 0, clock: '', kick: '', game_id: '' };
    snap.rows.push({ team_id: t.id, team: t.name.replace(/[^\x20-\x7E]/g, '').trim(), wins: r.wins, losses: r.losses,
      pf: Math.round(r.pointsFor * 100) / 100, slot: slot[e.lineupSlotId] ?? String(e.lineupSlotId),
      player_id: p.id, player: p.fullName, nfl: gm.abbr, nfl_game_id: gm.game_id, game_state: gm.state,
      period: gm.period, clock: gm.clock, kickoff_utc: gm.kick,
      actual: a ? Math.round(a.appliedTotal * 100) / 100 : 0, projected: pr ? Math.round(pr.appliedTotal * 100) / 100 : 0 });
  }
}
for (const m of pl.schedule.filter(x => x.matchupPeriodId == 13))
  for (const side of [m.home, m.away])
    for (const p of side.plays || [])
      for (const ps of p.playerStats || [])
        snap.plays.push([side.teamId, ps.playerId, Math.round(ps.appliedTotal * 100) / 100, p.wallClock, String(p.proGameId)]);
for (const m of ms.schedule.filter(x => x.matchupPeriodId == 13))
  for (const side of [m.home, m.away]) {
    snap.espn_win_prob[side.teamId] = side.winProbability;
    snap.espn_live[side.teamId] = side.totalPointsLive;
    snap.espn_proj_live[side.teamId] = side.totalProjectedPointsLive;
  }
JSON.stringify(snap)
