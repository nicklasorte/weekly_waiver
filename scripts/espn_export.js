// Export one ESPN fantasy league's history to CSV, from your own signed-in browser.
//
// The repo has no ESPN credentials by design (see data/roster.example.yaml), so this
// runs where your login already lives: open https://fantasy.espn.com/football/league?leagueId=<id>,
// open the browser console, paste this file, then run
//
//     await ncfomExport({ leagueId: 1693524206, seasons: [2023, 2024, 2025, 2026] })
//
// It downloads five CSVs per run into your Downloads folder. Move them into
// data/history/league/ and commit. Pass { download: false } to get row counts only.
//
//   teams.csv           season, team, manager, record, points, seed, final rank
//   matchups.csv        every game incl. playoff tier (WINNERS_BRACKET etc.)
//   draft.csv           every pick, with the keeper flag
//   roster_points.csv   every rostered player, every scoring period: slot, points, projection
//   transactions.csv    adds, drops, waivers, trades, with status and timestamps
//
// Field meanings: lineup_slot_id 0 QB, 2 RB, 4 WR, 6 TE, 16 D/ST, 17 K, 20 bench, 21 IR, 23 FLEX.
// pos_id 1 QB, 2 RB, 3 WR, 4 TE, 5 K, 16 D/ST. stat_source 0 actual, 1 projection.

async function ncfomExport({ leagueId, seasons, download = true, maxPeriod = 18 }) {
  const base = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons";
  const get = (s, q) => fetch(`${base}/${s}/segments/0/leagues/${leagueId}?${q}`, { credentials: "include" })
    .then((r) => { if (!r.ok) throw new Error(`${s} ${q}: HTTP ${r.status}`); return r.json(); });
  const out = { teams: [], matchups: [], draft: [], roster_points: [], transactions: [] };
  const head = {
    teams: ["season", "team_id", "team_name", "manager", "wins", "losses", "ties", "points_for", "points_against", "playoff_seed", "final_rank"],
    matchups: ["season", "matchup_period", "home_team_id", "home_points", "away_team_id", "away_points", "winner", "playoff_tier"],
    draft: ["season", "overall_pick", "round", "round_pick", "team_id", "espn_player_id", "keeper"],
    roster_points: ["season", "scoring_period", "team_id", "espn_player_id", "name", "pos_id", "pro_team_id", "lineup_slot_id", "injury_status", "pts", "proj"],
    transactions: ["season", "scoring_period", "tx_id", "tx_type", "status", "team_id", "item_type", "espn_player_id", "proposed_ms", "processed_ms"],
  };
  for (const s of seasons) {
    const L = await get(s, "view=mTeam&view=mMatchupScore&view=mSettings&view=mDraftDetail&view=mStatus");
    const mem = Object.fromEntries((L.members || []).map((m) => [m.id, `${m.firstName || ""} ${m.lastName || ""}`.trim()]));
    for (const t of L.teams) {
      const r = t.record.overall;
      out.teams.push([s, t.id, (t.name || `${t.location || ""} ${t.nickname || ""}`).trim(), mem[(t.owners || [])[0]] || "",
        r.wins, r.losses, r.ties, r.pointsFor.toFixed(2), r.pointsAgainst.toFixed(2), t.playoffSeed, t.rankCalculatedFinal || ""]);
    }
    for (const g of L.schedule) {
      out.matchups.push([s, g.matchupPeriodId, g.home ? g.home.teamId : "", g.home ? g.home.totalPoints.toFixed(2) : "",
        g.away ? g.away.teamId : "", g.away ? g.away.totalPoints.toFixed(2) : "", g.winner, g.playoffTierType]);
    }
    for (const p of ((L.draftDetail || {}).picks || [])) {
      out.draft.push([s, p.overallPickNumber, p.roundId, p.roundPickNumber, p.teamId, p.playerId, p.keeper ? 1 : 0]);
    }
    const last = Math.min(maxPeriod, (L.status && L.status.latestScoringPeriod) || maxPeriod);
    for (let w = 1; w <= last; w++) {
      const R = await get(s, `view=mRoster&view=mTransactions2&scoringPeriodId=${w}`);
      for (const t of R.teams) {
        for (const e of (t.roster || { entries: [] }).entries) {
          const p = e.playerPoolEntry.player;
          const st = (p.stats || []).filter((x) => x.scoringPeriodId === w);
          const act = st.find((x) => x.statSourceId === 0);
          const prj = st.find((x) => x.statSourceId === 1);
          out.roster_points.push([s, w, t.id, p.id, p.fullName, p.defaultPositionId, p.proTeamId, e.lineupSlotId,
            p.injuryStatus || "", act ? act.appliedTotal.toFixed(2) : "", prj ? prj.appliedTotal.toFixed(2) : ""]);
        }
      }
      for (const x of (R.transactions || [])) {
        for (const it of (x.items || [{}])) {
          out.transactions.push([s, w, x.id, x.type, x.status, it.toTeamId > 0 ? it.toTeamId : (x.teamId || ""), it.type || "",
            it.playerId || "", x.proposedDate || "", x.processDate || ""]);
        }
      }
    }
  }
  const esc = (v) => { const t = String(v ?? ""); return /[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t; };
  const counts = {};
  for (const [name, rows] of Object.entries(out)) {
    counts[name] = rows.length;
    if (!download) continue;
    const csv = [head[name], ...rows].map((r) => r.map(esc).join(",")).join("\n") + "\n";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = `${name}.csv`;
    document.body.appendChild(a); a.click(); a.remove();
  }
  return counts;
}
