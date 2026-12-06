# Live Week 13 data: how to get it, what's in it

Everything here was checked against live responses on Sun Dec 6, 2026 (about 4:15 PM ET).
League 1693524206, season 2026, scoring period / matchup period 13.

## Steps to update

1. Open a browser tab signed in to ESPN at
   `https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/2026/segments/0/leagues/1693524206?view=mTeam`.
   The shell can't authenticate to ESPN, so the pull has to run in the browser.
2. Run `pull13.js` in that tab (paste it into the console or a JS tool). It returns one JSON string.
3. Save the output: `python save_snap.py <file holding the output>` writes `snapshots/<UTC time>Z.json`.
4. Rebuild: `python upd13.py` (CSVs), then `python fig_odds_today.py` and `python fig_horse_race.py` (figures in `../out/`).
5. Optional: `python make_xlsx.py out.xlsx` builds the workbook behind the Claude Sheet.
6. Commit and push.

## Sources

All league URLs start with
`https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/2026/segments/0/leagues/1693524206`.
Add `&scoringPeriodId=13` to each, plus a cache-buster (`&_=<ms>`).

| Source | Query | What it gives | Used |
|---|---|---|---|
| Rosters | `?view=mRoster&view=mTeam` | Each team's record and points for; each rostered player's lineup slot, NFL team, pre-game projection (`stats[]` with `statSourceId 1`), and actual points (`statSourceId 0`) | Yes |
| Plays | `?view=mPlays` | Every fantasy-scoring play in each Week 13 matchup: `wallClock` (ms), NFL game id, player, points. The plays sum exactly to each player's actual points (704 of 704 checked). Lineups only. | Yes |
| Matchup scores | `?view=mMatchupScore` | Per team: `totalPointsLive`, `totalProjectedPointsLive` (ESPN's live projection, what the app shows), `winProbability` (the app's matchup win %) | Yes |
| NFL scoreboard | `https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week=13&dates=2026` | Each NFL game's kickoff, state (SCHEDULED / IN_PROGRESS / FINAL), quarter, clock, score; DraftKings spread and total in `competitions[0].odds` | Yes (game clock) |
| NFL game summary | `https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event=<NFL game id>` | ESPN's NFL win probability by play (`winprobability[]`: `homeWinPercentage`, `playId`; empty before kickoff), drives, scoring plays, `pickcenter` spread and over/under | Not yet |
| Game state | `?view=kona_game_state` | `currentMatchupPeriod`, `latestScoringPeriod`, `isActive` | Check only |
| Transactions | `?view=mTransactions2` | Week 13 adds, drops, lineup moves | No |
| Positional ratings | `?view=mPositionalRatings` | Points allowed by position, by NFL opponent | No |

ESPN's live player projection is the pre-game projection times the share of game clock left, plus points so far.
Checked against the app: Gibbs 21 + 26.28 × (0:39 of 60:00) = 21.29; Swift 3.5 + 12.58 × (1:44 / 60:00) = 3.86; Chase 23.2 + 16.96 × (4:05 / 60:00) = 24.35.
ESPN's team live projection differs from that sum by about 2 points for some teams, mostly D/ST (ESPN marks a defense down as it allows points), so `upd13.py` uses the team number ESPN reports at each pull.

No feed found gives the history behind the app's win-probability chart; `winProbability` is the current value only.
`espn_win_history.csv` builds that history one pull at a time.

## Data needed by the model

| Item | Source field |
|---|---|
| Wins and points for through Week 12, per team | `teams[].record.overall.wins`, `.pointsFor` |
| Week 13 matchups | fixed in `upd13.py` (`MATCHUPS`) |
| Starters (QB, RB, WR, TE, FLEX, D/ST, K) | roster `lineupSlotId` 0, 2, 4, 6, 23, 16, 17 |
| Pre-game projection per starter | `stats[]` with `statSourceId 1`, `scoringPeriodId 13`, `appliedTotal` |
| Points per play, with time | `mPlays` `plays[].playerStats[].appliedTotal`, `plays[].wallClock` |
| NFL game clock | scoreboard `status.period`, `status.displayClock`, `status.type.name` |
| ESPN live score, live projection, matchup win % | `mMatchupScore` `totalPointsLive`, `totalProjectedPointsLive`, `winProbability` |

## Snapshot format (`snapshots/*.json`)

```
pulled          ISO time of the pull (UTC)
games[]         id, kickoff_utc, state, period, clock, teams ("ATL 12 v DET 20")
rows[]          one per rostered player: team_id, team, wins, losses, pf, slot, player_id, player,
                nfl, nfl_game_id, game_state, period, clock, kickoff_utc, actual, projected
plays[]         [team_id, player_id, points, wallClock_ms, nfl_game_id]
espn_win_prob   {team_id: 0-1}
espn_live       {team_id: points}
espn_proj_live  {team_id: points}
```

The first snapshot (`20261206T210824Z.json`) predates `plays` and the `espn_*` fields; `upd13.py` skips it.

## CSV formats

`odds_latest.csv`: one row per team in the deciding matchups, latest pull.

| Column | Meaning |
|---|---|
| snapshot_utc | Pull time |
| team, opponent | Team names |
| record_before_wk13, points_for_before | Standing before Week 13 |
| live_score | ESPN live score |
| est_remaining | ESPN live projection minus live score |
| proj_final, opp_proj_final | ESPN live projection, team and opponent |
| p_win_wk13_pct | Model chance of winning the matchup |
| espn_win_prob_pct | ESPN's matchup win % |
| p_playoffs_pct | Model chance of a top-4 finish |

`players_latest.csv`: one row per starter in those matchups.
`snapshot_utc, team, slot, player, nfl, game_state, period, clock, so_far, projected, share_left, est_remaining, est_final`
(`est_final` = `so_far` + `projected` × `share_left`, ESPN's formula).

`odds_history.csv`: one row per bubble team every 5 minutes from 12:45 PM ET, plus the pull time.
`time_utc, time_et, team, p_playoffs_pct, p_win_wk13_pct, score_so_far, proj_final`.
Points before the pull are rebuilt from the plays, with game progress taken from wall time between kickoff and each game's last play.
The last row uses ESPN's own team numbers, so it can step by a point or two from the row before.

`espn_win_history.csv`: `pulled_utc, team, opponent, espn_win_prob_pct`, one row per team per pull.

## Model settings

- Weekly scatter: SD 34 × sqrt(points left / 110) per team, fit by least squares to ESPN's six matchup win probabilities at 4:15 PM ET.
- Seeding: wins, then points for. Top 4 make the playoffs.
- 40,000 runs per history point, 200,000 at the latest pull.
