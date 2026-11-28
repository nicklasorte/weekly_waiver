# League and NFL history (CSV)

Committed snapshots, so the history can be read without ESPN access or a fresh nflverse download.

## league/ (ESPN league 1693524206, No Country for Old Men)

| File | Rows | Coverage | What it holds |
| --- | ---: | --- | --- |
| `teams.csv` | 48 | 2023–2026 | Team name, manager, record, points for and against, playoff seed, final rank (2026 final rank blank until the season ends) |
| `matchups.csv` | 366 | 2023–2026 | Every game, with `playoff_tier`: NONE (regular season), WINNERS_BRACKET, WINNERS_CONSOLATION_LADDER, LOSERS_CONSOLATION_LADDER. Playoff rows are two-week totals. 2026 Weeks 12–13 are UNDECIDED with zero points |
| `rosters_weekly.csv` | 10,735 | 2023–2025 full, 2026 Weeks 1–4 | Every rostered player per scoring period and lineup slot |
| `roster_points.csv` | 10,551 | 2023–2025 full, 2026 Weeks 1–6 | Same, with name, position, pro team, injury status, points, projection, acquisition type |
| `transactions.csv` | 2,228 | 2023–2025 full, 2026 Weeks 1–4 | Adds, drops, waivers, trades, with status and timestamps |
| `lineup_efficiency.csv` | 132 | 2026 Weeks 1–11 | Actual points and best-possible-lineup points per team per week |
| `free_agents_2026_wk12.csv` | 150 | Nov 27, 2026 | Free agents and waiver players at 0.5% owned or more, with injury status |

Lineup slot IDs: 0 QB, 2 RB, 4 WR, 6 TE, 16 D/ST, 17 K, 20 bench, 21 IR, 23 FLEX. Position IDs: 1 QB, 2 RB, 3 WR, 4 TE, 5 K, 16 D/ST.

Sources: ESPN's league API, pulled through a signed-in browser (Nov 27, 2026 for teams, matchups, and free agents; Oct 2026 for rosters, points, and transactions). The 2023–2025 champions in `matchups.csv` match the league record: Cheeseburger Demise, Anton's Haircut, nondescript humans. To refresh or add a season, run `scripts/espn_export.js`.

## nfl/ (nflverse)

| File | Rows | What it holds |
| --- | ---: | --- |
| `player_week_panel_2022_2026.csv` | 26,215 | The model panel from `make panel`: usage features, league scoring, `fwd3` target, `on_wire` flag |
| `player_week_stats_2022_2026.csv` | 31,403 | Box scores for QB, RB, WR, TE, FB, K, regular and postseason |
| `nfl_games_2013_2026.csv` | 3,834 | Schedule, scores, spread, total |
| `player_week_panel_2013_2022.csv` | 53,866 | Replication panel, built with `build(range(2013, 2023), prior_seasons=[2013])` so no later season leaks into the empirical-Bayes priors |
| `player_week_stats_2013_2021.csv` | see file | Box scores for 2013–2021, same columns as the 2022–2026 file |
| `injuries_2013_2026.csv` | 23,301 | nflverse weekly injury reports (game status and practice status), QB/RB/WR/TE/FB |

Pulled Nov 27, 2026, nflverse data revision `63bb52f20beed3b3702c067358ee0f07ca79877ccbe0af179eed3f7370c8ceda`. The pinned revision in `data/raw/MANIFEST.json` is left to the scheduled job, so `make data` remains the source of truth for the models.
