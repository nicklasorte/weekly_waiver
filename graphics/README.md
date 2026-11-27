# NCFOM graphics archive

This file lists every league graphic made in conversations with Claude through Nov 27, 2026, and where each one is.

- **In this repo:** the 35 PNGs from the playoff-race session (Nov 25–27, 2026) are in [`../playoff_race/out/`](../playoff_race/out/). The scripts that draw them are in [`../playoff_race/`](../playoff_race/), and each one rebuilds from the CSVs in `data/history/league/`.
- **Not recoverable:** graphics from earlier chats were drawn in those chats' temporary workspaces, which no longer exist. The project folder stores text only, so the images were never saved there. They aren't in your Pictures folder either, which only holds the playoff-race charts. Each one is listed below with its chat, so it can be rebuilt from the plotting code still in that chat and the data now in this repo.

## Playoff-race session, Nov 25–27, 2026 (in repo)

| File | What it shows |
| --- | --- |
| `fig21_win_out_and_in_live_wk12.png` | "Win and you're in" cards updated with live Week 12 scores (Fri Nov 27, 5:56 pm ET) |
| `fig19_win_out_and_in.png` | "Win and you're in" cards after Week 11 |
| `fig18_paths_to_playoffs_wk12.png` | Odds for each contender if it wins 2, 1, or 0 games, with results to root for |
| `fig20_week11_recap_trends.png` | Week 11 results, prize money, playoff odds before and after, and form |
| `fig17_playoff_odds_by_week.png` | Every team's playoff odds by week, on one chart, with the Week 11–13 projection |
| `fig2`–`fig16`, `race_hero.png`, `ncfom_playoff_forecast_for_group.png` | After-Week-10 race charts: seed bump chart, odds ribbons, cutoff gap, schedule heat, tiebreak scatter, forecast board, paths, rooting guide, seed grid, prize tracker, odds movement, luck, win ladder, title odds |
| `t1_form_guide.png` – `t5_remaining_schedule.png` | Week 11 trends: form guide, scoring heat map, momentum, luck quadrant, remaining schedule |
| `t6_strength_of_schedule.png` | Hardest and softest schedules (opponent points relative to their usual) |
| `t7_mahomes_hot_but_losing.png` | Mahomes Cookin: top recent scoring, 1-4 over the last five |
| `u1_close_games.png` – `u6_adds_vs_strength.png` | Close games, rivalry grid, contenders against past champions, boom or bust, bench points, adds against team strength |

## "NCFOM fantasy football analysis" chat, Nov 9–11, 2026 (not recoverable)

Chat: <https://claude.ai/chat/31023a8d-a269-4883-8fa4-f8d8b599ecbe>

| File | What it showed | Data to rebuild it |
| --- | --- | --- |
| `ncfom-2026-allplay-luck-wk09.png` | All-play record and luck (actual minus expected wins) by team, with an all-play table, through Week 9 | `matchups.csv` |
| `ncfom-2026-weekly-score-heatmap.png` | Every team's score every week, losses starred | `matchups.csv` |
| `ncfom-2026-weekly-prize-ledger.png` | Net weekly prize money (+\$10/+\$5/−\$5/−\$10) | `matchups.csv` |
| `ncfom-2026-points-for-vs-against.png` | Points for against points against, with quadrants | `matchups.csv` |
| `ncfom-2026-lineup-efficiency.png` | Actual points as a share of the best possible lineup | `lineup_efficiency.csv`, `roster_points.csv` |
| `ncfom-2026-points-by-roster-source.png` | Starter points from keepers, draft, and in-season adds | `roster_points.csv` (acquisition type) plus the draft export |
| `ncfom-allplay-vs-win-pct-2023-2025.png` | All-play against actual win percentage, 2023–2025 | `matchups.csv` |
| `ncfom-playoff-rate-by-allplay-rank.png` | Playoff and title rate by all-play rank | `matchups.csv`, `teams.csv` |
| `ncfom-2026-expected-vs-actual-wins.png` | Expected wins against actual wins (dumbbell) | `matchups.csv` |
| `ncfom-champions-playoff-surge.png` | Champions and #1 seeds: regular-season against playoff points per game | `matchups.csv`, `teams.csv` |
| Always Call Tails all-play by season (filename not recorded) | Your all-play against each season's champion and #1 seed | `matchups.csv`, `teams.csv` |
| Close-game charts and a win-margin scatter of all 54 games (filenames not recorded) | Records in games decided by 10 points or fewer | `matchups.csv` |
| Interactive luck chart (inline, not a file) | Same data as the luck PNG | `matchups.csv` |

## "Fantasy football records against the Dixons" chat, Sep 16, 2026 (not recoverable)

Chat: <https://claude.ai/chat/2173d86f-3882-41af-8509-544468552339>

| File | What it showed | Data to rebuild it |
| --- | --- | --- |
| "The Dixon brothers tax" infographic (JPEG) | Every manager's all-time record against Joel Bixon and John Dixon, with roast captions and a table | `matchups.csv`, `teams.csv` |
| Chris Matthes opponents infographic (JPEG) | Every manager's record against Chris Matthes, with roast captions | `matchups.csv`, `teams.csv` |

## Draft tool, Aug 29, 2026

`ncfom-draft-assistant.html` is an interactive draft board kept in the Claude project, not a chart. It's still in the project.
