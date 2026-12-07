# The games that shaped the 2026 NCFOM playoff race

## Files

| File | What it holds |
|---|---|
| `espn_schedule_2026_pull.json` | Raw ESPN pull (Mon Dec 7, 2026, 6:24 AM ET): every Week 1–13 matchup, team names, league playoff settings |
| `matchups_2026.csv` | One row per head-to-head game: week, teams, points, status (`final`, `provisional`, `pending`) |
| `game_importance_2026.csv` | Each game's impact, leverage, both teams' odds before and after, biggest movers, and the flip test |
| `team_odds_by_week_2026.csv` | Each team's simulated playoff odds at the start of every week |
| `playoff_field_scenarios_2026.csv` | Final standings and seeds under each result of Interns vs Grim Keeper |
| `flip_changes_field_2026.csv` | Games whose flipped result (points unchanged) would change the four playoff teams |
| `run_meta.json` | Run settings: pull times, simulation count, seed, league mean, weekly SD |
| `important_games.py` | The model |
| `fig_important_games.py` | Figures `../out/fig28`–`fig33` |

## Method

This follows FiveThirtyEight's "The 10 games that shaped the NFL playoff picture the most": the most important games are the ones that caused the largest net change in playoff probabilities.

1. **Playoff odds before each week.** From the standings before the week, simulate the rest of the regular season 60,000 times. Each team's weekly score is drawn from a normal distribution: its points per game so far, shrunk toward the 2023–2025 league mean (114.3) with a weight of 6 games, and a weekly SD of 22.3 (pooled within-team SD, 2023–2025). Seeding follows the league settings: wins, then total points for; top 4 make it.
2. **Impact (the ranking).** Fix one game's actual score in the same simulation and recompute. Impact is the sum, over all 12 teams, of the absolute change in playoff odds. Other games that week stay simulated, so the change belongs to that game alone. Units: percentage points; the maximum is 200, which means one team goes from certain to out and another from out to certain.
3. **Leverage (what was at stake).** From the same simulation, the sum over all teams of the difference in playoff odds between the two possible winners. This is Brian Burke's and inpredictable's playoff leverage. A game can have high leverage and low impact when the favorite wins as expected.
4. **Flip test (hindsight).** Flip one game's winner, keep every point total, replay the final standings, and check whether the four playoff teams change. In a race this close, 24 to 29 of the 77 decided games pass that test (24 if the Interns win Monday night, 29 if Grim Keeper wins), so it doesn't discriminate much; it's in the CSV as a cross-check.

## Week 13 status

At the pull, Monday night's game (Dallas at Seattle) was still to play. Week 13 scores use ESPN's live points plus the pregame projection of each starter still to play, from the latest `../live13/snapshots` file. Two Week 13 games are still open. Pro Bowlers vs Anton's Haircut is close to a coin flip (Pro Bowlers need about 8.4 points from Javonte Williams) but has no playoff effect. The other is below.

Unpaid Interns vs Grim Keeper is open: the Interns trail 85.40 to 96.50 with only Sam Darnold left (ESPN projection 17.86, ESPN win probability 81% at the 6:24 AM pull, saved in `espn_winprob_2026-12-07T1124Z.json`). It's kept out of the ranking and reported under both results. Under the season-strength model (not ESPN's numbers), its impact would be 72 odds points if the Interns win and 128 if Grim Keeper wins, so it will rank first either way. Rerun everything after Monday night.

## Checks (run Dec 7, 2026)

- 78 games, 13 weeks, each team plays once a week (12 games through Week 12).
- Wins and points for through Week 12, rebuilt from `matchups_2026.csv`, match ESPN's pre-Week 13 standings for all 12 teams.
- Playoff odds sum to 4.000 seats in every week.
- A second run with a different random seed (99) gives the same top 10 games; the largest impact difference between the runs is 1.0 point. The gap between rank 10 and rank 11 is 2.4 points.
- The top three are tied. Across 8 seeds (`stability.py`, `impact_seed_range_2026.csv`), their impact ranges overlap (Fearsome over Hounds 63.3–64.9, Mahomes over Zorpwave 63.2–63.6, Mahomes' Week 10 game 61.6–63.4), and K = 12 instead of 6 puts Mahomes over Zorpwave first. Present them as co-#1; fig28 colors all three.
- `tests/test_importance.py`: seeding, raw-data match, odds sum to 4, M1 ≥ 2 × M6, M10 ignores eliminated teams, both scripts give the same M1 game by game, the win-probability source, both Monday scenarios, and the tie flag.

## Limits

- Team strength doesn't update inside each simulated season, and teams score independently.
- Impact depends on the model's odds. A different strength model would shuffle close ranks (games within about 3 points of each other).
- Exact ties use ESPN's slot-points tiebreak, which isn't modeled; none occurred.

## Rerun

```
python important_games.py --n 60000 --seed 13
python impact_metrics.py
python stability.py
python fig_important_games.py
python fig_team_paths.py
python -m pytest ../../tests/test_importance.py
```
