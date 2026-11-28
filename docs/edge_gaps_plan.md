# Edge gaps plan (Nov 28, 2026)

This plan lists the gaps in the system that could still give team 7 an edge, ranked by how much they could change a decision during the playoffs (Weeks 14–17) and then the 2027 draft. Each gap has a pass rule to register before any code runs, the data it needs, and a check that our own data can supply what the rule asks for. Nothing here is built yet. The system map is in the [README](../README.md#system-overview), and earlier gaps are in [gaps_research.md](gaps_research.md) and [source_mining_plan.md](source_mining_plan.md).

The independent review and red team of Nov 28 are still running. Their findings go into [plans_and_reviews.md](plans_and_reviews.md), and any finding that changes a gap below is added here.

## How the gaps were found

1. Each live decision in the README's decision table was checked for an input that the tool ignores.
2. A search of the code (`grep` across `src/`, `docs/`, and `scripts/`) confirmed which candidates have no code yet: starting-QB changes, the first game back from injury, kickoff order, opponent strength in later weeks, waiver-priority value, and the partner's view of a trade.
3. The league and nflverse files were counted to confirm that each test has enough rows. The counts are in the table and are computed from the committed files.

## Facts the plan rests on

| Fact | Source | Value |
|---|---|---|
| Starting-QB changes per NFL season, 2016–2025 | `data/raw/games.csv`, `home_qb_id` and `away_qb_id` by team-week | 51 a season on average |
| Non-Sunday games in our playoff weeks, 2026 | `games.csv`, Weeks 14–17 | Week 15: 2 Saturday. Week 16: 3 Friday. One Thursday and one Monday game each week |
| Waiver adds, 2023–2026 | `data/history/league/transactions.csv` | 358 won, 186 lost to a team with higher priority |
| Contested waiver adds (2 or more teams claimed the player that period) | same | 111 of 358 |
| Team 7's waiver record | same | 26 won, 8 lost |
| Trades in the league export | same | None. The export has waiver and free-agent rows only |
| ESPN projections on file for other teams' players | `espn_proj_2026_wk13.csv` | Our roster only, so a partner's view of a trade can't be scored yet |
| Game-day wind for Weeks 14–17 | `games.csv` | Not filled until the games are played |

## The gaps, ranked

| Rank | Gap | Decision it changes | When | Cost |
|---|---|---|---|---|
| 1 | Score each trade with ESPN's projections, the numbers the partner sees | Which trades to offer | Before Week 14 | 2 hours, plus one ESPN pull |
| 2 | Kickoff-order lineup rule: put uncertain players where a later-game backup can replace them | Lineup slots in Weeks 15 and 16 | Before Week 15 | 2 hours |
| 3 | Projection bias after a starting-QB change | Starts and claims for 49ers pass catchers (Purdy is out) and any team that changes QBs | Before Week 14 | 3 hours |
| 4 | Projection bias in the first game back from injury | Whether to start Walker when he returns | Before Week 14 | 3 hours |
| 5 | Waiver-priority value from contested claims | When to spend priority, and which rivals compete for the same players | Before Week 14 | 3 hours |
| 6 | Opponent strength for Weeks 15–17, before lines exist | Claims made now for the final | Week 14 | 4 hours |
| 7 | Tie-band choice by win probability in a two-week matchup | Close start/sit calls only | Week 14 | 3 hours |
| 8 | NFL teams resting starters in Week 17 | Final-week starts | Week 16 | 1 hour |
| 9 | Rival keeper forecast | Which players reach the 2027 draft pool | July 2027 | 4 hours |
| 10 | FTN charting (play action, motion) in the route features | Offseason projection work | Offseason | 1 day |

### 1. Trades the partner's numbers say to accept

**Why:** `trades.py` requires that the partner doesn't lose, but it measures that with our projections. The partner sees ESPN's. The edge in a trade is the gap between the two: an offer that ESPN says helps the partner and our model says helps us. The league export has no trades, so acceptance can't be learned from history, and this is the best available proxy.

**Build:** Pull ESPN projections for every rostered player in the league (the same browser export, all teams). Add a `their_gain_espn` column to the search, and list a trade as offerable only if `my_gain` beats the noise under our projections and `their_gain_espn` is 0 or more.

**Pass rule:** A deterministic change, so the check is a test: in a fixture where our projections and ESPN's disagree, the search keeps the trade ESPN favors for the partner and drops the one it doesn't. The expected rows are worked out by hand first. Coverage check: stop if more than 1% of rostered players lack an ESPN projection.

### 2. Kickoff-order lineup rule

**Why:** ESPN locks each player at his own kickoff. A Questionable player in a Friday or Saturday game, placed in FLEX, can be swapped for a Sunday or Monday backup if he's ruled out. Placed in a fixed RB or WR slot behind an already-locked player, he can't. Weeks 15 and 16 have five Friday or Saturday games between them.

**Build:** A function that, given the lineup, kickoff times, and chance to play, assigns players to slots so that the player with the lowest chance to play sits where the latest eligible backup can replace him. Add it to `edge.py` as a checklist item.

**Pass rule:** Before registering, count the team 7 lineups in 2023–2025 that had a Questionable starter in an early game; if fewer than 10, replay all 12 teams' lineups instead. Replay with the real kickoff times and inactive lists. The rule passes if it would have recovered points in at least 2 of the 3 seasons and lost none in any. A rule that only moves players between equivalent slots can't lose points, so a "lost none" result is checked against the replay's lock times, not assumed.

### 3. Starting-QB changes

**Why:** About 51 starting-QB changes happen each season. Our projections use recent games, so a pass catcher's projection may lag a QB downgrade or upgrade. Purdy is out now, so this applies to the 49ers this week.

**Build:** Flag WR and TE player-weeks in the first two games after their team's starting QB changes (from `games.csv`). Measure the walk-forward residual of `hgb_all_vegas_rbv` on those rows.

**Pass rule:** Before registering, count the flagged rows in each season the lab scores (2023–2026), and confirm each has at least 30. The gap passes if the mean residual has the same sign in at least 3 of the 4 seasons and its bootstrap interval (player clusters) excludes zero. If it passes, add a QB-change feature and run the usual paired comparison. If it fails, the projection already accounts for QB changes, and the checklist says so.

### 4. First game back from injury

**Why:** The weekly prompt treats a returning player like any other. Walker is listed as Out; when he returns, the start decision rests on whether projections run high in a player's first game back.

**Build:** Flag player-weeks that follow two or more missed games. Measure the walk-forward residual and the snap share in those games against the player's earlier average.

**Pass rule:** The same row count and sign rule as gap 3. Also check the ranges: the tier quantiles should cover 80% of first-game-back outcomes, within 5 points. If coverage is lower, widen the range for those rows only.

### 5. Waiver-priority value

**Why:** The rule now says "never spend priority on a kicker" and has a D/ST rival note, but nothing prices priority itself. The league history has 186 lost claims, and 111 of 358 won adds were contested. Lost claims also show which teams wanted the same players, which is better rival information than adds alone.

**Build:** For each contested add, record the claim position and the player's rest-of-season points. Estimate the points a team gets from holding the top priority, by season. Add the teams that most often claim the same positions as team 7 to the profiles.

**Pass rule:** Count the contested claims in each season first (2023, 2024, and 2025 have full seasons). The value is reported with an interval. It changes the burn rule only if the points from a top claim, minus the points from waiting a week, have an interval above zero in at least 2 of the 3 full seasons.

### 6. Opponent strength before the lines are out

**Why:** Claims for the final (Weeks 16–17) are made before those weeks have Vegas lines, and the default projection's opponent information comes from the lines.

**Build:** A shrunk points-allowed rating by position, from season-to-date games. Add it to the 2- to 4-week-ahead projections in `playoffs.py`.

**Pass rule:** Walk-forward, 2023–2026, the 2- to 4-week-ahead error with the rating must be lower than without it in at least 3 of the 4 seasons, with the paired interval below zero.

### 7. Tie-band choice by win probability

**Why:** Improvement #6 (choosing whole lineups by win probability) failed its rule. A narrower use remains untested: when two options are a tie under `is_tie`, pick the one that raises the chance to win the two-week matchup. An underdog would take the wider range, and a favorite the narrower one.

**Build:** For tie-band pairs only, simulate both options against the opponent's projected lineup using the tier ranges.

**Pass rule:** Replay 2023–2025 playoff matchups. The rule passes if it raises the simulated win rate in at least 2 of the 3 seasons and never lowers expected points by more than the tie band. Before registering, count the tie-band decisions in those matchups; if fewer than 20, report the gap as not testable.

### 8. Week 17 rest

**Why:** NFL Week 17 is the second half of our final. Teams that have clinched rest starters, mostly in Week 18, but sometimes in Week 17.

**Build:** For 2016–2025, count Week 17 games in which a starter by snap share in Weeks 13–16 played under half his usual snaps, split by whether his team had clinched its seed.

**Pass rule:** A count, not a model. If the rate for clinched teams is below 5%, the weekly prompt says rest isn't a Week 17 concern. If above, the Week 16 run checks clinch scenarios for our starters.

### 9. Rival keeper forecast

**Why:** The draft model removes kept players once keepers are known. Forecasting them earlier tells us which players reach the pool and which rounds are likely to be thin.

**Build:** Apply `keeper_option_values` to every team's roster each season and predict each team's keepers.

**Pass rule:** Backtest on 2024–2026 keepers from `drafts.csv`: the forecast must name at least 70% of actual keepers, and beat a baseline that picks each team's highest-ranked players.

### 10. FTN charting

Carried from [gaps_research.md](gaps_research.md). Route features (#7) failed their rule, so this goes to the offseason. Play action and motion rates would be added to the route features, and they'd face the same rule as #7.

## Work graph

```
ESPN all-teams pull ──► 1 (trade view)
games.csv ──► 2 (kickoff order), 3 (QB changes), 8 (Week 17 rest)
lab frame ──► 3, 4 (residuals) ──► paired comparison if passed
transactions.csv ──► 5 (priority value) ──► profiles
panel ──► 6 (opponent rating) ──► playoffs.py
tier ranges + is_tie ──► 7 (win probability in ties)
drafts.csv + keeper values ──► 9 (keeper forecast)
```

Gaps 1, 2, 3, 4, 5, and 8 share no inputs that the others produce, so they can run in parallel. Gap 7 waits for the red team's findings on the tie test.

## Checks for every gap

- Register the rule in this doc and commit it before any code. Count the rows, seasons, or cases first, and ask for no more than the data supplies.
- Commit each test before its code, run it once to show it fails, and write each expected value by hand beside the assertion.
- After each merge, stop if a join key repeats or if more than 1% of rows or points go unmatched.
- Write each results section with a script from the result files.
- No roster move, claim, or trade offer comes from this work without Nick's approval. Public sources only, and no keys in the repo.

## Stop condition

The plan is done when each of gaps 1–8 has a registered rule and a generated pass or fail result before its decision date, and each passing gap is wired into `edge.py` or the weekly prompt. Gaps 9 and 10 wait for the offseason.
