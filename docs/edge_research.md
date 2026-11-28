# How top fantasy researchers find an edge, and what this league's data says

Compiled Nov 27, 2026, from public sources (links at the bottom). Each method is checked against what this repo has already tested on league or nflverse data. Methods not yet tested are listed as experiments with pass rules written before any test runs.

## The short version

The strongest researchers agree on four things:
- Combine forecasts instead of trusting one.
- Project from opportunity (usage), not past points.
- Expect hot streaks to fade.
- Accept that the playoffs are mostly luck, so only small edges, used every week, add up.

This repo's own tests agree with all four. The newer ideas tested on Nov 28 (expected points, RB high-value touches, goal-line share, more projection sources, a stacked model) didn't beat the current model; see Results.

## Method by method

| Method (who) | What the research says | What this repo found | Status |
|---|---|---|---|
| **Average many forecasts** (Petersen, FantasyPros, Fantasy Football Analytics) | Averaged projections beat every single source, every year studied. The gain comes from errors cancelling, which only works when sources miss in different directions (they often don't: 70–78% of player forecasts all miss on the same side). | Average of our model and ESPN beat ESPN in all 4 seasons, 2023–2026 (round-3 E1). ESPN alone still set better lineups (E7). | **Agrees.** On league-rostered player-weeks, the all-source average (S1) beat any single source but not the current two-way average; X3 tested only against the two-way average. |
| **Opportunity over points** (Barrett, Zachariason, PFF, SumerSports) | Target share is the stickiest stat, with a year-to-year correlation of about 0.70. Yards per route run is the one efficiency stat that predicts. | Usage lowered error by 0.12 per player per week over points history, in all 4 seasons and replicated on 2014–2022 (round 1, round 3). | **Agrees.** Per-route stats need route data that isn't in free nflverse. |
| **Expected fantasy points and touchdown regression** (PFF, Mike Clay, Fantasy Footballers) | Touchdowns mostly follow opportunity; players far above their expected touchdowns tend to fall back. | Touchdowns follow opportunity (T1, RB, WR, and TE pooled). Adding play-level expected points to the model didn't lower its error (X1). | **Agrees; no model gain.** |
| **High-value touches for RBs** (Gretch) | Targets and carries near the goal line explain RB upside and are predictable. | No gain over the current model (X2). | **Tested, no gain.** |
| **Hot streaks fade** (Harstad) | The 24 hottest players entering the fantasy playoffs regressed about 98% of the way back to their season average. | Season average beat last-3-game average (4.255 against 4.465 MAE) and last game (5.250) in round 1. | **Agrees.** Don't chase hot pickups for the playoffs. |
| **The best team usually loses** (Harstad) | Higher seeds win only about 58% of playoff matchups. | No #1 seed has won this league (2023–2025). Our semifinal simulation says 70–78% for Always Call Tails. | **Agrees in direction.** Our number is higher, likely because the gap to seed 4 is larger than average (not tested). |
| **Variance theses** (Harstad) | Consistency barely matters, and doesn't repeat year to year. Favorites want low variance, underdogs high. Same-team QB+WR adds variance. Points matter far more than variance. | Same-team QB and pass-catcher misses correlate at 0.24 (round 3, both periods). | **Agrees.** Checklist item 5 is right, but it's a tiebreaker, not a strategy. |
| **Vegas for D/ST and K** (4for4, RotoWire, RotoBaller) | Stream defenses against low implied totals; Vegas is the best kicker predictor. | D/ST: Vegas beat season average and ESPN's projection (rank correlation 0.35 against 0.24). K: Vegas passed, but the signal is weak (0.12) (`docs/streamers.md`). | **Agrees for D/ST; weaker for K.** |
| **Player prop lines** (CBS Inside the Lines) | Prop lines are often a better predictor than consensus rankings. | Not testable: no free source of historical props. | **Untested** (needs data). |
| **Deny opponents points** (Harstad) | Footballguys' Nov 14, 2026 column, *Deny Points and You Deny Yourself*, asks whether a roster spot is worth spending on keep-away. Its title suggests the answer is usually no. This review used only the listing, not the article. | Skill-player pickups alone never decided one of 9 winners-bracket matchups; K and D/ST pickups alone decided 2, an upper bound (X4). | **Agrees for skill players.** Item 4 is now a judgment call limited to D/ST. |
| **Decision biases** (Baseball Prospectus, Renee Miller) | Managers who see themselves as favorites start safer, inferior players; they pick middle options by default. | Across 636 league team-weeks, managers' actual lineups scored 0.55 points a week less than ESPN-ordered lineups (E7, no interval). | **Consistent with it**, not proof: information or timing could explain the gap too. |

## Experiments (pass rules fixed before running)

Each uses the lab (`src/points_lab.py`), walk-forward, 2023–2026, with a 2014–2022 replication where the data allows. Each counts as a pass only if it lowers MAE in 3 of 4 seasons with the bootstrap interval below zero, and replicates in direction on 2014–2022.

- **X1, expected fantasy points.** Build each player's expected points per game from nflverse play-by-play: each target and carry valued by down, distance, field position, and air yards, fit on earlier seasons. Add it to `hgb_all_vegas_rbv`. Also report how well "touchdowns above expected" predicts a drop the next game.
- **X2, RB high-value touches.** Targets plus carries inside the 10, as a share of team high-value touches, added for RBs.
- **X3, more projection sources.** Average our model, ESPN, and one more public consensus (FantasyPros weekly projections, if they can be pulled). It passes if the three-way average beats the two-way average.
- **X4, opponent-aware blocking.** From the league's transaction history (2023–2026), find each playoff week where a playoff team added a free agent who then started. Measure how often the opposing team could have blocked that add, and what it cost. It passes as a recommendation only if blocked points would have changed at least 1 in 10 playoff matchups. Otherwise, drop checklist item 4.

Not testable with free data: per-route stats (yards per route run, targets per route run) and player prop lines.

## What changes now

- **Checklist item 4 (deny your opponent):** kept under the registered rule (X4), reworded as a judgment call: take the best D/ST your opponent needs if you have a spare bench spot; never spend waiver priority on it or on a kicker.
- **No model change.** X1, X2, X3, G1b, S1, and S2 didn't meet their rules, so `hgb_all_vegas_rbv` and the ours-plus-ESPN average stay.
- **No other checklist item changes.** Items not tested here keep their earlier evidence.

## Sources

- Isaac Petersen, *Fantasy Football Analytics* textbook, "Decision making" (crowd projections): https://isaactpetersen.github.io/Fantasy-Football-Analytics-Textbook/decision-making.html
- Fantasy Football Analytics, "Who Has the Best Fantasy Football Projections? 2017 Update": https://r-bloggers.com/?p=148850
- FantasyPros, "Expert consensus rankings accuracy": https://www.fantasypros.com/2011/01/expert-consensus-rankings-accuracy
- SumerSports, "Sticky football stats": https://sumersports.com/the-zone/sticky-football-stats-predictive-nfl-metrics/
- PFF, "Metrics that Matter: Yards per route run": https://pff.com/news/fantasy-football-metrics-that-matter-yards-per-route-run
- PFF, "Expected fantasy points: the most and least efficient touchdown scorers": https://www.pff.com/news/fantasy-football-expected-fantasy-points-the-most-and-least-efficient-touchdown-scorers
- Ben Gretch, "High-Value Touches help contextualize RB upside": https://bengretch.substack.com/p/high-value-touches-help-contextualize
- Adam Harstad, "13 Theses on Variance" (Oct 17, 2026): https://www.footballguys.com/article/2026-dynasty-in-theory-week06-13-theses-on-variance
- Adam Harstad, "Should the Best Team Win?" (Dec 28, 2024): https://www.footballguys.com/article/2024-dynasty-in-theory-should-best-team-win
- Adam Harstad, "Regression Alert: Week 18" (Jan 1, 2026): https://www.footballguys.com/article/2025-regression-alert-week-18
- 4for4, "Streaming Kickers": https://4for4.com/node/126108
- CBS Sports, Inside the Lines start/sit (props as predictors): https://www.cbssports.com/betting/news/fantasy-football-startsit-week-4-start-jones-over-baker-and-goff-vs-browns-bench-herbert-vs-giants
- Baseball Prospectus, "A behavioral look at lineup setting": https://baseballprospectus.com/fantasy/article/24577/fantasy-freestyle-a-behavioral-look-at-lineup-setting

---

## Implementation notes (registered Nov 28, 2026, before any X1–X4 run)

### X1: expected fantasy points (`src/xfp.py`)

- **Play models:** for each season S, fit on regular-season plays from all seasons before S (2013 on), gradient boosting:
  - **Targets:** P(catch), expected receiving yards, and P(receiving TD), from air yards, yard line, down, distance, and pass location.
  - **Carries:** expected rushing yards and P(rushing TD), from yard line, down, distance, and scramble flag.
  - **Pass attempts:** expected passing yards, P(TD), and P(interception), from the same pass features.
- **Expected points per play** in league scoring (`src/features.py:203`):
  - receiving: 0.5 (TE 1.0) × P(catch) + 0.1 × yards + 6 × P(TD)
  - rushing: 0.1 × yards + 6 × P(TD)
  - passing: 0.04 × yards + 4 × P(TD) − 2 × P(INT)
- **Player-game features:** expected points (`xfp`), and actual minus expected touchdowns (`tdoe`), summed per game. Lab features: season-to-date `us_xfp` and `us_tdoe`, last-3 `u3_xfp`.
- **Test:** idea `hgb_rbv_xfp` = `hgb_all_vegas_rbv` plus those three features, all positions, against `hgb_all_vegas_rbv`.
- **Secondary (descriptive):** rank correlation between `us_tdoe` and the next game's residual against the season average.

### X2: RB high-value touches

- **Definition:** targets plus carries inside the opponent's 10, per game. Lab features: the player's season-to-date and last-3 share of his team's high-value touches (`us_hvt_share`, `u3_hvt_share`).
- **Test:** idea `hgb_rbv_hvt` adds them for RBs only, against `hgb_all_vegas_rbv`, scored on RB rows.

### X3: a third source (changed before running)

- **Source:** FantasyPros weekly position consensus *ranks* (PPR pages), from the public `dynastyprocess/data` archive (`files/db_fpecr.parquet`, `ecr_type == "wp"`), scraped each Friday, 2023–2026. FantasyPros weekly *projections* history isn't public, so ranks replace projections.
- **Week:** a Friday scrape maps to the NFL week of the Sunday after it.
- **Ranks to points:** per position, isotonic regression of league points on log rank, fit on earlier seasons. For 2023, the first season, the fit uses 2023 weeks before the week scored.
- **Rows:** E1's rows (rostered players who played) that also have a consensus rank.
- **Rule:** the three-way average (ours, ESPN, consensus) passes if its MAE beats the two-way average in at least 3 of 4 seasons with the interval below zero. No replication (no ESPN data before 2023).

### X4: blocking

- **Matchups:** winners-bracket matchups, 2023–2025: 9 matchups, each two NFL weeks (Weeks 15–16, 17–18). Week 18 rosters are pulled from ESPN for this test.
- **Adds:** for each team, executed free-agent or waiver adds processed from the week before the matchup through its last week, where the added player started for that team in the matchup.
- **Marginal value:** his points in the weeks he started, minus the best benched player at the same position that week.
- **Rule:** a matchup "flips" if the winner's marginal value from such adds is larger than his winning margin. That's the case in which the loser blocking those adds would have changed the result. Blocking stays on the checklist only if at least 1 of the 9 matchups flips (1 in 10 rounds to 1). Otherwise, item 4 is dropped.
- **Caveat:** blocking requires the loser to have had priority and a roster spot; this test assumes both, so it overstates blocking's value.

---

## Added tests (registered Nov 28, 2026, before any pull or run)

### T1: do touchdowns follow opportunity?

- **Question:** does a player's *expected* touchdown rate (from X1's play models, which value each target and carry by field position, down, distance, and air yards) predict his next game's touchdowns better than his *actual* touchdown rate so far?
- **Rows:** lab rows for RB, WR, and TE with 3 or more games so far.
- **Predictors:**
  - **Actual:** season-to-date touchdowns per game.
  - **Expected:** season-to-date expected touchdowns per game.
  - **Blend:** a regression of next-game TDs on both, fit on earlier seasons.
- **Metric:** rank correlation with next-game touchdowns, per season and position.
- **Rule:** "touchdowns follow opportunity" holds if Expected's rank correlation is higher than Actual's in at least 3 of 4 test seasons (2023–2026) and in at least 7 of 9 replication seasons (2014–2022). Also reported: the Blend's weight on actual TDs. A weight near zero means past TDs add nothing beyond opportunity.
- **Practical test:** whether the TD-over-expected feature `us_tdoe` lowers MAE in X1 (already registered).

### S1/S2: every reachable projection source as an input

- **Sources:**
  - **ESPN:** weekly projections in league scoring, all players.
  - **RotoWire:** weekly projections (via Sleeper's public API), converted to league scoring by adding 0.5 per projected reception for TEs.
  - **FantasyPros:** weekly consensus ranks, converted to points as in X3.
  - **nflverse `ffopportunity`:** expected fantasy points, season to date.
  - **Our model:** `hgb_all_vegas_rbv`.
  - **NFL.com:** projections from the `faircourt/NFL-Data` archive, if it covers 2023–2026.
- **Seasons:** 2023 through 2026 Week 11. Pulled through a signed-in browser (ESPN) and public endpoints.
- **Rows:** QB, RB, WR, and TE player-weeks where the player played and at least ESPN and RotoWire have a projection.
- **S1 (average):** the equal-weight average of all available sources beats (a) the best single source and (b) the E1 two-way average (ours plus ESPN), each in at least 3 of 4 seasons with the player-bootstrap interval below zero.
- **S2 (stacked):** a per-position gradient-boosting model, walk-forward, taking every source's projection plus the lab's usage and Vegas features, beats the S1 average by the same rule. For 2023, the first season, it trains on 2023 weeks before the week predicted. That's the only setup possible, since no source data exists before 2023, and it's labeled as such.
- **Adoption:** S2 becomes the live projection if it passes. If only S1 passes, the live tools show the all-source average. If neither passes, ESPN keeps ordering lineups and the ESPN-plus-ours average stays as the point estimate.
- **Caveat:** ESPN's and RotoWire's past projections are whatever those sites stored. If they were updated after kickoff, they'd look better than they were in real time. This can't be checked from the data; the result will say so.

<!-- results:start -->

## Results (run Nov 28, 2026)

Generated by `scripts/edge_results.py` from `outputs/experiments/`. Negative MAE differences mean the new version is better.

| Test | Result | Rule met? |
|---|---|---|
| **X1** expected fantasy points, all positions | 2023–2026: +0.0024 (95% interval -0.0057 to +0.0104), better in 2 of 4 seasons, n = 16,170. 2014–2022: +0.0015 (95% interval -0.0025 to +0.0053), better in 4 of 9 seasons, n = 38,927. | No |
| **X2** RB high-value touches, RB rows | 2023–2026: +0.0105 (95% interval -0.0046 to +0.0254), better in 0 of 4 seasons, n = 4,214. 2014–2022: -0.0002 (95% interval -0.0057 to +0.0053), better in 4 of 9 seasons, n = 10,477. | No |
| **X3** FantasyPros consensus as a third source, rostered rows | Three-way minus two-way average: -0.0040 (interval -0.0198 to +0.0108), better in 2 of 4 seasons, n = 6,724. | No |
| **X4** blocking, winners-bracket matchups 2023–2025 | The winner's free-agent adds outscored his bench by more than the margin in 3 of 9. All of those came from K and D/ST adds; counting only QB, RB, WR, and TE adds, 0 of 9 flip. | Yes: keep item 4 |
| **T1** do touchdowns follow opportunity? RB, WR, TE rows with 3+ games | Expected-TD rate beat actual-TD rate as a predictor of next-game TDs in 4 of 4 test seasons and 9 of 9 replication seasons (n = 38,123). | Yes |
| **S1** all-source average, rostered rows | Against the best single source (ESPN): -0.0731 (interval -0.1003 to -0.0454). Against ours plus ESPN: -0.0105 (interval -0.0298 to +0.0073). n = 7,148. | No (beats ESPN, not ours plus ESPN) |
| **S2** stacked model on all sources, rostered rows | Against the S1 average: +0.1195 (interval +0.0710 to +0.1707), by season 2023 +0.211, 2024 +0.178, 2025 +0.073, 2026 -0.018. n = 6,698. | No |
| **G1a** does goal-line share explain the RB actual-TD weight? 2014–2022 RB rows | Actual-TD weight 0.253 without the goal-line share, 0.253 with it (goal-line weight 0.007), n = 8,289. | No |
| **G1b** goal-line share in the model, RB rows | 2023–2026: -0.0051 (95% interval -0.0194 to +0.0095), better in 2 of 4 seasons, n = 4,214. 2014–2022: -0.0003 (95% interval -0.0048 to +0.0042), better in 4 of 9 seasons, n = 10,477. | No |

Source MAE on the S rows (points per player-week): OURS 5.641, ESPN 5.539, RW 5.565, ECR 5.610.

### What the results mean

- **Touchdowns do follow opportunity (T1), but the model already knows it.** Expected touchdowns predicted the next game's touchdowns better than actual touchdowns in every season tested. Adding play-level expected points to the model (X1) didn't lower its error, likely because the usage features (target and carry shares) already carry that opportunity. In practice: don't chase last week's touchdowns, and trust the model's projection over a player's touchdown line.
- **Past touchdowns still count a little.** In the T1 regression (2014–2022), actual touchdowns kept some weight next to expected touchdowns: RB 0.25 against 0.40, TE 0.10 against 0.46, WR 0.14 against 0.45. The largest is for RBs; one possible reason, not tested here, is goal-line roles that per-play models miss.
- **More sources help over any one site, not over the current average.** Averaging ours, ESPN, RotoWire, and FantasyPros beats ESPN alone, but it's statistically the same as the ours-plus-ESPN average already in use. The stacked model loses, probably because it has only one to three seasons of source data to learn from; its deficit shrank each season, and it was slightly better in 2026. Rerun S2 after the 2027 season.
- **Goal-line role (G1) isn't the missing piece.** Expected touchdowns already price goal-line carries, so the goal-line share added nothing beside them, and it didn't improve the model. What makes past RB touchdowns count stays unexplained.
- **Blocking: keep item 4, narrowed to K and D/ST.** Under the registered rule, 3 flips keeps the item. Every flip came from kicker and defense pickups, so the item now says to claim the best K or D/ST when your opponent needs one, and not to burn priority on skill players for keep-away.

### Caveats

- **S1, S2, and X3 rows** are league-rostered player-weeks with an ESPN projection (from `e1_rows`), not every NFL player. Pulling ESPN projections for all free agents for four seasons wasn't practical through the browser.
- **RotoWire timestamps:** every stored Sleeper projection for 2023–2025 was last updated after that week's final kickoff, so it can't be confirmed these are the pregame numbers. RotoWire's error was close to ESPN's, not suspiciously low.
- **X4 measures what the winner's pickups were worth, not whether the loser could have claimed them first.** It's an upper bound on blocking value.
- **Not run:** a gate check on the 2014–2022 replication's `hgb_all_vegas_rbv` predictions (no saved copy existed before the rerun). The 2023–2026 gate passed: all 20,500 predictions unchanged.
- **Not reachable:** NFL.com projections (the `faircourt/NFL-Data` archive has no file paths that resolve), and any historical player prop lines.

<!-- results:end -->



---

## Added test (registered Nov 28, 2026, before any code or run)

### G1: do RB goal-line roles explain why past touchdowns still count?

T1 found that actual touchdowns keep weight for RBs (0.25) beside expected touchdowns (0.40). One possible reason is the goal-line role: who gets the carries inside the 5.

- **Feature:** an RB's share of his team's carries inside the opponent's 5-yard line, season to date (`us_gl_share`) and over the last 3 games (`u3_gl_share`). Built from nflverse play-by-play, regular season, no two-point tries (`src/xfp.py`, `gl_shares`).
- **G1a, explanation:** refit the T1 regression for RBs (2014–2022) with the season-to-date goal-line share added. The goal-line role explains the actual-TD weight if that weight falls by at least half (below 0.127). Otherwise it doesn't.
- **G1b, model:** idea `hgb_rbv_gl`, which is `hgb_all_vegas_rbv` plus the two goal-line features for RBs only, scored on RB rows against `hgb_all_vegas_rbv`. Same rule as X2: lower MAE in at least 3 of 4 seasons (2023–2026) with the player-bootstrap interval below zero, and lower MAE on 2014–2022 overall. If it passes, it becomes the default projection. If not, nothing changes.
- **Gate:** the `hgb_all_vegas_rbv` predictions for 2023–2026 must not change.
