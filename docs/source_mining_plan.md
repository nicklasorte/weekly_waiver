# Plan: mining more sources for an edge (Nov 28, 2026)

The [Moneyball doc](moneyball.md) says this league's edges come from managers' mistakes, not from out-predicting the consensus. So the best new sources are the ones that measure **what the other 11 managers will do**, or that **reach a decision before they do**. Player-level stats are lowest priority: every new player-level input tried so far failed to beat the current model ([edge research](edge_research.md), [improvements](improvements.md)).

## Ranking rule

Each candidate source is scored on three things: the decision it changes, whether it targets a league mispricing (rather than player prediction), and its cost. A source gets built only with a registered pass rule. It's dropped when that rule fails, with no second variant unless that's registered too.

## Candidates, in priority order

| # | Source | Inefficiency it targets | Data status (checked Nov 28) | First test (pass rule to register) |
|---|---|---|---|---|
| 1 | **This league's own manager behavior**: every lineup, claim, trade, and drop, 2023–2026 (ESPN, via the signed-in browser) | Opponents' habits: who starts injured or bye players, who never streams D/ST, who overpays in trades, who claims on Tuesday or waits | Already pulled for lineups, claims, and drafts; trade offers and rejections need the ESPN activity feed | Per-manager profile: "points left on bench," D/ST streaming rate, trade frequency. Rule: a profile that predicts a manager's next-season behavior (rank correlation of 0.3 or more, season to season) is kept |
| 2 | **Competing claims**: Sleeper trending adds (free, no key), ESPN ownership changes | Waiver races: knowing which free agents others will claim tells you when to spend priority and when to wait | Sleeper trending works now; history needs snapshots from now on | Snapshot trending adds every Tuesday. After 4 weeks, test whether a player's trending rank predicts whether an NCFOM team claims him. Rule: AUC of 0.65 or more |
| 3 | **Injury reports by day** (Wednesday, Thursday, Friday practice) from the weekly snapshots | Managers react to the final report; the trend earlier in the week is public sooner | Snapshots started Nov 28 (#5). nflverse keeps only the final report | After the season: does Wednesday-plus-Thursday practice predict playing as well as Friday's status? Rule: Brier within 0.02 of the Friday model, so Tuesday claims can act on it |
| 4 | **Wind forecasts** (Open-Meteo, free, no key) | Kicker choice; the wind test passed for kickers (#4) but couldn't run live | API reachable but rate-limited from this environment (HTTP 429); needs a retry or the built-in browser | Automate the kicker wind check. Rule: as registered for #4, now on forecast wind rather than game-time wind |
| 5 | **Player props** (The Odds API, free key) | The market's view of a player's week; analysts call props a better predictor than rankings | Code ready (#10); needs your key | After one season, same rule as S1 |
| 6 | **Line movement**: Vegas totals and spreads from Tuesday to Sunday, from the snapshots | Late news priced by the market before managers see it | Snapshots started Nov 28 | Does Tuesday-to-Saturday movement in a team's total predict its players' points beyond the Saturday line? Rule: 3 of 4 seasons, interval below zero |
| 7 | **Play context**: FTN charting (play action, motion) and depth charts | Player prediction (low priority, see above) | Both download; Next Gen Stats path needs confirming (404) | Only after #1–#3; same rule as X1 |
| 8 | **Beat-reporter news text** (team RSS feeds, coach quotes), mined for role changes | Role changes reported before snap counts move | Feeds would need checking; licensing varies by outlet | Hold: costly, and the role signals already tested (emerged starters) were noisy |

## What to build first

1. **Manager profiles (#1).** It's the most Moneyball source, it's already in the repo, and it feeds the trade search directly: offer each manager the trade his habits say he'll accept.
2. **Trending-add snapshots (#2).** One line in the weekly prompt starts the history now; the test can run after Week 17.
3. **Wind forecast (#4)**, once the API answers, since its rule already passed on game-time wind.

## Stop rules

- A source whose registered test fails is dropped from the weekly tools. Its code stays, labeled.
- A source with a licensing or terms question is held until that's answered, not worked around.
- No source enters the weekly prompt without a pass.

## Sources checked

- Sleeper trending adds: `https://api.sleeper.app/v1/players/nfl/trending/add` (HTTP 200, Nov 28)
- Open-Meteo forecast: `https://api.open-meteo.com/v1/forecast` (HTTP 429 from this environment, Nov 28)
- nflverse FTN charting and depth charts releases (HTTP 200, Nov 28)
- The Odds API player props: [the-odds-api.com](https://the-odds-api.com/sports/nfl-odds.html)

## Registered rule for #1, manager profiles (Nov 28, 2026, before any profile code)

- **Unit:** a team-season, kept only where the same manager ran the team in both seasons of a pair. Teams 9 and 10 changed managers in 2025, so their 2024→2025 pairs are dropped.
- **Metrics** (from `roster_points_espn_proj.csv` lineups, Weeks 1–17, 2026 through Week 11; claims from `transactions.csv`):
  - `bench_loss`: hindsight-best lineup points minus actual starters' points, per week.
  - `espn_gap`: actual starters' points minus the ESPN-ordered lineup's points, per week.
  - `zero_starts`: started players who scored 0 or less, per week.
  - `dst_change`: share of weeks the started D/ST differs from the week before.
  - `adds`: executed waiver and free-agent adds per week (2023–2025 only; 2026 transactions stop at Week 4).
- **Season pairs available:** 2023→2024 (12 teams), 2024→2025 (10), and 2025→2026 (12) for lineup metrics; the first two pairs only for `adds`.
- **Rule:** a metric counts as a stable manager trait if its mean Spearman correlation across the available pairs is 0.3 or more, with every pair having 10 or more teams. Stable traits go into the profile and the trade notes; unstable ones are reported and not used.
- **Privacy:** profiles use team IDs and in-game behavior only, nothing about the managers as people.

<!-- profiles:start -->

## Results for #1, manager profiles (run Nov 28, 2026)

Generated by `scripts/profile_results.py`.

| Metric | Season-pair Spearman (teams) | Mean | Stable trait? |
|---|---|---|---|
| `bench_loss` | 2023-2024 +0.06 (12); 2024-2025 -0.56 (10); 2025-2026 -0.20 (12) | -0.24 | No |
| `espn_gap` | 2023-2024 +0.32 (12); 2024-2025 -0.06 (10); 2025-2026 +0.22 (12) | +0.16 | No |
| `zero_starts` | 2023-2024 +0.66 (12); 2024-2025 -0.09 (10); 2025-2026 -0.17 (12) | +0.14 | No |
| `dst_change` | 2023-2024 +0.32 (12); 2024-2025 +0.84 (10); 2025-2026 +0.14 (12) | +0.43 | Yes |
| `adds` | 2023-2024 +0.46 (12); 2024-2025 +0.77 (10) | +0.62 | Yes |

Current profiles (team ID and team name only):

| Team | dst_change | adds_2025 |
|---|---|---|
| 1 Chancellor's Chumps | 1.00 | 1.65 |
| 2 Fearsome Creatures | 0.20 | 1.12 |
| 3 Anton's Haircut | 0.30 | 2.12 |
| 4 nondescript humans | 0.80 | 2.59 |
| 5 Grim Keeper | 0.50 | 2.35 |
| 6 Mahomes Cookin | 0.30 | 1.24 |
| 7 Always Call Tails | 0.40 | 0.82 |
| 8 Rather be skiing | 0.50 | 0.00 |
| 9 Pro Bowlers | 0.50 | 0.94 |
| 10 Unpaid Interns | 0.10 | 1.24 |
| 11 Hounds of Higgins | 0.40 | 1.59 |
| 12 The Zorpwave Initiative | 0.50 | 1.18 |

Reading these (hedged; the rule tested stability only, not what the habits cost):
- Lineup mistakes (`bench_loss`, `espn_gap`, `zero_starts`) didn't repeat from season to season here, so they look like luck, not trait. Don't target a manager for bad lineups.
- D/ST streaming and waiver activity did repeat. High-`dst_change` teams are the rivals for the best D/ST on the wire; high-adds teams are the rivals for any hot free agent.

<!-- profiles:end -->

