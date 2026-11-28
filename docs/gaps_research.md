# Gaps: what published research and top analysts use that this system doesn't

Researched Nov 28, 2026, from public sources (listed at the bottom). Each gap is checked against the [system map](system_map.md) and the [plans and reviews](plans_and_reviews.md). "Missed" means the repo has no test of it; "partial" means it's partly covered.

## Summary

| Gap | Status here | Why it matters | Free data? |
|---|---|---|---|
| Per-route usage (routes run, targets per route, yards per route) | **Missed, wrongly marked "not testable"** | Analysts treat routes as the real measure of receiving opportunity, and yards per route as one of the few stats that predicts better than past points | Yes: nflverse participation lists every offensive player on the field for each play |
| Team-level injury-tag tendencies | Missed | Questionable players play about 71% of the time overall, but teams differ widely | Yes: nflverse injuries plus snaps |
| Player prop lines | Partial (marked untestable) | CBS's model team calls props often the far better predictor of fantasy points; historical props are sparse | No free history; can be snapshotted going forward |
| Weather (wind) | Missed | High wind hurts passing and kicking more than cold or rain | Yes: `wind` and `temp` columns in nflverse schedules |
| Head-to-head win probability | Missed | Tools such as Footballguys' Matchup Dominator choose lineups by win probability, not projected points | Yes, once ranges are calibrated |
| Keeper pick-value curves | Partial | FantasyPros and PFF value each pick on a smooth curve from consensus ranks; ours comes from 2–3 replay picks per round | Yes: all 12 teams' picks |
| Keeper inflation | Missed | In keeper drafts, kept players make the remaining picks worth less than in a redraft | Yes: league drafts |
| Trade optimization | Missed (trade scans are judgment) | Published work uses search algorithms with a playoff bias to find trades | Yes |
| Charting data (play action, motion) | Missed | Context for routes and target quality | Yes: nflverse FTN charting, 2022 on |

## Details

### Per-route usage: the biggest miss

Earlier docs said per-route stats "need route data that isn't in free nflverse." That was wrong.

- **What exists:** nflverse participation data lists every offensive player on the field for each play, by gsis ID. It also gives formation and personnel. Its 2024 and 2025 files download from the nflverse releases (checked Nov 28).
- **Why it matters:** Ben Gretch calls routes run the real measure of receiving opportunity, and targets per route the bridge between opportunity and efficiency. The Fantasy Footballers report that yards per route needs about 11 games or 180 routes to stabilize for WRs.
- **What to build:** on dropbacks, count a WR, TE, or RB who's on the field as running a route. That's an approximation, since some block. Then compute route share, targets per route, and yards per route, season to date and over the last 3 games.

### Injury tags and team tendencies

- **League-wide rates:** Footballguys finds about 71% of Questionable players and about 7% of Doubtful players play. That matches this repo's own data after the red-team fix (Questionable 62%, Doubtful 0.6% for fantasy-relevant players).
- **Team tendencies:** Footballguys also finds team tendencies differ. Tampa Bay and Chicago use Questionable more loosely, while a Questionable tag in Philadelphia means a lower chance to play. Our classifier has no team term.
- **Practice timing:** Footballguys notes that players in the concussion protocol who logged a full final practice played nearly 90% of the time. Final-practice participation is already a feature here; injury type isn't.

### Player props

- **The case for:** CBS's Inside the Lines team says player prop lines are often a far better predictor of fantasy points than consensus rankings.
- **The limits:** FantasyPros notes historical props are sparse, not every player has a line, and props don't cover every part of fantasy scoring. Establish the Run warns that season-long props isolate one stat, while fantasy value combines several.
- **What to do:** snapshot weekly props going forward, the way RotoWire is now snapshotted, and test after a season.

### Weather

- **4for4:** rain and wind games fell short of Vegas totals more often, and snow shifted targets toward TEs and RBs.
- **PFF and AccuWeather:** high wind hurts passing more than cold or heavy rain. AccuWeather puts the concern at gusts of about 20–25 mph.
- **Here:** the lab uses Vegas totals, which already price some weather. The schedule file has `wind` and `temp`, but no test has used them.

### Head-to-head win probability

Footballguys' Matchup Dominator and Mike Clay's weekly playbook frame lineup choices as changes in win probability. This repo has two-week ranges but no tool that picks the lineup with the highest chance to beat a specific opponent. That matters most for a favorite in a two-week playoff matchup. The red-team review found the 80% ranges too narrow for starters, so they need fixing first.

### Keeper values

- **Pick-value curve:** FantasyPros values a keeper as the pick value at his consensus rank minus the pick value of the round he costs. It interpolates within rounds, so 1.01 and 1.12 aren't worth the same. PFF uses a value-over-replacement curve the same way, and notes that pick value drops steeply early and flattens later.
- **Inflation:** Sky Kalkman explains that keepers kept below their value make everyone else's picks worth less. The NCFOM league keeps 21–31 players a year.
- **Here:** our slot values come from 2–3 replay picks per round, and don't adjust for inflation.

### Trades and charting

- **Trades:** a 2025 paper describes a genetic algorithm that searches for trades and weights playoff weeks. Our weekly trade scan is judgment.
- **Charting:** nflverse FTN charting adds play action, motion, and other play context from 2022 on.

## Sources

- [nflreadr `load_participation` reference](https://search.r-project.org/CRAN/refmans/nflreadr/html/load_participation.html) and [participation data dictionary](https://archive.linux.duke.edu/cran/web/packages/nflreadr/vignettes/dictionary_participation.html)
- [Ben Gretch, Stealing Signals](https://bengretch.substack.com/i/187529180/miami-dolphins)
- [Fantasy Footballers, Just the Stats: 10 Usage Trends to Know for 2026](https://www.thefantasyfootballers.com/analysis/just-the-stats-10-usage-trends-to-know-for-2026/)
- [Footballguys, Chance to Play: Questionable vs. Doubtful (2025)](https://www.footballguys.com/article/2025-chance-to-play-questionable-vs-doubtful) and [2024 Injury Index](https://www.footballguys.com/article/2024-injury-index-chance-to-play-questionable-vs-doubtful)
- [Footballguys, Gameday Injury Expectations: Week 5](https://www.footballguys.com/article/2026-gameday-injury-expectations-week05)
- [CBS Sports, Inside the Lines start/sit, Week 4](https://www.cbssports.com/betting/news/fantasy-football-startsit-week-4-start-jones-over-baker-and-goff-vs-browns-bench-herbert-vs-giants)
- [FantasyPros, How to Use Vegas Odds for Fantasy Football](https://www.fantasypros.com/2023/08/how-to-use-vegas-odds-for-fantasy-football-2023/amp/)
- [Establish the Run, Why season-long player props can mislead drafters](https://establishtherun.com/why-nfl-season-long-player-props-can-mislead-fantasy-football-drafters/)
- [4for4, Weather Effects and Fantasy Football, Part 1](https://4for4.com/2018/preseason/weather-effects-and-fantasy-football-part-1) and [Part 3](https://www.4for4.com/node/123333)
- [PFF, The weather impact for every Week 16 matchup](https://www.pff.com/news/fantasy-football-the-weather-impact-for-every-week-16-matchup)
- [AccuWeather, Football and Weather Impacts](https://www.accuweather.com/en/weather-news/football-and-weather-impacts-not-a-fantasy-2/213549)
- [Footballguys, Matchup Dominator](https://www.footballguys.com/article/league-dominator-guide-matchup-dominator)
- [FantasyPros, Keepers Guide (2026)](https://www.fantasypros.com/2026/07/fantasy-football-keepers-guide-values-for-2026-drafts-july/amp/)
- [PFF, Fantasy football keeper value: A primer](https://www.pff.com/news/fantasy-football-keeper-value-a-2018-primer)
- [Sky Kalkman, Inflation in draft keeper leagues](https://skykalkman.substack.com/p/inflation-in-draft-keeper-leagues)
- [A Genetic Algorithm for Optimizing Fantasy Football Trades with Playoff Biasing (arXiv 2511.17535)](https://arxiv.org/html/2511.17535v1)
