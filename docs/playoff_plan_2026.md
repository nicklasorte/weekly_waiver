# NCFOM 2026 playoff plan: Always Call Tails

Written Fri Nov 27, 2026, after the Thursday Week 12 games. Every number below traces to a file in this repo; the source is named next to it.

## Answer

- **You're the #1 seed and have about a 38% chance of winning the title.** Simulation: 400,000 runs conditioned on live Week 12 scores (`playoff_race/upd12.py`).
- **No free agent improves your starting lineup in Weeks 14–17.** The new playoff scorer finds zero lineup gain for all 86 healthy free agents it scored (the top 25 at each position by projection), including every QB, even with Purdy out, because Cousins and your bench already cover each slot (`outputs/playoffs/2026/wk11.csv`).
- **So the waiver slot's job is insurance and D/ST, not upgrades.** Your biggest single exposures are Walker (29 weighted lineup points over the playoffs), Chase (19), and Golden (13). The free-agent pool recovers almost none of that (`outputs/playoffs/2026/wk11_insurance.csv`).
- **#1 seeds have not won this league.** In 2023 the #1 seed lost in the semifinal. In 2024 and 2025 it won the semifinal and lost the final (`data/history/league/matchups.csv`).

## What decides playoff matchups here

From the nine winners-bracket matchups of 2023–2025 (`matchups.csv`, `teams.csv`):

- **Every matchup was decided by at least 29.7 points over two weeks.** None was close. A one- or two-point waiver edge would not have flipped any of them.
- **Winners averaged 147.5 points a week; losers 118.4.** Your 2026 average is 132.6 (`teams.csv`).
- **Champions got hot.** Each champion scored 10 to 46 points a week above its own regular-season average in the playoffs: Cheeseburger Demise (2023), Anton's Haircut (2024), and nondescript humans (2025).

The takeaway: playoff matchups turn on stars scoring big and on not starting a zero. Small upgrades at the bottom of the lineup barely matter.

## Your semifinal opponent (seed 4)

Seed 4 is still open. Chance each team finishes 4th (`playoff_race/upd12.py`): Hounds 22%, Interns 19%, Mahomes 19%, nondescript 12%, Fearsome 11%, Zorpwave 11%, Chumps 6%.

## Calendar

| When | Do this |
| --- | --- |
| Week 13, by Wed Dec 2 | Rerun `src.playoffs` with the insurance board. Week 14 byes are ARI and DAL; you roster neither (`data/raw/games.csv`). |
| Tue Dec 8 (claims) | Spend waiver priority only on a D/ST or insurance add that the board scores above zero. Don't spend it on a skill player for depth alone. |
| Wed Dec 9 | Add the best Week 14 D/ST from free agency if both of yours have poor matchups. The Nov 24 semifinal simulation found a good Week 14 D/ST was worth about +2.5 points of semifinal win chance, more than any other bench move tested (project doc `ncfom-2026-semifinal-simulation-wk14-15.md`). Recheck it against the Week 14 betting lines. |
| Weeks 14–15 (Dec 10–21) | Semifinal. Set the lineup Saturday night after injury news. Start your highest projections; don't bench a star for a matchup. |
| Weeks 16–17 (Dec 24–Jan 4) | Final, if you advance. Same rule. Week 17 has no byes, but watch for NFL teams resting starters if they've clinched. |

## Injury contingencies (from the insurance board)

| If this starter misses the playoffs | Weighted points lost | Best free-agent fix |
| --- | ---: | --- |
| Kenneth Walker III | 29.4 | None; Emmett Johnson and Kamara cover what can be covered |
| Ja'Marr Chase | 19.0 | None; next WR up from the bench |
| Matthew Golden | 13.5 | None |
| Brock Purdy | 12.2 | None; Cousins starts |
| Nico Collins | 9.6 | None |
| Tony Pollard | 8.7 | None |
| T.J. Hockenson | 7.0 | Dalton Schultz recovers 0.4 |
| Breece Hall | 1.7 | None |

Final-round weeks count 0.75, which is the semifinal win chance from the Nov 24 simulation. Projections are each player's points per game this season, pulled toward the free-agent average for his position by 3 games of weight.

## How far to trust the scorer

The projection method was picked by a 2022–2025 backtest (`outputs/backtests/playoff_window/summary.csv`). At each of decision Weeks 10–13, the top 3 free agents at each position were picked by each method and scored on actual Weeks 14–17 points.

| Method | Points per pick per week | Against "sort by last week" (95% interval) |
| --- | ---: | --- |
| Season points per game, pulled toward the position average | 6.89 | +0.80 (−0.09 to +1.77) |
| Last 4 games' points per game | 6.78 | +0.69 (−0.12 to +1.60) |
| Season points per game | 6.61 | +0.52 (−0.38 to +1.64) |
| Last week's points (baseline) | 6.09 | — |

It beat the baseline in 10 of 16 season-position cells and 3 of 4 seasons, but the interval crosses zero, so treat it as a lean. Multiplying by games in the playoff window added nothing in 2022–2025, because byes rarely land in Weeks 14–17. It matters in 2026 only for ARI and DAL in Week 14. The method was chosen from 8 candidates on the same data, so its edge is probably a little smaller than measured.

## What the scorer leaves out

- **K and D/ST.** The D/ST decision is the one bench move with measured value. Make it with the semifinal simulation and the betting lines.
- **Injury odds.** Walker's 17 points per game assumes he plays. If his groin injury lingers, the Walker row above is the case to plan for.
- **Opponents' rosters.** Blocking an opponent's pickup isn't modeled.
