# Ten ways to measure which games mattered

`important_games.py` ranks games one way: FiveThirtyEight's net change in playoff odds. This doc lays out nine other ways to define "important," computes all ten on every 2026 game, and compares the rankings. Each measure answers a different question, so each crowns a different game.

- **Code:** `impact_metrics.py` (shares the simulation in `important_games.py`).
- **Data:** `impact_metrics_2026.csv` (one row per game, all ten measures), `impact_metrics_summary.csv` (top game per measure and agreement with M1).
- **Run:** 60,000 simulated seasons per week, seed 13; ESPN pull Mon Dec 7, 2026, 6:24 AM ET.
- **Scope:** 77 games. Unpaid Interns vs Grim Keeper (Week 13) is left out because it isn't decided until Monday night. Week 13 scores count the Monday-night starters at their ESPN projections.

## The ten measures

All odds come from the same simulation: team strength is points per game so far, shrunk toward the league mean; weekly SD 22.3; seeding by wins, then points for; top 4 make the playoffs. The playoff measures (M5) also simulate two-week semifinals (1 v 4, 2 v 3) and a two-week final.

| # | Measure | Question it answers | How it's computed | Who uses something like it |
|---|---|---|---|---|
| M1 | Net odds change | Which result moved the race most? | Sum over all 12 teams of the absolute change in playoff odds, before the week vs. with this game's actual score fixed in | FiveThirtyEight, "The 10 games that shaped the NFL playoff picture the most" |
| M2 | Leverage | What was at stake at kickoff, whichever way it went? | Sum over teams of the odds gap between the two possible winners | Brian Burke's playoff probability leverage (ESPN); inpredictable's weekly leverage tables |
| M3 | Expected impact | How much was this game *expected* to move the race? | Leverage × 2p(1 − p), where p is the pregame win probability. Lopsided games score low even with big stakes | Close cousin of FiveThirtyEight's game-quality-plus-stakes rankings |
| M4 | Uncertainty resolved | How much did this game settle the race? | Drop in total uncertainty (binary entropy, in bits) across all teams' playoff odds. Negative = the game made the race *less* settled | Information theory; used in tournament "decisiveness" studies |
| M5 | Title-odds change | Did it change who wins the whole thing? | Same as M1, but for championship odds, through a simulated bracket | FiveThirtyEight and ESPN FPI title-odds swings |
| M6 | Biggest one-team swing | Which single team's season turned here? | Largest absolute change in any one team's playoff odds | Team-page "biggest game" callouts; fig31 heat map |
| M7 | Points impact | Did the points scored matter, beyond the win? | Odds with the actual score vs. odds with the same result but both teams at their expected score. Captures the points-for tiebreak | Specific to leagues that break ties on total points |
| M8 | Closest call that decided a seat | Which seat came down to a few points? | Flip one result (points unchanged) in the final standings; if the four playoff teams change, the margin of that game is how close it came | "Margin of fate" stories; hindsight counterfactuals |
| M9 | Progress toward the final field | Which games pointed to how it actually ended? | Change in log2 of the simulated chance that the final four are exactly the real final four | Forecast scoring (log-likelihood gain) |
| M10 | Seeding change | Which games reshuffled the seeds, not just the field? | Sum over teams of the absolute change in expected seed (1 to 12). Seeds set semifinal matchups | Seeding-race coverage (byes, home field) |

## Results

| Measure | Top game | Value | Rank agreement with M1 (Spearman) | Top-10 overlap with M1 |
|---|---|---|---|---|
| M1 Net odds change | Wk 13: Fearsome beat Hounds 123–96 | 64.7 pts | 1.00 | 10 of 10 |
| M2 Leverage | Wk 13: Mahomes beat Zorpwave 131–107 | 143.1 pts | 0.86 | 8 |
| M3 Expected impact | Wk 13: Mahomes beat Zorpwave | 70.6 pts | 0.86 | 8 |
| M4 Uncertainty resolved | Wk 13: Mahomes beat Zorpwave | 0.94 bits | 0.11 | 4 |
| M5 Title-odds change | Wk 13: Mahomes beat Zorpwave | 15.9 pts | 0.94 | 6 |
| M6 Biggest one-team swing | Wk 13: Fearsome beat Hounds | 32.3 pts (Hounds) | 1.00 | 9 |
| M7 Points impact | Wk 10: Mahomes beat Interns 228–92 | 41.7 pts | 0.55 | 4 |
| M8 Closest call | Wk 11: Interns beat Pro Bowlers 97–90 | 6.46-point margin | — | 24 games would change the field if flipped |
| M9 Progress toward final field | Wk 12: Zorpwave beat Hounds 208–83 | +1.38 bits | 0.28 | 6 |
| M10 Seeding change | Wk 10: Mahomes beat Interns 228–92 | 3.85 seed places | 0.42 | 5 |

Source: `impact_metrics_summary.csv`. M8 uses the final standings if the Interns win Monday night (ESPN's 81% favorite); M9 uses the same final field.

## What the comparison shows

1. **Three games keep coming up.** Mahomes over Zorpwave (Week 13) tops four measures (M2–M5). Mahomes' 228-point Week 10 tops two (M7, M10). Fearsome over Hounds (Week 13) tops M1 and M6.
2. **M6 adds nothing over M1 here.** Playoff odds always sum to four seats, so any gain is matched by losses elsewhere and M1 is always at least twice M6 (two games fall just under 2 only from rounding). Across the 77 games the median ratio is 2.0 and the rank correlation is 1.00. Keep M6 for team pages, not for ranking.
3. **M2, M3, and M5 mostly agree with M1** (Spearman 0.86–0.94). They differ on lopsided games: a heavy favorite's win can have high stakes but little surprise.
4. **M4, M7, M9, and M10 measure something else** (Spearman 0.11–0.55). They're worth showing as separate awards, not as replacements.
5. **The points-for tiebreak is a real story.** M7 says Mahomes' 228 in Week 10 mattered 41.7 points of odds beyond the win itself. Zorpwave's 208 in Week 12 is second at 37.4.
6. **Many games could have flipped the field.** In hindsight, 24 of 77 games would change the four playoff teams if their result flipped, and the closest was decided by 6.46 points (Interns over Pro Bowlers, Week 11).

## Ways to show them

- **Awards card:** one tile per measure ("Most decisive," "Biggest stakes," "Points mattered most," "Closest call"), each naming its game. Easy to send the group.
- **Rank-agreement heat map:** games as rows, measures as columns, cells shaded by rank. Shows which games are important by every definition.
- **Stakes vs. surprise scatter:** M2 on one axis, pregame win probability on the other, dot size M1. Upsets with high stakes land in one corner.
- **Points-impact bars:** M7 for the top 10, split from the W/L effect, to explain the tiebreak.
- **"Margin of fate" strip:** the 24 field-changing games sorted by margin, labeled "X points from a different playoff field."

## Not computed

- **In-game volatility (excitement index):** how much each matchup's live win probability swung during the game, like inpredictable's excitement index. It needs per-play data for every week; `mPlays` was only pulled live for Week 13.
- **Shapley attribution of the final field:** credit each team's final in/out to individual games, averaging over game orderings. Costly (exponential in games) and sensitive to the strength model.
- **Manager-decision impact:** how much a lineup or waiver choice changed the result (bench points left). Needs weekly rosters and is a different question (decisions, not games).

## Limits

- All measures share one strength model; a different model would shuffle close ranks. A second seed (99) gave the same M1 top 10 (`README.md`).
- M4 can be negative (22 of 77 games made the race less settled), so its ranking favors late games that end races.
- M9 floors probabilities at 1/n (one simulated season) so Week 1 states don't divide by zero.
- M5 assumes no playoff home-field effect and uses each team's regular-season strength.
- Week 13 is provisional until Monday night; rerun both scripts after it's final.

## Sources

- FiveThirtyEight, "The 10 Games That Shaped The NFL Playoff Picture The Most" (net change in playoff odds).
- inpredictable, "NFL Playoff Implications Week 9" (leverage: uncertainty × swing).
- Pro Football Rumors weekly polls citing Brian Burke's playoff probability leverage (ESPN).
