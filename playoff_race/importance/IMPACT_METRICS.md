# Ten ways to measure which games mattered

`important_games.py` ranks games one way: FiveThirtyEight's net change in playoff odds. This doc lays out nine other ways to define "important," computes all ten on every 2026 game, and compares the rankings. The ten measures crown five different games, because each answers a different question.

- **Code:** `impact_metrics.py`. It and `important_games.py` both call `simulate_week` in `sim_core.py`, so the two can't drift apart; `tests/test_importance.py` checks that M1 here matches the base model game by game.
- **Data:** `impact_metrics_2026.csv` (one row per game, all ten measures), `impact_metrics_summary.csv` (top game per measure and agreement with M1), `impact_seed_range_2026.csv` (M1 across 8 random seeds and two shrinkage weights, from `stability.py`).
- **Run:** 60,000 simulated seasons per week, seed 13; ESPN pull Mon Dec 7, 2026, 6:24 AM ET.
- **Scope:** 77 games. Unpaid Interns vs Grim Keeper (Week 13) is left out because it isn't decided until Monday night. All Week 13 results are provisional: Monday-night starters count at their ESPN projections.
- **Units:** "odds points" means percentage points of playoff odds, summed over teams. Game scores are fantasy points.

## The ten measures

All odds come from the same simulation: team strength is points per game so far, shrunk toward the league mean (weight K = 6 games); weekly SD 22.3; seeding by wins, then points for; top 4 make the playoffs. M5 also simulates two-week semifinals (1 v 4, 2 v 3) and a two-week final.

| # | Measure | Question it answers | How it's computed | Who uses something like it |
|---|---|---|---|---|
| M1 | Net odds change | Which result moved the race most? | Sum over all 12 teams of the absolute change in playoff odds, before the week vs. with this game's actual score fixed in | FiveThirtyEight, "The 10 games that shaped the NFL playoff picture the most" |
| M2 | Leverage | What was at stake at kickoff, whichever way it went? | Sum over teams of the odds gap between the two possible winners | Brian Burke's playoff probability leverage (ESPN); inpredictable's weekly leverage tables |
| M3 | Expected impact | How much was this game *expected* to move the race? | Leverage × 2p(1 − p), where p is the pregame win probability. Lopsided games score low even with big stakes | Close cousin of FiveThirtyEight's game-quality-plus-stakes rankings |
| M4 | Uncertainty resolved | How much did this game settle the race? | Drop in total uncertainty (binary entropy, in bits) across all teams' playoff odds. Negative = the game made the race *less* settled | Information theory; tournament "decisiveness" studies |
| M5 | Title-odds change | Did it change who wins the whole thing? | Same as M1, but for championship odds, through a simulated bracket | FiveThirtyEight and ESPN FPI title-odds swings |
| M6 | Biggest one-team swing | Which single team's season turned here? | Largest absolute change in any one team's playoff odds | Team-page "biggest game" callouts; fig31 heat map |
| M7 | Points impact | Did the points scored matter, beyond the win? | Odds with the actual score vs. odds with the same result and expected scores. Each team gets its own expected score; in an upset the two expectations would reverse the result, so they're swapped. Captures the points-for tiebreak | Specific to leagues that break ties on total points |
| M8 | Closest call that decided a seat | Which seat came down to a few points? | Flip one result (points unchanged) in the final standings; if the four playoff teams change, that game's margin is how close it came. Computed for both Monday-night results | "Margin of fate" stories; hindsight counterfactuals |
| M9 | Progress toward the final field | Which games pointed to how it actually ended? | Change in log2 of the simulated chance that the final four are exactly the real final four (if the Interns win) | Forecast scoring (log-likelihood gain) |
| M10 | Seeding change | Which games reshuffled the playoff seeds? | Sum over teams of the absolute change in expected seed, counting seeds 1–4 and treating every non-playoff finish as 5 | Seeding-race coverage |

## Results

All Week 13 games are provisional until Monday night.

| Measure | Top game | Value | Rank agreement with M1 (Spearman) | Top-10 overlap with M1 |
|---|---|---|---|---|
| M1 Net odds change | Three-way tie: Wk 13 Fearsome beat Hounds 123–96 (64.7), Wk 13 Mahomes beat Zorpwave 131–107 (63.2), Wk 10 Mahomes beat Interns 228–92 (63.0) | 63–65 odds pts | 1.00 | 10 of 10 |
| M2 Leverage | Wk 13: Mahomes beat Zorpwave | 143.1 odds pts | 0.86 | 8 |
| M3 Expected impact | Wk 13: Mahomes beat Zorpwave | 70.6 odds pts | 0.86 | 8 |
| M4 Uncertainty resolved | Wk 13: Mahomes beat Zorpwave | 0.94 bits | 0.11 | 4 |
| M5 Title-odds change | Wk 13: Mahomes beat Zorpwave | 16.0 odds pts | 0.94 | 7 |
| M6 Biggest one-team swing | Wk 13: Fearsome beat Hounds | 32.3 odds pts (Hounds) | 1.00 | 9 |
| M7 Points impact | Wk 10: Mahomes beat Interns 228–92 | 41.7 odds pts | 0.55 | 4 |
| M8 Closest call, if the Interns win | Wk 11: Interns beat Pro Bowlers 97–90 | 6.46-point margin | — | 24 games would change the field if flipped |
| M8 Closest call, if Grim Keeper wins | Wk 4: Hounds beat Tails 138–136 | 1.24-point margin | — | 29 games would change the field if flipped |
| M9 Progress toward final field | Wk 12: Zorpwave beat Hounds 208–83 | +1.38 bits | 0.28 | 6 |
| M10 Seeding change (seeds 1–4) | Wk 13: Fearsome beat Hounds | 1.57 seed places | 0.89 | 6 |

Sources: `impact_metrics_summary.csv`; the M1 tie from `impact_seed_range_2026.csv`.

## What the comparison shows

1. **The #1 game under M1 is a three-way tie.** Across 8 random seeds, Fearsome over Hounds ranges 63.3–64.9, Mahomes over Zorpwave 63.2–63.6, and Mahomes' Week 10 game 61.6–63.4; the ranges overlap. Fearsome over Hounds comes first in 7 of 8 seeds and Mahomes' Week 10 game in 1. The shrinkage weight matters too: with K = 12, Mahomes over Zorpwave comes first (65.8 vs 62.2). Name all three as co-#1. From #4 down, no other game's range reaches the top three.
2. **Three games top eight of the ten measures.** Mahomes over Zorpwave tops four (M2–M5), Fearsome over Hounds three (M1 with the tie, M6, M10), and Mahomes' Week 10 game one (M7). M9 picks Zorpwave over Hounds, and M8 a different game for each Monday result.
3. **M6 adds nothing over M1 here.** Playoff odds always sum to four seats, so any gain is matched by losses elsewhere and M1 is always at least twice M6 before rounding. In the rounded CSV, 12 games fall just under 2. The rank correlation is 1.00. Keep M6 for team pages, not for ranking.
4. **M2, M3, M5, and M10 mostly agree with M1** (Spearman 0.86–0.94). They differ on lopsided games: a heavy favorite's win can have high stakes but little surprise.
5. **M4, M7, and M9 measure something else** (Spearman 0.11–0.55). They're worth showing as separate awards, not as replacements.
6. **The points-for tiebreak is a real story.** M7 says Mahomes' 228 in Week 10 mattered 41.7 odds points beyond the win itself. Zorpwave's 208 in Week 12 is second at 37.4.
7. **Many games could have flipped the field, and the closest call depends on Monday night.** If the Interns win, 24 of 77 games would change the four playoff teams if their result flipped, and the closest was 6.46 points (Interns over Pro Bowlers, Week 11). If Grim Keeper wins, it's 29 games, and the closest was 1.24 points (Hounds over Tails, Week 4).

## Ways to show them

- **Awards card:** one tile per measure ("Most decisive," "Biggest stakes," "Points mattered most," "Closest call"), each naming its game.
- **Rank-agreement heat map:** games as rows, measures as columns, cells shaded by rank.
- **Stakes vs. surprise scatter:** M2 on one axis, pregame win probability on the other, dot size M1.
- **Points-impact bars:** M7 for the top 10, split from the W/L effect, to explain the tiebreak.
- **"Margin of fate" strip:** the field-changing games sorted by margin, labeled "X points from a different playoff field."

## Not computed

- **In-game volatility (excitement index):** how much each matchup's live win probability swung during the game, like inpredictable's excitement index. It needs per-play data for every week; `mPlays` was only pulled live for Week 13.
- **Shapley attribution of the final field:** credit each team's final in/out to individual games, averaging over game orderings. Costly and sensitive to the strength model.
- **Manager-decision impact:** how much a lineup or waiver choice changed the result. A different question (decisions, not games).

## Limits

- **Strength doesn't update.** Fixing a game's score changes points for, but not the team's strength in the rest of the simulated season. Blowouts therefore score high on M1 largely through the points-for tiebreak (Mahomes Week 10: M1 63.0, M7 41.7). A model that updates strength would weight these games differently.
- **One strength model.** Close ranks (within about 3 odds points) can swap under a different model or K.
- **M4** can be negative: 22 of 77 games made the race less settled at seed 13 (21 at seed 99).
- **M9** rests on few simulated seasons early on: in Week 1 the exact final four turn up in about 0.2% of runs (about 128 of 60,000). The 1/n floor in the code never activates.
- **M5** assumes no playoff home-field effect and uses each team's regular-season strength.
- **Week 13** is provisional, and two games are still open: Interns vs Grim Keeper, and Pro Bowlers vs Anton's Haircut (no playoff effect). Rerun after Monday night.
- **The 81%** for the Interns is ESPN's win probability at the 6:24 AM pull, saved in `espn_winprob_2026-12-07T1124Z.json`. The last live13 snapshot (Sunday 8:23 PM) showed 65%.

## Sources

- FiveThirtyEight, "The 10 Games That Shaped The NFL Playoff Picture The Most" (net change in playoff odds).
- inpredictable, "NFL Playoff Implications Week 9" (leverage: uncertainty × swing).
- Pro Football Rumors weekly polls citing Brian Burke's playoff probability leverage (ESPN).
