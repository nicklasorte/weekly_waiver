# Moneyball for NCFOM: where this league misprices value

The goal isn't to predict players better than everyone; the tests here show that's nearly impossible (consensus rankings beat our stats models, and most new inputs added nothing). The goal is to find decisions this league's managers get systematically wrong, and take the other side. Every line below comes from a result file in this repo; numbers are for this league unless marked.

## Inefficiencies with measured value

| Market inefficiency | Evidence | How to exploit it |
|---|---|---|
| **Lineups.** Managers leave points on the bench. | Actual lineups scored 0.55 points a week less than ESPN-ordered lineups (636 team-weeks, round-3 E7). Our own model's blend didn't beat ESPN on close calls (red-team review). | Start the ESPN order, every week, after Saturday-night news. Free points with no trade or claim. |
| **D/ST.** Managers draft and hold a D/ST by name. | A unit's own season average predicts almost nothing; the opponent's Vegas total does (rank correlation 0.35 against ESPN's 0.24). Gaps of 3+ projected points pick the better unit 72–80% of the time (red team). | Stream D/ST by Vegas. Move only on a 3-point gap. |
| **Injury tags.** The tag carries more information than managers act on. | Doubtful players played 0.6% of the time, Out 0%, Questionable 62% (2023–2026). | Treat Doubtful as Out on Friday. Insure Questionable starters before the deadline. |
| **Keepers.** The league keeps stars at near-fair prices and lets cheap keepers go. | League median keeper surplus was 48 picks (2023–2025 history); your keepers captured +8 and +10. Round-15 keepers carry the most surplus against the pick-value curve (#8). | Keep for surplus over the round's value, not for player quality. Emmett Johnson at Round 15 is the only keeper with P(surplus > 0) of 0.7 or more today. |
| **Draft positions.** The league takes RBs and TEs early. | Position offsets: TE about 17 picks and RB about 10 picks ahead of consensus (D4; the league-fit simulator predicts who'll be gone better in 3 of 4 seasons). | Let them overpay. Take the WR or QB value the run leaves behind. |
| **K and D/ST in the draft.** The league spends Rounds 11–13 on them. | 27–50% of Round 11–13 picks are K or D/ST, with no measurable gain over Rounds 14–15 (D8). | Wait until Round 14. Use Rounds 11–13 on upside players. |
| **Trades (judgment, not a shown edge).** Managers value players by name; projections and roster fit say otherwise. | Not shown: the league export has no trades, and the search's pass rule is a filter, not evidence of mispricing. Review 5 found the Week 13 list counted Out players as healthy; with injuries counted and the Walker and Purdy cases tested, see the review 5 results in plans_and_reviews.md. Team 1 made 7 of 10 recorded trades (an anecdote). | Offer only trades that pass every injury case, don't give away a flagged keeper, and that ESPN's projections show helping the partner (edge gaps plan, gap 1). |

| **Opponent habits.** Some managers stream D/ST every week; some never touch the wire. | Of five in-game habits, only D/ST streaming (season-to-season Spearman 0.44) and waiver adds (0.62) repeated; lineup mistakes didn't (source plan #1). | Know who competes for each free agent and D/ST. Don't count on a rival's lineup mistakes; they don't persist. |

## Not inefficiencies (don't spend effort here)

- **Waiver pickups for your own skill lineup:** no measurable gain in the backtests. Save priority.
- **Kickers:** close to a coin flip. Wind helps a little (#4). Never spend priority.
- **Fancier projections:** expected points, high-value touches, goal-line share, and more sources all failed to beat the current model.
- **Blocking skill players:** never decided a playoff matchup here (X4).

## What makes this work

Each edge is small, so they add up only by applying every one, every week. And each one stays only while it's measured: the weekly checklist (`src/edge.py`) carries the edges that pass, and the ledger grades decisions after the fact.
