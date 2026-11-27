# NCFOM 2027 system design

How the repo should run the 2027 season, based on what the 2026 season and the playoff backtest showed. Proposed, not yet built beyond the pieces marked as built.

## What 2026 taught

1. **A fitted model barely beats a naive sort on the wire.** The ranking model was statistically tied with sorting by last week (models/MODEL_CARD.md and `outputs/diagnostics/`). The playoff backtest found the same pattern: the best simple projection beat "last week" by 0.8 points per pick per week, with an interval that crosses zero (`outputs/backtests/playoff_window/summary.csv`).
2. **The edge is in decisions the wire table doesn't make:** lineups, D/ST streaming, bye coverage, and trades. Lineup decisions alone were worth 10–13 points a week league-wide (project doc `ncfom-research-findings-2026-10.md`).
3. **Late in the season, a strong roster has nothing to gain from the wire.** By Week 11, zero free agents improved Always Call Tails' playoff lineup (`outputs/playoffs/2026/wk11.csv`). The waiver slot's late-season value is insurance.
4. **Playoff matchups are decided by wide margins.** All nine 2023–2025 winners-bracket matchups were decided by at least 29.7 points (`data/history/league/matchups.csv`). Stars and avoiding zeros matter; marginal adds don't.

## The system, by phase

| Phase | Weeks | Question | Tool | Status |
| --- | --- | --- | --- | --- |
| Offseason | Feb–Aug | Which keepers, at what cost? | Keeper planner from `roster_points.csv` and the draft export | To build |
| Draft | Aug | Best pick given the board and roster | Project `draft.py` and the draft assistant | Exists (project) |
| Early season | 1–5 | Who has a new role? | `make weekly` usage table | Built |
| Mid season | 6–9 | Burn priority or wait for free agency? | Burn rule plus the league's waiver-survival table | Built (skill) |
| Late season | 10–13 | Who helps *my* lineup in Weeks 14–17, and who insures it? | `python -m src.playoffs --insurance` | **Built (this change)** |
| Playoffs | 14–17 | Lineup, D/ST, insurance | Insurance board, semifinal simulation | Built in part |
| Postseason | Jan | Did the advice work? | Ledger grading, a rerun of the playoff backtest with the new season | Built (ledger) |

## Data

All league history is now in `data/history/league/` as CSV: teams, matchups (with playoff tier), weekly rosters, player points by roster slot, transactions, and 2026 lineup efficiency. The NFL side is in `data/history/nfl/`: the model panel, box scores, and games for 2022–2026.

To refresh or add a season, run `scripts/espn_export.js` in a signed-in browser console. It downloads teams, matchups, draft, roster points, and transactions for any seasons you pass. It was checked against the live league on Nov 27, 2026: 12 teams, 96 matchups, and 180 draft picks for 2025. Draft history isn't committed yet; running the script once fills that gap.

## Changes to build for 2027

1. **Start the playoff scorer at Week 10, every week, and log its picks.** Add its top add and insurance pick as a fourth arm in `outputs/ledger/claims.csv`, so the three-arm comparison can grade it in January.
2. **Add K and D/ST to the scorer.** Use the one signal that tested real here: opponent implied total (project research findings). This is the only bench move with measured playoff value.
3. **Add availability odds to the insurance board.** Weight each starter's loss by his chance of missing time, using injury designations. Injury reports didn't predict *points*, but they do predict *availability*, which is a different question.
4. **Pre-register the 2027 test.** Before Week 10, write down the rule: the scorer must beat "sort by last week" by at least 0.5 points per pick per week, pooled over 2022–2027, or it reverts to a sanity check. Then let the January rerun decide.
5. **Keep the ESPN pull out of the repo's automation.** The repo stays credential-free; the export script is run by hand once a season.

## Out of scope

- Opponent defense against the position, Vegas totals for skill players, team pace, and depth-chart rank all tested dead in this repo and stay out.
- Blocking other teams' pickups. It may matter in a 12-team league but has no data behind it yet.
