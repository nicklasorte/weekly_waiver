# Untested rules: P_FLAG, the insurance-board order, and acting on Wednesday practice

Registered Nov 28, 2026, before the tests ran. Script: `scripts/untested_rules.py` (`count` for the counts below,
`run` for the tests). Results are written by the script into the results section at the end.

## A. The 0.85 chance-to-play flag (`P_FLAG` in `src/edge.py`)

**Question.** The edge checklist lists a player under "Might sit" when his chance to play is below 0.85. Does 0.85
separate the players who didn't play better than 0.75 or 0.95?

**Data (counted).** Availability rows from `outputs/experiments/improve/avail_rows_*.csv.gz` (combined as
`src.q_calib.combine_rows` does), seasons 2023–2026, restricted to league-rostered player-weeks (the flag runs on
Nick's roster): 8,328 rows, 871 didn't play, 378 players. Byes aren't in the rows (REVIEW.md rule 3).

**Score.** The chance to play the live tool would have shown: walk-forward `p_model`, Questionable rows replaced by
the walk-forward recalibration (`src.q_calib.calibrated`), then the status caps (Doubtful 0.01, Out 0).

**Disclosure.** While counting I also printed, on raw `p_model` (before the recalibration and caps), how many
rostered rows each threshold flags and how many of those didn't play: 0.75 flags 966 (711 didn't play), 0.85 flags
1,287 (751), 0.95 flags 2,970 (827). The rule below is the one I'd register without those counts: "separate" is
Youden's J, the standard measure of how well a yes/no flag splits two groups.

**Rule.**
- Metric: J = (share of non-players flagged) − (share of players flagged), at each threshold.
- For each alternative (0.75, 0.95): ΔJ = J(alternative) − J(0.85), with a 95% player-cluster bootstrap interval
  (2,000 draws, seed 0).
- **Pass (change the threshold):** ΔJ > 0, the interval above 0, and J(alternative) > J(0.85) in at least 3 of 4
  seasons. If both alternatives pass, take the one with the larger ΔJ. Then change `P_FLAG` test-first.
- **Fail (keep 0.85):** any other result, including an interval that contains 0 (a tie) and ΔJ < 0.
- Precision, recall, and flags per threshold are reported but don't decide.

**Can a real effect pass?** ΔJ between neighbouring thresholds moves by the recall change (tens of non-players out
of 871, standard error about 0.01) minus the false-flag change (hundreds of players out of 7,457, standard error
about 0.005). With player clustering the interval half-width should be about 0.02–0.03, so a ΔJ of 0.03 or more
passes.

## B. The insurance-board order (`risk_weighted_loss` in `src/playoffs.py`)

**Question.** The checklist names the "biggest insurance risk" by (1 − chance to play next week) × weighted loss.
Does that order point at the starters whose absence actually cost the most in the playoff weeks, better than
weighted loss alone?

**Design.** One board per team and season, 2023–2025 (12 teams × 3 = 36 boards), built after Week 13 for Weeks 14–17
with the live weights (1, 1, 0.75, 0.75) and the live default projection (`shrunk_ppg`), using `insurance_board`
itself. Rosters are each team's QB, RB, WR, and TE at scoring period 13 (`rosters_weekly.csv`).

- **Chance to play next week.** Primary: the walk-forward classifier scored with no Week 14 injury report (what the
  board sees on Tuesday, when it's built). Secondary: the live chance with the Week 14 report (Questionable
  recalibration and status caps), as if built on Saturday.
- **Realized loss.** For each starter, the weighted lineup points lost in the weeks he actually missed (his team played
  and he has no stats row), with the same projections. This isolates the order from projection error.
- **Population.** Primary: starters who played in Week 13 and have a Week 14 availability row (live, players already
  ruled out carry return weights; without the Week 13 ESPN status the backtest can't apply them, so they're left
  out). Secondary: every starter with a Week 14 row.
- **Counted.** 319 board starters; 280 played Week 13; 278 have a Week 14 row; 82 missed at least one playoff week (61
  of those played Week 13).

**Rule (primary, top 1: the starter the checklist names).** Per board, D = realized loss of the risk order's top
starter − realized loss of the weighted-loss top starter. Mean D over boards with a 95% board bootstrap interval
(4,000 draws, seed 0), and the mean by season.
- **Risk order better (keep, now tested):** interval above 0 and mean D > 0 in at least 2 of 3 seasons.
- **Weighted loss better (change):** interval below 0 and mean D < 0 in at least 2 of 3 seasons. Then the checklist's
  "biggest insurance risk" line switches to weighted loss, test-first.
- **No difference shown (no change):** anything else. The doc then says the order is untested judgment.
- Top 2 and the secondary versions are reported, don't decide.

**Can a real effect pass?** Most playoff absences are new injuries no Week 13 signal can see, so power is low. The
script simulates seasons where the Tuesday chance is exactly right (Week 14 miss with chance 1 − p, then a 0.05
weekly new-injury chance) and reports how often this rule passes. If that's well under 0.5, a "no difference"
result says little.

## C. Acting before Friday on Wednesday practice status

**Question.** Does a Wednesday DNP predict missing the game beyond the Friday status?

**Data (counted).** `data/history/nfl/injuries_2013_2026.csv`: 23,301 rows, columns season, game_type, team, week,
gsis_id, position, full_name, report_status, practice_status; 4 duplicate player-weeks; no day or date column. One
practice status per player-week: the week's final one.

**Rule.** Not testable with this data: a Wednesday DNP can't be told apart from a Friday one. No change; the
checklist's "act before Friday" item stays judgment. It becomes testable with a daily practice report source.

## Results

<!-- results:start -->
Generated by `scripts/untested_rules.py run` from `outputs/experiments/untested_rules/results.json`.

### A. P_FLAG

League-rostered rows 8328, didn't play 871, players 378.

| Threshold | J | Flagged | Recall | Precision | J by season (2023/24/25/26) |
|---|---|---|---|---|---|
| 0.75 | 0.805 | 1072 | 0.850 | 0.690 | 0.770 / 0.828 / 0.812 / 0.810 |
| 0.85 | 0.813 | 1424 | 0.899 | 0.550 | 0.816 / 0.812 / 0.817 / 0.806 |
| 0.95 | 0.666 | 3047 | 0.962 | 0.275 | 0.659 / 0.655 / 0.689 / 0.661 |

- 0.75 against 0.85: J difference -0.008 (interval -0.027 to +0.008), better in 2 of 4 seasons: fails.
- 0.95 against 0.85: J difference -0.147 (interval -0.172 to -0.122), better in 0 of 4 seasons: fails.
- **Decision: keep 0.85.**

### B. Insurance-board order

| Comparison | Boards | Boards where the order differs | Realized loss, risk order | Realized loss, weighted loss | Difference per board (interval) | By season | Verdict |
|---|---|---|---|---|---|---|---|
| Primary (played Week 13, Tuesday chance to play), top 1 | 36 | 14 | 124.9 | 115.0 | +0.28 (-0.334 to +0.840) | +0.30 / +0.33 / +0.20 | no difference shown: no change |
| Primary, top 2 | 36 | 19 | 195.5 | 211.1 | -0.43 (-1.908 to +0.699) | -1.10 / -0.48 / +0.28 | no difference shown: no change |
| Secondary (all with a Week 14 row, chance with the Week 14 report), top 1 | 36 | 26 | 197.9 | 115.0 | +2.30 (+0.004 to +4.553) | +2.46 / +2.48 / +1.97 | risk order better: keep |
| Secondary (all with a Week 14 row, Tuesday chance), top 1 | 36 | 22 | 91.9 | 115.0 | -0.64 (-3.701 to +1.625) | -4.76 / +1.12 / +1.71 | no difference shown: no change |

- Power check: with Tuesday chances taken as true and a 0.05 weekly new-injury chance after Week 14, the rule says 'risk order better' in 4% of 200 simulated sets of seasons, so this test can't detect an order effect of the size a correct chance to play would produce. Share of primary starters who missed at least one playoff week: 0.229.
- The secondary rows don't decide. The Week 14 report comes out after a Tuesday board is built, and players already out keep their full weighted loss here, where the live board cuts it with return weights; both favour the risk order.
- **Decision: no difference shown: no change** (primary).

### C. Wednesday practice status

- Injuries file: 23301 rows, 4 duplicate player-weeks, columns season, game_type, team, week, gsis_id, position, full_name, report_status, practice_status; day or date columns: none.
- **Not testable:** one practice status per player-week (the week's final one), so a Wednesday DNP can't be told apart from a Friday one.
<!-- results:end -->
