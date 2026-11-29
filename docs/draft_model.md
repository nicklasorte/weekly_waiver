# Draft model for 2027 (plan, registered Nov 28, 2026, before any code or run)

This plan builds a full draft system for the 2027 NCFOM draft: season projections, a value-over-replacement (VOR) board, keeper values, a draft simulator fit to this league, and a pick assistant. It's built and backtested now on 2020–2026 data. In July 2027, it gets refreshed with that summer's FantasyPros rankings.

## League facts the model uses

These come from the league constitution and its ESPN data.

- **Teams and rounds:** 12 teams and a 15-round snake draft (180 picks). <!-- slot:start -->Slot order doesn't follow the previous year's finish: in 2024–2026, the rank correlation between a team's Round 1 slot and its final rank the year before was -0.33 to -0.18 (a worst-picks-first order would give -1; permutation p = 0.138 against a random order, `scripts/slot_order.py`). Treat the 2027 slot as unknown.<!-- slot:end -->
- **Lineup:** QB, 2 RB, 3 WR, TE, FLEX (RB, WR, or TE), K, and D/ST, plus 5 bench spots.
- **Scoring:** half PPR, with full PPR for TEs.
- **Keepers:** a keeper costs the round he was drafted the year before; an undrafted player costs Round 15. A player can be kept only once. The first keeper is free, the second costs $20, the third $30, and so on.
- **Draft history:** `data/history/league/drafts.csv`, pulled from ESPN `mDraftDetail`. It has 720 picks, 2023–2026, with 0, 28, 21, and 31 keepers per year. Negative player IDs are D/STs.

## Data

- **Preseason rankings:** FantasyPros expert consensus for redraft PPR (`ecr_type == "ro"`, page `ppr-cheatsheets`) from the `dynastyprocess/data` archive. Each season uses the last scrape before that season's first kickoff (2020–2026). Players are mapped to nflverse IDs through the `fantasypros_id` column of `dynastyprocess` `db_playerids.csv`. These are PPR ranks, not half PPR. They're used as ranks, not points.
- **Season outcomes:** league points per player-week from the panel. `pts` is set by `league_points` (`src/features.py:589`, defined at `src/features.py:203`). The season target is total points in Weeks 1–17.
- **Flex usage:** which position fills the FLEX slot. That comes from `lineup_slot_id == 23` in `data/history/league/roster_points.csv`.

## Steps, outputs, and pass rules

Each step's output feeds the next. Steps D1 and D4 run in parallel, since neither reads the other's output.

### D1: season projection (`src/draft.py`)

- **A, rank model (baseline):** maps each player's preseason position rank to season points. It's an isotonic fit on log rank, by position, trained only on earlier seasons.
- **B, stats + rank model:** per-position gradient boosting on the preseason ECR overall and position rank plus the prior season's games, points per game, target share, carry share, snap share, and age. Rookies have no prior season; their stat features are blank.
- **C, stats only (reported, not used):** B without the ECR features. It shows what the rankings add.
- **Test:** walk-forward, test seasons 2022–2025, each trained on 2020 through the season before. 2026 is incomplete and isn't scored.
- **Rows:** players ranked inside the draftable pool by preseason position rank: QB 1–36, RB 1–72, WR 1–96, TE 1–36.
- **Metric:** MAE of Weeks 1–17 points. Rank correlation by position is reported alongside.
- **Rule:** the board uses B if it lowers MAE against A in at least 3 of 4 seasons, with the player-bootstrap 95% interval below zero. Otherwise, it uses A.

### D2: value-over-replacement board

- **Replacement level:** for each position, the projected points of the last starter the league fields. That's 12 QBs, 12 TEs, 24 RBs, and 36 WRs, plus the 12 FLEX spots split by how this league actually filled FLEX in 2023–2026.
- **VOR:** projected points minus the replacement level. K and D/ST are left off the board. The assistant reserves Rounds 14 and 15 for them unless the league history shows a different pattern.
- **Check:** recompute every replacement level by hand from the board for one season. They must match to 0.01.

### D3: keeper values

- **Keeper surplus:** the keeper's projected VOR minus the expected VOR of the player the assistant would draft at that round's pick (from D4 and D5).
- **Output:** a ranked list of Nick's eligible 2027 keepers, with surplus per dollar of keeper fee.
- **No outcome test:** there's no way to backtest this. The arithmetic is unit-tested, and the list is labeled as a model estimate.

### D4: draft simulator

- **League ADP:** ECR overall rank plus a per-position offset (the league's median of pick minus ECR rank on non-keeper picks), with noise whose spread is fit by pick range. Roster limits from the league history cap each team's QBs, TEs, Ks, and D/STs.
- **Baseline:** the same simulator with no position offsets (ECR order plus noise).
- **Test:** leave one season out (2023–2026). The offsets and noise are fit on the other three seasons, and the simulator then predicts each non-keeper player's chance of being taken before each of Nick's picks.
- **Metric:** log loss of "taken before Nick's next pick" for every player in the top 200 by ECR.
- **Rule:** the assistant uses the league-fit simulator if it beats the baseline in at least 3 of 4 seasons. Otherwise, it uses the baseline.

### D5: pick assistant

- **Value over next available (VONA):** at each of Nick's picks, the assistant scores each candidate as his VOR minus the expected VOR of the best player at his position still available at Nick's next pick. That expectation comes from D4's simulated draws.
- **Choice:** it recommends the highest-scoring candidate among positions Nick can still start or bench under the roster rules.
- **Output:** a live page and a command-line version, with Nick's slot and the keepers as inputs.

### D6: replay backtest of the assistant

- **Replay:** for each complete season (2023–2025), the assistant picks for Nick at each of his non-keeper picks, from the players actually still available at that point in the real draft.
- **Score:** the realized Weeks 1–17 VOR of the assistant's picks, against Nick's actual picks and against "best ECR available."
- **Rule:** the assistant counts as better than Nick's drafting if its realized VOR beats his actual picks in at least 2 of 3 drafts and in total. That result is reported either way.
- **Caveat:** this replay ignores how other teams would have reacted to different picks. It's an approximation, not a counterfactual draft.

## Checks

- Tests for the deterministic pieces are committed before the code (`tests/test_draft.py`): snake slot, replacement level, VONA, keeper surplus, and the position-offset fit.
- No D1 model may train on a season it's tested on.
- Every number in the results section is written by a script from result files.
- Not testable: keeper surplus outcomes, and how the 2027 rankings will differ from 2026.

## Added step (registered Nov 28, 2026, after D6 ran and before any D7 code)

### D7: lineup-aware assistant

- **Why:** in the D6 replays, the VOR assistant took a second QB in Rounds 6–9 in 2023 and 2025 (`outputs/draft/d6_picks.csv`). Plain VOR credits a backup QB with the same value as a starter. The D3 keeper values inherit that, because each round's slot value is the VOR of the assistant's pick in that round.
- **Method:** score each candidate by how much he raises the projected points of Nick's best possible lineup (QB, 2 RB, 3 WR, TE, FLEX, built from season projections), minus the expected gain from the best same-position player still available at Nick's next pick. Everything else matches D5: the same simulator, pool, and replay.
- **New replay metric, used for D5, D7, and Nick:** realized lineup points. That's the best season-total lineup built from the 13 skill picks of Rounds 1–13 (keepers included at their slot), using actual Weeks 1–17 totals. It ignores weekly lineup changes and waiver pickups.
- **Rule:** D7 replaces D5 if it beats D5 on realized lineup points in at least 2 of 3 drafts (2023–2025) and in total. Whichever assistant wins is also compared with Nick's actual picks, and the result is reported either way.
- **D3 follows D7:** if D7 wins, the slot values (and so the keeper surpluses) are recomputed from D7's picks, in lineup-gain units.

<!-- results:start -->

## Results (rerun Nov 28, 2026, after the independent review)

Generated by `scripts/draft_results.py`. Replays cover Nick's 2023–2025 drafts, Rounds 1–13.

| Step | Result | Rule met? |
|---|---|---|
| **D1** season projection, 2022–2025, 960 pool rows | MAE: A (consensus rank) 48.68, B (stats + rank) 51.44, C (stats only) 55.3 points per player-season. B minus A: +2.76 (95% interval +1.22 to +4.18), better in 0 of 4 seasons. Rank correlation by position, A against B: QB 0.49 against 0.41, RB 0.61 against 0.54, WR 0.66 against 0.64, TE 0.49 against 0.44. | No: board uses A |
| **D2** VOR board | Starters per position including FLEX: QB 12.0, RB 29.92, WR 38.56, TE 15.52. FLEX share, 2023–2026: RB 49%, TE 29%, WR 21%. Replacement levels recomputed by hand: passed. | Check passed |
| **D4** simulator, log loss of "taken before Nick's next pick", top-200 consensus players | League-fit against plain consensus order: 2023 0.1691 against 0.1681; 2024 0.133 against 0.1426; 2025 0.1897 against 0.1935; 2026 0.2999 against 0.3117. League-fit better in 3 of 4. | Yes: assistant uses the league-fit simulator |
| **D6** VOR assistant, realized VOR summed over non-keeper picks (bench included) | Assistant -410.5, Nick -186.6, best consensus available 544.7. Assistant ahead of Nick in 1 of 3 drafts. | No |
| **D7** lineup-aware assistant, realized lineup points (best season-total lineup from Rounds 1–13 skill picks plus keepers) | D7 4365.7, D5 4243.3, Nick 4497.5. D7 beat D5 in 3 of 3 drafts and Nick in 1 of 3. | Yes: D7 replaces D5; it doesn't beat Nick's own picks |
| **D8** K and D/ST timing, 98 drafted units 2023–2026, points per rostered week | Drafted in Rounds 1–13 minus Rounds 14–15: K +0.45 (95% interval -0.76 to +1.76, n = 19 and 28); DST +0.61 (95% interval -0.91 to +2.10, n = 33 and 18). | No: keep Rounds 14-15 for K and D/ST |

**Before the review fixes,** the same steps reported: D4 league-fit better in 1 of 4; D6 assistant 147.1 against Nick -198.2 (passed); D7 4686.6 against D5 4545.0 and Nick 4322.4, ahead of Nick in 3 of 3. Those runs let the replays draft players other teams had already kept, scored 70 ranked players who played as 0 points (name-join failures), left later-round keepers in the D4 test pool, and counted each candidate in his own next-best value. The first D7 run also predates a tie-break change (ties now go to the better consensus rank).

### Keepers (interim)

Values use the FantasyPros dynasty consensus of 2026-11-27 as a stand-in for 2027 rankings, and Nick's Week 11 roster. Surplus is the keeper's projected 2027 VOR minus the average projected VOR of D7's pick in that round, over the 2023–2025 replays (2 or 3 picks per round).

| Player | Round cost | 2027 VOR | Slot VOR | Surplus |
|---|---|---|---|---|
| Brock Purdy | 7 | 47.6 | 19.9 | +27.6 |
| Breece Hall | 3 | 79.4 | 63.2 | +16.2 |
| Matthew Golden | 8 | 34.5 | 19.9 | +14.6 |
| Emmett Johnson | 15 | -9.7 | -17.8 | +8.1 |
| T.J. Hockenson | 11 | -1.9 | -7.5 | +5.7 |
| Michael Mayer | 15 | -24.9 | -17.8 | -7.1 |
| Ja'Marr Chase | 1 | 89.2 | 107.3 | -18.1 |
| Tony Pollard | 6 | 0.0 | 24.2 | -24.2 |
| Alvin Kamara | 15 | -61.1 | -17.8 | -43.4 |
| Nico Collins | 2 | 44.7 | 91.2 | -46.5 |

Not eligible (kept in 2026): Kenneth Walker III, Kyle Pitts Sr., Rashee Rice.

### What the results mean

- **Use the consensus for projections.** On MAE, neither stats model beat FantasyPros' preseason ranks turned into points (2022–2025, pool players).
- **The league's position habits are worth modeling.** Once keepers were handled correctly, a simulator that drafts RBs and TEs earlier than consensus predicted who'd be gone better than plain consensus order in 3 of 4 seasons.
- **The assistant isn't better than your own drafting.** The lineup-aware version beat the VOR version, but your actual picks scored more lineup points in total (4497.5 against 4365.7) and in 2 of 3 drafts. Use it as a second opinion at each pick, not an autopilot. On summed VOR, simply taking the best consensus player available scored highest of all (544.7); that metric counts bench depth that never starts, so treat it as a hint, not a result.
- **Keepers (interim): Brock Purdy +27.6, Breece Hall +16.2, Matthew Golden +14.6** lead on the current values. The slot values come from 2 or 3 replay picks per round, so differences under about 15 points shouldn't decide anything. Recheck in July with 2027 redraft rankings.

### Caveats

- **The replays ignore how other teams would react** to different picks, and they score season totals, not weekly lineups or waiver moves. Three drafts can't establish an edge.
- **Season totals come from nflverse weekly stats** (Weeks 1–17). Prior-season snap share still comes from the panel; 2020–2021 snap shares were built before the panel's name-suffix fix.
- **D3 deviation from the plan:** slot values are in VOR units from D7's picks, not lineup-gain units, because lineup gain depends on the rest of the roster.
- **K and D/ST rounds:** the league takes them from Round 11 (27% of Round 11 picks, 50% of Round 13), but D8 found no gain from drafting them before Round 14.
- **Live draft page:** `docs/draft_page/index.html` (also a private claude.ai artifact). It uses the interim board and the league-fit simulator; the command-line version is `python -m src.draft assist --slot N --taken picks.csv`.

<!-- results:end -->





## Added step (registered Nov 28, 2026, before any D8 code or run)

### D8: when to draft K and D/ST

- **Why:** the plan reserved Rounds 14–15 for K and D/ST unless league history differed. It does: 27% of Round 11, 29% of Round 12, and 50% of Round 13 picks were K or D/ST (`outputs/draft/d4.json`, `kdst`).
- **Data:** every K and D/ST drafted in 2023–2026 (`data/history/league/drafts.csv`), scored by points per week while rostered in Weeks 1–13 (`data/history/league/roster_points.csv`, any team).
- **Comparison:** for each position, mean points per rostered week of units drafted in Rounds 1–13 ("early") against Rounds 14–15 ("late"), with a 95% bootstrap interval over units.
- **Rule:** the assistant keeps Rounds 14–15 for K and D/ST unless early units outscore late ones by at least 1.0 point per week, with the interval above zero. If D/ST passes and K doesn't, the assistant may take a D/ST in Round 13; if both pass, it may take each in Rounds 12–13. If the gap passes but the interval doesn't, nothing changes.
- **Context, not the rule:** the streaming test (`docs/streamers.md`) found weekly D/ST streaming by Vegas lines beat drafted-unit season averages, which argues for late D/ST regardless.
