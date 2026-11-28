# Draft model for 2027 (plan, registered Nov 28, 2026, before any code or run)

This plan builds a full draft system for the 2027 NCFOM draft: season projections, a value-over-replacement (VOR) board, keeper values, a draft simulator fit to this league, and a pick assistant. It's built and backtested now on 2020–2026 data. In July 2027, it gets refreshed with that summer's FantasyPros rankings.

## League facts the model uses

These come from the league constitution and its ESPN data.

- **Teams and rounds:** 12 teams and a 15-round snake draft (180 picks). Slot order is set each year by the previous year's finish.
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

- **Why:** in the D6 replays, the VOR assistant took a second QB in Rounds 6–9 in every season (`outputs/draft/d6_picks.csv`). Plain VOR credits a backup QB with the same value as a starter. The D3 keeper values inherit that, because each round's slot value is the VOR of the assistant's pick in that round.
- **Method:** score each candidate by how much he raises the projected points of Nick's best possible lineup (QB, 2 RB, 3 WR, TE, FLEX, built from season projections), minus the expected gain from the best same-position player still available at Nick's next pick. Everything else matches D5: the same simulator, pool, and replay.
- **New replay metric, used for D5, D7, and Nick:** realized lineup points. That's the best season-total lineup built from the 13 skill picks of Rounds 1–13 (keepers included at their slot), using actual Weeks 1–17 totals. It ignores weekly lineup changes and waiver pickups.
- **Rule:** D7 replaces D5 if it beats D5 on realized lineup points in at least 2 of 3 drafts (2023–2025) and in total. Whichever assistant wins is also compared with Nick's actual picks, and the result is reported either way.
- **D3 follows D7:** if D7 wins, the slot values (and so the keeper surpluses) are recomputed from D7's picks, in lineup-gain units.

<!-- results:start -->

## Results (run Nov 28, 2026)

Generated by `scripts/draft_results.py`.

| Step | Result | Rule met? |
|---|---|---|
| **D1** season projection, 2022–2025, 960 pool rows | MAE: A (consensus rank) 51.82, B (stats + rank) 53.32, C (stats only) 55.37 points per player-season. B minus A: +1.50 (interval -0.51 to +3.39), better in 0 of 4 seasons. | No: board uses A |
| **D2** VOR board | Starters per position including FLEX: QB 12.0, RB 29.92, WR 38.56, TE 15.52. FLEX share: RB 49%, TE 29%, WR 21%. Replacement levels recomputed by hand: passed. | Check passed |
| **D4** simulator, log loss of "taken before Nick's next pick" | League-fit beat plain consensus order in 1 of 4 seasons: 2023 0.1691 against 0.1681; 2024 0.292 against 0.288; 2025 0.4069 against 0.4137; 2026 0.5371 against 0.5224. | No: assistant uses the baseline simulator |
| **D6** VOR assistant replay, realized VOR | Assistant 147.1, Nick -198.2, best consensus available 57.8; assistant ahead in 2 of 3 drafts. | Yes, but superseded by D7 |
| **D7** lineup-aware assistant, realized lineup points, 2023–2025 | D7 4686.6, D5 4545.0, Nick 4322.4. D7 beat D5 in 3 of 3 and Nick in 3 of 3 drafts. | Yes: D7 is the assistant |

D7 ran twice. The first run broke ties between equal projections by board order; the second breaks them by consensus rank, because isotonic projections give whole rank blocks the same value. First run: D7 4730.8, D5 4545.0, Nick 4322.4, D7 ahead of D5 in 2 of 3. Both runs meet the rule.

### Keepers (interim)

Values use the FantasyPros dynasty consensus of 2026-11-27 as a stand-in for 2027 rankings, and Nick's Week 11 roster. Surplus is the keeper's projected 2027 VOR minus the average projected VOR of D7's pick in that round (2023–2025 replays).

| Player | Round cost | 2027 VOR | Slot VOR | Surplus |
|---|---|---|---|---|
| Ja'Marr Chase | 1 | 91.6 | 91.3 | +0.3 |
| Breece Hall | 3 | 82.5 | 82.4 | +0.0 |
| Brock Purdy | 7 | 47.6 | 47.7 | -0.1 |
| Emmett Johnson | 15 | -18.0 | -6.0 | -12.0 |
| T.J. Hockenson | 11 | -10.1 | 6.6 | -16.7 |
| Matthew Golden | 8 | 22.7 | 41.2 | -18.5 |
| Michael Mayer | 15 | -27.3 | -6.0 | -21.4 |
| Tony Pollard | 6 | 0.0 | 45.5 | -45.5 |
| Alvin Kamara | 15 | -59.9 | -6.0 | -53.9 |
| Nico Collins | 2 | 37.5 | 120.7 | -83.2 |

Not eligible (kept in 2026): Kenneth Walker III, Kyle Pitts Sr., Rashee Rice.

### What the results mean

- **Use the consensus for projections.** Neither stats model beat FantasyPros' preseason ranks turned into points. Last season's stats added nothing beside them.
- **Expect the league to draft close to consensus.** Its habit of taking TEs and RBs early didn't predict who'd be gone better than plain consensus order did.
- **Draft for your lineup, not raw value.** The lineup-aware assistant beat both the VOR assistant and Nick's own picks in the replays. With three drafts, that's encouraging, not proof.
- **No keeper is a bargain yet.** Chase, Hall, and Purdy are worth about what their rounds cost; everyone else costs more than the round would return. One keeper is mandatory, so the choice is among those three. Recheck in July, when 2027 redraft rankings replace the dynasty stand-in.

### Caveats

- **The replays ignore how other teams would react** to different picks, and they score season totals, not weekly lineups or waiver moves.
- **Slot values come from 2 or 3 picks per round,** so they jump around (Round 2 is worth more than Round 1). Rounds 14–15 use Round 13's value.
- **D3 deviation from the plan:** slot values are in VOR units from D7's picks, not lineup-gain units. Lineup gain depends on the rest of the roster, so it can't be compared with one keeper on its own.
- **D7 can still take a backup QB or TE in Rounds 9–10** when every pick scores zero or less. The cost is small that late, but it isn't optimal.
- **Not built yet:** the live draft page. The command-line assistant works now (`python -m src.draft assist --slot N --taken picks.csv`); the page is easier to build once the 2027 rankings exist.

<!-- results:end -->

