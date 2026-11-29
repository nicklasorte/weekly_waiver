# Rule: backup lookup for role-change alerts (news plan step 3)

Registered Nov 29, 2026, before any lookup ran. The alert names the player who takes over when an NFL starter is ruled out; this rule checks that the name is usually right before the alert is used.

## Lookup

`src.news.backup_for(chart, team, position, exclude)`: from a depth chart in force before the game, the player at the same team and position with the best (lowest) rank, leaving out the injured starter. A tie on rank goes to the lower slot number, then the lower player id. QB, RB, and TE only: a team lists three starting WR slots, and a backup at one slot doesn't inherit the injured receiver's targets (the vacated-targets rule failed, `docs/rules/vacated_targets.md`).

## Cases (counted before the run; `scripts/news_counts.py`)

A case is a QB, RB, or TE with `report_status` **Out** on the nflverse injury report for a regular-season week W (Weeks 2–17, 2023–2025) who was rank 1 at his position for his team in week W−1's chart.

- Charts: 2023–2024 are weekly submissions (`depth_team`); 2025 is timestamped snapshots, taking each team's last snapshot before the week's first game day (`src.features._dc_week_cutoffs`).
- Cases: 202 (2023: 67, 2024: 58, 2025: 77; QB 58, RB 67, TE 77).
- Truth: the player at the same team and position, other than the injured starter, with the most offense snaps in week W (`snap_counts_<year>.csv`), matched on `name_key`. Every case joins to a team-week in the snap counts (0 dropped).
- Ceiling: in 188 of 202 cases (93%), the snap leader is on the week-W chart at all, so a chart-based lookup can reach 0.93 at most. 2023 is lowest (58 of 67): its charts stop at third string.

## Pass rule

The match rate is the share of cases where the lookup's player is the week-W snap leader. A case with no other player on the chart counts as a miss. The interval is the 95% Wilson interval.

- **Pass:** pooled match rate 0.70 or more, **and** the interval's lower bound 0.60 or more. The alert names the backup for all three positions.
- **Position pass:** the pooled rule fails, but a position with 50 or more cases has its own rate of 0.70 or more and lower bound 0.60 or more. The alert names the backup for that position only; for the others it lists the top two chart players and says the backup is uncertain.
- **Fail:** neither holds. The alert lists the injured starter and the top two chart players at every position, and names no single backup.
- Rates are compared unrounded; a rate exactly at a bar passes.

A correct lookup can pass: the ceiling (0.93) is above the bar, and a lookup that matched every case the chart allows would score 0.93.

## Second measure (record only, reports after the 2027 season)

For each alert whose backup is a free agent, record the snapshot time and whether a rival added the backup later (from `transactions.csv` times). Compare the backup's rest-of-season points with the average free-agent add. 2026 Weeks 13–17 can't have power; this is recorded, not decided.

## Results

Written by `scripts/news_backup_backtest.py`. Nothing below this line is typed by hand.

### Run (written by `scripts/news_backup_backtest.py`)

- Pooled: 149 of 202 matched (0.738), 95% interval 0.673 to 0.793.
- QB: 47 of 58 (0.810), lower bound 0.691; meets the position bar.
- RB: 47 of 67 (0.701), lower bound 0.583; misses the position bar.
- TE: 55 of 77 (0.714), lower bound 0.605; meets the position bar.
- 2023: 43 of 67 (0.642).
- 2024: 41 of 58 (0.707).
- 2025: 65 of 77 (0.844).

**Outcome: Pass.** Named positions: QB, RB, TE (`NAMED_POS` in `src/news.py`).
