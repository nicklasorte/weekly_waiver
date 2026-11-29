# News in the weekly decision system: plan (Nov 29, 2026)

This plan maps where news enters each weekly decision today, what league data says about acting on news, and how to build a news layer that can be tested. It uses public sources only. Nothing here acts on its own: every move still waits for Nick's approval.

## How news enters today

The system doesn't read news directly. It gets it second-hand, through four channels, each with its own delay.

| Channel | What it carries | When it updates | Decision it feeds | Gap |
|---|---|---|---|---|
| nflverse injury reports (`availability.py`, `q_calib.py`) | Practice status, then game status | Weekly file; game status Friday for Sunday teams | Chance to play, insurance board, return weights | One row per player-week, no time stamp, no daily practice detail (Wednesday DNP can't be tested) |
| ESPN projections and status (league API, browser pull) | ESPN's projection, which absorbs news, and its injury tag | Several times a day | Lineup order (ESPN sets lineups), trade check, lock break-evens | Pulled by hand; stored values aren't pregame (RT-38), so past decisions can't be replayed as of the moment |
| Vegas lines (`snapshot.py`) | Market reaction to news (a QB ruled out moves the total) | Many times a week | D/ST streaming, the projection's Vegas features | Two snapshots on disk |
| Sleeper trending adds and RotoWire projections (`sleeper_snapshot.py`, `snapshot.py`) | What the crowd is reacting to | Hourly | Not used yet; trending test registered for after Week 17 | One trending snapshot and three RotoWire snapshots on disk |

The weekly prompt then asks Nick to set the ESPN-ordered lineup after Saturday-night news. That's the one place news reaches a decision on purpose.

## What the league data shows

Counted from `data/history/league/transactions.csv` (2023 through 2026 Week 12) and `roster_points_espn_proj.csv`:

- Waiver claims process on Wednesday: 374 of 421 executed waiver adds were proposed that day.
- Free-agent adds happen after the news: 348 of 622 executed free-agent adds (56%) were made Thursday through Sunday, after practice reports, game statuses, and inactives.
- Those late adds are used at once: 60% start in the same week, against 63% for Monday–Wednesday adds, and they score about the same when started (8.5 against 8.7 points).
- Team 7 makes 50% of its free-agent adds Thursday through Sunday, about the league's rate.
- The injury file carries no time stamps, so who reacts to news first can't be measured from what's on disk.

The edge, if there is one, is speed and coverage: seeing the news that changes a player's value before the rivals do, and never starting a player who's already ruled out.

## Where news can add an edge, ranked

| Rank | Edge | Decision | Source (public) | Testable now? |
|---|---|---|---|---|
| 1 | **Status sweep before each lock.** Before each kickoff group (Thursday, Friday or Saturday, Sunday 1:00, Sunday late, Monday), pull ESPN game statuses for the lineup and flag any starter ruled Out or Doubtful whose backup locks later. | Start/sit | ESPN league API (browser), nflverse inactives after the fact | Prospectively: needs status snapshots from Week 13 on |
| 2 | **Role-change alerts.** When a starter is ruled out for weeks (IR, Out with a multi-week injury), list his backup and whether the backup is a free agent. Free agency is first come, first served after Wednesday waivers, so the first manager to act gets him. | Free-agent adds Thursday–Sunday | ESPN status and news blurbs, Sleeper trending, nflverse depth charts | Partly: depth charts and statuses are on disk; timing needs snapshots |
| 3 | **Projection drift.** ESPN's projection moves as news arrives; ours doesn't until the next refresh. Track ESPN's Tuesday-to-Sunday change for each rostered player. | Trades, insurance, lock break-evens | ESPN projections, snapshotted | Prospectively |
| 4 | **Crowd reaction.** Sleeper trending adds as an early signal of who rivals will chase. | Free-agent adds | Sleeper trending (registered test after Week 17, AUC 0.65 or more) | After Week 17 |
| 5 | **Vegas moves.** A total or spread that moves after news signals a role or availability change. | D/ST, kickers, projection features | Odds API (needs Nick's key) or the nflverse lines file | Two snapshots now; more with a schedule |

Not on the list: reading coach quotes or beat-reporter text to predict playing time. It can't be tested on public data in time, and its value would show up in ESPN's projection anyway.

## Build plan

### Step 1: as-of snapshots, pulled on demand

**Status (Nov 29):** built. `scripts/espn_snapshot.js` pulls every rostered player's slot, status, ESPN projection, and kickoff; `python -m src.news save` stores it under `data/external/snapshots/espn/<season>_wk<NN>/` with a row-count and player-id checksum. Nick chose on-demand pulls over a schedule: step 0 of `docs/playoff_weekly_prompt.md` pulls a snapshot on every run, and "Run the NCFOM news check" pulls one before a lock. The first live snapshot is Week 12, Sunday 10:03 AM ET (190 rows).

Every news test needs to know what was known at the moment of the decision. The times below are the useful moments to run; a pull happens only when Nick runs the prompt, so the measures cover only the moments he ran it:

| When (ET) | What | Why |
|---|---|---|
| Tuesday 9:00 | ESPN projections and statuses for all 12 rosters and the top free agents; Sleeper trending; lines | Waiver planning baseline |
| Wednesday 12:00 | Same, after waivers process | Who got whom; first free-agent window |
| Thursday 16:00 and Friday 17:00 | Same, plus nflverse injury report when it posts | Game statuses for Thursday and Sunday teams |
| Saturday 20:00 | Same | The "Saturday-night news" the prompt relies on |
| Sunday 11:30 | ESPN statuses and inactives for team 7's starters | Last chance before the 1:00 lock |
| Sunday 15:30 | Same, for late games | Before the 4:05/4:25 lock |

**Check:** each snapshot file has a UTC time stamp with seconds, is read back by `as_of` (`tests/test_review6.py`, `SnapshotAsOf`), and covers at least 99% of rostered players. ESPN pulls need the built-in browser on Nick's computer, so they run only while the desktop app is open; Sleeper and nflverse pulls run in the cloud.

### Step 2: the status sweep (edge 1)

A function `status_sweep(lineup, statuses, kickoffs, now)` that lists each starter whose status is Out, Doubtful, or Questionable and whose game hasn't locked, with his best legal backup, the backup's kickoff, and the lock break-even from `lock_advice`. Run it after every snapshot, and print it at the top of the report.

**Status (Nov 29):** built as `src.news.status_sweep` (tests in `tests/test_news.py`, 5 passing). It also flags a starter with no game, and marks a slot "no backup" when every fitting bench player has locked or can't play. First live run, Week 12: every starter active, no change.

**Check:** fixture tests with hand-worked values, including a starter whose game has already locked (no advice) and a backup in an earlier, already-locked game (no switch possible).

**Measure (registered before Week 14):** zero-point starts by team 7 against the league over the 2026 playoff weeks and 2027, using the snapshots to separate avoidable zeros (ruled out before the starter's lock) from unavoidable ones. The grader (`src/grade.py`) already reports the lineup gap by slot.

### Step 3: role-change alerts (edge 2)

**Status (Nov 29):** built as `python -m src.news alerts` (tests in `tests/test_news_alerts.py`) and in step 0 of the weekly prompt. The lookup rule passed (`docs/rules/backup_lookup.md`, written by `scripts/news_backup_backtest.py`). Sleeper trending counts aren't joined yet: the trending file carries Sleeper ids only. The zero-start measure for step 2 is registered in `docs/rules/zero_starts.md` and scored by `python -m src.news zero-starts`.

A function that, from the latest snapshot, finds starters newly ruled Out for two or more weeks or moved to IR, looks up their backup from the nflverse depth chart, and reports whether the backup is a free agent, his ESPN projection, and Sleeper's trending count.

**Check:** fixture tests; on 2023–2025 data, the backup lookup must match the next game's actual snap leader at the position in at least 70% of cases (count the cases before registering).

**Measure (registered):** for alerts raised before a rival added the backup (transaction time stamps against snapshot time), the backup's rest-of-season points against the average free-agent add. This needs 2027 data to have power; record it from Week 13 on.

### Step 4: projection drift (edge 3)

Store ESPN's projection at each snapshot. Report each rostered player's Tuesday-to-latest change in the report.

**Measure (registered):** whether Sunday's ESPN projection beats Tuesday's on outcomes, by how much, and whether our model adds anything to Sunday's (it didn't to ESPN's stored projection, E1 and E7). Needs 2026 Weeks 13–17 and 2027.

### Step 5: wire the outputs into the weekly prompt

- **Tuesday:** claims run as now, with the Tuesday snapshot.
- **Thursday–Saturday:** a short news check: role-change alerts and the status sweep for Thursday and Saturday games.
- **Sunday 11:30 and 15:30:** the status sweep, pushed to Nick's phone.

## Checks for every step

- Rules are registered in `docs/rules/` before they run, with the data counted first and a correct model shown able to pass (`REVIEW.md` rule 5).
- Tests come before code, with hand-worked values and a partly finished state, such as a snapshot taken mid-week.
- Every join stops on more than 1% unmatched players.
- Public sources only, no keys in the repo, and no paid feeds.
- The system proposes; Nick approves every claim, drop, and lineup change.

## Stop condition

The build is done when every weekly run pulls a snapshot from Week 13, the status sweep and role-change alerts are in the weekly prompt with passing tests, and the three measures are registered with their decision dates. The measures report after Week 17, and again after the 2027 season.

## What's missing

- **Time-stamped news:** ESPN's player news endpoint would supply it. Its terms and reach from this workspace need checking before use; until then, snapshots stand in for time stamps.
- **Daily practice reports:** the nflverse file is weekly, so the Wednesday-DNP rule stays untestable without another public source.
- **Odds snapshots:** need Nick's Odds API key.
