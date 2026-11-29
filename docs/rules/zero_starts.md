# Measure: avoidable zero-point starts (news plan step 2)

Registered Nov 29, 2026, before Week 13's games. It checks that the status sweep is used: a starter who scores 0 when the news before his lock said he wouldn't play is a process failure.

## Baseline (counted before registering; `scripts/zero_start_counts.py`)

Skill starters (QB, RB, WR, TE, FLEX slots), Weeks 1–17, from `roster_points_espn_proj.csv`:

- 155 of 5,936 starts scored 0 (2.6%): 2023 44 of 1,632, 2024 39 of 1,622, 2025 41 of 1,627, 2026 to date 31 of 1,055.
- Team 7: 13 of 496, the league's rate.
- Weeks 14–17: 40 of 1,150.

Stored statuses and projections aren't pregame (RT-38), so these zeros can't be split into avoidable and unavoidable. That split needs the snapshots, which start Week 12, 2026.

## Definitions

For each skill starter in the final lineup (`roster_points_espn_proj.csv`, refreshed after the week) who scored 0, take the latest snapshot in `data/external/snapshots/espn/<season>_wk<NN>/` whose time is before his game's kickoff and that lists him:

- **Avoidable:** that snapshot shows him Out, Doubtful, IR, or suspended, or with no game that week.
- **Questionable:** it shows him Questionable. Not counted as avoidable; the sweep's break-even covers these.
- **Active:** it shows him active. A real zero or a late scratch.
- **Not measured:** no snapshot before his kickoff lists him.

`src.news.zero_starts` applies these definitions to every team, so the same snapshots give the league's rate.

## Decision rule (reports after Week 17, Jan 5, 2027, and again after the 2027 season)

- **Holding:** team 7 has 0 avoidable zeros, and 90% or more of team 7's skill starts have a snapshot before their kickoff. Keep the sweep as it is.
- **Process failure:** team 7 has 1 or more avoidable zeros. List each with the snapshot time and the backup the sweep named, and add a pull time that would have caught it.
- **Not measured:** fewer than 90% of team 7's starts have a snapshot before kickoff. Report the share; the result says nothing about the sweep, only that the prompt wasn't run before enough locks.
- When more than one applies, report all of them.

The league comparison (team 7's avoidable rate against the other 11 teams') is descriptive only. At the 2.6% zero rate, team 7 has about 28 skill starts in Weeks 14–17 and about 0.7 expected zeros, so no difference can reach significance in 2026, and likely not in 2027 either.

A correct process can pass: a sweep that's acted on before every lock leaves no avoidable zeros.

## Results

Written by `python -m src.news zero-starts` after Week 17. Nothing below this line is typed by hand.
