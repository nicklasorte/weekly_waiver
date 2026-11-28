# System map: what's built (as of Nov 28, 2026)

This map covers the `weekly_waiver` repo for NCFOM team 7 (Always Call Tails): what each part does, what feeds it, and which live decision it drives. Plans and reviews are indexed in [plans_and_reviews.md](plans_and_reviews.md).

## How the parts connect

```
nflverse data (fetch.py) ──> weekly panel (features.py) ──> points lab (points_lab.py, lab_ideas.py)
       │                            │                         │
       │                            │                         ├─> default projection hgb_all_vegas_rbv
       │                            │                         ├─> ranges + chance to play (availability.py)
       │                            │                         └─> edge tests (xfp.py, sources.py)
       │                            └─> waiver model (models.py, weekly.py, report.py)
       ├─> K and D/ST streamers (streamers.py)
       └─> draft model (draft.py) <── league history (ESPN, via browser)
league history ──> playoff board + insurance (playoffs.py) ──> weekly edge checklist (edge.py) ──> weekly prompt
```

## Live decisions and what drives them

| Decision | Tool | Rule in use | Evidence |
|---|---|---|---|
| Who to claim for the playoffs | `playoffs.py` (`make playoffs`) | Rank by lineup gain, method `shrunk_ppg`; insure the starters with the highest risk-weighted loss | [playoff_plan_2026.md](playoff_plan_2026.md) |
| Who starts | ESPN projection | ESPN sets lineup order, close calls included | Round-3 E7; red-team review |
| Who might sit | `availability.py` via `points_lab ranges` | Chance to play from snaps, missed games, and injury reports; Doubtful capped at 0.01, Out at 0 | Round-3 E2; red-team fix |
| D/ST pickup | `streamers.py` | Vegas projection; move only on a gap of 3 or more points | [streamers.md](streamers.md); red-team fix |
| Kicker | `streamers.py` | Never spend waiver priority | [streamers.md](streamers.md) |
| Deny your opponent | `edge.py` item 4 | Judgment call, D/ST only, spare bench spot only | [edge_research.md](edge_research.md) X4 |
| Draft picks (2027) | `draft.py`, `draft_page/index.html` | Lineup-aware assistant as a second opinion | [draft_model.md](draft_model.md) D7 |
| Keepers (2027) | `draft.py keepers` | Interim surplus values; recheck in July | [draft_model.md](draft_model.md) |

## Modules

| Module | What it does |
|---|---|
| `src/fetch.py` | Downloads nflverse source files and pins each with a sha256 |
| `src/features.py` | Builds the player-week panel: stats joined to snaps (with suffix and nickname handling and a 1% coverage gate), shares, empirical-Bayes shrinkage, Kalman and CUSUM role signals |
| `src/models.py`, `src/weekly.py`, `src/report.py` | The original waiver ranking model, weekly scoring of the wire, and the two-minute report |
| `src/ledger.py`, `src/log_claim.py` | Grades past recommendations; logs claims (the three-arm comparison is retired) |
| `src/points_lab.py`, `src/lab_ideas.py` | The prediction lab: walk-forward tests, paired comparisons, ranges, quantiles, the ESPN blend |
| `src/round3.py` | Round-3 experiments E1–E7 (blend, chance to play, vacated carries, two-week ranges) |
| `src/availability.py` | Live chance to play, with status overrides |
| `src/playoffs.py` | Playoff lineup-gain board and insurance board, with backtest |
| `src/streamers.py` | K and D/ST projections and ranking |
| `src/edge.py` | The weekly six-item edge checklist |
| `src/xfp.py` | Expected points, high-value touches, goal-line share, T1, X3, X4 |
| `src/sources.py` | All-source projection average and stacked model (S1/S2) |
| `src/sleeper_snapshot.py` | Pregame snapshots of RotoWire projections, to test whether stored history is pregame |
| `src/draft.py` | 2027 draft model D1–D8, keepers, command-line assistant |
| `scripts/edge_results.py`, `scripts/draft_results.py` | Write results sections from result files |
| `scripts/edge_compare.py` | Paired comparisons for the edge ideas |
| `scripts/espn_export.js` | Exports league history from a signed-in ESPN browser |

## Data

| Data | Source | Coverage |
|---|---|---|
| Play-by-play, weekly stats, snaps, schedules and lines, injuries, depth charts | nflverse | 2013–2026 |
| League matchups, rosters, lineups, ESPN projections, transactions, drafts | ESPN (league 1693524206) | 2023–2026 |
| FantasyPros consensus ranks (weekly, preseason, dynasty) | `dynastyprocess/data` | 2019–2026 |
| RotoWire projections | Sleeper public API | 2023–2026 |
| Expected fantasy points | nflverse `ffopportunity` | 2013–2026 |

## Checks in the code

- **Tests:** 175 unit tests, written before the code they cover.
- **Panel coverage gate:** fails the build if the snap join drops more than 1% of a season's fantasy points.
- **Draft pool coverage gate:** fails if more than 1% of the draftable pool lacks an nflverse ID.
- **Replay assertion:** stops any draft replay that drafts a player who was already kept or picked.
- **Generated results:** every results section is written by a script from result files.
