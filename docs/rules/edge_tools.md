# Edge tools: lock advice for every slot, and bracket-opponent holes

Two deterministic tools in `src/edge.py` feed the weekly edge checklist (`python -m src.edge`). They don't
decide a rule from data, so there's no pass or fail test. Hand-worked fixtures in `tests/test_edge_tools.py`
check them. This file fixes their definitions before any live output is seen, and its results section holds
the live output, written by `scripts/edge_tools_results.py`.

## Data

- ESPN weekly projections, `data/history/league/espn_proj_2026_wk14_17.csv`: 160 rostered players on
  12 teams (12 to 14 a team), columns `team, player, pos, espn_status, espn_w14` to `espn_w17`. Positions:
  21 QB, 52 RB, 64 WR, 23 TE. No K or D/ST rows. One player (Tyreek Hill, team 6) has blank projections.
- Kickoffs: `data/raw/games.csv` (nflverse schedule), through `kickoff_table`.
- My players' NFL teams: the `team` column of the latest `roster_ranges_wk<week>.csv`.

## Shared definition: best legal lineup

QB, 2 RB, 3 WR, TE, and FLEX (RB, WR, or TE), filled by projection: the top QB, the top 2 RBs, the top 3
WRs, and the top TE, then the best remaining RB, WR, or TE at FLEX. Ties go to the earlier name in
alphabetical order. A blank projection counts as 0. A player projected 0 or less never fills a slot (he's on
a bye, out, or on IR), so the slot can be empty.

## Tool 1: `lock_advice` (every lineup slot)

ESPN locks each player at his own kickoff. For each starter in my best legal lineup:

1. Backup = the best bench player eligible for the starter's slot by projection (the same position; any RB,
   WR, or TE for FLEX). Chains that move a player between slots aren't considered.
2. Outcomes, one per starter:
   - **Backup kicks off earlier** (earlier `gameday`, or the same day and an earlier `gametime`): print the
     break-even chance to play = backup projection / starter projection. Start the starter only if his
     chance to play is at least that.
   - **Backup plays in the same game** (same NFL team, or the two teams play each other): print that no
     early switch is possible. Both lock at the same kickoff, so settle it from the inactives list.
   - **Backup kicks off later, or at the same time in another game**: no line (you can wait for news).
   - **No eligible bench player, or starter projected 0 or less**: no line.
3. If ESPN shows a status other than ACTIVE for the starter, the line names it.

Join: roster to ESPN file by `name_key` (src/playoffs.py: lowercase, no periods or apostrophes, no Jr., Sr.,
II, III, IV, or V). If more than 1% of my roster's skill players don't match, the checklist prints the
unmatched names and gives no lock advice.

## Tool 2: `opponent_holes` (bracket-opponent weak spots)

`opponent_holes(espn_weekly, opp_team_id, weeks, free_agents=None)`, for the two matchup weeks:

1. Build the opponent's best legal lineup each week from the ESPN file.
2. **Replacement bar** for each slot and week: the last-starter projection league-wide, from the same file.
   Rank every rostered player at the position across all 12 teams that week (blank = 0):
   - QB: 12th-best QB. RB: 24th-best RB. WR: 36th-best WR. TE: 12th-best TE (12 teams times the slots).
   - FLEX: drop the top 24 RBs, top 36 WRs, and top 12 TEs; the bar is the 12th-best RB, WR, or TE left.
   Every RB slot uses the RB bar, and every WR slot the WR bar.
3. Outcomes, one per slot and week:
   - **Empty**: no player projected above 0 fits the slot.
   - **Below bar**: the starter's projection is strictly less than the bar.
   - **OK**: at or above the bar (not listed).
4. Free agents (only if a file with `player, pos, espn_w<week>` for both weeks is given): for each position
   with a hole (FLEX: RB, WR, or TE), rank free agents by their two-week projected sum. Outcomes:
   - **Block candidate**: the best leads the next best by 3.0 points or more (checklist item 4's block rule).
   - **No block**: the lead is under 3.0.
   - **No comparison**: only one free agent at the position (lead can't be judged), or none.
   Free-agent weekly projections aren't on file in this repo yet, so this part can't run on live data.

The ESPN file has no K or D/ST rows, so this tool checks skill slots only. Check the opponent's D/ST and
kicker by hand.

<!-- results:start -->
<!-- results:end -->
