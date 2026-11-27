# Playoff-weeks run prompt (Weeks 13–17)

Paste into the Tuesday claims and Wednesday sweep runs from Week 13 on. It adds the repo's playoff tools to the existing `ncfom-waiver-report` skill; it doesn't replace it.

---

Run the NCFOM waiver report for Always Call Tails (team 7), playoff mode. Plan for winning the championship, not for this week alone.

1. **Refresh data.** Pull the live ESPN roster and free agents (skill-player positions, 0.5% owned or more, with injury status). Save the free agents as `data/history/league/free_agents_<season>_wk<NN>.csv` with columns `name, position, espn_status, pct_owned, injury_status`, and update `data/roster.yaml`. In the repo, run `make data`, `make panel`, and `python -m src.points_lab refresh`.
2. **Playoff board.** Run `make playoffs SEASON=<season> WEEK=<last completed week> AVAILABLE=<free agent file>`. Default method `shrunk_ppg` (chosen by the 2022–2025 backtest; the model projection lost in the 2023–2025 check, so don't switch it). Report:
   - every free agent with gain above zero, with the drop it implies, and
   - the insurance board: for each starter, the weighted points lost if he's out and the best free-agent fix.
   If no free agent has gain above zero, say so plainly and don't spend waiver priority on skill-player depth.
3. **Ranges.** Run `python -m src.points_lab run hgb_all_vegas`, then `python -m src.points_lab ranges --season <season> --week <last completed week>`. Use the medians to set the lineup. When two players are within 1 point at the median, show both ranges and say which one you'd start and why; don't present that tie-break as tested.
4. **D/ST and K.** These aren't in the repo models. Use opponent implied total (the one signal that tested real in this league) from the week's betting lines. Name the best available D/ST for the next playoff week.
5. **Report.** Save the report to the project as `ncfom-reports_<season>-wk<NN>-<day>-playoffs.md`, with every number traced to a repo output file or a named source. Place no claims, adds, drops, or lineup changes without my explicit approval.
