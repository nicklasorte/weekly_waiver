# Playoff-weeks run prompt (Weeks 13–17)

Paste into the Tuesday claims and Wednesday sweep runs from Week 13 on. It adds the repo's playoff tools to the existing `ncfom-waiver-report` skill; it doesn't replace it.

---

Run the NCFOM waiver report for Always Call Tails (team 7), playoff mode. Plan for winning the championship, not for this week alone.

1. **Refresh data.** Pull the live ESPN roster and free agents (skill-player positions, 0.5% owned or more, with injury status). Save the free agents as `data/history/league/free_agents_<season>_wk<NN>.csv` with columns `name, position, espn_status, pct_owned, injury_status`, and update `data/roster.yaml`. In the repo, run `make data`, `make panel`, `python -m src.points_lab refresh`, and `python -m src.availability refresh-injuries <season>` (this week's injury reports; game statuses for Sunday teams post on Friday, so a Tuesday or Wednesday run sees practice status only).
2. **Playoff board.** Run `make playoffs SEASON=<season> WEEK=<last completed week> AVAILABLE=<free agent file>`. Default method `shrunk_ppg` (chosen by the 2022–2025 backtest; the model projection lost in the 2023–2025 check, so don't switch it). Report:
   - every free agent with gain above zero, with the drop it implies, and
   - the insurance board: for each starter, the weighted points lost if he's out, the best free-agent fix, his chance to play next week (`p_play_next`), and `risk_weighted_loss`. Insure the top of that list first. Next week's chance is a proxy for the playoffs, not a playoff forecast.
   If no free agent has gain above zero, say so plainly and don't spend waiver priority on skill-player depth.
3. **Ranges.** Run `python -m src.points_lab run hgb_all_vegas`, then `python -m src.points_lab ranges --season <season> --week <last completed week>`. Each player gets a chance to play next week (`p_play`, validated in round-3 E2), his injury and practice status, expected points (`exp_next` = chance × median), a next-game 80% range, and a two-week range. Flag anyone under 0.85 to play. Also pull ESPN's projections for the roster for the target week, save them as `data/history/league/espn_proj_<season>_wk<NN>.csv` (columns `name, proj`), and pass `--espn <file>` to get `espn_proj` and `blend` (the average of ours and ESPN's, which beat ESPN on points in round-3 E1; blank when ESPN projects 0). ESPN's projection still sets lineup order (round-3 E7: it set better lineups than our model); use `blend`, `exp_next`, and the ranges to break close calls and to see who might sit. When two players are within 1 point at the median, show both ranges and say which one you'd start and why; don't present that tie-break as tested.
4. **D/ST and K.** These aren't in the repo models. Use opponent implied total (the one signal that tested real in this league) from the week's betting lines. Name the best available D/ST for the next playoff week.
5. **Report.** Save the report to the project as `ncfom-reports_<season>-wk<NN>-<day>-playoffs.md`, with every number traced to a repo output file or a named source. Place no claims, adds, drops, or lineup changes without my explicit approval.
