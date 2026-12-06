# Review rules

Rules for anyone reviewing or changing this repo, human or agent. Each one comes from a finding that showed up in more than one review. The reviews are in [docs/plans_and_reviews.md](docs/plans_and_reviews.md) and [reviews/red-team/](reviews/red-team/).

## 1. Every decision clears the bar on ESPN's projections too

Any rule that recommends a move from our projection (a trade, a claim, a start) must also clear its bar when ESPN's projection is used for the same players. Report both numbers, and count the players with no ESPN number.

ESPN sets better lineups than our model (round-3 E7), and the other managers see ESPN's numbers. A recommendation that passes only on ours rests on the projection most likely to be wrong. Two reviews found one: the Emmett Johnson projection in review 5, and the Matthew Golden projection in the Nov 28 red team review (RT-17).

Check: `src/trades.py` reports `my_gain_espn` and `their_gain_espn` and lists a trade only if both views pass (`tests/test_review6.py`, `EspnView`).

## 2. One function defines "last completed week"

Live code gets the last completed week from `src.availability.last_completed_week`: the latest regular-season week in which every game has a final score, and never later than the latest week in the stats frame. Don't write another definition. Code that plans a later week stops with an error instead of guessing.

Reviews 4 and 5 and the Nov 28 red team each found a timing bug at this boundary (RT-04, RT-18). `src.points_lab.last_complete_week` still filters the training panel by game date; it's the one other definition, and it must not be used for live targets.

Check: `tests/test_review6.py`, `GamesAheadOfFrame` and `GuardBoundary`.

## 3. A bye is not an injury

A player whose NFL team doesn't play counts as 0 for that week, and he's listed apart from injury risks. Don't feed a bye into a risk, a chance to play, or an insurance order (RT-20, RT-22).

## 4. Numbers in docs come from files

A count, rate, or percentage in a doc must be written by a script from a result file, or carry the file it came from. A number with neither is removed, not kept as background (RT-25, RT-28).

## 5. A registered rule must be passable by a correct model

Before registering a rule, run a correct model (simulated, or a known effect) through it and confirm it passes, and count the seasons or units that can actually differ. A rule that a perfect model fails most of the time, or that needs more differing cases than the data has, says nothing when a real model fails it.

Three reviews found rules like this: the Questionable calibration bins (a perfectly calibrated model passes 19.6% of the time), improvement #6 (1 of 18 lineups differed against a minimum of 6), and #3 (2023 couldn't differ). See `reviews/red-team/2026-11-28-gaps.md`, RT-51 and RT-54.

## 6. A rebuilt number matches the platform's own number before it's used

When code rebuilds a number that ESPN also reports (a team's live score, live projection, or win probability), it compares the two for every team on every run, writes the gaps to a file, and flags any gap over a set limit. Don't publish or plot the rebuilt number until that check has run.

The live Week 13 model added each D/ST's full projection on top of ESPN's +10 kickoff credit and overstated two teams by 7 to 9 points; a per-team comparison with ESPN's `totalProjectedPointsLive` would have caught it on the first run (`reviews/red-team/2026-12-06-live13.md`, RT-01). Rule 1 is the same idea for decisions.

Check: `playoff_race/live13/check_formula_vs_espn.csv` (limit 2 points) and `tests/test_live13.py`, `test_formula_matches_espn_team_projection`.

