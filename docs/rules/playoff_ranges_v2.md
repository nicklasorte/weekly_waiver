# Playoff ranges v2: one widening factor fit on earlier seasons' playoff weeks

Registered Nov 28, 2026, before the method was run. Follows rule #14 in `docs/improvements.md`, which failed: playoff-week-only tier quantiles covered 0.759 on 572 started non-fringe rows (2024–2025) against a 0.77 bar; the current all-week method covered 0.752 (`outputs/experiments/improve/playoff_ranges.json`).

## Why a new method

Rule #14 fit 8 position-by-tier quantile pairs from Week 14+ rows of at most two earlier seasons, so each pair rested on few rows. This method keeps the all-week tier quantiles (fit on every week, as now) and fits only **one number**, a widening factor, on Week 14+ rows. It adds the 2015–2022 replication frame, so the factor rests on thousands of rows instead of hundreds.

## Method

For a test season S:

1. **Base offsets (unchanged):** `tier_quantiles` on all-week eval rows of seasons before S, in the same frame. This is what `ranges` does today: `lo` (10th percentile error) and `hi` (90th) by position and tier.
2. **Calibration rows:** non-fringe (top and starter tier) rows with target week 14 or later, from every earlier season that has base offsets of its own, each scored against offsets fit on the seasons before it in its frame:
   - replication frame (`data/processed/lab_frame_replication_2014_2022.pkl`, `hgb_all_vegas_rbv` predictions from `outputs/experiments/replication_2014_2022/preds/`): seasons 2015–2022 (2014 has no earlier season);
   - main frame: 2024 up to S − 1 (2023 has no earlier main season).
   League starts aren't known before 2023, so calibration rows use the non-fringe tier, not "started".
3. **Score per row:** the smallest factor that covers it. With error e = y − pred: e / hi if e ≥ 0, else e / lo (both lo < 0 < hi; the run stops if any base offset has the wrong sign).
4. **Factor c:** the 80th percentile of those scores, pooled across positions and tiers.
5. **Range:** [pred + c·lo, pred + c·hi]. c > 1 widens; c < 1 narrows.

## Count (before running)

- Calibration rows: replication 2015–2022: 3,208 (373–482 a season; QB 404, RB 999, TE 406, WR 1,399). Main 2024: 449. So c for 2024 rests on 3,208 rows and c for 2025 on 3,657.
- Test rows: rule #14's 572 league-started, non-fringe rows with target week 14+, 2024–2025 (2026 has none yet), built by the same code as `scripts/gap_rule14.py`. The run stops if the count isn't 572.
- Power: with 572 rows and true coverage 0.80, the binomial standard error is 0.017, so the 0.77–0.83 band is about ±1.8 standard errors. A well-calibrated method passes the pooled bar about 93% of the time, ignoring clustering by player. A position with 60 rows has a standard error of 0.052, so 0.70 sits about 2 standard errors below 0.80.

## Rule (same bar as #14)

Pooled 80% coverage on the 572 test rows between 0.77 and 0.83, and no position with 50 or more rows below 0.70.

## Named outcomes

- **PASS:** `ranges` in `src/points_lab.py` scales `q10` and `q90` offsets by c when the target week is 14 or later, test-first. c for 2026 is fit on replication 2015–2022 plus main 2024–2025, written with the result to `outputs/experiments/improve/playoff_ranges_v2.json`, and read by `ranges`. Two-game ranges don't change.
- **FAIL, low:** pooled coverage below 0.77. No change.
- **FAIL, high:** pooled coverage above 0.83. No change.
- **FAIL, position:** pooled coverage in the band, but a position with 50+ rows is below 0.70. No change.
- In every case the weekly prompt keeps or drops "playoff ranges run narrow" based on the outcome.
- Reported alongside, not deciding: c by test season, coverage by season, position, and tier, mean width against the current method, and calibration-row coverage at c.

## Results

<!-- results:start -->
Written by `scripts/playoff_ranges_v2.py` from `outputs/experiments/improve/playoff_ranges_v2.json`.

- **Test rows:** 572.
- **Pooled coverage (decides):** 0.757 (current method 0.752).
- **Outcome:** **FAIL, low.** No change; playoff ranges still run narrow.

| Position | Rows | v2 coverage | Current | v2 mean width | Current width |
|---|---:|---:|---:|---:|---:|
| QB | 65 | 0.723 | 0.723 | 20.0 | 19.8 |
| RB | 192 | 0.724 | 0.719 | 19.1 | 18.9 |
| TE | 71 | 0.803 | 0.803 | 19.1 | 18.9 |
| WR | 244 | 0.779 | 0.770 | 18.9 | 18.7 |

Reported alongside, not deciding:

- Factor for 2024: c = 1.005 from 3208 calibration rows (they cover 0.800 at c).
- Factor for 2025: c = 1.017 from 3657 calibration rows (they cover 0.800 at c).
- Factor for live 2026: c = 1.028 from 4109 rows.
- 2024: 0.761 on 297 rows (current 0.758).
- 2025: 0.753 on 275 rows (current 0.745).
- Tier starter: 0.760 on 229 rows (current 0.751).
- Tier top: 0.755 on 343 rows (current 0.752).
- Mean width: 19.1 points against 18.9.

Added after the run (descriptive, not part of the rule): the current offsets (c = 1) on every non-fringe Week 14+ row, started or not:

- main 2024: 0.739 on 449 rows.
- main 2025: 0.737 on 452 rows.
- replication 2015: 0.807 on 373 rows.
- replication 2016: 0.773 on 374 rows.
- replication 2017: 0.828 on 373 rows.
- replication 2018: 0.772 on 373 rows.
- replication 2019: 0.805 on 369 rows.
- replication 2020: 0.777 on 386 rows.
- replication 2021: 0.788 on 482 rows.
- replication 2022: 0.818 on 478 rows.
<!-- results:end -->

## Reading

- The factor stays close to 1 because the all-week offsets already cover about 80% of Week 14+ rows in the replication seasons. The under-coverage shows up only in the main frame's 2024 and 2025 playoff weeks, started or not. A factor fit mostly on 2015–2022 can't fix a gap those seasons don't have.
- So the narrow playoff ranges are a 2024–2025 problem, not a general Week 14+ effect. Two seasons can't tell a trend from noise, and a fix fit on them alone would be fit on the test rows. No change; ranges in Weeks 14–17 still run narrow, about 0.75 against 0.80.
