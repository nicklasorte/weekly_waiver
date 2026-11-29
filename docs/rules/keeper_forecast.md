# Rival keeper forecast

Registered Nov 28, 2026, before any forecast code or run in this repo. Source: edge gaps plan gap 9 (`docs/edge_gaps_plan.md`) and red team finding RT-44 (`reviews/red-team/2026-11-28-gaps.md`).

## Why

The draft model removes kept players only once keepers are announced. A forecast tells us earlier which players are likely to reach the 2027 pool, and which rounds rivals will give up.

## Data

- **Keepers:** `data/history/league/drafts.csv`, `keeper == 1`: 28 in 2024, 21 in 2025, and 31 in 2026 (80 keepers, 36 team-seasons). 2023 had no keepers.
- **Candidates:** each team's final roster the season before (`rosters_weekly.csv`, scoring period 18 of 2023, 2024, and 2025), minus D/STs and minus players kept the season before (a player can be kept only once). That leaves 171, 151, and 158 candidates (480).
- **Coverage:** all 80 keepers were on their team's final roster the season before. 79 of 80 are candidates; the other is a 2025 repeat keeper. He counts as a miss in every test below.
- **Consensus rank:** that season's preseason FantasyPros overall rank (`preseason_ecr`), joined on ESPN ID; unranked players get 400.
- **Cost:** the round the player was drafted the season before; undrafted players cost Round 15.

## Model

Logistic regression (scikit-learn defaults) on three features: log consensus rank, log cost pick (`(round - 1) * 12 + 6.5`), and an undrafted flag. Each season is scored by a model fit on the other two seasons (leave one season out).

## Test A: keepers found, given the true counts

- For each team, name its `k` candidates with the highest probability, where `k` is the number the team actually kept.
- **Baseline:** each team's `k` candidates with the best consensus rank.
- **Pass:** the forecast names at least 70% of the 80 actual keepers (56 or more) and names more of them than the baseline. A tie with the baseline is a fail.

## Test B: keeper-count model, without the true counts

- **Count model:** each team's predicted count is its candidates' summed probabilities, rounded to the nearest whole number. The forecast names that many candidates per team, highest probability first.
- **Count baseline:** every team keeps the training seasons' mean keepers per team, rounded.
- **Pass:** both of these:
  1. The count model's mean absolute error per team-season (36 team-seasons) is lower than the count baseline's. A tie is a fail.
  2. With the predicted counts, the forecast names at least 60% of the 80 actual keepers (recall), and at least 60% of the players it names are actual keepers (precision).

## Outcomes

- **A and B pass:** the 2027 forecast (`outputs/draft/rival_keepers_2027.csv`) names predicted keepers per team with the count model.
- **A passes, B fails:** the 2027 file lists each candidate's probability, and the predicted-keeper flag is left out. Expected counts are shown but labeled as failing their test.
- **A fails:** the 2027 file is still written, with its status marked as a failed backtest. Nothing downstream uses it.

## Applying it to 2027

- Candidates: `data/history/league/rosters_live_2026_wk13.csv` (Week 13 rosters, so later waiver moves are missing), minus D/STs, players kept in 2026, and team 7.
- Consensus rank: the interim 2027 board (`interim_2027`, the Nov 27, 2026 FantasyPros dynasty consensus), which stands in for July's redraft ranks. The model was fit on redraft ranks, so this is a mismatch until July.
- The model is refit on all three seasons. Predicted keeper sets get their cost rounds from `keeper_cost_rounds` (a team's second undrafted keeper costs Round 14).

## Can a correct effect pass?

Gap 9's 70% bar was registered before any run. The red team's exploratory run of this same model, given the true counts, found 58 of 79 (73%) against 43 of 80 for the consensus baseline, so Test A's outcome is partly known in advance. Test B hasn't been run. With 73% recall at the true counts, counts estimated within about one keeper per team should keep recall and precision near 60%, so a working count model can pass, but not by much.

<!-- results:start -->
<!-- results:end -->
