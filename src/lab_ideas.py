"""Registered ideas for the points-prediction lab. Add yours at the bottom.

Each idea gets `train` (all seasons before the test season) and `test` (one
season) and returns one prediction per test row. Columns available: see
src/points_lab.py build_frame() -- points history (last, mean, roll3/5,
ewm2/4/8, sd, g, prev_ppg), usage (u3_* = last 3 games, us_* = season to date),
the panel's shrunk shares (eb_tgt_share, eb_car_share, kal_role, wopr_opp,
neutral_opp), and Vegas implied team totals (imp_now this week, imp_next for the
game being predicted).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.points_lab import MIN_GAMES, POSITIONS, USAGE, idea


def _rows(train: pd.DataFrame) -> pd.DataFrame:
    return train[train["y"].notna() & (train["g"] >= MIN_GAMES)]


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------

@idea("position_mean", "null model: average next-game points for the position in training seasons")
def _(train, test):
    m = _rows(train).groupby("position")["y"].mean()
    return test["position"].map(m).to_numpy()


for _col, _desc in [("last", "last game's points"), ("mean", "season-to-date average"),
                    ("roll3", "average of the last 3 games"), ("roll5", "average of the last 5 games"),
                    ("ewm2", "exponentially weighted average, half-life 2 games"),
                    ("ewm4", "exponentially weighted average, half-life 4 games"),
                    ("ewm8", "exponentially weighted average, half-life 8 games")]:
    idea(_col, _desc)(lambda train, test, c=_col: test[c].to_numpy())


def _shrink(train, test, col, prior_col=None):
    """col shrunk toward a prior by k games of weight, k picked on training seasons."""
    tr = _rows(train)

    def prior(df):
        pm = tr.groupby("position")["y"].mean()
        p = df["position"].map(pm)
        if prior_col is not None:
            p = df[prior_col].where(df[prior_col].notna(), p)
        return p

    best_k, best = 0.0, np.inf
    for k in (0, 1, 2, 3, 4, 6, 8, 12):
        est = (tr["g"] * tr[col] + k * prior(tr)) / (tr["g"] + k)
        mae = (tr["y"] - est).abs().mean()
        if mae < best:
            best_k, best = k, mae
    return ((test["g"] * test[col] + best_k * prior(test)) / (test["g"] + best_k)).to_numpy()


@idea("shrunk_mean", "season average shrunk toward the position average (k tuned on training seasons)")
def _(train, test):
    return _shrink(train, test, "mean")


@idea("shrunk_ewm4", "half-life-4 average shrunk toward the position average")
def _(train, test):
    return _shrink(train, test, "ewm4")


@idea("shrunk_prev", "season average shrunk toward the player's previous-season average (position average if none)")
def _(train, test):
    return _shrink(train, test, "mean", prior_col="prev_ppg")


@idea("shrunk_ewm4_prev", "half-life-4 average shrunk toward the previous-season average")
def _(train, test):
    return _shrink(train, test, "ewm4", prior_col="prev_ppg")


# --------------------------------------------------------------------------
# fitted models (one per position)
# --------------------------------------------------------------------------

POINTS_F = ["last", "mean", "roll3", "ewm4", "sd", "g"]
USAGE_F = [f"u3_{c}" for c in USAGE] + [f"us_{c}" for c in USAGE] + ["eb_tgt_share", "eb_car_share", "kal_role", "neutral_opp"]
PRIOR_F = ["prev_ppg", "prev_g"]
VEGAS_F = ["imp_next"]


def _fit_per_position(train, test, features, make):
    tr = _rows(train)
    out = pd.Series(np.nan, index=test.index)
    for pos in POSITIONS:
        a, b = tr[tr["position"] == pos], test[test["position"] == pos]
        if a.empty or b.empty:
            continue
        # A column with no training values (e.g. prev_ppg when 2022 is the only
        # training season) carries nothing; drop it rather than let the fit fail.
        f = [c for c in features if a[c].notna().any()]
        model = make()
        model.fit(a[f], a["y"])
        out.loc[b.index] = model.predict(b[f])
    return out.to_numpy()


def _ridge():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-2, 3, 12)))


def _hgb(loss="absolute_error"):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return lambda: HistGradientBoostingRegressor(loss=loss, max_depth=3, max_iter=300, learning_rate=0.05,
                                                 min_samples_leaf=40, random_state=0)


for _name, _feats, _desc in [
    ("ridge_points", POINTS_F, "ridge on points history only"),
    ("ridge_usage", USAGE_F, "ridge on usage only (snaps, targets, carries, shares)"),
    ("ridge_points_usage", POINTS_F + USAGE_F, "ridge on points history + usage"),
    ("ridge_all", POINTS_F + USAGE_F + PRIOR_F, "ridge on points + usage + previous season"),
    ("ridge_all_vegas", POINTS_F + USAGE_F + PRIOR_F + VEGAS_F, "ridge_all + Vegas implied team total for the game"),
]:
    idea(_name, _desc)(lambda train, test, f=_feats: _fit_per_position(train, test, f, _ridge))

for _name, _feats, _desc in [
    ("hgb_points_usage", POINTS_F + USAGE_F, "gradient boosting (MAE loss) on points + usage"),
    ("hgb_all", POINTS_F + USAGE_F + PRIOR_F, "gradient boosting on points + usage + previous season"),
    ("hgb_all_vegas", POINTS_F + USAGE_F + PRIOR_F + VEGAS_F, "hgb_all + Vegas implied team total"),
]:
    idea(_name, _desc)(lambda train, test, f=_feats: _fit_per_position(train, test, f, _hgb()))


@idea("hgb_all_vegas_sq", "hgb_all_vegas with squared-error loss (predicts the mean, not the median)")
def _(train, test):
    return _fit_per_position(train, test, POINTS_F + USAGE_F + PRIOR_F + VEGAS_F, _hgb("squared_error"))


@idea("ens_ridge_hgb", "average of ridge_all_vegas and hgb_all_vegas")
def _(train, test):
    f = POINTS_F + USAGE_F + PRIOR_F + VEGAS_F
    return (_fit_per_position(train, test, f, _ridge) + _fit_per_position(train, test, f, _hgb())) / 2


# --------------------------------------------------------------------------
# add new ideas below
# --------------------------------------------------------------------------

@idea("shrunk_ewm4_prev_median", "EXPLORATORY: shrunk_ewm4_prev scaled per position to minimize MAE on training seasons (tests how much of boosting's MAE edge is median-vs-mean)")
def _(train, test):
    tr = _rows(train)
    base_tr, base_te = _shrink(train, tr, "ewm4", prior_col="prev_ppg"), _shrink(train, test, "ewm4", prior_col="prev_ppg")
    out = pd.Series(base_te, index=test.index)
    for pos in POSITIONS:
        m = (tr["position"] == pos).to_numpy()
        grid = np.linspace(0.6, 1.2, 61)
        c = grid[np.argmin([np.abs(tr["y"].to_numpy()[m] - g * base_tr[m]).mean() for g in grid])]
        out[test["position"] == pos] *= c
    return out.to_numpy()


@idea("hgb_all_vegas_rbv", "hgb_all_vegas, plus for RBs the carry share vacated by a teammate reported Out/Doubtful (round-3 E6)")
def _(train, test):
    f = POINTS_F + USAGE_F + PRIOR_F + VEGAS_F
    out = pd.Series(_fit_per_position(train, test, f, _hgb()), index=test.index)
    rb_tr, rb_te = train[train["position"] == "RB"], test[test["position"] == "RB"]
    if not rb_te.empty:
        out.loc[rb_te.index] = _fit_per_position(rb_tr, rb_te, f + ["vacated_report"], _hgb())[
            np.flatnonzero((rb_te["position"] == "RB").to_numpy())]
    return out.to_numpy()


XFP_F = ["us_xfp", "u3_xfp", "us_tdoe"]
HVT_F = ["us_hvt_share", "u3_hvt_share"]


def _rbv_plus(train, test, extra_all, extra_rb):
    """hgb_all_vegas_rbv with extra features for every position and/or RBs only."""
    f = POINTS_F + USAGE_F + PRIOR_F + VEGAS_F
    out = pd.Series(_fit_per_position(train, test, f + extra_all, _hgb()), index=test.index)
    rb_tr, rb_te = train[train["position"] == "RB"], test[test["position"] == "RB"]
    if not rb_te.empty:
        out.loc[rb_te.index] = _fit_per_position(rb_tr, rb_te, f + extra_all + ["vacated_report"] + extra_rb, _hgb())
    return out.to_numpy()


@idea("hgb_rbv_xfp", "X1: hgb_all_vegas_rbv plus play-level expected points (season, last 3) and TDs over expected")
def _(train, test):
    return _rbv_plus(train, test, XFP_F, [])


@idea("hgb_rbv_hvt", "X2: hgb_all_vegas_rbv plus, for RBs, share of team high-value touches (targets + carries inside the 10)")
def _(train, test):
    return _rbv_plus(train, test, [], HVT_F)


@idea("hgb_rbv_gl", "G1: hgb_all_vegas_rbv plus, for RBs, share of team carries inside the 5 (season, last 3)")
def _(train, test):
    return _rbv_plus(train, test, [], ["us_gl_share", "u3_gl_share"])


@idea("hgb_all_vegas_rbv_vt", "hgb_all_vegas_rbv plus, for WR and TE, the target share of teammates reported Out for the next game (docs/rules/vacated_targets.md)")
def _(train, test):
    from src.round3 import teammate_vacated_targets
    out = pd.Series(_rbv_plus(train, test, [], []), index=test.index)
    f = POINTS_F + USAGE_F + PRIOR_F + VEGAS_F + ["vacated_tgt"]
    vt_tr, vt_te = teammate_vacated_targets(train), teammate_vacated_targets(test)
    for pos in ("WR", "TE"):
        tr, te = train[train["position"] == pos], test[test["position"] == pos]
        if not te.empty:
            out.loc[te.index] = _fit_per_position(tr.assign(vacated_tgt=vt_tr.loc[tr.index]),
                                                  te.assign(vacated_tgt=vt_te.loc[te.index]), f, _hgb())
    return out.to_numpy()


ROUTE_F = ["us_route_share", "u3_route_share", "us_tprr", "u3_tprr", "us_yprr", "u3_yprr"]


@idea("hgb_rbv_routes", "Improvement #7: hgb_all_vegas_rbv plus route share, targets per route and yards per route for WR and TE")
def _(train, test):
    out = pd.Series(_rbv_plus(train, test, [], []), index=test.index)
    f = POINTS_F + USAGE_F + PRIOR_F + VEGAS_F + ROUTE_F
    for pos in ("WR", "TE"):
        tr, te = train[train["position"] == pos], test[test["position"] == pos]
        if not te.empty:
            out.loc[te.index] = _fit_per_position(tr, te, f, _hgb())
    return out.to_numpy()
