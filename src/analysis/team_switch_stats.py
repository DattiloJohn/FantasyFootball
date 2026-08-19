"""Statistics for the team-switch analysis, kept separate from the fold
machinery in team_switch.py so they can be exercised on synthetic frames
without a 100-second model run.

The single hardest problem here is a confound, not a computation: switchers
are systematically LOWER-SCORING than stayers (mean prior REG PPR ~162 vs
~199 at the >=100 cut), and low-scoring players have smaller absolute errors
mechanically. A naive MAE comparison therefore reports switchers as MORE
accurately projected while they are simultaneously MORE over-projected --
the exact paradox the scoping probe hit. Everything below exists to avoid
reporting that artifact as a finding:

  * stratify on prior-season production before comparing anything
  * lead with SIGNED error (bias), not MAE
  * carry `discount_gap`, in which `actual` cancels algebraically, as the
    high-power read on the mechanism
  * cluster the bootstrap on player_id, because the same player recurs
    across folds (a stayer in 2019, a switcher in 2025)

Sign convention matches walk_forward_backtest._metrics: err = pred - actual,
so POSITIVE means over-projection.
"""

import numpy as np
import pandas as pd

N_STRATA = 5
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20260817
GAMES_PER_SEASON = 17.0


def assign_strata(df: pd.DataFrame, n_strata: int = N_STRATA) -> pd.Series:
    """Quantile bins of prior-season REG PPR, computed WITHIN each fold so a
    stratum means the same thing across seasons with different scoring
    environments. duplicates='drop' guards the low-floor case where many
    players share a boundary value."""
    def _bin(g):
        try:
            return pd.qcut(g, n_strata, labels=False, duplicates="drop")
        except ValueError:  # too few distinct values in this fold
            return pd.Series(0, index=g.index)

    return df.groupby("eval_season")["prior_reg_ppr"].transform(_bin)


def stratified_gap(df: pd.DataFrame, value_col: str) -> float:
    """ATT-weighted switched-minus-stayed difference in mean `value_col`.

    Direct standardization to the TREATED (switched) distribution: each
    (fold x prior-PPR) stratum contributes in proportion to how many
    switchers it holds, so the answer is "for the switchers we actually
    observed, how much does the model differ from otherwise-comparable
    stayers" -- not a reweighting toward strata dominated by stayers.
    Strata with no stayer to compare against are dropped (they carry no
    contrast); count_unmatched_strata reports how much that discards."""
    num, den = 0.0, 0.0
    for _, g in df.groupby(["eval_season", "stratum"], observed=True):
        sw = g.loc[g.switch_status == "switched", value_col]
        st = g.loc[g.switch_status == "stayed", value_col]
        if len(sw) == 0 or len(st) == 0:
            continue
        num += len(sw) * (sw.mean() - st.mean())
        den += len(sw)
    return num / den if den else float("nan")


def count_unmatched_strata(df: pd.DataFrame) -> tuple[int, int]:
    """(switchers dropped for having no stayer in their stratum, total switchers)."""
    dropped = 0
    for _, g in df.groupby(["eval_season", "stratum"], observed=True):
        n_sw = (g.switch_status == "switched").sum()
        if n_sw and not (g.switch_status == "stayed").any():
            dropped += n_sw
    return dropped, int((df.switch_status == "switched").sum())


def cluster_bootstrap_ci(
    df: pd.DataFrame, value_col: str, n: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED, alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile CI, resampling PLAYERS (not player-seasons) with
    replacement. Clustering matters because a player can appear in several
    folds and his projection errors are correlated across them; treating
    player-seasons as independent would understate the interval.

    Vectorized: drawing a player k times is identical to weighting his rows
    by k, so each replicate is a weighted stratified_gap computed with
    np.bincount rather than a physical concat of ~2,000 frames. Same
    estimator, ~500x faster. _weighted_stratified_gap is checked against
    stratified_gap on unit weights in tests/test_team_switch.py.
    """
    rng = np.random.default_rng(seed)

    # sort=True is load-bearing, not cosmetic: DuckDB does not guarantee row
    # order, and factorize's default first-appearance coding would then map
    # the same seed onto a different set of drawn players from run to run --
    # producing a slightly different CI for identical data. Sorting the
    # cluster keys makes the interval a function of the data alone.
    # Guarded by test_bootstrap_is_invariant_to_row_order.
    codes_player, players = pd.factorize(df["player_id"], sort=True)
    strata_key = df["eval_season"].astype(str) + "|" + df["stratum"].astype(str)
    codes_stratum, strata = pd.factorize(strata_key)
    is_sw = (df["switch_status"] == "switched").to_numpy()
    vals = df[value_col].to_numpy(dtype=float)
    n_strata, n_players = len(strata), len(players)

    stats = np.empty(n, dtype=float)
    for i in range(n):
        draw = rng.integers(0, n_players, size=n_players)
        mult = np.bincount(draw, minlength=n_players).astype(float)
        w = mult[codes_player]
        stats[i] = _weighted_stratified_gap(w, vals, is_sw, codes_stratum, n_strata)

    stats = stats[~np.isnan(stats)]
    return float(np.percentile(stats, 100 * alpha / 2)), float(np.percentile(stats, 100 * (1 - alpha / 2)))


def _weighted_stratified_gap(
    w: np.ndarray, vals: np.ndarray, is_sw: np.ndarray, codes: np.ndarray, n_strata: int,
) -> float:
    """ATT-weighted stratified gap on row weights -- the bincount core of
    both stratified_gap (unit weights) and the bootstrap (draw counts)."""
    w_sw, w_st = w * is_sw, w * ~is_sw
    n_sw = np.bincount(codes, weights=w_sw, minlength=n_strata)
    n_st = np.bincount(codes, weights=w_st, minlength=n_strata)
    s_sw = np.bincount(codes, weights=w_sw * vals, minlength=n_strata)
    s_st = np.bincount(codes, weights=w_st * vals, minlength=n_strata)

    ok = (n_sw > 0) & (n_st > 0)
    if not ok.any():
        return float("nan")
    diff = s_sw[ok] / n_sw[ok] - s_st[ok] / n_st[ok]
    return float((n_sw[ok] * diff).sum() / n_sw[ok].sum())


def minimum_detectable_effect(df: pd.DataFrame, value_col: str, power: float = 0.80) -> dict:
    """What size of gap this design could actually resolve, computed from the
    OBSERVED dispersion rather than assumed. Reported BEFORE the estimate in
    the report, so a null reads as a bound rather than as an absence."""
    sw = df.loc[df.switch_status == "switched", value_col]
    st = df.loc[df.switch_status == "stayed", value_col]
    se = float(np.sqrt(sw.var(ddof=1) / len(sw) + st.var(ddof=1) / len(st)))
    z_power = {0.80: 0.8416, 0.90: 1.2816}[power]
    return {
        "se": se,
        "sd_switched": float(sw.std(ddof=1)),
        "sd_stayed": float(st.std(ddof=1)),
        "ci_half_width": 1.96 * se,
        "mde": (1.96 + z_power) * se,
        "mde_per_game": (1.96 + z_power) * se / GAMES_PER_SEASON,
    }


def group_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """The unadjusted picture -- deliberately including MAE so the report can
    SHOW the confound rather than assert it."""
    out = df.groupby(group_cols, observed=True).apply(
        lambda g: pd.Series({
            "n": len(g),
            "mean_prior_ppr": g.prior_reg_ppr.mean(),
            "mean_predicted": g.predicted_total.mean(),
            "mean_actual": g.actual_total.mean(),
            "bias": g.err.mean(),
            "mae": g.err.abs().mean(),
            "rmse": float(np.sqrt((g.err ** 2).mean())),
        }),
        include_groups=False,
    ).reset_index()
    out["n"] = out["n"].astype(int)
    return out


def fold_sign_test(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Per-fold gaps. With 10 independent folds a consistent sign is strong
    evidence even where the pooled CI is too wide to exclude zero
    (10/10 same-signed ~ p=0.002 two-sided, 9/10 ~ p=0.021)."""
    rows = []
    for season, g in df.groupby("eval_season", observed=True):
        rows.append({
            "eval_season": int(season),
            "n_switched": int((g.switch_status == "switched").sum()),
            "n_stayed": int((g.switch_status == "stayed").sum()),
            "gap": stratified_gap(g, value_col),
        })
    return pd.DataFrame(rows)


def sign_test_p(gaps: pd.Series) -> tuple[int, int, float]:
    """(n_positive, n_total, two-sided exact binomial p) under H0: p=0.5."""
    from scipy.stats import binomtest
    gaps = gaps.dropna()
    k, n = int((gaps > 0).sum()), len(gaps)
    return k, n, float(binomtest(k, n, 0.5).pvalue)


def prepare(players: pd.DataFrame, prior_ppr_floor: float, reg_only: bool = False) -> pd.DataFrame:
    """Restrict to the comparison population and derive the error columns.

    reg_only swaps in regular-season-only predicted/actual totals. The
    backtest is playoff-inclusive on both sides (see team_switch.py), which
    loads extra games onto whichever group makes the playoffs more often --
    a real confounder for this specific question, carried as a robustness
    cut rather than silently chosen.
    """
    pred_col = "predicted_total_reg" if reg_only else "predicted_total"
    actual_col = "actual_total_reg" if reg_only else "actual_total"

    df = players[
        (players.switch_status != "no_prior_season") & (players.prior_reg_ppr >= prior_ppr_floor)
    ].copy()

    df["predicted_total"] = df[pred_col]
    df["actual_total"] = df[actual_col]
    df["err"] = df["predicted_total"] - df["actual_total"]
    df["baseline_err"] = df["baseline_total"] - df["actual_total"]

    # discount: how much the model marks a player DOWN from simply carrying
    # last season forward. `actual` cancels, so this is near-noise-free and
    # is the direct test of whether carried-over usage gets discounted at all.
    df["discount"] = df["predicted_total"] - df["baseline_total"]

    # excess |error| vs the naive baseline, paired within player: isolates
    # model-specific weakness from a group simply being harder to predict.
    df["excess_abs_err"] = df["err"].abs() - df["baseline_err"].abs()

    df["stratum"] = assign_strata(df)
    return df
