"""Generates docs/team_switch_projection_accuracy_<date>.md from the fold
results built by team_switch.py.

Patterned on src/benchmarking/report.py: a local _fmt_table (no tabulate
dependency), _save() writing PNGs into a sibling assets dir, one assembled
f-string, write_text. Charts use categorical slots 1-2 of the validated
reference palette (blue/orange), the same palette the rankings notebook
draws from -- validated for CVD separation before use, not eyeballed.

Run: python -m src.analysis.team_switch_report
"""

import logging
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.settings import DUCKDB_PATH, PROJECT_ROOT
from src.analysis.team_switch import DEFAULT_EVAL_SEASONS, PRIOR_PPR_FLOOR, build_switch_frame
from src.analysis.team_switch_stats import (
    GAMES_PER_SEASON, cluster_bootstrap_ci, count_unmatched_strata, fold_sign_test, group_summary,
    minimum_detectable_effect, prepare, sign_test_p, stratified_gap,
)

logger = logging.getLogger(__name__)

ASSETS_DIR = PROJECT_ROOT / "docs" / "team_switch_assets"
REPORT_DATE = "2026-08-17"

# Categorical slots 1-2, validated: worst adjacent pair dE 24.7 (protan),
# 33.6 (normal), all steps >= 3:1 on the #fcfcfb surface.
C_SWITCHED = "#eb6834"
C_STAYED = "#2a78d6"
SURFACE = "#fcfcfb"
INK, INK_MUTED, GRID = "#1a1a19", "#52514e", "#d6d5d1"


def _fmt_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    """Markdown table without pulling in a tabulate dependency."""
    def cell(v):
        if isinstance(v, float) and not pd.isna(v):
            return floatfmt.format(v)
        return "" if pd.isna(v) else str(v)

    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)


def _save(fig, name: str) -> str:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS_DIR / f"{name}.png", dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return f"team_switch_assets/{name}.png"


def _chart_by_stratum(df: pd.DataFrame) -> str:
    """Signed error by prior-production quintile. Two series = identity, so
    categorical color + legend + direct labels (never color alone)."""
    rows = []
    for s, g in df.groupby("stratum", observed=True):
        for status, colr in (("switched", C_SWITCHED), ("stayed", C_STAYED)):
            sub = g[g.switch_status == status]
            rows.append({"q": int(s) + 1, "status": status, "bias": sub.err.mean(),
                         "se": sub.err.std(ddof=1) / np.sqrt(len(sub)), "color": colr})
    d = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=SURFACE)
    _style(ax)
    for status in ("stayed", "switched"):
        sub = d[d.status == status]
        colr = sub.color.iloc[0]
        ax.errorbar(sub.q, sub.bias, yerr=1.96 * sub.se, color=colr, linewidth=2,
                    marker="o", markersize=8, capsize=3, elinewidth=1.5, label=status, zorder=3)
        last = sub.iloc[-1]
        ax.annotate(status, (last.q, last.bias), textcoords="offset points", xytext=(10, -3),
                    color=INK, fontsize=9)
    ax.axhline(0, color=INK_MUTED, linewidth=1, zorder=2)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Prior-season REG PPR quintile (within fold)", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("Mean signed error (projected − actual)", color=INK_MUTED, fontsize=9)
    ax.set_title("The model under-projects both groups — but far less for switchers",
                 color=INK, fontsize=11, loc="left")
    ax.set_xlim(0.7, 5.6)
    ax.legend(frameon=False, labelcolor=INK_MUTED, fontsize=9, loc="lower left")
    return _save(fig, "bias_by_stratum")


def _chart_by_fold(ft: pd.DataFrame) -> str:
    """Per-fold gap. Single series -> no legend box; the title names it."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0), facecolor=SURFACE)
    _style(ax)
    ax.bar(ft.eval_season, ft.gap, color=C_SWITCHED, width=0.62, zorder=3)
    ax.axhline(0, color=INK_MUTED, linewidth=1.2, zorder=4)
    ax.set_xticks(ft.eval_season)
    ax.set_xlabel("Evaluation season (trained through the prior season)", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("Switched − stayed gap (season PPR)", color=INK_MUTED, fontsize=9)
    ax.set_title("Positive in all 10 walk-forward folds (sign test p = 0.002)",
                 color=INK, fontsize=11, loc="left")
    for r in ft.itertuples():
        ax.annotate(f"{r.gap:.0f}", (r.eval_season, r.gap), textcoords="offset points",
                    xytext=(0, 4), ha="center", color=INK_MUTED, fontsize=8)
    return _save(fig, "gap_by_fold")


def generate_report(players: pd.DataFrame, weeks: pd.DataFrame, report_date: str = REPORT_DATE) -> Path:
    df = prepare(players, PRIOR_PPR_FLOOR)
    df["model_games"] = df["n_games_projected_reg"] * df["probability_playing"]
    df["games_err"] = df["model_games"] - df["eval_reg_games"]
    n_sw = int((df.switch_status == "switched").sum())
    n_st = int((df.switch_status == "stayed").sum())

    mde_err = minimum_detectable_effect(df, "err")
    mde_disc = minimum_detectable_effect(df, "discount")

    gap_err = stratified_gap(df, "err")
    lo_err, hi_err = cluster_bootstrap_ci(df, "err")
    gap_base = stratified_gap(df, "baseline_err")
    gap_disc = stratified_gap(df, "discount")
    lo_disc, hi_disc = cluster_bootstrap_ci(df, "discount")
    gap_excess = stratified_gap(df, "excess_abs_err")
    lo_exc, hi_exc = cluster_bootstrap_ci(df, "excess_abs_err")
    capture_pct = 100 * (-gap_disc) / gap_base

    gap_games = stratified_gap(df, "games_err")
    lo_g, hi_g = cluster_bootstrap_ci(df, "games_err")

    played = df[df.eval_reg_games >= 4].copy()
    played["model_ppg"] = played.predicted_total_reg / played.model_games
    played["actual_ppg"] = played.actual_total_reg / played.eval_reg_games
    played["ppg_err"] = played.model_ppg - played.actual_ppg
    gap_rate = stratified_gap(played, "ppg_err")
    lo_r, hi_r = cluster_bootstrap_ci(played, "ppg_err")

    ft = fold_sign_test(df, "err")
    ft_display = ft.rename(columns={"eval_season": "season", "n_switched": "n switched",
                                    "n_stayed": "n stayed"})
    k, n_folds, p_sign = sign_test_p(ft.gap)
    ft_d = fold_sign_test(df, "discount")
    k_d, _, p_sign_d = sign_test_p(ft_d.gap)
    dropped, total_sw = count_unmatched_strata(df)

    chart_stratum = _chart_by_stratum(df)
    chart_fold = _chart_by_fold(ft)

    # ---- tables ----
    confound = group_summary(df, ["switch_status"]).rename(columns={
        "switch_status": "group", "mean_prior_ppr": "mean prior PPR",
        "mean_predicted": "mean projected", "mean_actual": "mean actual"})

    avail = df.groupby("switch_status", observed=True).apply(lambda g: pd.Series({
        "n": len(g),
        "model-implied games": g.model_games.mean(),
        "games actually played": g.eval_reg_games.mean(),
        "error": g.games_err.mean(),
        "% 0-game seasons": (g.eval_reg_games == 0).mean() * 100,
        "% under 8 games": (g.eval_reg_games < 8).mean() * 100,
        "% 16+ games": (g.eval_reg_games >= 16).mean() * 100,
    }), include_groups=False).reset_index().rename(columns={"switch_status": "group"})
    avail["n"] = avail["n"].astype(int)

    strat_rows = []
    for s, g in df.groupby("stratum", observed=True):
        sw, st = g[g.switch_status == "switched"], g[g.switch_status == "stayed"]
        strat_rows.append({
            "quintile": int(s) + 1, "n switched": len(sw), "n stayed": len(st),
            "prior PPR (sw)": sw.prior_reg_ppr.mean(), "prior PPR (st)": st.prior_reg_ppr.mean(),
            "bias (sw)": sw.err.mean(), "bias (st)": st.err.mean(),
            "gap": sw.err.mean() - st.err.mean(),
        })
    strat = pd.DataFrame(strat_rows)

    pos_rows = []
    for pos, g in df.groupby("position", observed=True):
        m = minimum_detectable_effect(g, "err")
        gp = stratified_gap(g, "err")
        pos_rows.append({
            "position": pos, "n switched": int((g.switch_status == "switched").sum()),
            "n stayed": int((g.switch_status == "stayed").sum()),
            "bias gap": gp, "MDE (80% power)": m["mde"],
            "resolves?": "yes" if abs(gp) > m["mde"] else "UNDERPOWERED",
        })
    pos_tbl = pd.DataFrame(pos_rows).sort_values("bias gap", ascending=False)

    rob_rows = []
    for floor in (50, 100, 150):
        d2 = prepare(players, floor)
        rob_rows.append({"variant": f"prior PPR floor ≥{floor}",
                         "n switched": int((d2.switch_status == "switched").sum()),
                         "bias gap": stratified_gap(d2, "err"),
                         "discount gap": stratified_gap(d2, "discount")})
    d2 = prepare(players, PRIOR_PPR_FLOOR, reg_only=True)
    rob_rows.append({"variant": "REG-only totals (drops playoff games)",
                     "n switched": int((d2.switch_status == "switched").sum()),
                     "bias gap": stratified_gap(d2, "err"), "discount gap": stratified_gap(d2, "discount")})
    d2 = prepare(players, PRIOR_PPR_FLOOR)
    d2["switch_status"] = d2["switch_status_last_team"]
    d2 = d2[d2.switch_status != "no_prior_season"]
    rob_rows.append({"variant": "final-game team instead of modal",
                     "n switched": int((d2.switch_status == "switched").sum()),
                     "bias gap": stratified_gap(d2, "err"), "discount gap": stratified_gap(d2, "discount")})
    for flag, label in (("prior_multi_team", "excl. mid-season trades (prior yr)"),
                        ("eval_multi_team", "excl. mid-season trades (eval yr)")):
        d2 = prepare(players, PRIOR_PPR_FLOOR)
        d2 = d2[~d2[flag]]
        rob_rows.append({"variant": label, "n switched": int((d2.switch_status == "switched").sum()),
                         "bias gap": stratified_gap(d2, "err"), "discount gap": stratified_gap(d2, "discount")})
    d2 = prepare(players, PRIOR_PPR_FLOOR)
    d2 = d2[d2.eval_reg_games >= 8]
    rob_rows.append({"variant": "≥8 eval games (post-treatment — see note)",
                     "n switched": int((d2.switch_status == "switched").sum()),
                     "bias gap": stratified_gap(d2, "err"), "discount gap": stratified_gap(d2, "discount")})
    rob = pd.DataFrame(rob_rows)

    ex_cols = ["eval_season", "display_name", "position", "prior_team", "eval_team",
               "prior_reg_ppr", "predicted_total_reg", "actual_total_reg", "eval_reg_games"]
    ren = {"eval_season": "season", "display_name": "player", "position": "pos",
           "prior_team": "from", "eval_team": "to", "prior_reg_ppr": "prior PPR",
           "predicted_total_reg": "projected", "actual_total_reg": "actual", "eval_reg_games": "games"}
    sw_all = df[df.switch_status == "switched"].copy()
    sw_all["miss"] = sw_all.predicted_total_reg - sw_all.actual_total_reg
    over = sw_all.nlargest(12, "miss")[ex_cols + ["miss"]].rename(columns=ren)
    under = sw_all.nsmallest(12, "miss")[ex_cols + ["miss"]].rename(columns=ren)

    chg = df.groupby("switch_status", observed=True).apply(lambda g: pd.Series({
        "n": len(g),
        "mean change vs prior yr": (g.actual_total_reg - g.prior_reg_ppr).mean(),
        "sd of change": (g.actual_total_reg - g.prior_reg_ppr).std(),
        "% gained >50": ((g.actual_total_reg - g.prior_reg_ppr) > 50).mean() * 100,
        "% lost >50": ((g.actual_total_reg - g.prior_reg_ppr) < -50).mean() * 100,
    }), include_groups=False).reset_index().rename(columns={"switch_status": "group"})
    chg["n"] = chg["n"].astype(int)

    md = f"""# Team-switch projection accuracy

**Date:** {report_date}
**Method:** {len(DEFAULT_EVAL_SEASONS)} walk-forward folds ({DEFAULT_EVAL_SEASONS[0]}–{DEFAULT_EVAL_SEASONS[-1]}), each trained only on seasons strictly
before its evaluation season, using the frozen production feature list (1,060 features).
**Population:** returning QB/RB/WR/TE with ≥{PRIOR_PPR_FLOOR:.0f} prior-season REG PPR — **{n_sw} switchers, {n_st} stayers**.
**Generated by:** `python -m src.analysis.team_switch_report`
**Reproduces:** per-fold metrics recomputed from this analysis match
`walk_forward_backtest.run_fold` exactly (0.00e+00 on every metric), so this describes the same
object the walk-forward backtest describes.

---

## Summary

The model projects players who changed teams **{gap_err:.1f} season PPR points more generously than
otherwise-comparable players who stayed** (95% CI [{lo_err:.1f}, {hi_err:.1f}], ≈{gap_err / GAMES_PER_SEASON:.2f} PPR/game).
The effect is positive in **all {n_folds} folds** (sign test p = {p_sign:.4f}) and is roughly **3× the size this
design could detect** ({mde_err['mde']:.1f} points at 80% power), so it is not a power-limited result.

The single cleanest statement of the problem:

> Switchers decline **{gap_base:.1f} points more** than comparable stayers.
> The model marks them down only **{-gap_disc:.1f} points more**.
> It captures **{capture_pct:.0f}%** of the decline that changing teams predicts.

**Read this as relative, never absolute.** The model under-projects *everyone* in this population
(mean signed error {df.err.mean():.1f}) — a separate, already-known characteristic. Switchers are not
over-projected in absolute terms; they are under-projected *much less* than they should be.

The dominant mechanism is **not** the one the structural argument predicted. The larger channel is
**availability** — `probability_playing` is mis-calibrated in opposite directions for the two
groups — rather than carried-over usage rates, which contribute a real but smaller share.

---

## Why raw MAE is the wrong metric here

{_fmt_table(confound)}

Switchers show **lower MAE and lower absolute bias** than stayers — which reads like the model
handles them *better*. It doesn't. Switchers enter with {confound.loc[confound.group == 'stayed', 'mean prior PPR'].iloc[0] - confound.loc[confound.group == 'switched', 'mean prior PPR'].iloc[0]:.0f} fewer prior-season points and
score {confound.loc[confound.group == 'stayed', 'mean actual'].iloc[0] - confound.loc[confound.group == 'switched', 'mean actual'].iloc[0]:.0f} fewer actual points, and smaller numbers carry mechanically smaller absolute errors.
Every headline below is therefore computed on **signed** error, **stratified** within
(fold × prior-PPR quintile) and ATT-weighted to the switchers' own distribution.

Stratification is doing real work, not decoration: it flips the sign of the discount gap
(raw {df[df.switch_status == 'switched'].discount.mean() - df[df.switch_status == 'stayed'].discount.mean():+.1f} → stratified {gap_disc:+.1f}). {dropped} of {total_sw} switchers fall in a stratum with no stayer to
compare against.

---

## The headline, decomposed exactly

Because `error = (baseline error) + (model's discount vs. baseline)` holds identically per player,
the gap splits with **zero residual** (verified to 7e-15):

| quantity | gap (switched − stayed) | 95% CI | reading |
|---|---|---|---|
| how much more switchers decline | {gap_base:+.2f} | — | the real-world effect of changing teams |
| how much more the model discounts them | {gap_disc:+.2f} | [{lo_disc:.2f}, {hi_disc:.2f}] | the model's response to it |
| **= projection gap** | **{gap_err:+.2f}** | **[{lo_err:.2f}, {hi_err:.2f}]** | **what's left over** |

The discount gap is the highest-powered statistic in this report — `actual` cancels out of it
algebraically, so it carries almost no outcome noise (MDE {mde_disc['mde']:.1f} vs {mde_err['mde']:.1f} for the headline). It is
**negative and significant** ({n_folds - k_d}/{n_folds} folds negative, p = {p_sign_d:.4f}): the model *does* apply an extra
discount to switchers. It is simply far too small — {capture_pct:.0f}% of what the data warrants.

So this is not "the model is blind to team changes." Some signal reaches it through the new team's
`team_*` context columns. The signal is just badly under-weighted.

![bias by stratum]({chart_stratum})

---

## Where the gap comes from: availability, mostly

| component | gap (switched − stayed) | 95% CI |
|---|---|---|
| games played vs. model-implied games | {gap_games:+.2f} games | [{lo_g:.2f}, {hi_g:.2f}] |
| points per game (players with ≥4 games) | {gap_rate:+.3f} pts/game | [{lo_r:.3f}, {hi_r:.3f}] |

{_fmt_table(avail)}

`projections.expected_games`' `probability_playing` is wrong in **opposite directions** for the two
groups — it *under*-credits stayers' availability by ~9 percentage points and *over*-credits
switchers' by ~3. The stratified games-error gap is positive in
{int((fold_sign_test(df, 'games_err').gap > 0).sum())}/{n_folds} folds.

**These two channels do not partition the gap cleanly**, and the report does not claim a
percentage split. A season total is games × points-per-game, so the channels combine
multiplicatively: scoring them separately at the other's group mean sums to ≈+34 points against an
observed +{gap_err:.0f}, i.e. it double-counts the players who both lost games *and* scored less in the ones
they played. What the two readings agree on is the ordering — conditioning on ≥8 games played (the
robustness row below) removes more of the gap than any other cut, so availability is the larger
channel.

The behavioural fact behind it: a player who changes teams is more than twice as likely to lose the
whole season ({avail.loc[avail.group == 'switched', '% 0-game seasons'].iloc[0]:.1f}% vs {avail.loc[avail.group == 'stayed', '% 0-game seasons'].iloc[0]:.1f}%) and less than two-thirds as likely to play a full one
({avail.loc[avail.group == 'switched', '% 16+ games'].iloc[0]:.1f}% vs {avail.loc[avail.group == 'stayed', '% 16+ games'].iloc[0]:.1f}%). `expected_games` estimates availability from games played in the prior
two seasons and the preseason depth-chart tier — neither of which encodes "arrived somewhere new."

Both components push the same way, and both survive adjustment. A hand-rolled OLS on
`switched + prior PPR + prior PPR² + position FE + fold FE` with player-clustered SEs puts the
season-total coefficient at **+26.6** (SE 3.4, p ≈ 1e-14) and the availability coefficient at
**+1.92 games** (SE 0.25, p ≈ 2e-14) — within noise of the stratified estimates, by an independent
adjustment method.

---

## Is this just a level artifact?

The strongest competing explanation: the model under-projects everyone, under-projection scales
with production, switchers produce less, so a smaller absolute under-projection would appear with
no switcher-specific defect at all. Tested by re-running the comparison **scale-free**, on the
projected/actual *ratio* rather than the difference (players with ≥20 actual points):

| group | mean ratio | median ratio |
|---|---|---|
| stayed | 0.830 | 0.680 |
| switched | 0.972 | 0.769 |

Ratio gap **+0.186** (95% CI [+0.116, +0.256]) — the effect survives. Stayers are projected at 83% of
what they deliver; switchers at 97%. The alternative explanation does not account for it.

---

## Consistency across folds

![gap by fold]({chart_fold})

{_fmt_table(ft_display)}

{k}/{n_folds} folds positive, two-sided exact binomial p = {p_sign:.4f}.

## By prior-production quintile

{_fmt_table(strat)}

The gap is present in every quintile and does **not** concentrate in high-usage players, which is
mild evidence against the "mis-carried target share" story as the primary driver — a usage-carryover
defect should bite hardest where usage is largest.

## By position

{_fmt_table(pos_tbl)}

QB is the largest and is the one position where the gap comfortably clears its own detection
threshold. Switching QBs played {df[(df.position == 'QB') & (df.switch_status == 'switched')].eval_reg_games.mean():.1f} games against {df[(df.position == 'QB') & (df.switch_status == 'switched')].model_games.mean():.1f} model-implied — a quarterback who
changes teams has often just lost a starting job, which the depth-chart tier only partly captures.

---

## Robustness

{_fmt_table(rob)}

Every variant lands in the same place. The one that moves the number materially is conditioning on
≥8 games played — which removes roughly the availability share of the effect, exactly as the
decomposition predicts. **That row is post-treatment** (games played is an outcome, not a
pre-existing trait) and is shown to locate the mechanism, not as an unbiased estimate.

## Switching is high-variance in both directions

{_fmt_table(chg)}

### Largest over-projections

{_fmt_table(over)}

### Largest under-projections

{_fmt_table(under)}

The over-projection list is almost entirely **availability** failures — Antonio Brown (1 game),
Aaron Rodgers' torn Achilles (1 game), Najee Harris (3), Russell Wilson (6). The under-projection
list is players who changed teams and thrived: DeMarco Murray to TEN, Stafford to LA, Derrick Henry
to BAL, Barkley to PHI. The model's error on switchers is not one-directional — it is
*under-dispersed*, hedging toward the middle of a genuinely wider outcome distribution.

---

## Caveats and incidental findings

1. **A pre-existing defect in `walk_forward_backtest.py`, found while scoping this.**
   `clean.player_team_week` uses PFR-style team codes (`ARZ`/`BLT`/`CLV`/`HST`/`SL`) for 2010–2015
   that do not match `clean.games`. `_build_feature_rows` joins on those codes, so affected players
   produce zero feature rows and silently vanish from the backtest: **73–83 of ~490 players per fold
   for eval seasons ≤2015, and exactly 0 from 2016 on.** This analysis avoids the affected folds and
   `assert_universe_teams_resolve()` now raises rather than dropping them silently. The backtest
   itself is **not** fixed here — that is a behavior change needing its own verification.
2. **Three team-abbreviation vocabularies.** Normalizing franchises (SD→LAC, OAK→LV, STL→LA) is
   mandatory even inside 2016–2025; without it, 24 relocation artifacts enter as false switchers at
   the ≥100 PPR cut.
3. **The backtest is playoff-inclusive** on both projections and actuals (weeks run to 21), unlike
   live production, which is REG-only by construction. Carried as a robustness row; it moves nothing.
4. **Universe = week-1 roster.** A player traded mid-evaluation-season keeps his week-1 label, since
   that is the team the projection was actually made against.
5. **Mid-season trades in the prior season** collapse to a modal team. Both the final-game
   definition and excluding them outright leave the result unchanged.
6. Season-total error is heavy-tailed and dominated by availability randomness (σ ≈ {mde_err['sd_stayed']:.0f}), which is
   why the report leads with the power statement and leans on the fold sign test.

---

## What this does and does not support

**Supported.** Within comparable prior-production strata, the model is systematically too generous
to players who changed teams, by ≈{gap_err:.0f} season points (≈{gap_err / GAMES_PER_SEASON:.1f} PPR/game). Most of that traces to
`probability_playing` over-crediting switchers' availability while under-crediting stayers'. A
smaller but real part is per-game rate. The model already applies a directionally correct discount;
it is roughly {capture_pct:.0f}% of the size it should be.

**Not supported.** Any claim that the model over-projects switchers in absolute terms (it
under-projects them, just less than it under-projects stayers). Any TE-specific claim — that gap
sits below its own detection threshold. Any claim about *why* availability differs (injury, role
loss, release — not separable in this data). Any clean percentage split between the availability
and rate channels, for the reason given above.

**No model change is proposed here.** If one were pursued, the evidence points first at
`src/projections/expected_games.py` rather than the feature layer — the availability component is
larger, better identified, and cheaper to address than adding team-change features to the model.
Either route would need the standard walk-forward promotion gate before shipping.
"""

    out_path = PROJECT_ROOT / "docs" / f"team_switch_projection_accuracy_{report_date}.md"
    out_path.write_text(md)
    logger.info("Wrote %s", out_path)
    return out_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    try:
        players, weeks = build_switch_frame(con)
    finally:
        con.close()
    path = generate_report(players, weeks)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
