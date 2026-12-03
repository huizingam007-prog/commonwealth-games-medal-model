"""LSDV (least-squares dummy variable) estimation of M1, with a verification
gate proving it reproduces the within (fixed-effects) estimator, and the
>=10 vs >=8 threshold sensitivity comparison.

M1:  share ~ lag1 + host  with country fixed effects entered as explicit 0/1
dummies. The design matrix X is (windows) x (2 + N): lag1, host, and one dummy
per KEPT country, with NO constant term, so all N dummies are estimable and
each reads as that country's own intercept (a level, not a deviation from an
omitted baseline).

    theta_hat = (X'X)^{-1} X'y          solved with a stable lstsq/QR route.

STANDARD ERRORS reuse the pipeline's own finite-sample convention. linearmodels
PanelOLS(entity_effects).fit(cov_type="clustered", cluster_entity=True) forms a
cluster-robust sandwich on the WITHIN-demeaned regressors and within residuals
with a scalar debias of nobs/(nobs - k) where k is the number of REGRESSORS
(2, NOT 2+N) and NO group debias; p-values and CIs then use a t-distribution
with (nobs - 2 - N) residual degrees of freedom. Applying that identical scalar
to the full (2+N)-column LSDV sandwich makes the lag1/host block reproduce the
within clustered SEs to machine precision (Frisch-Waugh-Lovell), which the gate
checks. The same matrix yields the N fixed-effect SEs the within route never
produces directly.

Writes outputs/lsdv_coefficients.json, outputs/lsdv_fixed_effects.csv,
outputs/lsdv_verification.json, outputs/lsdv_sensitivity.json. If the two routes
disagree beyond machine precision the gate FAILS and the script raises rather
than emitting anything downstream can trust.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy import stats

import model_fixes as mf

SEED = 20260719
np.random.seed(SEED)

PANEL_IN = "outputs/model_panel.csv"
HOSTED_IN = "outputs/model_hosted.csv"
REG = ["lag1", "host"]

# Gate tolerance: the task expects agreement at ~1e-12 or smaller. Anything
# above this scream-tests a real discrepancy and STOPS the run.
GATE_TOL = 1e-9


# --------------------------------------------------------------------------
# LSDV design and estimator
# --------------------------------------------------------------------------
def build_design(panel: pd.DataFrame):
    """Return (X, y, countries, cluster_codes). X = [lag1, host, D_1..D_N],
    no constant; one dummy per country, 1 on that country's rows."""
    countries = sorted(panel["country"].unique())
    cidx = {c: j for j, c in enumerate(countries)}
    n, N = len(panel), len(countries)
    X = np.zeros((n, 2 + N))
    X[:, 0] = panel["lag1"].to_numpy(float)
    X[:, 1] = panel["host"].to_numpy(float)
    codes = panel["country"].map(cidx).to_numpy()
    X[np.arange(n), 2 + codes] = 1.0
    y = panel["share"].to_numpy(float)
    return X, y, countries, codes


def lsdv_fit(X, y):
    """Solve theta_hat = (X'X)^{-1} X'y with a stable least-squares route
    (no explicit inverse formed to obtain the point estimates)."""
    theta, _res, rank, _sv = np.linalg.lstsq(X, y, rcond=None)
    return theta, rank


def clustered_cov(X, resid, codes, n_reg=2):
    """Cluster-robust sandwich reproducing linearmodels' PanelOLS clustered
    convention: scale = nobs/(nobs - n_reg), no group debias. Returns the full
    (2+N)x(2+N) covariance; the [:2,:2] block is the within clustered cov."""
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)          # small (2+N) and well-conditioned
    xe = X * resid[:, None]
    meat = np.zeros((k, k))
    for g in np.unique(codes):
        s = xe[codes == g].sum(0)
        meat += np.outer(s, s)
    scale = n / (n - n_reg)                  # pipeline's debias: regressors only
    V = bread @ (scale * meat) @ bread
    return (V + V.T) / 2


# --------------------------------------------------------------------------
# 2022 backtest helper (share scale), used by the sensitivity comparison
# --------------------------------------------------------------------------
def backtest_2022(panel):
    train = panel[panel["year"] <= 2018]
    test = panel[panel["year"] == 2022]
    beta, alpha = mf.within_fit(train, REG)
    yt, yp = [], []
    for _, r in test.iterrows():
        c = r["country"]
        if c not in alpha:
            continue
        yp.append(alpha[c] + np.array([r["lag1"], r["host"]]) @ beta)
        yt.append(r["share"])
    yt, yp = np.array(yt), np.array(yp)
    err = yt - yp
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))


def within_r2(panel):
    dm = panel.copy()
    for c in ("share", "lag1", "host"):
        dm[c + "_dm"] = dm[c] - dm.groupby("country")[c].transform("mean")
    yd = dm["share_dm"].to_numpy(float)
    Xd = dm[["lag1_dm", "host_dm"]].to_numpy(float)
    beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    ss_res = float(((yd - Xd @ beta) ** 2).sum())
    ss_tot = float((yd ** 2).sum())
    return 1 - ss_res / ss_tot


def spec_summary(threshold, hosted):
    """One row of the >=10 vs >=8 sensitivity comparison."""
    p = mf.panel_at(threshold, hosted)
    res = mf.fit_fe(p, REG)                  # within (PanelOLS), clustered
    lag1, host = mf.coef_row(res, "lag1"), mf.coef_row(res, "host")
    fc_rmse, _ = mf.forward_chain_perfold(p, REG)
    bt_rmse, bt_mae = backtest_2022(p)
    return dict(
        threshold=threshold,
        countries=int(p["country"].nunique()), windows=int(len(p)),
        coverage=mf.medal_coverage(set(p["country"].unique())),
        lag1=lag1["coef"], lag1_se=lag1["se"],
        host=host["coef"], host_se=host["se"],
        within_r2=within_r2(p),
        fwd_chain_mean_rmse=fc_rmse,
        backtest2022_rmse=bt_rmse, backtest2022_mae=bt_mae,
    )


# --------------------------------------------------------------------------
def main() -> None:
    panel = pd.read_csv(PANEL_IN)
    hosted = pd.read_csv(HOSTED_IN)
    countries = sorted(panel["country"].unique())
    n, N = len(panel), len(countries)
    print(f"LSDV M1 on the >=8 frame: {n} windows, {N} countries "
          f"(design is {n} x {2 + N}), seed={SEED}\n")

    # ---- design, rank, conditioning ---------------------------------------
    X, y, countries, codes = build_design(panel)
    rank = np.linalg.matrix_rank(X)
    full_rank = bool(rank == 2 + N)
    XtX = X.T @ X
    cond = float(np.linalg.cond(XtX))
    print(f"design rank = {rank} of {2 + N}  -> full column rank: {full_rank}")
    print(f"cond(X'X)   = {cond:.4g}")
    if not full_rank:
        raise SystemExit("STOP: X is not full column rank; cannot estimate all "
                         "N dummies. Check the design.")

    # ---- LSDV solve --------------------------------------------------------
    theta, solve_rank = lsdv_fit(X, y)
    resid = y - X @ theta
    beta_lsdv = theta[:2]                    # lag1, host
    fe_lsdv = theta[2:]                       # N country intercepts (levels)
    df_resid = n - 2 - N
    print(f"residual df = n - 2 - N = {n} - 2 - {N} = {df_resid}")

    # ---- clustered covariance (pipeline convention) ------------------------
    V = clustered_cov(X, resid, codes, n_reg=2)
    se_all = np.sqrt(np.diag(V))
    se_beta, se_fe = se_all[:2], se_all[2:]
    tcrit = float(stats.t.ppf(0.975, df=df_resid))

    def row(term, coef, se):
        t = coef / se
        p = float(2 * stats.t.sf(abs(t), df=df_resid))
        return dict(term=term, coef=float(coef), se=float(se), t=float(t),
                    p=p, lo=float(coef - tcrit * se), hi=float(coef + tcrit * se))

    m1_rows = [row("lag1", beta_lsdv[0], se_beta[0]),
               row("host", beta_lsdv[1], se_beta[1])]

    # windows per country (identifies each intercept)
    wpc = panel.groupby("country").size()
    fe_rows = []
    for j, c in enumerate(countries):
        r = row(c, fe_lsdv[j], se_fe[j])
        r["n_obs"] = int(wpc[c])
        fe_rows.append(r)

    # ======================================================================
    # VERIFICATION GATE  -- LSDV must reproduce the within estimator
    # ======================================================================
    res_within = mf.fit_fe(panel, REG)                       # PanelOLS within
    beta_within = np.array([float(res_within.params["lag1"]),
                            float(res_within.params["host"])])
    se_within = np.array([float(res_within.std_errors["lag1"]),
                          float(res_within.std_errors["host"])])

    # FE recovered from country means: alpha_i = mean(s_i) - b1 mean(lag1_i)
    #                                            - g mean(host_i)
    b_recover, alpha_recover = mf.within_fit(panel, REG)
    alpha_vec = np.array([alpha_recover[c] for c in countries])

    d_coef = float(np.max(np.abs(beta_lsdv - beta_within)))
    d_fe = float(np.max(np.abs(fe_lsdv - alpha_vec)))
    d_se = float(np.max(np.abs(se_beta - se_within)))

    print("\nVERIFICATION GATE (LSDV vs within, new >=8 frame):")
    print(f"  lag1/host coef   max|diff| = {d_coef:.3e}")
    print(f"  N={N} fixed effects vs recovered alpha_i  max|diff| = {d_fe:.3e}")
    print(f"  clustered SE lag1/host   max|diff| = {d_se:.3e}")
    worst = max(d_coef, d_fe, d_se)
    passed = worst <= GATE_TOL
    print(f"  worst = {worst:.3e}  (tol {GATE_TOL:.0e})  -> "
          f"{'PASS' if passed else 'FAIL'}")
    if not passed:
        raise SystemExit(
            f"STOP: LSDV and within disagree beyond machine precision "
            f"(worst {worst:.3e} > {GATE_TOL:.0e}). Not proceeding.")

    # sanity: LSDV and within lag1/host SEs also match PanelOLS reporting
    print(f"  (within lag1 SE {se_within[0]:.6f} == LSDV {se_beta[0]:.6f}; "
          f"host {se_within[1]:.6f} == {se_beta[1]:.6f})")

    # ======================================================================
    # SENSITIVITY REPORT  -- >=10 vs >=8
    # ======================================================================
    print("\nSENSITIVITY (>=10 vs >=8):")
    sens = [spec_summary(10, hosted), spec_summary(8, hosted)]
    hdr = ("thr", "ctys", "win", "lag1", "lag1SE", "host", "hostSE",
           "wR2", "fcRMSE", "bt22RMSE", "bt22MAE")
    print("  " + "".join(f"{h:>9}" for h in hdr))
    for s in sens:
        print("  " + f"{s['threshold']:>9}{s['countries']:>9}{s['windows']:>9}"
              f"{s['lag1']:>9.4f}{s['lag1_se']:>9.4f}{s['host']:>9.4f}"
              f"{s['host_se']:>9.4f}{s['within_r2']:>9.4f}"
              f"{s['fwd_chain_mean_rmse']:>9.4f}{s['backtest2022_rmse']:>9.4f}"
              f"{s['backtest2022_mae']:>9.4f}")

    # ======================================================================
    # DUMP
    # ======================================================================
    coeff_out = dict(
        seed=SEED, n_windows=n, n_countries=N, df_resid=df_resid,
        M1=m1_rows, fixed_effects=fe_rows,
        grand_mean_share=float(panel["share"].mean()))
    with open("outputs/lsdv_coefficients.json", "w") as f:
        json.dump(coeff_out, f, indent=2)

    pd.DataFrame(fe_rows)[["term", "n_obs", "coef", "se", "t", "p", "lo", "hi"]] \
        .rename(columns={"term": "country", "coef": "fixed_effect"}) \
        .to_csv("outputs/lsdv_fixed_effects.csv", index=False)

    verif_out = dict(
        seed=SEED, n_windows=n, n_countries=N, df_resid=df_resid,
        design_cols=2 + N, design_rank=int(rank), full_column_rank=full_rank,
        cond_XtX=cond, gate_tol=GATE_TOL,
        max_abs_diff_coef=d_coef, max_abs_diff_fixed_effects=d_fe,
        max_abs_diff_clustered_se=d_se, worst=worst, gate_passed=passed,
        within_lag1_se=float(se_within[0]), within_host_se=float(se_within[1]))
    with open("outputs/lsdv_verification.json", "w") as f:
        json.dump(verif_out, f, indent=2)

    with open("outputs/lsdv_sensitivity.json", "w") as f:
        json.dump({"specs": sens}, f, indent=2)

    print("\nwrote outputs/lsdv_coefficients.json, lsdv_fixed_effects.csv, "
          "lsdv_verification.json, lsdv_sensitivity.json")


if __name__ == "__main__":
    main()
