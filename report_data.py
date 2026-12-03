"""Compute every figure the PDF report needs, from the real run. No placeholders.

Writes outputs/report_figures.json, outputs/model_triage.csv, and three PNG
charts. Prints a verification summary; if any required number is missing it
raises rather than emitting a blank.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import model_fixes as mf

SEED = 20260719
np.random.seed(SEED)

PANEL = "outputs/model_panel.csv"
LONG = "outputs/model_long.csv"
SHARES = "outputs/model_shares.csv"
WINDOWS = "outputs/model_windows.csv"
WIDE = "outputs/cwg_restricted_totals_1930_2022.csv"

M1 = ["lag1", "host"]
M2 = ["lag1", "lag2", "lag3", "host"]


def fit_fe(df: pd.DataFrame, reg: list[str]):
    p = df.set_index(["country", "year"]).sort_index()
    return PanelOLS(p["share"], p[reg], entity_effects=True).fit(
        cov_type="clustered", cluster_entity=True)


def coef_table(res) -> list[dict]:
    ci = res.conf_int()
    out = []
    for t in res.params.index:
        lo, hi = float(ci.loc[t, "lower"]), float(ci.loc[t, "upper"])
        out.append(dict(term=t, coef=float(res.params[t]),
                        se=float(res.std_errors[t]), t=float(res.tstats[t]),
                        p=float(res.pvalues[t]), lo=lo, hi=hi,
                        crosses_zero=bool(lo < 0 < hi)))
    return out


def within_fit(train: pd.DataFrame, reg: list[str]):
    y = train["share"].to_numpy(float)
    X = train[reg].to_numpy(float)
    ent = train["country"].to_numpy()
    yd = np.empty_like(y); Xd = np.empty_like(X)
    ybar, Xbar = {}, {}
    for c in np.unique(ent):
        m = ent == c
        ybar[c] = y[m].mean(); Xbar[c] = X[m].mean(0)
        yd[m] = y[m] - ybar[c]; Xd[m] = X[m] - Xbar[c]
    beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    alpha = {c: float(ybar[c] - Xbar[c] @ beta) for c in ybar}
    return beta, alpha


def resid_se(res) -> float:
    r = res.resids.to_numpy(float)
    return float(np.sqrt(r @ r / res.df_resid))


def main() -> None:
    D: dict = {"seed": SEED}
    panel = pd.read_csv(PANEL)
    long = pd.read_csv(LONG)
    shares = pd.read_csv(SHARES)
    windows = pd.read_csv(WINDOWS)
    wide = pd.read_csv(WIDE)

    # ---- edition totals (for "pool grew" statement) ------------------------
    ed_tot = shares.dropna(subset=["medals"]).groupby("year")["medals"].sum().astype(int)
    D["edition_totals"] = {int(y): int(v) for y, v in ed_tot.items()}
    D["total_1930"], D["total_2022"] = int(ed_tot.loc[1930]), int(ed_tot.loc[2022])
    D["pool_growth_x"] = round(D["total_2022"] / D["total_1930"], 2)

    # ---- panel facts -------------------------------------------------------
    D["n_windows"] = int(len(panel))
    D["n_countries"] = int(panel["country"].nunique())
    D["kept_countries"] = sorted(panel["country"].unique().tolist())
    D["max_windows_per_country"] = int(panel.groupby("country").size().max())
    # Nickell T: max windows per country is the effective time length.
    D["nickell_T"] = D["max_windows_per_country"]

    # ---- models on full panel ---------------------------------------------
    res1, res2 = fit_fe(panel, M1), fit_fe(panel, M2)
    D["M1"] = dict(coef=coef_table(res1), within_r2=float(res1.rsquared_within),
                   overall_r2=float(res1.rsquared_overall), nobs=int(res1.nobs),
                   entities=int(res1.entity_info.total),
                   in_sample_rmse=float(np.sqrt((res1.resids ** 2).mean())),
                   resid_se=resid_se(res1))
    D["M2"] = dict(coef=coef_table(res2), within_r2=float(res2.rsquared_within),
                   overall_r2=float(res2.rsquared_overall), nobs=int(res2.nobs),
                   entities=int(res2.entity_info.total),
                   in_sample_rmse=float(np.sqrt((res2.resids ** 2).mean())),
                   resid_se=resid_se(res2))
    resid0 = (panel["share"] - panel["lag1"]).to_numpy(float)
    D["M0"] = dict(in_sample_rmse=float(np.sqrt((resid0 ** 2).mean())),
                   in_sample_mae=float(np.abs(resid0).mean()))

    # country fixed effects (M1)
    eff = res1.estimated_effects.groupby("country").first()["estimated_effects"]
    gm = float(panel["share"].mean())
    D["grand_mean_share"] = gm
    D["country_fe"] = [dict(country=c, fe=float(v), base=float(gm + v))
                       for c, v in eff.sort_values(ascending=False).items()]

    # ---- validation (from the CV run) -------------------------------------
    cv = pd.read_csv("outputs/model_cv_folds.csv")
    D["cv_folds"] = cv.to_dict("records")
    D["cv_mean"] = {m: dict(rmse=float(cv[f"rmse{i}"].mean()),
                            mae=float(cv[f"mae{i}"].mean()))
                    for i, m in ((0, "M0"), (1, "M1"), (2, "M2"))}
    winner = min(D["cv_mean"], key=lambda k: D["cv_mean"][k]["rmse"])
    D["cv_winner"] = winner
    D["m1_vs_m0_pct"] = round((D["cv_mean"]["M0"]["rmse"] - D["cv_mean"]["M1"]["rmse"])
                              / D["cv_mean"]["M0"]["rmse"] * 100, 1)
    D["m2_vs_m1_pct"] = round((D["cv_mean"]["M1"]["rmse"] - D["cv_mean"]["M2"]["rmse"])
                              / D["cv_mean"]["M1"]["rmse"] * 100, 1)

    # ---- triage (built from real window counts; thresholds stated) --------
    wc = windows.groupby("country").size()
    all_countries = wide["country"].tolist()
    wc = wc.reindex(all_countries).fillna(0).astype(int)

    def tier(n: int) -> str:
        if n >= 8: return "KEPT"
        if n >= 4: return "MARGINAL"
        return "TRIVIAL"
    tri = pd.DataFrame({"country": wc.index, "windows": wc.values})
    tri["tier"] = tri["windows"].map(tier)
    tri = tri.sort_values(["windows", "country"], ascending=[False, True])
    tri.to_csv("outputs/model_triage.csv", index=False)
    D["triage"] = tri.to_dict("records")
    D["triage_counts"] = {t: int((tri["tier"] == t).sum())
                          for t in ("KEPT", "MARGINAL", "TRIVIAL")}
    D["triage_thresholds"] = {"KEPT": ">=8 windows", "MARGINAL": "4-7 windows",
                              "TRIVIAL": "<4 windows"}

    # % of all medals the KEPT countries represent (all editions, 10 sports)
    tot_medals = int(long["medals"].dropna().sum())
    kept_medals = int(long[long["country"].isin(D["kept_countries"])]["medals"].dropna().sum())
    D["total_medals_all"] = tot_medals
    D["kept_medals"] = kept_medals
    D["kept_medal_pct"] = round(kept_medals / tot_medals * 100, 1)

    # ---- 2022 backtest: train through 2018, predict 2022 ------------------
    train = panel[panel["year"] <= 2018]
    test = panel[panel["year"] == 2022].copy()
    b1, a1 = within_fit(train, M1)
    tot2022 = int(ed_tot.loc[2022])
    D["total_2022_used_for_counts"] = tot2022
    rows = []
    for _, r in test.iterrows():
        ps = a1[r["country"]] + np.array([r["lag1"], r["host"]]) @ b1
        rows.append(dict(country=r["country"], pred_share=float(ps),
                         actual_share=float(r["share"]),
                         pred_count=float(ps * tot2022),
                         actual_count=float(r["share"] * tot2022),
                         err_share=float(r["share"] - ps)))
    bt = pd.DataFrame(rows).sort_values("actual_share", ascending=False)
    D["backtest"] = bt.to_dict("records")
    es = bt["err_share"].to_numpy()
    ec = (bt["actual_count"] - bt["pred_count"]).to_numpy()
    D["backtest_rmse_share"] = float(np.sqrt((es ** 2).mean()))
    D["backtest_mae_share"] = float(np.abs(es).mean())
    D["backtest_rmse_count"] = float(np.sqrt((ec ** 2).mean()))
    D["backtest_mae_count"] = float(np.abs(ec).mean())
    pers = (bt["actual_share"] - test.set_index("country").loc[bt["country"], "lag1"].values)
    D["backtest_persist_rmse_share"] = float(np.sqrt((pers ** 2).mean()))
    worst = bt.reindex(bt["err_share"].abs().sort_values(ascending=False).index).head(3)
    D["backtest_worst"] = worst[["country", "actual_share", "pred_share", "err_share"]].to_dict("records")

    # ---- 2026 prediction: M1 and M2, host = Scotland ----------------------
    # lags per kept country: 2022 (lag1), 2018 (lag2), 2014 (lag3)
    sw = shares.pivot(index="country", columns="year", values="share")
    b1f, a1f = within_fit(panel, M1)
    b2f, a2f = within_fit(panel, M2)
    s1, s2 = D["M1"]["resid_se"], D["M2"]["resid_se"]
    preds = []
    for c in D["kept_countries"]:
        l1, l2, l3 = sw.loc[c, 2022], sw.loc[c, 2018], sw.loc[c, 2014]
        if pd.isna(l1) or pd.isna(l2) or pd.isna(l3):
            raise SystemExit(f"STOP: missing 2014/2018/2022 share for {c} - cannot predict 2026")
        host = 1 if c == "Scotland" else 0
        p1 = a1f[c] + np.array([l1, host]) @ b1f
        p2 = a2f[c] + np.array([l1, l2, l3, host]) @ b2f
        preds.append(dict(country=c, host=host, lag1_2022=float(l1),
                          lag2_2018=float(l2), lag3_2014=float(l3),
                          m1_share=float(p1), m1_lo=float(p1 - 1.96 * s1),
                          m1_hi=float(p1 + 1.96 * s1),
                          m2_share=float(p2), m2_lo=float(p2 - 1.96 * s2),
                          m2_hi=float(p2 + 1.96 * s2)))
    pr = pd.DataFrame(preds).sort_values("m1_share", ascending=False)
    D["pred2026"] = pr.to_dict("records")
    D["pred2026_assumed_total"] = tot2022  # explicit assumption
    D["pred2026_m1_se"], D["pred2026_m2_se"] = s1, s2

    # ===================================================================
    # FIX-DRIVEN ADDITIONS (all computed from this run)
    # ===================================================================

    # ---- M0 within-R2 (comparable to M1's within-R2) ----------------------
    dm = panel.copy()
    for c in ("share", "lag1"):
        dm[c + "_dm"] = dm[c] - dm.groupby("country")[c].transform("mean")
    ss_tot = float((dm["share_dm"] ** 2).sum())
    ss_res = float(((dm["share_dm"] - dm["lag1_dm"]) ** 2).sum())  # M0: coeff=1
    D["M0"]["within_r2"] = 1 - ss_res / ss_tot

    # ---- Nickell bias: effective T after Fix-1, with the gap/unbalance caveat
    wpc = panel.groupby("country").size()
    T_mean, T_max, T_min = float(wpc.mean()), int(wpc.max()), int(wpc.min())
    D["nickell"] = dict(
        T_mean=T_mean, T_max=T_max, T_min=T_min,
        bias_pct_mean=round(100.0 / T_mean, 1),   # ~1/T rule of thumb
        bias_pct_max=round(100.0 / T_max, 1),
        note=("Panel is unbalanced (T from {}-{}, mean {:.1f}); the 1986 "
              "attendees now close the boycott hole but boycotters still have "
              "it, so the standard balanced-panel 1/T formula is only a rough "
              "guide and, because gaps/unbalance worsen the bias, likely "
              "UNDERSTATES it.".format(T_min, T_max, T_mean)))

    # ---- Fix 2: threshold sensitivity 8 / 10 / 12 -------------------------
    hosted = pd.read_csv("outputs/model_hosted.csv")
    # "enters/leaves" is reported relative to the headline threshold (now 8).
    base_head = set(mf.panel_at(8, hosted)["country"].unique())
    ths = []
    for T in (8, 10, 12):
        pt = mf.panel_at(T, hosted)
        cs = set(pt["country"].unique())
        r = mf.fit_fe(pt, ["lag1", "host"])
        lag1, host = mf.coef_row(r, "lag1"), mf.coef_row(r, "host")
        rmse, mae = mf.forward_chain_perfold(pt, ["lag1", "host"])
        ths.append(dict(threshold=T, countries=len(cs), windows=len(pt),
                        coverage=mf.medal_coverage(cs),
                        lag1=lag1["coef"], lag1_lo=lag1["lo"], lag1_hi=lag1["hi"],
                        host=host["coef"], host_lo=host["lo"], host_hi=host["hi"],
                        oos_rmse=rmse, enters=sorted(cs - base_head),
                        leaves=sorted(base_head - cs)))
    D["threshold_sens"] = ths
    lags = [t["lag1"] for t in ths]
    hosts = [t["host"] for t in ths]
    D["threshold_lag1_spread"] = round(max(lags) - min(lags), 4)
    D["threshold_host_spread"] = round(max(hosts) - min(hosts), 4)

    # ---- Fix 2: all-zero / no-signal exclusion ----------------------------
    full_kept = mf.panel_at(8, hosted, drop_nosignal=False)
    fl = mf.allzero_flags(full_kept)
    D["allzero"] = [dict(country=c, windows=int(r.windows),
                         allzero=int(r.allzero), frac=float(r.frac))
                    for c, r in fl.iterrows() if r.allzero > 0]
    D["nosignal_excluded"] = sorted(mf.NO_SIGNAL)

    # ---- Fix 3: sqrt vs untransformed (+clip) -----------------------------
    pf3 = mf.panel_at(8).copy()
    for col in ("share", "lag1"):
        pf3[col + "_s"] = np.sqrt(pf3[col].clip(lower=0))
    r_raw, m_raw = mf.forward_chain_perfold(pf3, ["lag1", "host"])
    r_clip, m_clip = mf.forward_chain_perfold(pf3, ["lag1", "host"], clip0=True)
    back = lambda z: np.clip(z, 0, None) ** 2
    r_sqrt, m_sqrt = mf.forward_chain_perfold(
        pf3, ["lag1_s", "host"], y="share_s", back=back)
    # count negative raw predictions
    eds3 = sorted(pf3.year.unique()); nneg = ntot = 0; mnp = 1.0
    for i in range(3, len(eds3)):
        te = eds3[i]; tr = pf3[pf3.year < te]; ts = pf3[pf3.year == te]
        if tr.country.nunique() < 5 or len(ts) == 0:
            continue
        b, a = mf.within_fit(tr, ["lag1", "host"])
        _, yp, _ = mf._predict_rows(ts, ["lag1", "host"], b, a)
        nneg += int((yp < 0).sum()); ntot += len(yp); mnp = min(mnp, float(yp.min()))
    D["fix3"] = dict(rmse_raw=r_raw, mae_raw=m_raw, rmse_clip=r_clip,
                     mae_clip=m_clip, rmse_sqrt=r_sqrt, mae_sqrt=m_sqrt,
                     n_neg=nneg, n_total=ntot, pct_neg=round(100 * nneg / ntot, 1),
                     min_pred=mnp, recommend="sqrt")

    # ---- Fix 5: 1-lag panel, OOS comparison, extensions, M2 refit ----------
    p3 = mf.panel_at(8)
    p1 = mf.build_1lag_panel(8)
    c3, c1 = set(p3.country.unique()), set(p1.country.unique())
    common = sorted(set(p3.year.unique()) & set(p1.year.unique()))

    def fc_common(df, reg, y="share", back=None):
        eds = sorted(df.year.unique()); rm, ma = [], []
        for i in range(3, len(eds)):
            te = eds[i]
            if te not in common:
                continue
            tr = df[df.year < te]; ts = df[df.year == te]
            if tr.country.nunique() < 5 or len(ts) == 0:
                continue
            b, a = mf.within_fit(tr, reg, y=y)
            yt, yp, _ = mf._predict_rows(ts, reg, b, a, back=back)
            if len(yt):
                r, m = mf.metrics(yt, yp); rm.append(r); ma.append(m)
        return float(np.mean(rm)), float(np.mean(ma))

    r_m1_3, mae_m1_3 = fc_common(p3, ["lag1", "host"])
    r_m1_1, mae_m1_1 = fc_common(p1, ["lag1", "host"])
    r_m2_3, mae_m2_3 = fc_common(p3, ["lag1", "lag2", "lag3", "host"])
    # posthost extension on 1-lag
    res_ph = mf.fit_fe(p1, ["lag1", "host", "posthost"])
    ph = mf.coef_row(res_ph, "posthost")
    r_ph, _ = fc_common(p1, ["lag1", "host", "posthost"])
    # edition FE extension on 1-lag (in-sample only)
    d1 = p1.set_index(["country", "year"]).sort_index()
    res_fe = PanelOLS(d1["share"], d1[["lag1", "host"]], entity_effects=True,
                      time_effects=True, drop_absorbed=True).fit(
        cov_type="clustered", cluster_entity=True)
    fe_ci = res_fe.conf_int()
    # M2 refit on enlarged 3-lag sample (already the current panel)
    m2r = {t: mf.coef_row(res2, t) for t in ("lag1", "lag2", "lag3", "host")}
    # broader-training rigor check
    def fc_restrict(train_df, test_df, reg, restrict):
        eds = sorted(train_df.year.unique()); rm = []
        for i in range(3, len(eds)):
            te = eds[i]
            if te not in common:
                continue
            tr = train_df[train_df.year < te]
            ts = test_df[(test_df.year == te) & (test_df.country.isin(restrict))]
            if tr.country.nunique() < 5 or len(ts) == 0:
                continue
            b, a = mf.within_fit(tr, reg); yt, yp, _ = mf._predict_rows(ts, reg, b, a)
            if len(yt):
                rr, _ = mf.metrics(yt, yp); rm.append(rr)
        return float(np.mean(rm))
    D["fix5"] = dict(
        p3_rows=len(p3), p3_ctys=len(c3), p1_rows=len(p1), p1_ctys=len(c1),
        mult=round(len(p1) / len(p3), 2), coverage_1lag=mf.medal_coverage(c1),
        newly_qualify=sorted(c1 - c3), dropped_from_3lag=sorted(c3 - c1),
        nosignal_1lag=p1.attrs.get("nosignal_dropped", []),
        oos=dict(m1_3lag_rmse=r_m1_3, m1_3lag_mae=mae_m1_3,
                 m1_1lag_rmse=r_m1_1, m1_1lag_mae=mae_m1_1,
                 m2_3lag_rmse=r_m2_3, m2_3lag_mae=mae_m2_3),
        posthost=dict(coef=ph["coef"], lo=ph["lo"], hi=ph["hi"], t=ph["t"],
                      p=ph["p"], oos_rmse=r_ph,
                      crosses_zero=bool(ph["lo"] < 0 < ph["hi"])),
        editionfe=dict(lag1=float(res_fe.params["lag1"]),
                       lag1_lo=float(fe_ci.loc["lag1", "lower"]),
                       lag1_hi=float(fe_ci.loc["lag1", "upper"]),
                       host=float(res_fe.params["host"]),
                       host_lo=float(fe_ci.loc["host", "lower"]),
                       host_hi=float(fe_ci.loc["host", "upper"]),
                       within_r2=float(res_fe.rsquared_within)),
        m2_refit=dict(lag2_old=-0.21, lag2_old_t=-6.2,
                      lag2=m2r["lag2"]["coef"], lag2_t=m2r["lag2"]["t"],
                      lag2_p=m2r["lag2"]["p"], lag2_lo=m2r["lag2"]["lo"],
                      lag2_hi=m2r["lag2"]["hi"],
                      lag3=m2r["lag3"]["coef"], lag3_t=m2r["lag3"]["t"],
                      lag3_p=m2r["lag3"]["p"],
                      lag3_crosses_zero=bool(m2r["lag3"]["lo"] < 0 < m2r["lag3"]["hi"])),
        train_breadth=dict(
            core20=fc_restrict(p3, p3, ["lag1", "host"], c3),
            broad32=fc_restrict(p1, p1, ["lag1", "host"], c3)),
    )

    # ---- Fix 4 + Fix 3a: 2026 counts at two pools, with zero-clipping -------
    POOL_A, POOL_B = 635, 350
    D["pred2026_pool_A"], D["pred2026_pool_B"] = POOL_A, POOL_B
    D["pred2026_pool_note"] = (
        "Shares are the model's output. Counts are illustrative: Pool A = 635 "
        "(the actual 2022 restricted-10 medal total, an upper bound) and Pool B "
        "= 350 (an assumption for the reduced 2026 programme). Glasgow 2026 "
        "publishes 215 gold-medal events across its FULL 10-sport programme "
        "(1,168 physical medals in total, gold + silver + bronze), but "
        "the medal COUNT in these specific 10 restricted sports is not derivable "
        "from that without further assumptions, so 350 is stated, not claimed.")
    for d in D["pred2026"]:
        pt = max(0.0, d["m1_share"])         # Fix 3a: post-hoc clip at 0
        d["m1_share_clip"] = pt
        d["m1_lo_clip"] = max(0.0, d["m1_lo"])
        d["m1_hi_clip"] = max(0.0, d["m1_hi"])
        d["count_A"] = pt * POOL_A
        d["count_B"] = pt * POOL_B
        d["count_A_lo"] = max(0.0, d["m1_lo"]) * POOL_A
        d["count_A_hi"] = max(0.0, d["m1_hi"]) * POOL_A
        d["count_B_lo"] = max(0.0, d["m1_lo"]) * POOL_B
        d["count_B_hi"] = max(0.0, d["m1_hi"]) * POOL_B

    # ---- charts -----------------------------------------------------------
    # 1. actual vs predicted 2022 scatter
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.scatter(bt["actual_share"], bt["pred_share"], s=32, alpha=0.75, color="#0369A1")
    lim = float(max(bt["actual_share"].max(), bt["pred_share"].max()) * 1.1)
    ax.plot([0, lim], [0, lim], "k--", lw=0.8, label="perfect")
    for _, r in bt.iterrows():
        if abs(r["err_share"]) > 0.015 or r["actual_share"] > 0.1:
            ax.annotate(r["country"], (r["actual_share"], r["pred_share"]),
                        fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("actual 2022 share"); ax.set_ylabel("predicted 2022 share")
    ax.set_title("2022 backtest: predicted vs actual (M1, trained through 2018)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig("outputs/chart_backtest_scatter.png", dpi=130); plt.close(fig)

    # 2. residuals vs fitted (M1 full sample)
    fitted = res1.fitted_values.values.ravel() + res1.estimated_effects.values.ravel()
    resid = res1.resids.values.ravel()
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.scatter(fitted, resid, s=22, alpha=0.6, color="#0369A1")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("fitted share"); ax.set_ylabel("residual")
    ax.set_title("M1 residuals vs fitted (full sample)")
    fig.tight_layout(); fig.savefig("outputs/chart_resid_fitted.png", dpi=130); plt.close(fig)

    # 3. SMALL MULTIPLES: six mini-panels sharing axes, one country each,
    #    with the 2026 M1 prediction marked (Fix: was six lines in one panel).
    top6 = [d["country"] for d in D["country_fe"][:6]]
    m1map = {d["country"]: d for d in D["pred2026"]}
    yrs = sorted(shares["year"].unique())
    ymax = float(max(sw.loc[c, yrs].max() for c in top6)) * 1.12
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.0), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), top6):
        ser = sw.loc[c, yrs]
        ax.plot(yrs, ser.values, marker="o", ms=2.5, lw=1.1, color="#0F172A")
        p = m1map[c]
        yhat = max(0.0, p["m1_share"])       # clipped for display
        ax.scatter([2026], [yhat], marker="*", s=110, color="#0369A1",
                   edgecolor="k", zorder=5)
        ax.plot([yrs[-1], 2026], [ser.values[-1], yhat], ls="--", lw=0.8,
                color="#0369A1")
        ax.axvline(1986, color="grey", ls=":", lw=0.7)
        ax.set_title(c, fontsize=8.5)
        ax.set_ylim(0, ymax)
        ax.tick_params(labelsize=6.5)
    for ax in axes[-1]:
        ax.set_xlabel("edition", fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("medal share", fontsize=7.5)
    fig.suptitle("Top-6 medal share 1930-2022 with 2026 prediction (star); "
                 "dotted line = 1986 Edinburgh", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig("outputs/chart_smallmultiples.png", dpi=130); plt.close(fig)

    # ---- dump & verify ----------------------------------------------------
    with open("outputs/report_figures.json", "w") as f:
        json.dump(D, f, indent=2)

    print("VERIFICATION SUMMARY")
    print(f"  panel: {D['n_windows']} windows, {D['n_countries']} countries")
    print(f"  pool: {D['total_1930']} (1930) -> {D['total_2022']} (2022) = "
          f"x{D['pool_growth_x']}")
    print(f"  M1 lag1={D['M1']['coef'][0]['coef']:.4f} host={D['M1']['coef'][1]['coef']:.4f}")
    print(f"  CV winner={D['cv_winner']}  M1 vs M0={D['m1_vs_m0_pct']}%  "
          f"M2 vs M1={D['m2_vs_m1_pct']}%")
    print(f"  triage: {D['triage_counts']}  (total {sum(D['triage_counts'].values())})")
    print(f"  kept {D['n_countries']} hold {D['kept_medal_pct']}% of all "
          f"{D['total_medals_all']} medals")
    print(f"  backtest 2022 RMSE share={D['backtest_rmse_share']:.4f} "
          f"count={D['backtest_rmse_count']:.2f}")
    print(f"  worst 2022 miss: {D['backtest_worst'][0]['country']} "
          f"err={D['backtest_worst'][0]['err_share']:+.4f}")
    print(f"  2026 top: {D['pred2026'][0]['country']} "
          f"share={D['pred2026'][0]['m1_share']:.4f} "
          f"[{D['pred2026'][0]['m1_lo']:.4f},{D['pred2026'][0]['m1_hi']:.4f}]")
    print(f"  resid_se M1={s1:.4f} M2={s2:.4f}")
    print(f"  M1 within-R2={D['M1']['within_r2']:.3f}  "
          f"M0 within-R2={D['M0']['within_r2']:.3f}")
    print(f"  Nickell: T mean={D['nickell']['T_mean']:.1f} "
          f"(min {D['nickell']['T_min']}, max {D['nickell']['T_max']}) "
          f"-> ~{D['nickell']['bias_pct_mean']}% (rough, likely understated)")
    print("  threshold sens (T: lag1, host, OOS RMSE):")
    for t in D["threshold_sens"]:
        print(f"    {t['threshold']:>2}: lag1={t['lag1']:.3f} host={t['host']:.3f} "
              f"rmse={t['oos_rmse']:.4f} ({t['countries']} ctys)")
    print(f"  Fix3 OOS RMSE raw={D['fix3']['rmse_raw']:.4f} "
          f"clip={D['fix3']['rmse_clip']:.4f} sqrt={D['fix3']['rmse_sqrt']:.4f} "
          f"-> recommend {D['fix3']['recommend']} "
          f"({D['fix3']['n_neg']}/{D['fix3']['n_total']} preds <0)")
    print(f"  Fix5 panels: 3-lag {D['fix5']['p3_rows']}r/{D['fix5']['p3_ctys']}c  "
          f"1-lag {D['fix5']['p1_rows']}r/{D['fix5']['p1_ctys']}c "
          f"({D['fix5']['mult']}x)")
    print(f"    newly qualify: {D['fix5']['newly_qualify']}")
    print(f"    OOS RMSE M1/3lag={D['fix5']['oos']['m1_3lag_rmse']:.4f} "
          f"M1/1lag={D['fix5']['oos']['m1_1lag_rmse']:.4f} "
          f"M2/3lag={D['fix5']['oos']['m2_3lag_rmse']:.4f}")
    print(f"    posthost coef={D['fix5']['posthost']['coef']:+.4f} "
          f"p={D['fix5']['posthost']['p']:.3f} "
          f"OOS rmse={D['fix5']['posthost']['oos_rmse']:.4f} (keep? "
          f"{'no' if D['fix5']['posthost']['oos_rmse'] >= D['fix5']['oos']['m1_1lag_rmse'] else 'yes'})")
    print(f"    M2 lag2 refit: old -0.21 (t=-6.2) -> {D['fix5']['m2_refit']['lag2']:+.4f} "
          f"(t={D['fix5']['m2_refit']['lag2_t']:.2f}, p={D['fix5']['m2_refit']['lag2_p']:.3f})")
    print(f"    train-breadth: core20={D['fix5']['train_breadth']['core20']:.4f} "
          f"broad32={D['fix5']['train_breadth']['broad32']:.4f}")
    print(f"  2026 top {D['pred2026'][0]['country']}: share={D['pred2026'][0]['m1_share_clip']:.4f}"
          f" -> {D['pred2026'][0]['count_A']:.0f} (pool 635) / "
          f"{D['pred2026'][0]['count_B']:.0f} (pool 350)")
    # sanity: no NaNs anywhere in the dumped dict
    txt = json.dumps(D)
    assert "NaN" not in txt, "NaN present in report figures!"
    print("  OK: no NaN in report_figures.json")


if __name__ == "__main__":
    main()
