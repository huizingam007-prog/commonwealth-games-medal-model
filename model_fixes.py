"""Shared harness for Fixes 2-5: threshold sensitivity, all-zero screen,
non-negative predictions, the 1-lag panel, and edition / post-host extensions.

Everything reuses the SAME within (fixed-effects) estimator and forward-chaining
validation the pipeline already uses (Stage 7 in-sample, Stage 8 out-of-sample),
so numbers are directly comparable to the main run. Nothing here invents data:
every figure is computed from outputs/model_hosted.csv (post-Fix-1 windows) and
outputs/model_long.csv (raw medal counts for the coverage denominator).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

HOSTED_IN = "outputs/model_hosted.csv"
LONG_IN = "outputs/model_long.csv"
NO_SIGNAL = {"Jersey", "Malawi", "Guernsey"}  # Fix 2: mostly all-zero windows
SEED = 20260719
np.random.seed(SEED)


# --------------------------------------------------------------------------
# in-sample fixed-effects fit (Stage 7 machinery)
# --------------------------------------------------------------------------
def fit_fe(df: pd.DataFrame, regressors: list[str], y: str = "share"):
    d = df.set_index(["country", "year"]).sort_index()
    mod = PanelOLS(d[y], d[regressors], entity_effects=True, drop_absorbed=True)
    return mod.fit(cov_type="clustered", cluster_entity=True)


def coef_row(res, term: str) -> dict:
    ci = res.conf_int()
    return dict(coef=float(res.params[term]), se=float(res.std_errors[term]),
                t=float(res.tstats[term]), p=float(res.pvalues[term]),
                lo=float(ci.loc[term, "lower"]), hi=float(ci.loc[term, "upper"]))


# --------------------------------------------------------------------------
# within estimator by hand, for out-of-sample prediction (Stage 8 machinery)
# --------------------------------------------------------------------------
def within_fit(train: pd.DataFrame, regressors: list[str], y: str = "share"):
    yv = train[y].to_numpy(float)
    X = train[regressors].to_numpy(float)
    ent = train["country"].to_numpy()
    yd = np.empty_like(yv)
    Xd = np.empty_like(X)
    ybar, Xbar = {}, {}
    for c in np.unique(ent):
        m = ent == c
        ybar[c] = yv[m].mean()
        Xbar[c] = X[m].mean(axis=0)
        yd[m] = yv[m] - ybar[c]
        Xd[m] = X[m] - Xbar[c]
    beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    alpha = {c: ybar[c] - Xbar[c] @ beta for c in ybar}
    return beta, alpha


def _predict_rows(test, regressors, beta, alpha, back=None):
    """Predict on the SHARE scale. `back` back-transforms (e.g. sqrt fit)."""
    yt, yp = [], []
    skipped = 0
    for _, r in test.iterrows():
        c = r["country"]
        if c not in alpha:
            skipped += 1
            continue
        raw = alpha[c] + r[regressors].to_numpy(float) @ beta
        yp.append(back(raw) if back else raw)
        yt.append(r["share"])          # always compare on the share scale
    return np.array(yt), np.array(yp), skipped


def metrics(yt, yp):
    err = yt - yp
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))


def forward_chain(df: pd.DataFrame, regressors: list[str], y: str = "share",
                  back=None, clip0: bool = False):
    """Mean forward-chaining RMSE/MAE on the share scale. Trains on y (which may
    be sqrt(share)); back-transforms predictions with `back` before scoring."""
    editions = sorted(df["year"].unique())
    yts, yps = [], []
    for i in range(3, len(editions)):
        te = editions[i]
        train = df[df["year"] < te]
        test = df[df["year"] == te]
        if train["country"].nunique() < 5 or len(test) == 0:
            continue
        beta, alpha = within_fit(train, regressors, y=y)
        yt, yp, _ = _predict_rows(test, regressors, beta, alpha, back=back)
        if len(yt):
            yts.append(yt)
            yps.append(yp)
    yt = np.concatenate(yts)
    yp = np.concatenate(yps)
    if clip0:
        yp = np.clip(yp, 0.0, None)
    # per-fold then averaged, matching Stage 8's reporting
    return metrics(yt, yp)


def forward_chain_perfold(df, regressors, y="share", back=None, clip0=False):
    editions = sorted(df["year"].unique())
    rm, ma = [], []
    for i in range(3, len(editions)):
        te = editions[i]
        train = df[df["year"] < te]
        test = df[df["year"] == te]
        if train["country"].nunique() < 5 or len(test) == 0:
            continue
        beta, alpha = within_fit(train, regressors, y=y)
        yt, yp, _ = _predict_rows(test, regressors, beta, alpha, back=back)
        if not len(yt):
            continue
        if clip0:
            yp = np.clip(yp, 0.0, None)
        r, m = metrics(yt, yp)
        rm.append(r)
        ma.append(m)
    return float(np.mean(rm)), float(np.mean(ma))


# --------------------------------------------------------------------------
# panel construction at a given window threshold
# --------------------------------------------------------------------------
def panel_at(threshold: int, hosted: pd.DataFrame | None = None,
             drop_nosignal: bool = True) -> pd.DataFrame:
    h = hosted if hosted is not None else pd.read_csv(HOSTED_IN)
    counts = h.groupby("country").size()
    keep = [c for c in counts[counts >= threshold].index
            if not (drop_nosignal and c in NO_SIGNAL)]
    return h[h["country"].isin(keep)].copy()


MASK_IN = "outputs/model_masked.csv"
# Host CGA per edition (mirrors model_stage5.HOSTS).
from model_stage5 import HOSTS


def build_1lag_panel(threshold: int = 10, drop_nosignal: bool = True
                     ) -> pd.DataFrame:
    """Windows requiring only t and t-1 valid (M1 needs a single lag).

    Adds host (home nation at t), posthost (home nation at the PREVIOUS edition
    t-1), and lag1. Applies the same >=threshold window count and the same
    no-signal (>50% all-zero, but here 'target & lag1 == 0') screen as the
    3-lag panel, so the two panels are filtered on comparable rules.
    """
    m = pd.read_csv(MASK_IN).sort_values(["country", "year"]).reset_index(drop=True)
    g = m.groupby("country", sort=False)
    m["lag1"] = g["share"].shift(1)
    m["lag1_valid"] = g["valid"].shift(1)
    m["lag1_year"] = g["year"].shift(1)
    ok = m["valid"] & (m["lag1_valid"] == True)  # noqa: E712
    w = m[ok].copy()
    w["host"] = (w["year"].map(HOSTS) == w["country"]).astype(int)
    w["posthost"] = (w["lag1_year"].map(HOSTS) == w["country"]).astype(int)

    counts = w.groupby("country").size()
    keep = counts[counts >= threshold].index
    w = w[w["country"].isin(keep)].copy()
    if drop_nosignal:
        z = (w["share"] == 0) & (w["lag1"] == 0)
        frac = w.assign(z=z).groupby("country")["z"].mean()
        nosig = set(frac[frac > 0.5].index)
        w = w[~w["country"].isin(nosig)].copy()
        w.attrs["nosignal_dropped"] = sorted(nosig)
    return w[["country", "year", "share", "lag1", "host", "posthost"]]


def medal_coverage(countries) -> float:
    long = pd.read_csv(LONG_IN)
    long["medals"] = pd.to_numeric(long["medals"], errors="coerce")
    tot = long["medals"].sum()
    return float(long[long["country"].isin(countries)]["medals"].sum()) / float(tot)


def allzero_flags(panel: pd.DataFrame) -> pd.DataFrame:
    """Per country: fraction of windows where target + all 3 lags == 0."""
    z = ((panel["share"] == 0) & (panel["lag1"] == 0) &
         (panel["lag2"] == 0) & (panel["lag3"] == 0))
    g = panel.assign(allzero=z).groupby("country")
    out = g.agg(windows=("share", "size"), allzero=("allzero", "sum"))
    out["frac"] = out["allzero"] / out["windows"]
    return out.sort_values("frac", ascending=False)
