"""Stage 8: forward-chaining validation BY EDITION (never a random split).

Time-series cross-validation: order the target editions, and for each fold
train on all earlier editions and test on the next one. A random split would
leak the future into the past and is meaningless for a temporal model.

Fixed effects out of sample: we fit the within (fixed-effects) estimator by
hand so we can predict a held-out edition. On the TRAIN rows we compute each
country's mean of y and X, demean, and OLS (no intercept) for beta. The
country intercept is alpha_i = ybar_i - Xbar_i @ beta (train only). A held-out
row is predicted as alpha_i + x @ beta. Test rows whose country never appeared
in training can't get an alpha and are skipped (counted).

M0 (persistence) needs no training: its prediction is simply lag1.

Everything is reported on the ORIGINAL share scale (RMSE and MAE), per fold and
averaged, so M0 / M1 / M2 are directly comparable. Negative results are stated
plainly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PANEL_IN = "outputs/model_panel.csv"

SEED = 20260719
np.random.seed(SEED)


def within_fit(train: pd.DataFrame, regressors: list[str]
               ) -> tuple[np.ndarray, dict[str, float]]:
    """Return (beta, alpha_by_country) for the within (FE) estimator."""
    y = train["share"].to_numpy(float)
    X = train[regressors].to_numpy(float)
    ent = train["country"].to_numpy()

    # Demean y and X within country.
    yd = np.empty_like(y)
    Xd = np.empty_like(X)
    ybar: dict[str, float] = {}
    Xbar: dict[str, np.ndarray] = {}
    for c in np.unique(ent):
        m = ent == c
        ybar[c] = y[m].mean()
        Xbar[c] = X[m].mean(axis=0)
        yd[m] = y[m] - ybar[c]
        Xd[m] = X[m] - Xbar[c]

    beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    alpha = {c: ybar[c] - Xbar[c] @ beta for c in ybar}
    return beta, alpha


def predict(test: pd.DataFrame, regressors: list[str],
            beta: np.ndarray, alpha: dict[str, float]
            ) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (y_true, y_pred, n_skipped) for test rows with a known country."""
    yt, yp = [], []
    skipped = 0
    for _, r in test.iterrows():
        c = r["country"]
        if c not in alpha:
            skipped += 1
            continue
        yt.append(r["share"])
        yp.append(alpha[c] + r[regressors].to_numpy(float) @ beta)
    return np.array(yt), np.array(yp), skipped


def metrics(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float]:
    err = yt - yp
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))


def main() -> None:
    df = pd.read_csv(PANEL_IN)
    editions = sorted(df["year"].unique())
    print(f"panel: {len(df)} windows, target editions: {editions}")
    print("Forward chaining: train on editions < E, test on E.\n")

    m1_reg = ["lag1", "host"]
    m2_reg = ["lag1", "lag2", "lag3", "host"]

    rows = []
    # Start from the 4th edition so the first training set is non-trivial.
    for i in range(3, len(editions)):
        test_year = editions[i]
        train = df[df["year"] < test_year]
        test = df[df["year"] == test_year]
        if train["country"].nunique() < 5 or len(test) == 0:
            continue

        # M0 persistence.
        r0_t, r0_p = test["share"].to_numpy(float), test["lag1"].to_numpy(float)
        rmse0, mae0 = metrics(r0_t, r0_p)

        # M1 / M2 within-FE.
        b1, a1 = within_fit(train, m1_reg)
        yt1, yp1, sk1 = predict(test, m1_reg, b1, a1)
        rmse1, mae1 = metrics(yt1, yp1) if len(yt1) else (np.nan, np.nan)

        b2, a2 = within_fit(train, m2_reg)
        yt2, yp2, sk2 = predict(test, m2_reg, b2, a2)
        rmse2, mae2 = metrics(yt2, yp2) if len(yt2) else (np.nan, np.nan)

        rows.append(dict(test_year=test_year, n_test=len(test), skipped=sk1,
                         rmse0=rmse0, rmse1=rmse1, rmse2=rmse2,
                         mae0=mae0, mae1=mae1, mae2=mae2))

    res = pd.DataFrame(rows)
    print("Per-fold RMSE (share scale):")
    print(f"  {'test':>6}{'n':>4}{'skip':>5}{'M0':>9}{'M1':>9}{'M2':>9}   best")
    for _, r in res.iterrows():
        trio = {"M0": r.rmse0, "M1": r.rmse1, "M2": r.rmse2}
        best = min(trio, key=trio.get)
        print(f"  {int(r.test_year):>6}{int(r.n_test):>4}{int(r.skipped):>5}"
              f"{r.rmse0:>9.4f}{r.rmse1:>9.4f}{r.rmse2:>9.4f}   {best}")

    print("\nMean across folds (share scale):")
    print(f"  {'':6}{'RMSE':>10}{'MAE':>10}")
    for m, rc, mc in (("M0", "rmse0", "mae0"), ("M1", "rmse1", "mae1"),
                      ("M2", "rmse2", "mae2")):
        print(f"  {m:<6}{res[rc].mean():>10.4f}{res[mc].mean():>10.4f}")

    # Verdict.
    mr = {m: res[c].mean() for m, c in (("M0", "rmse0"), ("M1", "rmse1"),
                                         ("M2", "rmse2"))}
    winner = min(mr, key=mr.get)
    print(f"\nBest mean out-of-sample RMSE: {winner} ({mr[winner]:.4f}).")
    print(f"  M1 vs M0: {(mr['M0'] - mr['M1']) / mr['M0'] * 100:+.1f}% RMSE")
    print(f"  M2 vs M0: {(mr['M0'] - mr['M2']) / mr['M0'] * 100:+.1f}% RMSE")
    print(f"  M2 vs M1: {(mr['M1'] - mr['M2']) / mr['M1'] * 100:+.1f}% RMSE")
    res.to_csv("outputs/model_cv_folds.csv", index=False)
    print("\nwrote model_cv_folds.csv")


if __name__ == "__main__":
    main()
