"""Stage 7: fit the three models.

  M0  persistence baseline: predicted share = lag1 (no parameters).
  M1  share ~ lag1 + host                    (entity FE, clustered SEs)
  M2  share ~ lag1 + lag2 + lag3 + host       (entity FE, clustered SEs)

All fits use linearmodels.PanelOLS with entity_effects=True and standard errors
clustered by country. A lagged dependent variable inside entity fixed effects
is biased (Nickell bias, ~1/T downward on the lag1 coefficient); we do NOT
"correct" it with Arellano-Bond (see Stage 10) - we just report and interpret
it honestly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

PANEL_IN = "outputs/model_panel.csv"

SEED = 20260719
np.random.seed(SEED)


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(PANEL_IN)
    df = df.set_index(["country", "year"]).sort_index()
    return df


def rmse(resid: np.ndarray) -> float:
    return float(np.sqrt(np.mean(resid ** 2)))


def fit(df: pd.DataFrame, regressors: list[str]) -> "PanelOLS":
    y = df["share"]
    X = df[regressors]
    mod = PanelOLS(y, X, entity_effects=True, drop_absorbed=True)
    return mod.fit(cov_type="clustered", cluster_entity=True)


def report(name: str, res) -> None:
    print(f"\n=== {name} :  share ~ {' + '.join(res.params.index)}  "
          "(entity FE, clustered by country) ===")
    print(f"  n obs = {int(res.nobs)}   entities = "
          f"{res.entity_info.total}   within-R2 = {res.rsquared_within:.3f}   "
          f"overall-R2 = {res.rsquared_overall:.3f}")
    ci = res.conf_int()
    print(f"  {'term':<8}{'coef':>10}{'clust.SE':>10}{'t':>8}{'p':>8}"
          f"{'2.5%':>10}{'97.5%':>10}")
    for term in res.params.index:
        lo, hi = ci.loc[term, "lower"], ci.loc[term, "upper"]
        flag = "  <-- CI spans 0" if lo < 0 < hi else ""
        print(f"  {term:<8}{res.params[term]:>10.4f}{res.std_errors[term]:>10.4f}"
              f"{res.tstats[term]:>8.2f}{res.pvalues[term]:>8.3f}"
              f"{lo:>10.4f}{hi:>10.4f}{flag}")
    print(f"  in-sample RMSE (share scale) = {rmse(res.resids.values):.4f}")


def main() -> None:
    df = load_panel()
    print(f"panel: {df.shape[0]} windows, "
          f"{df.index.get_level_values('country').nunique()} countries, "
          f"seed={SEED}")

    # --- M0 persistence baseline ------------------------------------------
    resid0 = (df["share"] - df["lag1"]).values
    print("\n=== M0 : persistence (predicted share = lag1, no parameters) ===")
    print(f"  in-sample RMSE (share scale) = {rmse(resid0):.4f}")
    print(f"  in-sample MAE  (share scale) = {np.mean(np.abs(resid0)):.4f}")

    # --- M1 ---------------------------------------------------------------
    res1 = fit(df, ["lag1", "host"])
    report("M1", res1)

    # --- M2 ---------------------------------------------------------------
    res2 = fit(df, ["lag1", "lag2", "lag3", "host"])
    report("M2", res2)

    print("\nNote: lag1 coefficient is downward-biased by entity FE with a "
          "lagged dependent variable (Nickell bias, ~1/T with T up to 15). "
          "Reported as-is; not corrected via Arellano-Bond (see write-up).")


if __name__ == "__main__":
    main()
