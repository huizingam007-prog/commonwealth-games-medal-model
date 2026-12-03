"""Stage 1: melt the wide medal table to long form and inspect its shape.

The wide CSV has one row per country and columns total_1930 ... total_2022.
Cells are integers (medals won in the 10 restricted sports; 0 is a real value
meaning "competed, won nothing") or "-" (country was not a Commonwealth Games
association / did not compete that edition). Crucially, "-" is parsed as
MISSING, never as zero.
"""
from __future__ import annotations

import pandas as pd

CSV_IN = "outputs/cwg_restricted_totals_1930_2022.csv"
LONG_OUT = "outputs/model_long.csv"


def load_long() -> pd.DataFrame:
    """Return a long frame: country, year, medals (medals is nullable Int)."""
    wide = pd.read_csv(CSV_IN, dtype=str)
    year_cols = [c for c in wide.columns if c.startswith("total_")]

    long = wide.melt(
        id_vars=["country"],
        value_vars=year_cols,
        var_name="year",
        value_name="raw",
    )
    long["year"] = long["year"].str.removeprefix("total_").astype(int)

    # "-" -> missing; everything else is an integer count (including 0).
    is_dash = long["raw"].str.strip() == "-"
    long["medals"] = pd.to_numeric(long["raw"].where(~is_dash), errors="coerce")
    long["medals"] = long["medals"].astype("Int64")  # nullable integer
    long = long.drop(columns="raw").sort_values(["country", "year"]).reset_index(drop=True)
    return long


def main() -> None:
    long = load_long()

    n_countries = long["country"].nunique()
    editions = sorted(long["year"].unique())
    total_cells = len(long)
    n_real = int(long["medals"].notna().sum())
    n_dash = int(long["medals"].isna().sum())

    print(f"countries : {n_countries}")
    print(f"editions  : {len(editions)}  ({editions[0]}..{editions[-1]})")
    print(f"cells      : {total_cells}  (= {n_countries} x {len(editions)})")
    print(f"  real numbers : {n_real}")
    print(f"  dashes (NA)  : {n_dash}")
    print(f"  dash fraction: {n_dash / total_cells:.1%}")

    real = long["medals"].dropna().astype(int)
    print("\nmedal-count distribution (real cells only):")
    print(real.describe().to_string())
    print(f"\n  zeros (competed, no medals): {int((real == 0).sum())}")
    print("\n  value counts (low end):")
    vc = real.value_counts().sort_index()
    print(vc.head(12).to_string())
    print("\n  quantiles:")
    for q in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0):
        print(f"    {int(q*100):>3}th: {real.quantile(q):.0f}")

    long.to_csv(LONG_OUT, index=False)
    print(f"\nwrote {LONG_OUT}  ({len(long)} rows)")


if __name__ == "__main__":
    main()
