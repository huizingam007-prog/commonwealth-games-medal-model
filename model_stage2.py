"""Stage 2: convert medal counts to share of each edition's total.

share[i,t] = medals[i,t] / sum of all medals at edition t.

Dashes stay missing (a non-participating country has no share, not a 0% share).
A real 0 (competed, won nothing) becomes a genuine 0.0 share.

Sanity check: per-edition total medals should trend upward as the programme
grew. A sharp drop would mean the scrape lost a sport - in that case STOP and
report rather than model broken data.
"""
from __future__ import annotations

import pandas as pd

LONG_IN = "outputs/model_long.csv"
SHARE_OUT = "outputs/model_shares.csv"


def add_shares(long: pd.DataFrame) -> pd.DataFrame:
    """Attach edition_total and share columns to the long frame."""
    long = long.copy()
    long["medals"] = long["medals"].astype("Int64")
    # Sum of medals per edition, ignoring dashes (NaN) automatically.
    edition_total = long.groupby("year")["medals"].transform("sum")
    long["edition_total"] = edition_total.astype("Int64")
    # share is NaN wherever medals is NaN (dash), else medals / edition_total.
    long["share"] = long["medals"].astype("float") / edition_total.astype("float")
    return long


def main() -> None:
    long = pd.read_csv(LONG_IN)
    long["medals"] = long["medals"].astype("Int64")
    shares = add_shares(long)

    print("Per-edition medal totals (should trend upward; a sharp drop = a "
          "lost sport):")
    print(f"{'year':>6} {'total':>7} {'n_countries':>12}  {'trend':<6}")
    per_ed = (shares.dropna(subset=["medals"])
              .groupby("year")
              .agg(total=("medals", "sum"), n=("medals", "size"))
              .reset_index())
    prev = None
    max_drop = None
    for _, row in per_ed.iterrows():
        year, total, n = int(row["year"]), int(row["total"]), int(row["n"])
        trend = ""
        if prev is not None:
            ratio = total / prev
            if ratio < 0.7:
                trend = f"DROP x{ratio:.2f}  <-- CHECK"
                max_drop = (year, ratio)
            elif total > prev:
                trend = "up"
            else:
                trend = f"dn x{ratio:.2f}"
        print(f"{year:>6} {total:>7} {n:>12}  {trend}")
        prev = total

    # A couple of share-level sanity checks.
    print("\nShare sanity checks:")
    grp = shares.dropna(subset=["share"]).groupby("year")["share"].sum()
    print(f"  every edition's shares sum to 1.0 : "
          f"{bool((grp.round(9) == 1.0).all())}  "
          f"(min {grp.min():.6f}, max {grp.max():.6f})")
    print(f"  share range                       : "
          f"[{shares['share'].min():.4f}, {shares['share'].max():.4f}]")
    n_zero_share = int((shares["share"] == 0).sum())
    print(f"  zero shares (competed, no medals) : {n_zero_share}")
    print(f"  missing shares (dash)             : "
          f"{int(shares['share'].isna().sum())}")

    if max_drop is not None:
        print(f"\n!! STOP: sharp drop at {max_drop[0]} (x{max_drop[1]:.2f}). "
              "Investigate before modelling.")
    else:
        print("\nNo sharp drops. Totals grow as the programme expands. OK to "
              "proceed.")

    # Biggest single-edition shares, for a feel of the concentration.
    top = shares.dropna(subset=["share"]).nlargest(8, "share")
    print("\nLargest single-country single-edition shares:")
    for _, r in top.iterrows():
        print(f"  {r['country']:<20} {int(r['year'])}  "
              f"{r['share']:.3f}  ({int(r['medals'])}/{int(r['edition_total'])})")

    shares.to_csv(SHARE_OUT, index=False)
    print(f"\nwrote {SHARE_OUT}  ({len(shares)} rows)")


if __name__ == "__main__":
    main()
