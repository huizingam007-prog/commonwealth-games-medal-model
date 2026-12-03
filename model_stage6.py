"""Stage 6: drop countries with fewer than 8 surviving windows, and drop
no-signal countries whose windows are mostly all-zero.

A within-country (fixed-effects) autoregression needs enough repeated
observations per country to estimate that country's own dynamics. Countries
with a handful of windows contribute almost nothing but noise and unstable
fixed effects, so we keep only those with >= 8 windows. (This threshold was
lowered from 10 to 8; see the report's Section 3 note.)

NO-SIGNAL EXCLUSION (Fix 2): Jersey, Malawi and Guernsey each pass the window
count but >50% of their windows have target AND all three lags == 0. Such a row
is 0 = alpha_i + beta1*0 + ... : it does not identify any slope, only pins the
country's fixed effect near zero, and because we cluster by country each is a
full cluster inflating the inferential base without adding information. Their
lone single-medal blips enter as noise-as-dynamics. They are dropped HERE, at
the panel stage - NOT from the share denominator. Their medals still count in
each edition's total (Stage 2), so every other country's share is unchanged;
per-edition shares still sum to 1.0. Verified in main().
"""
from __future__ import annotations

import pandas as pd

HOSTED_IN = "outputs/model_hosted.csv"
SHARE_IN = "outputs/model_shares.csv"
PANEL_OUT = "outputs/model_panel.csv"

MIN_WINDOWS = 8
NO_SIGNAL = {"Jersey", "Malawi", "Guernsey"}


def main() -> None:
    df = pd.read_csv(HOSTED_IN)
    counts = df.groupby("country").size().sort_values(ascending=False)

    keep = [c for c in counts[counts >= MIN_WINDOWS].index if c not in NO_SIGNAL]
    kept = df[df["country"].isin(keep)].copy()

    dropped_nosignal = sorted(NO_SIGNAL & set(counts[counts >= MIN_WINDOWS].index))
    print(f"Countries before : {df['country'].nunique()}  ({len(df)} windows)")
    print(f"Threshold        : >= {MIN_WINDOWS} windows")
    print(f"No-signal dropped: {dropped_nosignal}")
    print(f"Countries kept   : {len(keep)}  ({len(kept)} windows)")
    print(f"Countries dropped: {df['country'].nunique() - len(keep)}  "
          f"({len(df) - len(kept)} windows)")

    # Denominator invariant: dropping countries here must NOT move any share.
    shares = pd.read_csv(SHARE_IN)
    per_ed = shares.dropna(subset=["share"]).groupby("year")["share"].sum()
    ok = bool((per_ed.round(9) == 1.0).all())
    print(f"Share-denominator check: every edition still sums to 1.0 -> {ok} "
          f"(min {per_ed.min():.6f}, max {per_ed.max():.6f})")

    print("\nKept (country: windows):")
    for c, n in counts[counts >= MIN_WINDOWS].items():
        if c in keep:
            print(f"  {c:<22} {n}")

    dropped = counts[(counts < MIN_WINDOWS)]
    print(f"\nDropped for < {MIN_WINDOWS} windows ({len(dropped)} countries):")
    print("  " + ", ".join(f"{c}({n})" for c, n in dropped.items()))

    print(f"\nHost rows retained: {int(kept['host'].sum())} of "
          f"{int(df['host'].sum())}")

    kept.to_csv(PANEL_OUT, index=False)
    print(f"\nwrote {PANEL_OUT}  ({len(kept)} rows, {len(keep)} countries)")


if __name__ == "__main__":
    main()
