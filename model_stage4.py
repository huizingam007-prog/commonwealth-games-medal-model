"""Stage 4: build lag windows and apply the validity mask strictly.

For each country the rows are ordered by edition, and every one of the 22
editions is present as a row (dashes included), so a positional shift lands on
the immediately preceding EDITION - which is what an autoregressive term wants
here ("your share last Games"), not a fixed calendar offset.

    lag1 = share at the previous edition
    lag2 = share two editions back
    lag3 = share three editions back

STRICT mask rule: a window at edition t survives ONLY if t AND t-1 AND t-2 AND
t-3 are all VALID. If any of the four is invalid (dash or the 1986 boycott
edition) the whole window is dropped - we never let an invalid cell leak in as
a lag value or as a target.

Caveat surfaced, not hidden: editions are not evenly spaced. The WWII gap means
the edition BEFORE 1950 is 1938 (12 years, not 4). Positional lags treat it as
one step. Windows spanning that gap are reported separately so the effect is
visible.
"""
from __future__ import annotations

import pandas as pd

MASK_IN = "outputs/model_masked.csv"
WINDOWS_OUT = "outputs/model_windows.csv"

LAGS = (1, 2, 3)


def build_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per country-edition with lag shares and validity flags."""
    df = df.sort_values(["country", "year"]).reset_index(drop=True)
    g = df.groupby("country", sort=False)

    for k in LAGS:
        df[f"lag{k}"] = g["share"].shift(k)
        df[f"lag{k}_valid"] = g["valid"].shift(k)
        df[f"lag{k}_year"] = g["year"].shift(k).astype("Int64")

    # Window is usable only if the target and all three lags are valid.
    valid_lag = pd.concat([df[f"lag{k}_valid"] == True for k in LAGS], axis=1).all(axis=1)
    df["window_ok"] = df["valid"] & valid_lag

    # Does the window straddle the 1938->1950 WWII gap? Check the gap between
    # each CONSECUTIVE pair of editions in the window (t->t-1, t-1->t-2,
    # t-2->t-3); a normal step is 4 years, the WWII gap is 12.
    edition_years = [df["year"], df["lag1_year"], df["lag2_year"], df["lag3_year"]]
    spans = pd.Series(False, index=df.index)
    for newer, older in zip(edition_years, edition_years[1:]):
        spans |= (newer - older).gt(6).fillna(False)
    df["spans_wwii_gap"] = df["window_ok"] & spans
    return df


def main() -> None:
    df = pd.read_csv(MASK_IN)
    df = build_windows(df)

    windows = df[df["window_ok"]].copy()
    print("Window construction (strict mask: t, t-1, t-2, t-3 all VALID):")
    print(f"  country-editions total        : {len(df)}")
    print(f"  have a valid target share      : {int(df['valid'].sum())}")
    print(f"  SURVIVING 4-point windows      : {len(windows)}")
    print(f"    of which span the WWII gap    : {int(windows['spans_wwii_gap'].sum())}")

    print("\nSurviving windows per target edition:")
    per_ed = windows.groupby("year").size()
    for year in sorted(df["year"].unique()):
        n = int(per_ed.get(year, 0))
        note = ""
        if year <= 1938 + 0:
            note = "  (too early: no 3 prior editions)" if n == 0 else ""
        if year == 1986:
            note = "  (0: 1986 is an invalid boycott edition)"
        if year in (1990, 1994, 1998) and n == 0:
            note = "  (lag chain hits invalid 1986)"
        print(f"  {year}: {n:>3}{note}")

    print("\nWhy windows are lost (share of the 837 valid targets that still "
          "fail the lag test):")
    valid_targets = df[df["valid"]]
    failed = valid_targets[~valid_targets["window_ok"]]
    print(f"  valid targets with an INVALID lag in window : {len(failed)}")
    # How often is 1986 the culprit in a lag slot?
    hits_1986 = 0
    for _, r in failed.iterrows():
        if 1986 in {r.get("lag1_year"), r.get("lag2_year"), r.get("lag3_year")}:
            hits_1986 += 1
    print(f"    ...because a lag lands on invalid 1986      : {hits_1986}")

    print("\nWindows per country (top 12 by count):")
    per_c = windows.groupby("country").size().sort_values(ascending=False)
    for country, n in per_c.head(12).items():
        print(f"  {country:<22} {n}")
    print(f"  ...{(per_c > 0).sum()} countries have >=1 window; "
          f"{(per_c >= 10).sum()} have >=10 (Stage 6 keeps these).")

    keep = [c for c in df.columns if not c.endswith("_valid")]
    windows[keep].to_csv(WINDOWS_OUT, index=False)
    print(f"\nwrote {WINDOWS_OUT}  ({len(windows)} rows)")


if __name__ == "__main__":
    main()
