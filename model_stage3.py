"""Stage 3: build the VALID / INVALID mask - the part that must be right.

A country-edition is a usable observation of competitive performance only if
the country actually competed that edition.

INVALID when:
  * dash            the country was not a CGA / did not compete that edition.
                    This encodes ordinary non-participation AND the boycotters
                    who stayed home, e.g. the 32 nations that withdrew from
                    1986 Edinburgh - a boycotter's 1986 cell is a dash and so
                    is invalid on the ordinary non-participation rule.

1986 EDINBURGH BOYCOTT - PER-COUNTRY, NOT BLANKET (fixed):
Previously the WHOLE 1986 edition was marked invalid, which deleted it even for
the 27 nations that competed normally and have real results. That was wrong:
attendees have genuine performances. We now invalidate 1986 ONLY for the
nations that were absent (their cells are dashes). The 27 attendees keep 1986.

The denominator is already correct without any adjustment: Stage 2 sums the
medals ACTUALLY AWARDED in 1986 (dashes excluded), i.e. the pool the attendees
competed over. The medals the 32 absentees would have won went to attendees, so
that pool is exactly the right share denominator. Any residual edition-level
distortion is left for the edition control added in Fix 5, not hard-coded here.

The 1986 attendee list is not guessed: it is the "Participating teams" section
of the cached 1986 Games article (27 teams, matching the article's own stated
count and the historical 32-of-~59 withdrawal). Every attendee row in our data
appears in that list; no absent (dash) nation does - see cross_check below.

Everything is cross-checked against the participant lists scraped from each
edition's main Games article (cached, no network), so we are not trusting the
CSV's own dash encoding on faith. Any edition whose participation can't be
established is listed explicitly rather than guessed at.
"""
from __future__ import annotations

import pandas as pd

import stage4

SHARE_IN = "outputs/model_shares.csv"
MASK_OUT = "outputs/model_masked.csv"

# The 1986 Edinburgh boycott is the only mass boycott in the 1930-2022 record;
# no other edition lost a comparable bloc of nations. We no longer blanket-
# invalidate it - only the absentees (dashes) are invalid; see module docstring.
BOYCOTT_EDITIONS = {1986}


def build_mask(shares: pd.DataFrame) -> pd.DataFrame:
    """Attach `valid` (bool) and `invalid_reason` to each country-edition."""
    df = shares.copy()
    df["medals"] = df["medals"].astype("Int64")

    is_dash = df["medals"].isna()
    is_1986 = df["year"].isin(BOYCOTT_EDITIONS)

    reason = pd.Series("", index=df.index, dtype=object)
    reason[is_dash] = "non-participation"
    # A 1986 dash is a boycott/absence specifically; label it so the withdrawal
    # is visible in the audit. Attendees (real 1986 value) stay VALID.
    reason[is_dash & is_1986] = "boycott-absence"
    df["invalid_reason"] = reason
    df["valid"] = ~is_dash
    # Flag 1986 attendees (real value, competed) for the Fix-5 edition control
    # and audit; these are the rows the old blanket rule wrongly deleted.
    df["boycott_attendee"] = (is_1986 & ~is_dash)
    return df


def cross_check(df: pd.DataFrame) -> list[str]:
    """Re-derive participation from the cached Games articles and compare.

    Returns a list of problems. Empty means the CSV's dash encoding matches the
    independently-scraped participant lists for every one of our countries.
    """
    problems: list[str] = []
    years = sorted(df["year"].unique())
    our_countries = set(df["country"].unique())

    for year in years:
        parts = stage4.edition_participants(year)
        if parts is None:
            problems.append(f"{year}: NO participant list could be established")
            continue
        sub = df[df["year"] == year]
        for _, r in sub.iterrows():
            country = r["country"]
            in_list = country in parts
            has_value = pd.notna(r["medals"])
            positive = has_value and int(r["medals"]) > 0
            if has_value and not in_list and not positive:
                # A real ZERO must mean "competed, won nothing", so the nation
                # must be in the participant list. (A real positive proves
                # participation on its own, so it is exempt.)
                problems.append(
                    f"{year}: {country!r} has a 0 but is NOT in participant list")
            if not has_value and in_list:
                problems.append(
                    f"{year}: {country!r} is a dash but IS in participant list")
    return problems


def main() -> None:
    shares = pd.read_csv(SHARE_IN)
    df = build_mask(shares)

    total = len(df)
    n_valid = int(df["valid"].sum())
    print("Mask summary:")
    print(f"  total country-editions : {total}")
    print(f"  VALID                  : {n_valid}")
    print(f"  INVALID                : {total - n_valid}")
    print("  invalid by reason:")
    print(df.loc[~df["valid"], "invalid_reason"].value_counts().to_string())

    # --- 1986 boycott: per-country, not blanket ---
    print("\n1986 Edinburgh boycott check (participants among our 62 countries):")
    for y in (1982, 1986, 1990):
        sub = df[df["year"] == y]
        attended = int(sub["medals"].notna().sum())
        print(f"  {y}: {attended} of our countries have a real value "
              f"(dash = {int(sub['medals'].isna().sum())})")
    n_att = int(df["boycott_attendee"].sum())
    print(f"  -> 1986 attendees kept VALID: {n_att}. Absentees (dashes) stay "
          "INVALID as 'boycott-absence'. Denominator is the medals actually "
          "awarded in 1986, which is already correct.")

    # --- South Africa 1962-1990 absence (left the Commonwealth 1961-1994) ---
    print("\nSouth Africa presence by edition (expect dash 1962-1990):")
    sa = df[df["country"] == "South Africa"].sort_values("year")
    if sa.empty:
        print("  (South Africa is not one of our 62 countries)")
    else:
        marks = []
        for _, r in sa.iterrows():
            token = "-" if pd.isna(r["medals"]) else str(int(r["medals"]))
            marks.append(f"{int(r['year'])}:{token}")
        print("  " + "  ".join(marks))

    # --- independent cross-check against the cached participant lists ---
    print("\nCross-check vs scraped participant lists (offline, from cache):")
    problems = cross_check(df)
    if not problems:
        print("  OK - every dash/0 in our 62 countries matches the "
              "independently-scraped participant lists. No inconsistencies.")
    else:
        print(f"  {len(problems)} inconsistency(ies) - listing all:")
        for p in problems:
            print("   ", p)

    df.to_csv(MASK_OUT, index=False)
    print(f"\nwrote {MASK_OUT}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
