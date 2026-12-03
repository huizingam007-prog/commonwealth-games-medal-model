"""Stage 5: host-nation binary.

`host` = 1 when the country IS the specific home nation staging that edition,
0 otherwise. The home nation is the actual CGA, never "the UK": Scotland hosts
1970/1986/2014, England 1934/2002/2022, Wales 1958, so an England row is NOT a
host in 2014 and a Scotland row is NOT a host in 2022.

The flag lives on the TARGET edition of each window (the outcome being
modelled). Host editions that fall in the 1986-1998 window-hole contribute no
rows; that is reported, not hidden.
"""
from __future__ import annotations

import pandas as pd

WINDOWS_IN = "outputs/model_windows.csv"
HOSTED_OUT = "outputs/model_hosted.csv"

# Host CGA of every edition 1930-2022 (specific home nation, not "UK").
HOSTS: dict[int, str] = {
    1930: "Canada",        # Hamilton
    1934: "England",       # London
    1938: "Australia",     # Sydney
    1950: "New Zealand",   # Auckland
    1954: "Canada",        # Vancouver
    1958: "Wales",         # Cardiff
    1962: "Australia",     # Perth
    1966: "Jamaica",       # Kingston
    1970: "Scotland",      # Edinburgh
    1974: "New Zealand",   # Christchurch
    1978: "Canada",        # Edmonton
    1982: "Australia",     # Brisbane
    1986: "Scotland",      # Edinburgh
    1990: "New Zealand",   # Auckland
    1994: "Canada",        # Victoria
    1998: "Malaysia",      # Kuala Lumpur
    2002: "England",       # Manchester
    2006: "Australia",     # Melbourne
    2010: "India",         # Delhi
    2014: "Scotland",      # Glasgow
    2018: "Australia",     # Gold Coast
    2022: "England",       # Birmingham
}


def add_host(windows: pd.DataFrame) -> pd.DataFrame:
    df = windows.copy()
    df["host"] = (df["year"].map(HOSTS) == df["country"]).astype(int)
    return df


def main() -> None:
    windows = pd.read_csv(WINDOWS_IN)
    df = add_host(windows)

    n_host = int(df["host"].sum())
    print("Host flag (specific home nation per edition):")
    print(f"  window rows        : {len(df)}")
    print(f"  host==1 rows       : {n_host}")
    print(f"  host==0 rows       : {len(df) - n_host}")

    print("\nHost rows present in the window set (target edition, host CGA):")
    hosts_present = (df[df["host"] == 1][["year", "country"]]
                     .drop_duplicates().sort_values("year"))
    for _, r in hosts_present.iterrows():
        print(f"  {int(r['year'])}  {r['country']}")

    print("\nHost editions with NO window row (host got no usable window):")
    present_years = set(hosts_present["year"])
    for year, host in sorted(HOSTS.items()):
        if year in present_years:
            continue
        reason = ""
        if year <= 1938:
            reason = "no 3 prior editions"
        elif year in (1986, 1990, 1994, 1998):
            reason = "1986-1998 window-hole (boycott lag chain)"
        else:
            reason = "host had no surviving 4-point window"
        print(f"  {year}  {host:<14} ({reason})")

    # Sanity: the flag must never fire for the wrong home nation.
    print("\nHome-nation sanity (each should be host ONLY in its own editions):")
    for hn in ("England", "Scotland", "Wales", "Northern Ireland"):
        yrs = sorted(int(y) for y, c in HOSTS.items() if c == hn)
        got = sorted(int(y) for y in df[(df["country"] == hn) & (df["host"] == 1)]["year"].unique())
        print(f"  {hn:<16} hosts {yrs} -> flagged in windows {got}")

    df.to_csv(HOSTED_OUT, index=False)
    print(f"\nwrote {HOSTED_OUT}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
