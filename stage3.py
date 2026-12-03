"""Stage 3: normalise historical nation names/codes to modern ones.

Input tokens come in four decorations that all denote the same nation:
    "Australia", "Australia (AUS)", "Australia *", "AUS"
So we first strip the "(CODE)" suffix and the "*" host-nation marker, map a
bare 3-letter code to its nation, then apply an explicit historical->modern
map. Home nations stay separate (England/Scotland/Wales/Northern Ireland),
and Newfoundland is deliberately NOT merged into Canada.

Anything that survives without an explicit decision is printed for review -
we never silently guess.
"""
from __future__ import annotations

import re

# Bare 3-letter codes that appear WITHOUT a name (older code-only tables).
CODE_MAP: dict[str, str] = {
    "AUS": "Australia", "CAN": "Canada", "ENG": "England",
    "NIR": "Northern Ireland", "NZL": "New Zealand", "SAF": "South Africa",
    "SCO": "Scotland", "WAL": "Wales",
}

# Historical / colonial names -> modern nation, per the project spec plus the
# extra historical entrants actually seen in the scraped data.
NAME_MAP: dict[str, str] = {
    # --- from the spec ---
    "Rhodesia": "Zimbabwe",
    "Southern Rhodesia": "Zimbabwe",
    "Northern Rhodesia": "Zambia",
    "Ceylon": "Sri Lanka",
    "Malaya": "Malaysia",
    "North Borneo": "Malaysia",
    "Sarawak": "Malaysia",
    "Gold Coast": "Ghana",
    "British Guiana": "Guyana",
    "British Honduras": "Belize",
    "Swaziland": "Eswatini",
    "Western Samoa": "Samoa",
    "Burma": "Myanmar",
    # Newfoundland intentionally absent -> keeps its own name (do NOT merge).
    # --- extra tidy-ups seen in the data (mechanical, not judgement calls) ---
    "Papua and New Guinea": "Papua New Guinea",
    "The Gambia": "Gambia",
    "Saint Vincent": "Saint Vincent and the Grenadines",
    "Bahama Islands": "Bahamas",  # 1958 article's name for the Bahamas
    "United Republic of Tanzania": "Tanzania",
    "Brunei Darussalam": "Brunei",
    "Irish Free State": "Ireland",
}

# Tokens that are NOT a clean 1:1 historical rename and need a human call.
# Surfaced to the user rather than mapped silently.
NEEDS_DECISION: dict[str, str] = {
    "Rhodesia and Nyasaland": (
        "1958 federation of Southern Rhodesia + Northern Rhodesia + Nyasaland "
        "-> today spans Zimbabwe + Zambia + Malawi; no single modern nation."),
    "Ireland": (
        "Competed at the early (1930s) Games as 'Ireland' (the whole island / "
        "Free State), distinct from today's 'Northern Ireland'. Keep separate?"),
}

_CODE_SUFFIX = re.compile(r"\(([A-Z]{2,4})\)")


def normalise_nation(raw: str) -> str:
    """Map any decorated/historical token to its modern nation name."""
    s = raw.strip()
    s = _CODE_SUFFIX.sub("", s)          # drop "(ENG)"
    s = s.replace("*", "").strip()        # drop host-nation marker
    if re.fullmatch(r"[A-Z]{2,4}", s):    # a bare code like "AUS"
        return CODE_MAP.get(s, s)
    return NAME_MAP.get(s, s)


def _demo() -> None:
    """Print the normalisation of every raw token seen, and flag decisions."""
    import stage2
    import stage2b
    import cwg_scraper as cwg

    raw: set[str] = set()
    for sport in cwg.SPORTS:
        for year in cwg.EDITIONS:
            a = stage2.run_one(sport, year)
            if a.status == "ok":
                raw.update(n for n, _ in a.rows)
    for medals in stage2b.collect().values():
        raw.update(m.nation for m in medals)

    mapping = {r: normalise_nation(r) for r in raw}
    modern = sorted(set(mapping.values()))
    print(f"{len(raw)} raw tokens -> {len(modern)} modern nations\n")
    print("Modern nations:")
    for m in modern:
        print("   ", m)

    print("\nHistorical/code tokens that were remapped:")
    for r in sorted(raw):
        if mapping[r] != normalise_nation(r.split("(")[0]) or mapping[r] != r:
            base = _CODE_SUFFIX.sub("", r).replace("*", "").strip()
            if mapping[r] != base:
                print(f"    {r!r:34} -> {mapping[r]}")

    print("\nFLAG - tokens needing your decision:")
    for tok, why in NEEDS_DECISION.items():
        present = any(tok in r for r in raw)
        print(f"    {tok!r}  (seen={present})\n        {why}")


if __name__ == "__main__":
    _demo()
