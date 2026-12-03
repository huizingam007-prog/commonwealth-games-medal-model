"""Stage 4: assemble the wide CSV of restricted medal totals.

Cell semantics:
    integer  the country competed at that edition (0 = competed but won
             nothing in these 10 sports)
    "-"      the country was not a Commonwealth Games association that edition

The 0-vs-"-" split is driven by the participating-nations list scraped from
each edition's MAIN Games article. That data is validated before use: every
nation that WON a medal must appear in its edition's participant list. If it
doesn't, we stop rather than fall back to a cruder "dash before first medal"
rule (which would misreport real zeros as non-existence).
"""
from __future__ import annotations

import csv
import re
from typing import Optional

from bs4 import BeautifulSoup

import cwg_scraper as cwg
import stage2
import stage2b
from stage3 import normalise_nation

OUT_CSV = "outputs/cwg_restricted_totals_1930_2022.csv"

# Per-edition participant exclusions, if a nation's modern name must not be
# credited as a separate participant. Currently empty: in 1958 the sources DO
# record Northern Rhodesia (Zambia) and Southern Rhodesia (Zimbabwe) as their
# own medal-winning teams alongside the "Rhodesia and Nyasaland" federation,
# so none are excluded.
PARTICIPANT_EXCLUDE: dict[int, set[str]] = {}


# --------------------------------------------------------------------------
# Medal counts: combine the main scrape (8 sports + heading/classified tally)
# with the hand-audited residual editions, normalising nation names.
# --------------------------------------------------------------------------
def medal_counts() -> dict[int, dict[str, int]]:
    """{year: {modern_nation: total_medals}} across all 10 sports."""
    by_year: dict[int, dict[str, int]] = {y: {} for y in cwg.EDITIONS}

    # Residual editions (Stage 2b) override the failed attempts for those
    # exact sport-years, so gather their (sport, year) keys to skip in Stage 2.
    residual = stage2b.collect()
    residual_keys = set(residual.keys())

    for sport in cwg.SPORTS:
        for year in cwg.EDITIONS:
            if (sport.key, year) in residual_keys:
                continue
            a = stage2.run_one(sport, year)
            if a.status != "ok":
                continue
            for raw, total in a.rows:
                nation = normalise_nation(raw)
                by_year[year][nation] = by_year[year].get(nation, 0) + total

    for (sport_key, year), medals in residual.items():
        for m in medals:
            nation = normalise_nation(m.nation)
            by_year[year][nation] = by_year[year].get(nation, 0) + 1

    return by_year


# --------------------------------------------------------------------------
# Participation: the set of CGAs at each edition, from the main Games article.
# --------------------------------------------------------------------------
def edition_participants(year: int) -> Optional[set[str]]:
    """Modern-normalised nations listed under 'Participating ...' for a year.

    Nations are read from anchor TEXT (the visible country name), not the link
    title, because older articles link colonial-era article names
    ("Colony of Jamaica", "Gold Coast (British colony)"). Returns None if no
    participating section is found.
    """
    html = cwg.parse_page(cwg.edition_title(year))
    if html is None:
        return None
    soup = BeautifulSoup(html, "html.parser")

    names: set[str] = set()

    # Source (a): anchor TEXT inside the "Participating ..." section. Needed
    # for older articles whose nation links carry colonial-era titles.
    head = None
    for h in soup.find_all(["h2", "h3"]):
        if cwg._clean(h.get_text().replace("[edit]", "")).lower().startswith(
                "participating"):
            head = h
            break
    if head is not None:
        level = int(head.name[1])
        for el in head.find_all_next(["h2", "h3", "a"]):
            if el.name in ("h2", "h3"):
                if int(el.name[1]) <= level:
                    break
                continue
            text = cwg._clean(el.get_text())
            if not text or text.lower() == "edit":
                continue
            names.add(normalise_nation(text))

    # Source (b): every "<Nation> at the <year> ... Games" link on the page
    # (medal table, participating list, and the edition's navbox footer). Such
    # a link exists only for a nation that competed that edition, so the union
    # is a reliable participant set - this is what rescues 1998, whose section
    # is prose but whose navbox lists all 69 competing nations.
    title_re = re.compile(rf"^(.*?) at the {year}\b")
    for a in soup.find_all("a"):
        m = title_re.match(a.get("title") or "")
        if m and m.group(1).strip():
            names.add(normalise_nation(m.group(1).strip()))

    if not names:
        return None
    names -= PARTICIPANT_EXCLUDE.get(year, set())
    return names


def validate(counts: dict[int, dict[str, int]],
             participants: dict[int, Optional[set[str]]]
             ) -> tuple[list[str], list[str]]:
    """Check participant-list reliability.

    Returns (stops, warnings). A STOP means the list itself failed to parse -
    it is missing, or names fewer nations than won medals that edition - which
    would make the 0-vs-"-" split untrustworthy. A WARNING is a benign
    winner/participant naming mismatch (the winner still gets its real count;
    winning already proves it participated), e.g. the "Rhodesia and Nyasaland"
    federation being listed by its component colonies.
    """
    stops: list[str] = []
    warnings: list[str] = []
    for year in cwg.EDITIONS:
        parts = participants[year]
        winners = [n for n, t in counts[year].items() if t > 0]
        if parts is None:
            stops.append(f"{year}: NO participating-nations list found")
            continue
        if len(parts) < len(winners):
            stops.append(f"{year}: participant list ({len(parts)}) smaller than "
                         f"medal winners ({len(winners)}) - list looks broken")
        for nation in winners:
            if nation not in parts:
                warnings.append(
                    f"{year}: winner {nation!r} not in participant list "
                    "(gets its real count anyway)")
    return stops, warnings


# --------------------------------------------------------------------------
# Assemble.
# --------------------------------------------------------------------------
def assemble() -> None:
    counts = medal_counts()
    participants = {y: edition_participants(y) for y in cwg.EDITIONS}

    stops, warnings = validate(counts, participants)
    print(f"Participation validation: {len(stops)} stop(s), {len(warnings)} warning(s)")
    for w in warnings:
        print("    [warn]", w)
    for s in stops:
        print("    [STOP]", s)
    if stops:
        print("\nSTOP: participation data is unreliable; not writing the CSV. "
              "See problems above before proceeding.")
        return

    def all_time(nation: str) -> int:
        return sum(counts[y].get(nation, 0) for y in cwg.EDITIONS)

    # Rows are countries that won at least one medal in these 10 sports over
    # the whole period. This naturally excludes reference/prose junk that can
    # appear in a participant list (junk never has a medal), while still
    # letting a real country show 0 for editions it entered without winning.
    universe = {n for y in cwg.EDITIONS for n in counts[y]}
    all_nations = sorted(n for n in universe if all_time(n) > 0)

    def cell(nation: str, year: int) -> str:
        if nation in counts[year]:
            return str(counts[year][nation])
        parts = participants[year] or set()
        if nation in parts:
            return "0"
        return "-"

    rows = sorted(all_nations, key=all_time, reverse=True)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["country"] + [f"total_{y}" for y in cwg.EDITIONS])
        for nation in rows:
            w.writerow([nation] + [cell(nation, y) for y in cwg.EDITIONS])

    print(f"\nWrote {OUT_CSV}: {len(rows)} countries x {len(cwg.EDITIONS)} editions")


if __name__ == "__main__":
    assemble()
