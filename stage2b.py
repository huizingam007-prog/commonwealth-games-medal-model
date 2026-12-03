"""Stage 2b: event-level parsing for the 8 residual sub-discipline editions.

These editions have no clean discipline heading AND their combined tables
need per-event handling. Per the agreed approach this is a small, bounded,
hand-audited job, NOT a generic solver:

  * CYCLING (1950, 1966, 1970, 1974, 1982, 1998): the medallist table lists
    every event with its three medal winners. We keep only TRACK events using
    an EXPLICIT literal event->bucket map (below) - no keyword heuristic - and
    read each medal cell's nation via the page's own medal-table vocabulary.

  * GYMNASTICS 1998: artistic and rhythmic each have their own medallist
    table, and their event names collide ("All-around", "Team"). So the split
    is done at TABLE level (drop the rhythmic apparatus table), keeping every
    row of the artistic table.

  * GYMNASTICS 2006: no medallist table at all. Medalists are the top three
    rows of each per-event ranking table, grouped under "Artistic gymnastics"
    vs "Rhythmic gymnastics" h2 sections. We read the artistic section only.

Everything is stored at COUNTRY-EVENT granularity so any final number can be
traced back to the exact event it came from.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from bs4 import BeautifulSoup, Tag

import cwg_scraper as cwg

# --------------------------------------------------------------------------
# EXPLICIT hand-classification of every cycling event string encountered, from
# the medallist "Event" column of the six cycling editions. Keys are compared
# case-insensitively. track = on the Glasgow 2026 programme; road = excluded;
# skip = a Men/Women sub-header row, not an event.
# --------------------------------------------------------------------------
CYCLING_BUCKET: dict[str, str] = {
    # --- track (kept) ---
    "time trial": "track",
    "sprint 1000m": "track",
    "4000m individual pursuit": "track",
    "10-mile scratch": "track",
    "sprint": "track",
    "individual pursuit": "track",
    "10 miles scratch": "track",
    "tandem": "track",
    "team pursuit": "track",
    "1000m individual sprint": "track",
    "1,000m individual sprint": "track",
    "1,000m time trial": "track",
    "4000m team pursuit": "track",
    "scratch race": "track",
    "points race": "track",
    "3000m individual pursuit": "track",
    # --- road (excluded) ---
    "road race": "road",
    "road time trial": "road",
    "road team time trial": "road",
    # --- sub-header rows, not events ---
    "men": "skip",
    "women": "skip",
}

# Rhythmic-gymnastics apparatus: presence marks a whole table/section as
# rhythmic (to be dropped from an artistic tally).
_RHYTHMIC_APPARATUS = ("hoop", "ribbon", "clubs", "rope", "ball")


@dataclass
class Medal:
    """One medal, kept at country-event granularity for traceability."""
    sport: str
    year: int
    event: str
    medal: str      # gold / silver / bronze
    nation: str     # raw string as parsed (normalised later in Stage 3)


# --------------------------------------------------------------------------
# Helpers.
# --------------------------------------------------------------------------
def _first_event_table(soup: BeautifulSoup) -> Optional[Tag]:
    tables = cwg._event_tables(soup)
    return tables[0] if tables else None


def _is_rhythmic_table(table: Tag) -> bool:
    names = " ".join(cwg._clean(r.find(["th", "td"]).get_text()).lower()
                     for r in table.find_all("tr")[1:] if r.find(["th", "td"]))
    return any(app in names for app in _RHYTHMIC_APPARATUS)


def _medal_labels(n: int) -> list[str]:
    base = ["gold", "silver", "bronze"]
    return base[:n]


# --------------------------------------------------------------------------
# Cycling: explicit per-event track/road split from the medallist table.
# --------------------------------------------------------------------------
def parse_cycling(html: str, year: int) -> tuple[list[Medal], list[str]]:
    """Return (kept track medals, unknown-event-strings) for one cycling page."""
    soup = BeautifulSoup(html, "html.parser")
    vocab = cwg.page_nation_vocabulary(html)
    table = _first_event_table(soup)
    medals: list[Medal] = []
    unknown: list[str] = []
    if table is None:
        return medals, unknown

    for row in table.find_all("tr")[1:]:
        cells = row.find_all(["th", "td"])
        if not cells:
            continue
        event = cwg._clean(cells[0].get_text())
        bucket = CYCLING_BUCKET.get(event.lower())
        if bucket is None:
            unknown.append(f"{year}: {event!r}")
            continue
        if bucket != "track":
            continue  # road event or sub-header
        medal_cells = cells[1:]
        for label, cell in zip(_medal_labels(len(medal_cells)), medal_cells):
            for nation in cwg.recognise_nations(cell, vocab):
                medals.append(Medal("track cycling", year, event, label, nation))
    return medals, unknown


# --------------------------------------------------------------------------
# Gymnastics 1998: keep the artistic medallist table, drop the rhythmic one.
# --------------------------------------------------------------------------
# Gymnastics editions whose medalists sit in an [Event, G, S, B] medallist
# table (artistic + optionally a rhythmic table). 2006 is handled separately
# because it has ranking tables instead.
GYMNASTICS_MEDALLIST_EDITIONS = {
    1978: "Gymnastics at the 1978 Commonwealth Games",
    1998: "Gymnastics at the 1998 Commonwealth Games",
}


def parse_gymnastics_medallist(html: str, year: int) -> list[Medal]:
    soup = BeautifulSoup(html, "html.parser")
    vocab = cwg.page_nation_vocabulary(html)
    medals: list[Medal] = []
    for table in cwg._event_tables(soup):
        if _is_rhythmic_table(table):
            continue  # rhythmic apparatus table -> excluded
        for row in table.find_all("tr")[1:]:
            cells = row.find_all(["th", "td"])
            if len(cells) < 2:
                continue  # Men/Women sub-header row
            event = cwg._clean(cells[0].get_text())
            medal_cells = cells[1:]
            for label, cell in zip(_medal_labels(len(medal_cells)), medal_cells):
                for nation in cwg.recognise_nations(cell, vocab):
                    medals.append(
                        Medal("artistic gymnastics", year, event, label, nation))
    return medals


# --------------------------------------------------------------------------
# Gymnastics 2006: top-3 rows of each ranking table in the Artistic section.
# --------------------------------------------------------------------------
def parse_gymnastics_2006(html: str) -> list[Medal]:
    soup = BeautifulSoup(html, "html.parser")
    vocab = cwg.global_nation_vocabulary()  # page has no medal table of its own
    medals: list[Medal] = []

    for tbl in soup.find_all("table", class_="wikitable"):
        first_row = tbl.find("tr")
        if first_row is None:
            continue
        headers = [cwg._clean(c.get_text()).lower()
                   for c in first_row.find_all(["th", "td"])]
        # Individual ranking table: [rank, gymnast, country, point(s)] - the
        # top three ROWS are the medalists (a nation may repeat). Team table:
        # [pos, nation, name, ..., total] - nation cells are rowspanned across
        # each team's gymnasts, so we take the top three DISTINCT nations.
        # Header labels can carry footnote refs ("rank[4][5]"), so match by
        # prefix rather than equality.
        h0 = headers[0] if headers else ""
        is_individual = (h0.startswith("rank") or h0.startswith("pos")) and "country" in headers
        is_team = h0.startswith("pos") and "nation" in headers
        if not (is_individual or is_team):
            continue

        # Discipline is named at h3 ("Men's artistic gymnastics" /
        # "Rhythmic gymnastics"); the event is the h4 above the table.
        h3 = tbl.find_previous("h3")
        discipline = cwg._clean(h3.get_text().replace("[edit]", "")) if h3 else ""
        if "artistic" not in discipline.lower():
            continue  # rhythmic (or unknown) -> excluded
        event_h = tbl.find_previous("h4")
        event = cwg._clean(event_h.get_text().replace("[edit]", "")) if event_h else "?"

        # Nation per row via the global vocabulary (bare "Australia" links).
        ordered: list[str] = []
        for row in tbl.find_all("tr")[1:]:
            found = cwg.recognise_nations(row, vocab)
            ordered.append(found[0] if found else "")

        if is_individual:
            podium = [n for n in ordered if n][:3]
        else:  # collapse rowspanned duplicates, keep first 3 distinct teams
            podium = []
            for n in ordered:
                if n and (not podium or podium[-1] != n) and n not in podium:
                    podium.append(n)
            podium = podium[:3]

        for label, nation in zip(("gold", "silver", "bronze"), podium):
            medals.append(Medal("artistic gymnastics", 2006, event, label, nation))
    return medals


# --------------------------------------------------------------------------
# Driver.
# --------------------------------------------------------------------------
CYCLING_EDITIONS = {
    1950: "Cycling at the 1950 British Empire Games",
    1966: "Cycling at the 1966 British Empire and Commonwealth Games",
    1970: "Cycling at the 1970 British Commonwealth Games",
    1974: "Cycling at the 1974 British Commonwealth Games",
    1978: "Cycling at the 1978 Commonwealth Games",
    1982: "Cycling at the 1982 Commonwealth Games",
    1998: "Cycling at the 1998 Commonwealth Games",
}


def collect() -> dict[tuple[str, int], list[Medal]]:
    """Parse all 8 residual edition-sports; return medals keyed by (sport, year)."""
    out: dict[tuple[str, int], list[Medal]] = {}
    all_unknown: list[str] = []

    for year, title in CYCLING_EDITIONS.items():
        html = cwg.parse_page(title)
        medals, unknown = parse_cycling(html, year)
        out[("track cycling", year)] = medals
        all_unknown.extend(unknown)

    for year, title in GYMNASTICS_MEDALLIST_EDITIONS.items():
        out[("artistic gymnastics", year)] = parse_gymnastics_medallist(
            cwg.parse_page(title), year)
    out[("artistic gymnastics", 2006)] = parse_gymnastics_2006(
        cwg.parse_page("Gymnastics at the 2006 Commonwealth Games"))

    if all_unknown:
        print("UNCLASSIFIED event strings (add to CYCLING_BUCKET):")
        for u in all_unknown:
            print("  ", u)
    return out


def _summarise(medals: list[Medal]) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for m in medals:
        counts[m.nation] = counts.get(m.nation, 0) + 1
    return sorted(counts.items(), key=lambda kv: kv[1], reverse=True)


def main() -> None:
    data = collect()
    for (sport, year), medals in sorted(data.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        n_events = len({m.event for m in medals})
        totals = _summarise(medals)
        print(f"\n{sport} {year}: {len(medals)} medals across {n_events} events")
        print("   ", totals)


if __name__ == "__main__":
    main()
