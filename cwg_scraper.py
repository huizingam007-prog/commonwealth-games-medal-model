"""Commonwealth Games restricted-medal scraper.

Counts medals per country per Games edition (1930-2022), restricted to the
10 sports on the Glasgow 2026 programme.

Two parsing modes:
  * SUMMARY  - read the page's "Medals won by nation" table directly
               (athletics, swimming, boxing, judo, weightlifting, bowls,
               netball, 3x3 basketball).
  * TALLY    - the page covers a broader sport, so count medals from the
               per-event result tables under a specific sub-discipline
               heading (track cycling -> "Track"; artistic gymnastics ->
               "Artistic"). This deliberately EXCLUDES road/mountain-bike/
               para-track cycling and rhythmic gymnastics.

Network use is polite: descriptive User-Agent, ~1 request/second, and every
response is cached to disk so re-runs don't refetch.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests
from bs4 import BeautifulSoup, Tag

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = (
    "CWG-medal-scraper/0.2 (Commonwealth Games research; "
    "https://github.com/huizingam007-prog/commonwealth-games-medal-model)"
)
CACHE_DIR = Path("cache")
REQUEST_PAUSE_S = 1.0  # politeness: ~1 req/sec against a volunteer-run site

# --------------------------------------------------------------------------
# Editions: the Games changed name over time, so titles are era-dependent.
# --------------------------------------------------------------------------
EDITIONS = [
    1930, 1934, 1938, 1950, 1954, 1958, 1962, 1966, 1970, 1974, 1978,
    1982, 1986, 1990, 1994, 1998, 2002, 2006, 2010, 2014, 2018, 2022,
]


def games_name(year: int) -> str:
    """The Games' official name in a given year (used to build titles)."""
    if year <= 1950:
        return "British Empire Games"
    if year <= 1966:
        return "British Empire and Commonwealth Games"
    if year <= 1974:
        return "British Commonwealth Games"
    return "Commonwealth Games"


def edition_title(year: int) -> str:
    """Main Games article title, e.g. '1954 British Empire and ... Games'."""
    return f"{year} {games_name(year)}"


# --------------------------------------------------------------------------
# Sport configuration.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Sport:
    key: str                     # our canonical label used in outputs
    page_stems: tuple[str, ...]  # candidate "<stem> at the <edition>" titles
    mode: str                    # "summary" or "tally"
    section: Optional[str] = None  # heading to bound the tally (tally mode)
    years: Optional[tuple[int, ...]] = None  # restrict to these years if set


SPORTS: tuple[Sport, ...] = (
    Sport("athletics", ("Athletics",), "summary"),
    Sport("swimming", ("Swimming", "Swimming and diving"), "summary"),
    # 3x3 basketball only entered the programme in 2022.
    Sport("3x3 basketball", ("3x3 basketball", "Basketball"), "summary",
          years=(2022,)),
    Sport("artistic gymnastics", ("Gymnastics",), "tally", section="Artistic"),
    Sport("boxing", ("Boxing",), "summary"),
    Sport("judo", ("Judo",), "summary"),
    Sport("track cycling", ("Cycling",), "tally", section="Track"),
    # Netball is a single tournament with only a 3-team podium (no per-nation
    # medal table), so it needs the "podium" parser.
    Sport("netball", ("Netball",), "podium"),
    Sport("weightlifting", ("Weightlifting",), "summary"),
    Sport("lawn bowls", ("Lawn bowls", "Bowls"), "summary"),
)


# --------------------------------------------------------------------------
# Fetching + on-disk cache.
# --------------------------------------------------------------------------
def _cache_path(kind: str, key: str) -> Path:
    """A filesystem-safe cache path for a given request key."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", key)
    return CACHE_DIR / f"{kind}__{safe}.json"


def _get_json(params: dict[str, str], cache_key: str) -> dict:
    """GET the API with disk caching. Only real network hits are rate-limited."""
    path = _cache_path("api", cache_key)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    resp = requests.get(
        API, params=params, headers={"User-Agent": USER_AGENT}, timeout=30
    )
    resp.raise_for_status()
    data = resp.json()
    CACHE_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(REQUEST_PAUSE_S)
    return data


def parse_page(title: str) -> Optional[str]:
    """Return rendered HTML for a page, or None if it does not exist.

    Uses action=parse. A non-existent page returns an error with code
    'missingtitle' (or similar); we translate that to None so callers can
    try the next title variant.
    """
    data = _get_json(
        {
            "action": "parse",
            "page": title,
            "prop": "text",
            "format": "json",
            "formatversion": "2",
            "redirects": "1",
        },
        cache_key=f"parse_{title}",
    )
    if "error" in data:
        return None
    return data["parse"]["text"]


def search_title(query: str) -> Optional[str]:
    """Fall back to the search API; return the top result's title, or None."""
    data = _get_json(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": "1",
            "format": "json",
            "formatversion": "2",
        },
        cache_key=f"search_{query}",
    )
    hits = data.get("query", {}).get("search", [])
    return hits[0]["title"] if hits else None


# --------------------------------------------------------------------------
# Parsing helpers.
# --------------------------------------------------------------------------
def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _medal_cols(headers: list[str]) -> bool:
    return {"gold", "silver", "bronze", "total"}.issubset(set(headers))


# Header labels used for the nation column across eras. Modern pages use
# "CGA" (Commonwealth Games Association) instead of "Nation".
_NATION_HEADERS = {"nation", "team", "country", "cga"}


def find_summary_table(html: str) -> Optional[Tag]:
    """Find a per-nation medal table (Rank/Nation/Gold/Silver/Bronze/Total)."""
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table", class_="wikitable"):
        first_row = table.find("tr")
        if first_row is None:
            continue
        headers = [_clean(c.get_text()).lower()
                   for c in first_row.find_all(["th", "td"])]
        has_nation = any(h in _NATION_HEADERS for h in headers)
        if has_nation and _medal_cols(headers):
            return table
    return None


def parse_summary_table(table: Tag) -> list[tuple[str, int]]:
    """Extract (nation, total) from a medal table.

    Index from the RIGHT: on tied ranks Wikipedia drops the leading Rank
    cell, so absolute column indices would silently miss those rows. The
    last four cells are always Gold/Silver/Bronze/Total; the nation sits at
    cells[-5]. The trailing 'Totals (N)' summary row is skipped by label.
    """
    results: list[tuple[str, int]] = []
    for row in table.find_all("tr")[1:]:
        texts = [_clean(c.get_text(" ")) for c in row.find_all(["th", "td"])]
        if len(texts) < 5:
            continue
        nation = texts[-5]
        if nation.lower().startswith("total"):
            continue
        total_raw = texts[-1]
        if not total_raw.isdigit():
            continue
        results.append((nation, int(total_raw)))
    return results


# Nations are credited in event/podium cells via anchor titles. Two shapes:
#   "<Nation> at the <year> ... Games"      (event tables, most sports)
#   "<Nation> national <sport> team"        (netball / team-sport podiums)
_NATION_LINK_RES = (
    re.compile(r"^(.*?) at the .*\bGames\b", re.IGNORECASE),
    re.compile(r"^(.*?) national .*\bteam\b", re.IGNORECASE),
)


def _nation_from_title(title: str) -> Optional[str]:
    for rx in _NATION_LINK_RES:
        m = rx.match(title)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return None


# Older pages have no nation links; they append a code in the cell text,
# e.g. "Martin Vinnicombe ( AUS )". Codes are 2-4 uppercase letters.
_CODE_RE = re.compile(r"\(\s*([A-Z]{2,4})\s*\)")


def _nations_in_cell(cell: Tag) -> list[str]:
    """Distinct nations credited in one medal cell.

    Prefer anchor titles ("Australia at the 2014 Commonwealth Games",
    "England national netball team"); if a cell has none (older pages), fall
    back to bracketed 3-letter codes in the text ("( AUS )"). We never mix
    the two, so the same nation isn't counted twice under two spellings.

    Distinct-within-cell handles relays/teams (one nation, many athletes ->
    1) and shared medals (two nations in one cell -> 2) correctly. Score
    cells and event-name cells yield nothing.
    """
    seen: list[str] = []
    for a in cell.find_all("a"):
        nation = _nation_from_title(a.get("title") or "")
        if nation and nation not in seen:
            seen.append(nation)
    if seen:
        return seen
    for code in _CODE_RE.findall(cell.get_text(" ")):
        if code not in seen:
            seen.append(code)
    return seen


def _heading_level(tag: Tag) -> int:
    """2/3/4 for h2/h3/h4."""
    return int(tag.name[1])


def _section_matches(heading_text: str, section: str) -> bool:
    """True if a heading names the wanted sub-discipline.

    Matches the bare label ("Track", "Artistic") and the qualified form
    ("Track cycling", "Artistic gymnastics"), but NOT "Para-track cycling".
    """
    return heading_text == section or heading_text.startswith(section + " ")


def tally_discipline(html: str, section: str) -> Optional[list[tuple[str, int]]]:
    """Count per-nation medals from event tables under one section heading.

    The section heading (e.g. "Track cycling", h3) may contain deeper
    sub-headings ("Men"/"Women", h4) that hold the actual event tables, so we
    collect every event table from the heading up to the next heading of the
    SAME OR HIGHER rank. That spans the h4 subsections while stopping at the
    sibling "Para-track cycling" / "Rhythmic" h3.

    Returns None (not an empty list) when the section heading isn't found or
    yields no event tables, so callers can flag early combined-table editions
    for manual review rather than silently reporting zero.
    """
    soup = BeautifulSoup(html, "html.parser")

    heading = None
    for h in soup.find_all(["h2", "h3", "h4"]):
        if _section_matches(_clean(h.get_text().replace("[edit]", "")), section):
            heading = h
            break
    if heading is None:
        return None
    section_level = _heading_level(heading)

    counts: dict[str, int] = {}
    found_table = False
    for el in heading.find_all_next(["h2", "h3", "h4", "table"]):
        if el.name in ("h2", "h3", "h4"):
            if _heading_level(el) <= section_level:
                break  # left the section
            continue   # a deeper subsection (Men/Women) - keep going
        if "wikitable" not in (el.get("class") or []):
            continue
        first_row = el.find("tr")
        headers = ([_clean(c.get_text()).lower()
                    for c in first_row.find_all(["th", "td"])]
                   if first_row else [])
        # Event result tables are [event, gold, silver, bronze].
        if not {"gold", "silver", "bronze"}.issubset(set(headers)):
            continue
        found_table = True
        for row in el.find_all("tr")[1:]:
            cells = row.find_all(["th", "td"])
            if len(cells) < 4:
                continue
            # Scan every cell after the event-name column. Medal cells hold
            # one nation each; score cells (gymnastics) hold none. This is
            # robust to score columns interleaved between the medal columns.
            for medal_cell in cells[1:]:
                for nation in _nations_in_cell(medal_cell):
                    counts[nation] = counts.get(nation, 0) + 1

    if not found_table:
        return None
    return sorted(counts.items(), key=lambda kv: kv[1], reverse=True)


# Event-name keywords used to separate sub-disciplines when a page has no
# clean grouping heading (older editions with one combined "Medallists" table).
_ROAD_MTB_KEYWORDS = ("road", "mountain", "cross-country", "cross country",
                      "bmx", "cyclo")
_RHYTHMIC_KEYWORDS = ("rhythmic", "hoop", "ribbon", "clubs", "rope", "ball")


def _event_tables(soup: BeautifulSoup) -> list[Tag]:
    """All [Event, Gold, Silver, Bronze] result tables on a page."""
    out: list[Tag] = []
    for tbl in soup.find_all("table", class_="wikitable"):
        first_row = tbl.find("tr")
        if first_row is None:
            continue
        headers = [_clean(c.get_text()).lower()
                   for c in first_row.find_all(["th", "td"])]
        if headers[:1] == ["event"] and {"gold", "silver", "bronze"}.issubset(set(headers)):
            out.append(tbl)
    return out


def classify_tally(html: str, sport_key: str) -> Optional[list[tuple[str, int]]]:
    """Fallback tally for editions with no discipline grouping heading.

    Older pages dump every event into one combined "Medallists" table, so we
    classify by event NAME instead of by section:

      track cycling      -> keep rows whose event name is not road/MTB/BMX.
      artistic gymnastics -> keep whole tables that are not rhythmic (a table
                             is rhythmic if any event name names a rhythmic
                             apparatus). Table-level is required because
                             "All-around"/"Team" occur in BOTH disciplines.

    Returns None if there are no event tables at all (e.g. gymnastics 2006,
    which uses per-event ranking tables and must be flagged, not guessed).
    """
    soup = BeautifulSoup(html, "html.parser")
    tables = _event_tables(soup)
    if not tables:
        return None

    counts: dict[str, int] = {}

    def add_row(row: Tag) -> None:
        cells = row.find_all(["th", "td"])
        if len(cells) < 4:
            return
        # Every cell after the event name; score cells contribute no nation.
        for medal_cell in cells[1:]:
            for nation in _nations_in_cell(medal_cell):
                counts[nation] = counts.get(nation, 0) + 1

    for tbl in tables:
        rows = tbl.find_all("tr")[1:]
        event_names = [_clean(r.find(["th", "td"]).get_text()).lower()
                       for r in rows if r.find(["th", "td"])]
        if sport_key == "artistic gymnastics":
            # Skip a table that is a rhythmic-gymnastics result table.
            if any(any(k in name for k in _RHYTHMIC_KEYWORDS)
                   for name in event_names):
                continue
            for row in rows:
                add_row(row)
        elif sport_key == "track cycling":
            for row in rows:
                name_cell = row.find(["th", "td"])
                name = _clean(name_cell.get_text()).lower() if name_cell else ""
                if any(k in name for k in _ROAD_MTB_KEYWORDS):
                    continue  # road / mountain-bike event -> not track
                add_row(row)
        else:
            return None

    return sorted(counts.items(), key=lambda kv: kv[1], reverse=True)


def page_nation_vocabulary(html: str) -> list[str]:
    """Distinct nation strings named in a page's whole-sport medal table.

    Used to recognise nations in event cells on older pages, where the nation
    is only a bare country link ("New Zealand") or trailing plain text
    ("... Mockridge Australia") rather than an "at the Games" link. The medal
    table is the authoritative list of who competed on that page, so matching
    against it avoids false hits. Codes and host-nation "*" markers are
    stripped; the raw code (e.g. "ENG") is kept as an additional token.
    """
    table = find_summary_table(html)
    if table is None:
        return []
    vocab: list[str] = []
    for nation, _ in parse_summary_table(table):
        name = re.sub(r"\(([A-Z]{2,4})\)", "", nation)  # drop "(ENG)"
        name = name.replace("*", "").strip()
        if name and name not in vocab:
            vocab.append(name)
        m = re.search(r"\(([A-Z]{2,4})\)", nation)
        if m and m.group(1) not in vocab:
            vocab.append(m.group(1))
    return vocab


_GLOBAL_VOCAB: Optional[list[str]] = None


def global_nation_vocabulary() -> list[str]:
    """Union of every nation string seen in any cached page's medal table.

    Provides a Commonwealth-wide vocabulary for recognising bare country
    links on pages that have no medal table of their own (e.g. gymnastics
    2006). Built once from the on-disk cache and memoised.
    """
    global _GLOBAL_VOCAB
    if _GLOBAL_VOCAB is not None:
        return _GLOBAL_VOCAB
    vocab: list[str] = []
    for path in CACHE_DIR.glob("api__parse_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if "parse" not in data:
            continue
        for name in page_nation_vocabulary(data["parse"]["text"]):
            if name not in vocab:
                vocab.append(name)
    _GLOBAL_VOCAB = vocab
    return vocab


def recognise_nations(cell: Tag, vocab: list[str]) -> list[str]:
    """Nations in a cell, matched against a known page vocabulary.

    Tries, in order: standard "at the Games"/"national team" anchor titles;
    bare anchor titles that equal a known nation; bracketed codes; and finally
    known nation names appearing in the cell's plain text. Longest names are
    matched first so "South Africa" wins over any shorter overlap. Returns at
    most one nation (the medal cell names a single winner/team); shared-medal
    handling is left to the caller if ever needed.
    """
    # 1) explicit "<Nation> at the ... Games" / "national ... team" links.
    for a in cell.find_all("a"):
        nation = _nation_from_title(a.get("title") or "")
        if nation:
            return [nation]
    # 2) a bare country link whose title is exactly a known nation.
    for a in cell.find_all("a"):
        title = _clean(a.get("title") or "")
        if title in vocab:
            return [title]
    # 3) a bracketed 3-letter code.
    codes = _CODE_RE.findall(cell.get_text(" "))
    if codes:
        return [codes[0]]
    # 4) a known nation name embedded in the cell text (longest first).
    text = _clean(cell.get_text(" "))
    for name in sorted(vocab, key=len, reverse=True):
        if name and name in text:
            return [name]
    return []


def parse_podium(html: str) -> Optional[list[tuple[str, int]]]:
    """One medal each to the gold/silver/bronze nation of a single tournament.

    Netball pages carry no per-nation medal table, only a 'Medallists' table
    whose first data row lists the three teams. We read one nation per medal
    column from that row. Returns None if no such podium table is found.
    """
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table", class_="wikitable"):
        first_row = table.find("tr")
        if first_row is None:
            continue
        headers = [_clean(c.get_text()).lower()
                   for c in first_row.find_all(["th", "td"])]
        # A podium table has gold/silver/bronze but is NOT a per-nation medal
        # table (no total column, no rank/nation column).
        is_podium = (
            {"gold", "silver", "bronze"}.issubset(set(headers))
            and "total" not in headers
            and not (set(headers) & _NATION_HEADERS)
            and "rank" not in headers
        )
        if not is_podium:
            continue
        data_rows = table.find_all("tr")[1:]
        if not data_rows:
            continue
        # The first data row holds the three medal-winning teams.
        counts: dict[str, int] = {}
        for cell in data_rows[0].find_all(["th", "td"]):
            nations = _nations_in_cell(cell)
            if nations:
                counts[nations[0]] = counts.get(nations[0], 0) + 1
        if counts:
            return sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    return None
