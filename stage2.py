"""Stage 2: fetch and parse all 10 sports x 22 editions.

Writes cwg_scrape_audit.csv (one row per attempt) and caches every response
under cache/. Missing pages are expected (netball pre-1998, judo is
intermittent, 3x3 basketball only 2022) - they are logged, never crashed on.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import Optional
from urllib.parse import quote

import cwg_scraper as cwg

AUDIT_PATH = "outputs/cwg_scrape_audit.csv"

# Records which tally editions were resolved cleanly ("heading") vs by the
# event-name classifier ("classified"), so classified ones can be reviewed.
_CLASSIFIED_LOG: dict[str, list[tuple[str, int]]] = {}


def wiki_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))


@dataclass
class Attempt:
    sport: str
    year: int
    url_attempted: str
    status: str            # ok / 404 / parse_failed
    n_nations: int
    total_medals: int
    resolved_title: str    # what actually parsed (may differ via search)
    rows: list[tuple[str, int]]  # (nation, total), kept in memory for later stages
    method: str = "n/a"    # heading / classified / podium / summary / none


def resolve_html(sport: cwg.Sport, year: int) -> tuple[Optional[str], str]:
    """Return (html, title_used). Tries each stem, then the search API."""
    edition = cwg.edition_title(year)
    tried: list[str] = []
    for stem in sport.page_stems:
        title = f"{stem} at the {edition}"
        tried.append(title)
        html = cwg.parse_page(title)
        if html is not None:
            return html, title
    # Fallback: search API with a broad query. Validate the hit strictly so
    # that genuinely-missing editions (judo 1934, netball 1930, ...) stay 404
    # instead of latching onto an irrelevant page that happens to parse.
    query = f"{sport.page_stems[0]} at the {year} Commonwealth Games"
    found = cwg.search_title(query)
    if found and _plausible_hit(found, sport, year):
        html = cwg.parse_page(found)
        if html is not None:
            return html, found
    return None, tried[0]


def _plausible_hit(title: str, sport: cwg.Sport, year: int) -> bool:
    """Accept a search hit only if it names this sport AND this exact year."""
    t = title.lower()
    if f"at the {year}" not in t:
        return False
    return any(stem.lower() in t for stem in sport.page_stems)


def run_one(sport: cwg.Sport, year: int) -> Attempt:
    if sport.years is not None and year not in sport.years:
        # Sport not contested this edition by construction (e.g. 3x3 in 2022).
        title = f"{sport.page_stems[0]} at the {cwg.edition_title(year)}"
        return Attempt(sport.key, year, wiki_url(title), "404", 0, 0, title,
                       [], "n/a")

    html, title_used = resolve_html(sport, year)
    if html is None:
        return Attempt(sport.key, year, wiki_url(title_used), "404", 0, 0,
                       title_used, [], "n/a")

    if sport.mode == "summary":
        method = "summary"
        table = cwg.find_summary_table(html)
        if table is None:
            return Attempt(sport.key, year, wiki_url(title_used),
                           "parse_failed", 0, 0, title_used, [], "none")
        rows = cwg.parse_summary_table(table)
    elif sport.mode == "podium":
        method = "podium"
        rows = cwg.parse_podium(html) or []
        if not rows:
            return Attempt(sport.key, year, wiki_url(title_used),
                           "parse_failed", 0, 0, title_used, [], "none")
    else:  # tally
        assert sport.section is not None
        rows = cwg.tally_discipline(html, sport.section)
        method = "heading"
        if not rows:
            # No clean discipline heading: fall back to event-name
            # classification over the combined table, and mark it so the
            # user can review these (old cycling / gymnastics editions).
            rows = cwg.classify_tally(html, sport.key)
            method = "classified"
        if not rows:
            # Structurally different page (e.g. gymnastics 2006): flag it.
            return Attempt(sport.key, year, wiki_url(title_used),
                           "parse_failed", 0, 0, title_used, [], "none")
        _CLASSIFIED_LOG.setdefault(method, []).append((sport.key, year))

    n = len(rows)
    total = sum(t for _, t in rows)
    status = "ok" if n > 0 else "parse_failed"
    return Attempt(sport.key, year, wiki_url(title_used), status, n, total,
                   title_used, rows, method)


def main() -> list[Attempt]:
    import stage2b  # local import to avoid a cycle at module load

    attempts: list[Attempt] = []
    for sport in cwg.SPORTS:
        for year in cwg.EDITIONS:
            attempts.append(run_one(sport, year))

    # Overlay the hand-audited residual editions so the audit reflects the
    # FINAL resolved status, not just the raw first pass.
    residual = stage2b.collect()
    by_key = {(a.sport, a.year): a for a in attempts}
    for (sport_key, year), medals in residual.items():
        if not medals:
            continue
        a = by_key[(sport_key, year)]
        a.status = "ok"
        a.method = "event-level"
        a.rows = stage2b._summarise(medals)
        a.n_nations = len(a.rows)
        a.total_medals = sum(t for _, t in a.rows)

    # Write the audit log.
    with open(AUDIT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sport", "year", "url_attempted", "status",
                    "n_nations", "total_medals"])
        for a in attempts:
            w.writerow([a.sport, a.year, a.url_attempted, a.status,
                        a.n_nations, a.total_medals])

    # Console summary.
    ok = [a for a in attempts if a.status == "ok"]
    p404 = [a for a in attempts if a.status == "404"]
    pf = [a for a in attempts if a.status == "parse_failed"]
    print(f"Attempts: {len(attempts)}  ok={len(ok)}  404={len(p404)}  "
          f"parse_failed={len(pf)}")

    print("\nParse-failed (need a closer look):")
    for a in pf:
        print(f"  {a.sport:<20} {a.year}  {a.resolved_title}")

    print("\nPer-sport OK coverage (editions with a parsed table):")
    for sport in cwg.SPORTS:
        yrs = [a.year for a in ok if a.sport == sport.key]
        print(f"  {sport.key:<20} {len(yrs):>2}/22  {yrs}")

    classified = _CLASSIFIED_LOG.get("classified", [])
    if classified:
        print("\nFLAG - sub-discipline resolved by EVENT-NAME classification "
              "(combined-table editions, please review):")
        for key, year in classified:
            print(f"  {key:<20} {year}")

    return attempts


ATTEMPTS: list[Attempt] = []  # populated by main(), reused by later stages


if __name__ == "__main__":
    main()
