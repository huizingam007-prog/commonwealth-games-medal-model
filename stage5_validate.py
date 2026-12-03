"""Stage 5: validation report. Prints the checks; asserts nothing.

  1. Per-edition medal total and rough event count (total/3), plus which of
     the 10 sports were parsed - a sharp drop usually means a page failed.
  2. The 2018 and 2022 columns, to eyeball against an external file.
  3. Countries whose total jumps >3x between consecutive editions (a classic
     symptom of a nation-name mapping failure merging/splitting a row).
"""
from __future__ import annotations

import csv

import cwg_scraper as cwg
import stage2
import stage2b
import stage4


def sports_parsed_per_edition() -> dict[int, list[str]]:
    """Which of the 10 sports yielded medals each edition (for gap-spotting)."""
    out: dict[int, list[str]] = {y: [] for y in cwg.EDITIONS}
    residual = stage2b.collect()
    for (sport_key, year), medals in residual.items():
        if medals:
            out[year].append(sport_key)
    for sport in cwg.SPORTS:
        for year in cwg.EDITIONS:
            if (sport.key, year) in residual:
                continue
            a = stage2.run_one(sport, year)
            if a.status == "ok":
                out[year].append(sport.key)
    return out


def main() -> None:
    counts = stage4.medal_counts()
    parsed = sports_parsed_per_edition()

    print("=" * 72)
    print("1. Per-edition medal totals (should trend upward; a sharp drop "
          "means a missing/failed page)")
    print(f"{'year':>6} {'medals':>7} {'~events':>8} {'sports':>7}  parsed")
    prev = None
    for y in cwg.EDITIONS:
        total = sum(counts[y].values())
        n_sports = len(parsed[y])
        arrow = ""
        if prev is not None and total < prev * 0.7:
            arrow = "  <-- sharp drop, check pages"
        print(f"{y:>6} {total:>7} {total/3:>8.0f} {n_sports:>5}/10  "
              f"{sorted(parsed[y])}{arrow}")
        prev = total

    print("\n" + "=" * 72)
    print("2. 2018 & 2022 columns (top 20 by all-time total) - eyeball vs your file")
    rows = list(csv.reader(open(stage4.OUT_CSV, encoding="utf-8")))
    hdr = rows[0]
    i18, i22 = hdr.index("total_2018"), hdr.index("total_2022")
    print(f"    {'country':<28}{'2018':>6}{'2022':>6}")
    for r in rows[1:21]:
        print(f"    {r[0]:<28}{r[i18]:>6}{r[i22]:>6}")

    print("\n" + "=" * 72)
    print("3. >3x jumps between consecutive editions (possible mapping failure)")
    years = [int(h.split("_")[1]) for h in hdr[1:]]
    flagged = 0
    for r in rows[1:]:
        country = r[0]
        vals = r[1:]
        for a, b, ya, yb in zip(vals, vals[1:], years, years[1:]):
            if a in ("-", "0") or b in ("-", "0"):
                continue
            ia, ib = int(a), int(b)
            if ia >= 3 and (ib > 3 * ia or ia > 3 * ib):
                print(f"    {country:<26} {ya}:{ia} -> {yb}:{ib}")
                flagged += 1
    if not flagged:
        print("    none")


if __name__ == "__main__":
    main()
