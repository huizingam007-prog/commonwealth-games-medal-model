"""Run the full Commonwealth Games restricted-medals pipeline.

Produces:
    cwg_scrape_audit.csv                  - one row per fetch/parse attempt
    cwg_restricted_totals_1930_2022.csv   - the wide medal table
    cache/                                 - raw cached API responses

Everything after the first run is served from cache/, so re-runs are fast and
hit the network zero times.
"""
from __future__ import annotations

import stage2
import stage4
import stage5_validate


def main() -> None:
    print("### STAGE 2/2b: fetch, parse, audit " + "#" * 34)
    stage2.main()

    print("\n### STAGE 4: assemble wide CSV " + "#" * 41)
    stage4.assemble()

    print("\n### STAGE 5: validation report " + "#" * 40)
    stage5_validate.main()


if __name__ == "__main__":
    main()
