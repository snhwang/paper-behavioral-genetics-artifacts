#!/usr/bin/env python3
"""The paper's run table (Table "The runs"): per cell, generations, births, causes of death, population.

Written 2026-11-15 for the final runs. It is descriptive and tests nothing.
The preview table was computed ad hoc. This script makes the final one
reproducible, reading the same fields as sustain.py.

Per run: the highest generation among births, the number of births, the
causes of death (from death_log), and the mean population over the
snapshots. Per cell: the range of generations and births across the seeds
of the set, the share of all deaths in the cell from each cause, and the range of
mean populations.

Usage: scripts/run_table.py [--set first|b] [--log-dir DIR] [--out DIR]

--set b was added on 2026-12-08 under amendment 7 (configuration B in the runs
table). It reads the two H2 cells at seeds 31 to 42. The default, --set first,
reads the first set's seven cells at seeds 1 to 6, as before.

--set rerun-h3 and --set rerun-h12 were added on 2026-12-13 for the rerun on
BEAR 0.6.2 (ALife design/rerun-plan-2026-12-12.md): the four H3 cells at seeds
1 to 30, and the standard haploid and diploid arms at seeds 1 to 18. B in the
rerun is --set b on the rerun's B folder.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

CELLS = ([("H3", f"h3-{m}-{a}") for m in ("conserve", "interpret") for a in ("pred", "nopred")]
         + [("H1, H2", f"h12-{a}") for a in ("std-hap", "fixed-hap", "std-dip")])
CELLS_B = [("H2, configuration B", f"h12-{a}") for a in ("std-hap", "fixed-hap")]
SETS = {"first": (CELLS, range(1, 7)), "b": (CELLS_B, range(31, 43)),
        "rerun-h3": (CELLS[:4], range(1, 31)),
        "rerun-h12": ([("H1, H1b", f"h12-{a}") for a in ("std-hap", "std-dip")], range(1, 19))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=sorted(SETS), default="first")
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "Work/behavioral-genetics-logs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/runs")
    a = ap.parse_args()
    cells, seeds = SETS[a.set]
    out = {}
    for campaign, cell in cells:
        gens, births, pops, causes = [], [], [], Counter()
        for s in seeds:
            log = json.loads((a.log_dir / f"{cell}-s{s}.json").read_text(encoding="utf-8"))
            b = log.get("birth_log") or []
            gens.append(max((x.get("generation", 0) for x in b), default=0))
            births.append(len(b))
            causes.update(d.get("cause") for d in log.get("death_log") or [])
            snaps = log.get("snapshots") or []
            pops.append(sum(x["population"] for x in snaps) / len(snaps) if snaps else float("nan"))
        total = sum(causes.values())
        out[cell] = {"campaign": campaign, "generations": [min(gens), max(gens)],
                     "births": [min(births), max(births)],
                     "mean_population": [min(pops), max(pops)],
                     "deaths": total,
                     "death_share": {str(c): n / total for c, n in causes.most_common()}}
        shares = ", ".join(f"{c} {100 * v:.0f}%" for c, v in out[cell]["death_share"].items())
        print(f"{cell:22s} gen {min(gens)}-{max(gens)}  births {min(births)}-{max(births)}  "
              f"pop {min(pops):.1f}-{max(pops):.1f}  deaths {total}: {shares}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "run_table.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
