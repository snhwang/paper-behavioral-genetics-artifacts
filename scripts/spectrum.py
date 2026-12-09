#!/usr/bin/env python3
"""The mutation spectrum of a run: how mutations kept, lost and gained markers.

Usage: scripts/spectrum.py <log.json> [<log.json> ...]

For each genome (real and shadow), counts mutations, the share that changed the
allele's action markers or its conditions, and which markers were lost and
gained. Under conserve, also the share of placements whose clause no longer
means the marker (meaning score below 0.60, the embedding reader's radius).
Then, for the real genome, the action markers carried at each locus by the
population near the start and at the end of the run.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

MARKER = re.compile(r"\[![a-z_]+(?:\([^)]*\))?\]")
MISREGULATED = 0.60


def split(markers):
    acts = sorted(m for m in set(markers) if not m.startswith("[!on("))
    conds = sorted(m for m in set(markers) if m.startswith("[!on("))
    return acts, conds


def spectrum(log: dict) -> None:
    by_genome = defaultdict(list)
    for m in log.get("mutation_log") or []:
        by_genome[m.get("genome", "real")].append(m)
    for genome, muts in sorted(by_genome.items()):
        changed_act = changed_cond = 0
        lost, gained = Counter(), Counter()
        meanings = []
        for m in muts:
            a0, c0 = split(m.get("markers_before") or [])
            a1, c1 = split(m.get("markers_after") or [])
            changed_act += a0 != a1
            changed_cond += c0 != c1
            lost.update(set(a0 + c0) - set(a1 + c1))
            gained.update(set(a1 + c1) - set(a0 + c0))
            for p in m.get("placements") or []:
                if p.get("meaning") is not None:
                    meanings.append(p["meaning"])
        n = len(muts) or 1
        print(f"  {genome}: {len(muts)} mutations, action markers changed in "
              f"{100 * changed_act / n:.0f}%, conditions changed in {100 * changed_cond / n:.0f}%")
        if lost:
            print("    lost:   " + ", ".join(f"{k} {v}" for k, v in lost.most_common(8)))
        if gained:
            print("    gained: " + ", ".join(f"{k} {v}" for k, v in gained.most_common(8)))
        if meanings:
            bad = sum(1 for x in meanings if x < MISREGULATED)
            print(f"    placements: {len(meanings)}, meaning below {MISREGULATED} in "
                  f"{100 * bad / len(meanings):.0f}%")


def carried(snapshot: dict) -> dict[str, Counter]:
    out = defaultdict(Counter)
    for c in snapshot.get("per_creature") or []:
        for locus, text in (c.get("genes") or {}).items():
            acts, _ = split(MARKER.findall(text or ""))
            out[locus][" ".join(acts) or "none"] += 1
    return out


def main(paths):
    for path in paths:
        log = json.loads(Path(path).read_text(encoding="utf-8"))
        meta = log.get("metadata") or {}
        print(f"== {Path(path).name}: marker_mode={meta.get('marker_mode')}, "
              f"interpreter={meta.get('marker_interpreter')}")
        spectrum(log)
        snaps = [s for s in log.get("snapshots") or [] if s.get("per_creature")]
        if len(snaps) >= 2:
            first, last = carried(snaps[0]), carried(snaps[-1])
            print(f"  action markers carried, tick {snaps[0]['tick']} -> tick {snaps[-1]['tick']}:")
            for locus in ("predator_defense", "stealth", "foraging", "climate_survival", "mating"):
                a = ", ".join(f"{k} {v}" for k, v in first[locus].most_common(4))
                b = ", ".join(f"{k} {v}" for k, v in last[locus].most_common(4))
                print(f"    {locus:17s} {a}\n    {'':17s} -> {b}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
