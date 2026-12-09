#!/usr/bin/env python3
"""Does a run sustain itself? Population, births, deaths and decisions by epoch.

Usage: scripts/sustain.py <log.json> [<log.json> ...]

A chunked run (<name>_NN.json) is read as one run when its chunks are given
together. Snapshots are taken every 500 ticks.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(paths: list[str]) -> dict:
    run = {"metadata": None, "snapshots": [], "birth_log": [], "death_log": [],
           "action_log": [], "predator_log": [], "final": None}
    for path in sorted(paths):
        log = json.loads(Path(path).read_text(encoding="utf-8"))
        run["metadata"] = run["metadata"] or log.get("metadata")
        for key in ("snapshots", "birth_log", "death_log", "action_log", "predator_log"):
            run[key].extend(log.get(key) or [])
        run["final"] = log.get("final") or run["final"]
    return run


def main(paths: list[str]) -> None:
    run = load(paths)
    meta = run["metadata"] or {}
    keys = ("seed", "n_creatures", "ploidy", "mutation_rate", "marker_mode", "physiology",
            "template_defaults", "founder_draw", "spontaneous_fraction", "expression", "shadow")
    print("settings:", ", ".join(f"{k}={meta.get(k)}" for k in keys if k in meta))
    founders = (meta.get("founder_alleles") or {}).get("path")
    print("founders:", founders or "the gene bank as written")

    snaps = run["snapshots"]
    if not snaps:
        print("no snapshots")
        return
    print("\npopulation every 500 ticks (epoch initial):")
    line = []
    for s in snaps:
        line.append(f"{s['population']}{s['epoch'][0]}")
    print(" ".join(line))
    extinct = next((s["tick"] for s in snaps if s["population"] == 0), None)
    last = snaps[-1]
    print(f"\nlast snapshot: tick {last['tick']}, population {last['population']}, "
          f"births {last['births']}, deaths {last['deaths']}")
    if extinct is not None:
        print(f"EXTINCT by tick {extinct}")

    births = Counter(b.get("epoch") for b in run["birth_log"])
    deaths = Counter(d.get("epoch") for d in run["death_log"])
    causes = defaultdict(Counter)
    for d in run["death_log"]:
        causes[d.get("epoch")][d.get("cause")] += 1
    gens = [b.get("generation", 0) for b in run["birth_log"]]
    print(f"max generation: {max(gens, default=0)}")

    pops = defaultdict(list)
    for s in snaps:
        pops[s["epoch"]].append(s["population"])
    print("\nby epoch: mean population, births, deaths, causes of death")
    for epoch in sorted(set(births) | set(deaths) | set(pops), key=str):
        mean = sum(pops[epoch]) / len(pops[epoch]) if pops[epoch] else float("nan")
        cause = ", ".join(f"{c} {n}" for c, n in causes[epoch].most_common())
        print(f"  {str(epoch):15s} pop {mean:5.1f}  births {births[epoch]:4d}  "
              f"deaths {deaths[epoch]:4d}  [{cause}]")

    decided = defaultdict(Counter)
    for a in run["action_log"]:
        decided[a.get("epoch")][a.get("decided_by") or "nothing (wander)"] += 1
    if decided:
        print("\ndecisions by the check that made them, per epoch:")
        for epoch, counts in sorted(decided.items(), key=lambda kv: str(kv[0])):
            total = sum(counts.values())
            share = ", ".join(f"{k} {100 * n / total:.0f}%" for k, n in counts.most_common())
            print(f"  {str(epoch):15s} n={total:6d}  {share}")

    visits = run["predator_log"]
    if visits:
        print("\npredator visits by epoch: visits, why they ended, bites, kills, mean length")
        by_epoch = defaultdict(list)
        for v in visits:
            by_epoch[v.get("epoch")].append(v)
        for epoch, vs in sorted(by_epoch.items(), key=lambda kv: str(kv[0])):
            reasons = Counter(v.get("reason") for v in vs)
            why = ", ".join(f"{k} {n}" for k, n in reasons.most_common())
            mean_len = sum(v.get("duration_s", 0) for v in vs) / len(vs)
            print(f"  {str(epoch):15s} visits {len(vs):3d}  [{why}]  bites "
                  f"{sum(v.get('attacks', 0) for v in vs):3d}  kills {sum(v.get('kills', 0) for v in vs):3d}"
                  f"  mean {mean_len:5.1f} s")

    final = run["final"] or {}
    if final:
        print(f"\nfinal: population {final.get('population')}, births "
              f"{final.get('total_births')}, deaths {final.get('total_deaths')}, discarded "
              f"births {final.get('discarded_births')}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
