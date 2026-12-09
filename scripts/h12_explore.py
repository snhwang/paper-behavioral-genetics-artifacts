#!/usr/bin/env python3
"""H1b and H2, EXPLORATORY (written 2026-10-14, after the named results were seen).

1. H1b on raw slopes. The named H1b test uses the null-corrected slope and
   found no difference. The raw offspring-on-midparent slopes do differ. Welch
   on the raw per-run slopes, standard haploid against standard diploid.
2. Why H2 is null. Within a check, situational expression can only choose
   among a creature's genes that answer that check. Per run and check: how
   many distinct loci decide for one creature, and the share of creature-check
   pairs decided by more than one locus. If a check almost always has one
   candidate, fixing the query has nothing to change.

Usage: scripts/h12_explore.py [--log-dir DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from h12_analysis import alive, build_lives, welch

BEHAVIORS = ("flee", "rally", "freeze")


def loci_per_check(log: dict) -> dict:
    _, by_name = build_lives(log)
    used = defaultdict(set)                  # (life, check) -> loci
    for a in log.get("action_log") or []:
        check = a.get("decided_by")
        if not check:
            continue
        life = alive(by_name, a.get("creature"), a.get("tick", 0))
        locus = ((a.get("checks") or {}).get(check) or {}).get("locus") or a.get("locus")
        if life is not None and locus:
            used[(id(life), check)].add(locus)
    by_check = defaultdict(list)
    for (_, check), loci in used.items():
        by_check[check].append(len(loci))
    return {check: {"pairs": len(v), "share_multi": float(np.mean([n > 1 for n in v])),
                    "mean_loci": float(np.mean(v))} for check, v in by_check.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "Work/behavioral-genetics-logs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/h12")
    a = ap.parse_args()
    rows = list(csv.DictReader((a.out / "h12_runs.csv").open(encoding="utf-8")))
    out = {"exploratory": True, "H1b raw slopes (std-hap minus std-dip)": {}, "loci per check": {}}
    print("EXPLORATORY.")
    print("1. H1b on raw offspring-on-midparent slopes, haploid minus diploid:")
    for kind in ("behavior", "assay"):
        for b in BEHAVIORS:
            hap = [float(r[f"{kind}_{b}_slope"]) for r in rows if r["arm"] == "std-hap"]
            dip = [float(r[f"{kind}_{b}_slope"]) for r in rows if r["arm"] == "std-dip"]
            w = welch(hap, dip)
            out["H1b raw slopes (std-hap minus std-dip)"][f"{kind} {b}"] = w
            print(f"   {kind:8s} {b:6s} {w['estimate']:+.3f} [{w['ci95'][0]:+.3f}, {w['ci95'][1]:+.3f}] "
                  f"p={w['p']:.3g}")
    print("2. Loci deciding within one check for one creature (std-hap and fixed-hap runs):")
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["arm"] == "std-dip":
            continue
        log = json.loads((a.log_dir / f"{r['run']}.json").read_text(encoding="utf-8"))
        for check, v in loci_per_check(log).items():
            agg[r["arm"]][check].append(v["share_multi"])
            out["loci per check"].setdefault(r["run"], {})[check] = v
    for arm, checks in agg.items():
        for check, vals in sorted(checks.items()):
            print(f"   {arm:9s} {check:9s} share of creatures with more than one locus deciding: "
                  f"{np.mean(vals):.3f} (runs {min(vals):.3f} to {max(vals):.3f})")
    (a.out / "h12_explore.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
