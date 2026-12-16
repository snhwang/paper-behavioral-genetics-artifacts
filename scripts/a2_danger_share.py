#!/usr/bin/env python3
"""A2, planned test (final-runs plan d641daad): the danger check's predator-defense share.

Added 2026-11-13, before any final run, as the plan requires ("Code these
tests need"). It computes one of A2's two measures. The other, the share of
creature-check pairs decided by more than one locus, is h12_explore.py,
item 2. planned_tests.py reads both and applies A2's reading rule.

Per run (situation haploid and fixed-query haploid): of the decisions made by
the danger check (`decided_by == "danger"`), the share whose deciding locus is
`predator_defense`. The locus is read the same way h12_explore.py reads it.

Usage: scripts/a2_danger_share.py [--log-dir DIR] [--out DIR] [--seeds 1 2 ...]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ARMS = ("std-hap", "fixed-hap")
LOCUS = "predator_defense"


def danger_share(log: dict) -> dict:
    loci = Counter()
    for a in log.get("action_log") or []:
        if a.get("decided_by") != "danger":
            continue
        locus = (((a.get("checks") or {}).get("danger") or {}).get("locus") or a.get("locus"))
        loci[locus or "(none)"] += 1
    n = sum(loci.values())
    return {"danger_decisions": n,
            "predator_defense_share": loci[LOCUS] / n if n else float("nan"),
            "by_locus": dict(loci.most_common())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "Work/behavioral-genetics-logs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/h12")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS),
                    help="added 2026-12-13: the rerun has the standard haploid arm only")
    a = ap.parse_args()
    out = {}
    for s in a.seeds:
        for arm in [x for x in ARMS if x in a.arms]:
            run = f"h12-{arm}-s{s}"
            log = json.loads((a.log_dir / f"{run}.json").read_text(encoding="utf-8"))
            out[run] = {"arm": arm, "seed": s, **danger_share(log)}
            print(f"  {run:18s} danger decisions {out[run]['danger_decisions']:6d}  "
                  f"predator-defense share {out[run]['predator_defense_share']:.3f}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "a2_danger_share.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
