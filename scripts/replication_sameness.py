#!/usr/bin/env python3
"""Amendment 4's check on sameness, before any replication log is analyzed.

Written 2026-11-28, after both blocks ended and before any replication log was
read. It reads only each log's "metadata" block, never its outcomes.

For every H3 cell (conserve or interpret, with the predator or without) and
every replication seed, the log's metadata is flattened and compared with the
first set's seed-1 log of the same cell. Every field must be equal except
"seed", and "seed" must be the seed in the run's name. The first set's six logs
of each cell are compared with one another the same way, as a control.

Any difference is printed, and the script exits with status 1, so the analysis
job stops before anything is computed. By the amendment, a run that differs is
set aside and Scott is told before anything is read.

Usage:
  python scripts/replication_sameness.py --first DIR --rep DIR --seeds 7-30 [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODES = ("conserve", "interpret")
ARMS = ("pred", "nopred")
FIRST_SEEDS = range(1, 7)


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def metadata(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return flat(json.load(f).get("metadata") or {})


def compare(ref: dict, other: dict, seed: int) -> list[str]:
    problems = []
    for k in sorted(set(ref) | set(other)):
        if k == "seed":
            continue
        if ref.get(k, "<missing>") != other.get(k, "<missing>"):
            problems.append(f"{k}: first set {ref.get(k, '<missing>')!r}, this run {other.get(k, '<missing>')!r}")
    if other.get("seed") != seed:
        problems.append(f"seed: name says {seed}, metadata says {other.get('seed')!r}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first", type=Path, required=True, help="the first set's logs (seeds 1 to 6)")
    ap.add_argument("--rep", type=Path, required=True, help="the replication logs")
    ap.add_argument("--seeds", required=True, help="first-last, such as 7-30")
    ap.add_argument("--out", type=Path, default=None, help="write the outcome as JSON here")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = range(lo, hi + 1)

    report: dict = {"plan": "final-runs plan, amendment 4", "fields_compared": {}, "control": {}, "runs": {}}
    failed = []
    for mode in MODES:
        for arm in ARMS:
            cell = f"h3-{mode}-{arm}"
            ref = metadata(a.first / f"{cell}-s1.json")
            report["fields_compared"][cell] = len(ref) - 1
            for s in FIRST_SEEDS:
                p = compare(ref, metadata(a.first / f"{cell}-s{s}.json"), s)
                report["control"][f"{cell}-s{s}"] = p
                if p:
                    failed.append((f"{cell}-s{s} (first set)", p))
            for s in seeds:
                name = f"{cell}-s{s}"
                path = a.rep / f"{name}.json"
                p = compare(ref, metadata(path), s) if path.exists() else ["log missing"]
                report["runs"][name] = p
                if p:
                    failed.append((name, p))

    n = len(report["runs"])
    fields = ", ".join(f"{c} {k}" for c, k in report["fields_compared"].items())
    print(f"metadata fields besides the seed, by cell: {fields}")
    print(f"{n} replication logs, {len(report['control'])} first-set logs as control")
    for name, problems in failed:
        print(f"DIFFERS {name}")
        for line in problems:
            print(f"    {line}")
    report["differing"] = [name for name, _ in failed]
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    if failed:
        print(f"{len(failed)} logs differ. Stop, set them aside and tell Scott before anything is read.")
        sys.exit(1)
    print("every log matches its cell's first-set log in every field but the seed")


if __name__ == "__main__":
    main()
