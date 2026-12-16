#!/usr/bin/env python3
"""The family of 24 again, with the arms that share founder seeds paired by seed.

Written 2026-12-16 for ALife design/seed-pairing-plan-2026-12-16.md. A
review of the manuscript (c6a17a9) noted that the two arms of H2 and the two
arms of each H3 rule share founder seeds, while rerun_tests.py compares them
with Welch's test as if independent, and that the A5 tests take the 60
interpret runs as units although the two runs of a seed share founders.

Nine tests change:

- H2 (1). Configuration B, seeds 31 to 42. For each seed, the within-creature
  share with expression by situation minus that with a fixed description.
  Paired t over the 12 seeds, predicted above 0.
- H3 (4). Seeds 1 to 30, per rule. For each seed, the real-minus-shadow slope
  of the marker's share among births in the predator cell minus that in the
  no-predator cell. Paired t over the 30 seeds. Flee predicted above 0, rally
  below. Freeze is computed the same way and stays outside the family.
- A5 (4). The interpret H3 runs. For each run, the real-minus-shadow contrast
  as in rerun_tests.py. For each seed, the mean of the contrasts of its two runs
  (predator and no predator), or the one that exists. One-sample t over the
  seeds against 0. Lost, gained and distance predicted below 0. Kept is the
  control, supported if the adjusted p is not below 0.05 and the 95% interval
  lies within plus or minus 0.05.

The other 15 tests (H1, H1b, H4a) keep the p values in rerun_tests.json. Holm's
adjustment is taken over all 24, and the readings use planned_tests.read, as in
rerun_tests.py. The script reads only the per-run tables and rerun_tests.json.

Usage: seed_paired_tests.py --results results-rerun --out results-rerun/tests
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planned_tests import ALPHA, holm, num, paired, read, seed_of

PLAN = "ALife design/seed-pairing-plan-2026-12-16.md"
FAMILY = 24
MARKERS = ("flee", "rally", "freeze")
H3_SEEDS = set(range(1, 31))
B_SEEDS = set(range(31, 43))


def rows_of(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"stopped: {msg}")


def by_seed(rows, value, keep) -> dict[int, float]:
    out = {}
    for r in rows:
        if keep(r):
            s = int(r["seed"])
            need(s not in out, f"seed {s} appears twice")
            out[s] = num(r[value])
    return out


def seed_paired(a: dict[int, float], b: dict[int, float], seeds: set[int]) -> dict:
    need(set(a) == seeds and set(b) == seeds, "the arms do not have the planned seeds")
    order = sorted(seeds)
    return paired([a[s] for s in order], [b[s] for s in order])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R = a.results
    base = json.loads((R / "tests/rerun_tests.json").read_text(encoding="utf-8"))
    need(base.get("family") == FAMILY, "rerun_tests.json is not the family of 24")
    old = base["tests"]
    tests: dict[str, dict] = {}
    outside: dict[str, dict] = {}

    # H2, configuration B.
    h2b = rows_of(R / "h2b/h2b_runs.csv")
    sit = by_seed(h2b, "within_switch", lambda r: r["arm"] == "std-hap")
    fix = by_seed(h2b, "within_switch", lambda r: r["arm"] == "fixed-hap")
    tests["H2 within a creature"] = {**seed_paired(sit, fix, B_SEEDS), "prediction": "above 0",
                                     "test": "paired t by seed, expression by situation minus fixed description"}

    # H3, per rule and marker.
    h3 = rows_of(R / "h3/h3_by_marker_runs.csv")
    for mode in ("conserve", "interpret"):
        for b in MARKERS:
            col = f"{b}_diff"
            pred = by_seed(h3, col, lambda r, m=mode: r["mode"] == m and r["arm"] == "pred")
            nopred = by_seed(h3, col, lambda r, m=mode: r["mode"] == m and r["arm"] == "nopred")
            t = {**seed_paired(pred, nopred, H3_SEEDS),
                 "test": "paired t by seed, predator minus no predator, real-minus-shadow slope"}
            name = f"H3 {b} {mode}"
            if b == "freeze":
                outside[name] = {**t, "prediction": "none", "note": "reported, not in the family"}
            else:
                tests[name] = {**t, "prediction": "above 0" if b == "flee" else "below 0"}

    # A5, the interpret H3 runs averaged within each seed.
    h5 = [r for r in rows_of(R / "h5/h5_runs.csv")
          if r["mode"] == "interpret" and r["run"].startswith("h3-interpret-")]
    need(len(h5) == 60, f"A5: {len(h5)} interpret H3 runs, not 60")
    for label, field, pred in (("lost", "persist_lost", "below 0"), ("gained", "persist_gained", "below 0"),
                               ("kept", "persist_kept", "zero"), ("distance", "distance_change", "below 0")):
        per_seed: dict[int, list[float]] = {}
        for r in h5:
            c = num(r[f"real_{field}"]) - num(r[f"shadow_{field}"])
            per_seed.setdefault(seed_of(r["run"]), [])
            if not math.isnan(c):
                per_seed[seed_of(r["run"])].append(c)
        need(set(per_seed) == H3_SEEDS, "A5: seeds are not 1 to 30")
        means = [sum(v) / len(v) for s, v in sorted(per_seed.items()) if v]
        tests[f"A5 {label}"] = {**paired(means, [0.0] * len(means)), "prediction": pred,
                                "seeds_used": len(means),
                                "test": f"one-sample t over seeds of the mean real-minus-shadow {field} of the seed's runs"}

    # The other 15 keep their p values.
    for k, t in old.items():
        if k not in tests:
            tests[k] = {key: t.get(key) for key in ("estimate", "ci95", "p", "n", "prediction", "test")}
            tests[k]["unchanged"] = True
    need(len(tests) == FAMILY, f"{len(tests)} tests, not {FAMILY}")

    adj = holm({k: (t.get("p") if t.get("p") is not None else float("nan")) for k, t in tests.items()}, FAMILY)
    for k, t in tests.items():
        t["p_holm"] = adj[k]
        if t["prediction"] == "fit":
            t["reading"] = "contradicted" if t["p_holm"] < ALPHA else "supported"
        else:
            t["reading"] = read(t)
        t["reading_with_welch"] = old[k]["reading"]
        t["p_holm_with_welch"] = old[k]["p_holm"]

    changed = [k for k, t in tests.items() if t["reading"] != t["reading_with_welch"]]
    directional = [t["p_holm"] for t in tests.values()
                   if t["reading"] == "supported" and t["prediction"] in ("above 0", "below 0")]
    out = {"plan": PLAN, "family": FAMILY, "alpha": ALPHA, "tests": tests, "outside_the_family": outside,
           "readings_changed": changed,
           "largest_adjusted_p_of_supported_directional": max(directional) if directional else None}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "seed_paired_tests.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with open(a.out / "seed_paired_tests.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "prediction", "estimate", "ci_low", "ci_high", "p", "p_holm", "reading",
                    "p_holm_with_welch", "reading_with_welch", "unchanged_test"])
        for k, t in tests.items():
            ci = t.get("ci95") or [None, None]
            w.writerow([k, t["prediction"], t.get("estimate"), ci[0], ci[1], t.get("p"), t["p_holm"],
                        t["reading"], t["p_holm_with_welch"], t["reading_with_welch"], bool(t.get("unchanged"))])
    for k, t in tests.items():
        if t.get("unchanged"):
            continue
        ci = t.get("ci95") or [float("nan")] * 2
        print(f"  {k:24s} {t['estimate']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={t['p']:.3g}  "
              f"holm={t['p_holm']:.3g} (Welch {t['p_holm_with_welch']:.3g})  {t['reading']}")
    print("readings changed:", changed or "none")
    print("largest adjusted p, supported directional tests:", out["largest_adjusted_p_of_supported_directional"])


if __name__ == "__main__":
    main()
