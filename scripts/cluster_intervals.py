#!/usr/bin/env python3
"""Seeds as the unit where runs share founders.

Final-runs plan, amendment 5, part C (paper repo
design/final-runs-plan-amendment-5.md, sha256 7743a4ba). Written 2026-11-26.
The list below was fixed, and this file committed, before the script was run on
the final tables.

A seed gives the same 30 founders to every cell, so runs that share a seed are
not independent. Where the paper takes a 95% interval across runs of more than
one cell, the seed becomes the unit: the runs of a seed are averaged, and the
interval is the t interval across the seed means. The script prints the
interval as the paper has it (across runs) and the interval by seed. It reads
per-run tables that the final analyses already wrote and computes nothing new
per run.

THE LIST. Every mean with an interval in body.tex whose runs come from more
than one cell (body.tex at ALife 66785d4):
1. Effective population size of the shadow, haploid runs (known-answer table
   and "The effective population size is 49 [45, 54] in the haploid runs").
   24 runs, the four conserve haploid cells.
2. Misregulated action markers under conserve (Table tab:h5 and "61% of action
   markers [59, 63]"). 30 runs, five cells.
3. Fall of on(danger) in the shadow under interpret ("falls by 0.11 [0.09,
   0.12] of loci"). 12 runs, two cells.
4. Share of decisions in the two predator situations that differ without names
   (Limits, "1.4% ... [0.7, 2.1]", amendment 3 revision 1). 42 runs, seven
   cells. Its rule is read again: the influence is called small if the upper
   bound is below 0.05.

Not on the list, with the reason. Intervals within one cell (six runs, six
seeds) do not change. Tests between arms (Welch) and paired tests within a run
are not changed (amendment 5). A2's two shares are each within one arm.

Usage:
  python scripts/cluster_intervals.py --results results-final --out results-final/cluster_intervals
  python scripts/cluster_intervals.py --self-test

--without-name-effect (added 2026-12-13) leaves out item 4, for the rerun on
BEAR 0.6.2, where no name enters the match and the name-effect analysis is
not run (ALife design/rerun-plan-2026-12-12.md, "Left out").
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from scipy import stats

HAPLOID_CONSERVE = ("h3-conserve-pred", "h3-conserve-nopred", "h12-std-hap", "h12-fixed-hap")
SMALL = 0.05


def split(run: str) -> tuple[str, int]:
    m = re.search(r"^(.*)-s(\d+)$", run)
    if not m:
        raise SystemExit(f"no seed in the run name {run}")
    return m.group(1), int(m.group(2))


def mean_ci(values) -> dict:
    v = [float(x) for x in values]
    m = sum(v) / len(v)
    if len(v) < 2:
        return {"n": len(v), "mean": m}
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    h = float(stats.t.ppf(0.975, len(v) - 1)) * sd / math.sqrt(len(v))   # plain float, so the result can be written as JSON
    return {"n": len(v), "mean": m, "ci95": [m - h, m + h]}


def by_seed(points) -> dict:
    """points: (cell, seed, value). The mean within each seed over its cells, then the interval across seeds."""
    cells = sorted({c for c, _, _ in points})
    per = defaultdict(dict)
    for c, s, v in points:
        if c in per[s]:
            raise SystemExit(f"two runs for cell {c} seed {s}")
        per[s][c] = v
    balanced = all(sorted(d) == cells for d in per.values())
    means = {s: sum(d.values()) / len(d) for s, d in sorted(per.items())}
    return {"cells": cells, "seeds": sorted(per), "balanced": balanced, "seed_means": means,
            **mean_ci(means.values())}


def item(label, where, points) -> dict:
    # A run whose value is undefined (NaN, such as an effective size the drift fit
    # could not estimate from fewer than three generations) is left out, as
    # known_answer.py's own summary leaves it out. One NaN would otherwise make the
    # whole interval NaN.
    dropped = [f"{c}-s{s}" for c, s, v in points if not math.isfinite(v)]
    points = [(c, s, v) for c, s, v in points if math.isfinite(v)]
    runs = mean_ci([v for _, _, v in points])
    seeds = by_seed(points)
    widen = None
    if runs.get("ci95") and seeds.get("ci95"):
        widen = (seeds["ci95"][1] - seeds["ci95"][0]) / (runs["ci95"][1] - runs["ci95"][0])
    return {"label": label, "where": where, "across_runs": runs, "by_seed": seeds, "width_ratio": widen,
            "dropped_undefined": dropped}


def collect(results: Path, name_effect: bool = True) -> list[dict]:
    out = []
    ka = list(csv.DictReader((results / "known_answer/known_answer_runs.csv").open(encoding="utf-8")))
    pts = [(r["cell"], int(r["seed"]), float(r["Ne_uncorrected"])) for r in ka if r["cell"] in HAPLOID_CONSERVE]
    out.append(item("Effective population size of the shadow, haploid runs",
                    "known-answer table and text, 49 [45, 54]", pts))

    h5 = json.loads((results / "h5/h5_runs.json").read_text(encoding="utf-8"))
    pts = [(*split(r["run"]), float(r["real_misregulated_action"])) for r in h5 if r["mode"] == "conserve"]
    out.append(item("Misregulated action markers under conserve, real genome",
                    "Table tab:h5 and text, 61% [59, 63]", pts))
    pts = [(*split(r["run"]), float(r["shadow_marker_change"]["[!on(danger)]"])) for r in h5 if r["mode"] == "interpret"]
    out.append(item("Change of on(danger) in the shadow under interpret, share of loci",
                    "H5 text, falls by 0.11 [0.09, 0.12]", pts))

    if not name_effect:
        return out
    ne = list(csv.DictReader((results / "name_effect_r1/name_effect_runs.csv").open(encoding="utf-8")))
    pts = [(*split(r["run"]), float(r["n1_predator"])) for r in ne]
    it = item("Decisions in the two predator situations that differ without names",
              "Limits, 1.4% [0.7, 2.1]", pts)
    it["rule"] = {"small_if_upper_bound_below": SMALL,
                  "across_runs_small": bool(it["across_runs"]["ci95"][1] < SMALL),
                  "by_seed_small": bool(it["by_seed"]["ci95"][1] < SMALL)}
    out.append(it)
    return out


def self_test() -> None:
    # two cells, three seeds. Seed means are 1, 2 and 6, so the mean is 3 and the sd is sqrt(7).
    pts = [("a", 1, 0.0), ("b", 1, 2.0), ("a", 2, 1.0), ("b", 2, 3.0), ("a", 3, 5.0), ("b", 3, 7.0)]
    it = item("test", "nowhere", pts)
    s = it["by_seed"]
    assert s["balanced"] and s["n"] == 3 and abs(s["mean"] - 3.0) < 1e-12
    half = stats.t.ppf(0.975, 2) * math.sqrt(7.0) / math.sqrt(3)
    assert abs(s["ci95"][0] - (3 - half)) < 1e-9 and abs(s["ci95"][1] - (3 + half)) < 1e-9
    r = it["across_runs"]
    assert r["n"] == 6 and abs(r["mean"] - 3.0) < 1e-12
    assert split("h3-conserve-pred-s12") == ("h3-conserve-pred", 12)
    unbal = by_seed([("a", 1, 1.0), ("b", 1, 3.0), ("a", 2, 4.0)])
    assert not unbal["balanced"] and unbal["seed_means"] == {1: 2.0, 2: 4.0}
    # Job 754 failed when a result could not be written as JSON, so the self-test writes one too.
    it["rule"] = {"across_runs_small": bool(r["ci95"][1] < SMALL), "by_seed_small": bool(s["ci95"][1] < SMALL)}
    json.loads(json.dumps({"items": [it]}))
    print("self-test passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--without-name-effect", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.results or not a.out:
        raise SystemExit("give --results and --out, or --self-test")
    items = collect(a.results, name_effect=not a.without_name_effect)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cluster_intervals.json").write_text(
        json.dumps({"plan": "final-runs plan, amendment 5, part C", "items": items}, indent=1), encoding="utf-8")
    with (a.out / "cluster_intervals.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "where", "runs", "mean", "runs_low", "runs_high", "seeds", "cells", "balanced",
                    "seed_low", "seed_high", "width_ratio"])
        for it in items:
            r, s = it["across_runs"], it["by_seed"]
            w.writerow([it["label"], it["where"], r["n"], r["mean"], r["ci95"][0], r["ci95"][1], s["n"],
                        len(s["cells"]), s["balanced"], s["ci95"][0], s["ci95"][1], it["width_ratio"]])
    for it in items:
        r, s = it["across_runs"], it["by_seed"]
        print(f"== {it['label']} ({it['where']})")
        print(f"   across {r['n']} runs: {r['mean']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")
        if it.get("dropped_undefined"):
            print(f"   left out as undefined: {', '.join(it['dropped_undefined'])}")
        print(f"   by seed ({s['n']} seeds, {len(s['cells'])} cells, balanced {s['balanced']}): "
              f"{s['mean']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}], {it['width_ratio']:.2f} times as wide")
        if "rule" in it:
            print(f"   called small across runs: {it['rule']['across_runs_small']}, by seed: {it['rule']['by_seed_small']}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
