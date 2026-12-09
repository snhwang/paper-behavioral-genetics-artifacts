#!/usr/bin/env python3
"""The tests of the H3 replication set (final-runs plan, amendment 4).

Written 2026-11-26, before any replication run exists. It reads the per-run
tables the README's scripts write and computes nothing new per run.

- <results>/h3/h3_by_marker_runs.csv   h3_by_marker.py   A3, per defense marker
- <results>/h5/h5_runs.csv             h5_analysis.py    A5, selection on mutants

Two families, each Holm-corrected within itself at alpha 0.05. The tests, their
predictions and the rule for reading them are those of the plan (d641daad), and
the functions are imported from planned_tests.py, which is not changed.

- R3 (H3, four tests). Per rule (conserve, interpret), Welch's t test of the
  real-minus-shadow slope with the predator against without it, for flee
  (predicted above 0) and rally (predicted below 0).
- R5 (H5, four tests). Paired t tests within the interpret runs, real against
  shadow: mutants that lost an action marker (below 0), gained one (below 0),
  kept theirs (zero, the control) and the change in allele distance (below 0).

Freeze under each rule has no predicted sign. It is computed and reported with
its interval and unadjusted p, outside the families.

--seeds picks the runs, for example 7-30 for the replication set. With --set
all, the script reports estimates and intervals only, with no p value, because
the first six seeds were seen before the replication set was planned.

Usage:
  python scripts/replication_tests.py --results results-rep --seeds 7-30 --out results-rep/replication
  python scripts/replication_tests.py --results results-all --seeds 1-30 --set all --out results-all/replication
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planned_tests import holm, num, paired, read, seed_of, sign, welch  # noqa: E402

ALPHA = 0.05
R3 = (("flee", "conserve", "above 0"), ("rally", "conserve", "below 0"),
      ("flee", "interpret", "above 0"), ("rally", "interpret", "below 0"))
R5 = (("lost", "persist_lost", "below 0"), ("gained", "persist_gained", "below 0"),
      ("kept", "persist_kept", "zero"), ("distance", "distance_change", "below 0"))


def seed_range(text: str) -> set[int]:
    lo, hi = (int(x) for x in text.split("-"))
    return set(range(lo, hi + 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--seeds", required=True, help="first-last, such as 7-30")
    ap.add_argument("--set", choices=("replication", "all"), default="replication")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    seeds = seed_range(a.seeds)

    h3 = [r for r in csv.DictReader((a.results / "h3/h3_by_marker_runs.csv").open(encoding="utf-8"))
          if int(r["seed"]) in seeds]
    h5 = [r for r in csv.DictReader((a.results / "h5/h5_runs.csv").open(encoding="utf-8"))
          if r["mode"] == "interpret" and r["run"].startswith("h3-interpret-") and seed_of(r["run"]) in seeds]
    found3 = sorted({int(r["seed"]) for r in h3})
    found5 = sorted({seed_of(r["run"]) for r in h5})
    if set(found3) != seeds or set(found5) != seeds:
        raise SystemExit(f"seeds asked {sorted(seeds)}, found {found3} (h3) and {found5} (h5)")
    for mode in ("conserve", "interpret"):
        for arm in ("pred", "nopred"):
            n = sum(r["mode"] == mode and r["arm"] == arm for r in h3)
            if n != len(seeds):
                raise SystemExit(f"{mode} {arm}: {n} runs for {len(seeds)} seeds")

    def a3(rows, marker, mode):
        col = f"{marker}_diff"
        return welch([num(r[col]) for r in rows if r["mode"] == mode and r["arm"] == "pred"],
                     [num(r[col]) for r in rows if r["mode"] == mode and r["arm"] == "nopred"])

    def a5(rows, field):
        return paired([num(r[f"real_{field}"]) for r in rows], [num(r[f"shadow_{field}"]) for r in rows])

    families: dict[str, dict[str, dict]] = {"R3": {}, "R5": {}}
    loo: dict[str, dict] = {}
    for marker, mode, pred in R3:
        name = f"A3 {marker} {mode}"
        families["R3"][name] = {**a3(h3, marker, mode), "prediction": pred,
                                "test": "Welch, predator minus no predator, real-minus-shadow slope"}
        loo[name] = {s: a3([r for r in h3 if int(r["seed"]) != s], marker, mode)["estimate"] for s in found3}
    for label, field, pred in R5:
        name = f"A5 {label}"
        families["R5"][name] = {**a5(h5, field), "prediction": pred,
                                "test": f"paired t, real minus shadow, {field}, interpret H3 runs"}
        loo[name] = {s: a5([r for r in h5 if seed_of(r["run"]) != s], field)["estimate"] for s in found5}
    outside = {f"A3 freeze {mode}": {**a3(h3, "freeze", mode), "prediction": "none",
                                     "test": "Welch, predator minus no predator, real-minus-shadow slope",
                                     "family": "none"}
               for mode in ("conserve", "interpret")}

    tests: dict[str, dict] = {}
    for fam, members in families.items():
        adj = holm({k: t.get("p", float("nan")) for k, t in members.items()}, len(members))
        for k, t in members.items():
            t.setdefault("p", float("nan"))
            t["family"] = fam
            if a.set == "replication":
                t["p_holm"] = adj[k]
                t["reading"] = read(t)
                flips = [s for s, e in loo[k].items() if sign(e) != sign(t["estimate"])]
                t["leave_one_seed_out"] = {"min": min(loo[k].values()), "max": max(loo[k].values())}
                t["fragile"] = (t["reading"] == "supported" and t["prediction"] != "zero" and bool(flips))
                t["sign_flips_without_seed"] = flips
            tests[k] = t
    tests.update(outside)
    if a.set == "replication" and tests["A5 kept"]["reading"] != "supported":
        for k in ("A5 lost", "A5 gained"):
            tests[k]["note"] = ("the kept-marker control is not supported, so this can't be read as "
                                "selection on function")
    if a.set == "all":
        for t in tests.values():       # estimates and intervals only
            t.pop("p", None)

    out = {"plan": "final-runs plan, amendment 4", "set": a.set, "seeds": sorted(seeds), "alpha": ALPHA,
           "families": {"R3": [k for k in families["R3"]], "R5": [k for k in families["R5"]]}, "tests": tests}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "replication_tests.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    cols = ["test", "family", "prediction", "estimate", "ci_low", "ci_high", "p", "p_holm", "reading", "fragile"]
    with (a.out / "replication_tests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for k, t in tests.items():
            ci = t.get("ci95") or [float("nan"), float("nan")]
            w.writerow([k, t.get("family"), t["prediction"], t["estimate"], ci[0], ci[1],
                        t.get("p", ""), t.get("p_holm", ""), t.get("reading", ""), t.get("fragile", "")])
    print(f"{a.set} set, seeds {min(seeds)} to {max(seeds)}, {len(seeds)} per cell")
    for k, t in tests.items():
        ci = t.get("ci95")
        ci_s = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""
        tail = (f" p {t['p']:.4f}" if "p" in t else "") + \
               (f" holm {t['p_holm']:.4f} {t['reading']}" if "p_holm" in t else "")
        print(f"  {k:22s} {t.get('family'):5s} {t['prediction']:8s} {t['estimate']:+.4f} {ci_s}{tail}")


if __name__ == "__main__":
    main()
