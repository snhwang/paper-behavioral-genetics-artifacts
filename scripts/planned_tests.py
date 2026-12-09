#!/usr/bin/env python3
"""The planned tests A1, A2, A3 and A5 of the final-runs plan, with the Holm correction.

Added 2026-11-13, before any final run, as the plan requires ("Code these
tests need"). The plan is paper-behavioral-genetics-ALife/design/final-runs-plan.md,
approved at sha256 d641daad141b8d3354cd8b670556ae18d17a3215b902c6fc4da4ce42e2195d0a.
This script runs its tests exactly as written there. It reads the per-run
values the other scripts write and computes no per-run value itself.

Inputs (run these first, in the README's order):
- results/h12/h12_runs.csv            h12_analysis.py        A1
- results/h12/h12_explore.json        h12_explore.py         A2, more-than-one-locus share
- results/h12/a2_danger_share.json    a2_danger_share.py     A2, predator-defense share
- results/h3/h3_by_marker_runs.csv    h3_by_marker.py        A3
- results/h5/h5_runs.csv              h5_analysis.py         A5

The tests:
- A1 (6). Raw offspring-on-midparent slope, situation haploid minus situation
  diploid, per marker (flee, rally, freeze) and measure (danger behavior,
  common-garden assay). Welch. Predicted above 0.
- A3 (6). Real-minus-shadow slope of each marker's share among births, per
  10,000 ticks. Per rule, predator cells minus no-predator cells. Welch with
  each cell's own variance. Rally predicted below 0, flee above 0, freeze has
  no predicted sign.
- A5 (4). The 12 interpret H3 runs. Paired t test, real minus shadow within
  each run, on the share of mutants still carried at the end (lost an action
  marker, gained one, kept them) and on the change in mean pairwise cosine
  distance per locus. Lost, gained and distance predicted below 0. Kept is
  predicted indistinguishable from 0.
- Correction. The 16 tests form one family, Holm-corrected at alpha 0.05. The
  family size is fixed at 16. A test whose p value can't be computed (for
  example zero variance) counts with p = 1, so it can't lower the others' bar.
- A2 (descriptive, no p value). Per arm (situation haploid, fixed-query
  haploid) and check, the mean and 95% interval across runs of the
  more-than-one-locus share, and for the danger check the predator-defense
  share.

Reading, from the plan:
- Directional test. Supported if the Holm-adjusted p is below 0.05 with the
  predicted sign. Contradicted if below 0.05 with the opposite sign. Not shown
  otherwise.
- Freeze (A3). Supported only if the adjusted p is below 0.05. Its sign is
  reported. There is no "contradicted".
- Kept (A5). Supported if the adjusted p is not below 0.05 and the 95%
  interval lies within plus or minus 0.05. Contradicted if the adjusted p is
  below 0.05. Not shown otherwise. It is the control. If it isn't supported,
  lost and gained are flagged as not readable as selection on function.
- Fragile. A supported test whose estimate changes sign when any one seed is
  left out (all runs with that seed dropped) is marked fragile. For kept, which
  predicts no effect, the leave-one-seed-out estimates are reported but no
  fragility is assigned, because the plan defines fragility by a sign flip.
- A2. A check has no choice within it if the upper bound of its
  more-than-one-locus share is below 0.05. The danger check is effectively
  single-gene if the lower bound of its predator-defense share is above 0.90.
  If hunger, weather and breeding have no choice and the danger check is
  single-gene, in an arm, an H2 null may be attributed to the configuration in
  that arm. Other checks (such as "general") are reported but not in the rule.

Intervals are 95% from the t distribution across runs, and p values are
two-sided. The run is the unit.

Usage: scripts/planned_tests.py [--results DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

from h12_analysis import welch

ALPHA = 0.05
FAMILY = 16
MARKERS = ("flee", "rally", "freeze")
EQUIV = 0.05
A2_ARMS = ("std-hap", "fixed-hap")
A2_RULE_CHECKS = ("hunger", "weather", "breeding")


def seed_of(run: str) -> int:
    return int(re.search(r"-s(\d+)$", run).group(1))


def num(x) -> float:
    if x is None or x == "" or x == "None":
        return float("nan")
    return float(x)


def mean_ci(v) -> dict:
    v = np.array([x for x in v if not math.isnan(x)], float)
    if len(v) < 2:
        return {"n": int(len(v)), "mean": float(v.mean()) if len(v) else float("nan")}
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    h = float(stats.t.ppf(0.975, len(v) - 1) * se)
    return {"n": int(len(v)), "mean": m, "ci95": [m - h, m + h]}


def paired(real, shadow) -> dict:
    d = np.array([r - s for r, s in zip(real, shadow) if not (math.isnan(r) or math.isnan(s))], float)
    if len(d) < 2:
        return {"estimate": float(d.mean()) if len(d) else float("nan"), "n": int(len(d))}
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    if se == 0:
        return {"estimate": m, "n": int(len(d))}
    h = float(stats.t.ppf(0.975, len(d) - 1) * se)
    return {"estimate": m, "ci95": [m - h, m + h], "df": int(len(d) - 1),
            "p": float(2 * stats.t.sf(abs(m / se), len(d) - 1)), "n": int(len(d))}


def holm(ps: dict[str, float], m: int) -> dict[str, float]:
    """Holm step-down adjusted p values. The family size is m. NaN counts as 1."""
    items = sorted((1.0 if math.isnan(p) else p, k) for k, p in ps.items())
    items += [(1.0, None)] * (m - len(items))
    out, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, p * (m - i)))
        if k is not None:
            out[k] = running
    return out


def sign(x: float) -> int:
    return 0 if math.isnan(x) or x == 0 else (1 if x > 0 else -1)


def read(test: dict) -> str:
    p, est, kind = test["p_holm"], test["estimate"], test["prediction"]
    sig = p < ALPHA
    if kind == "zero":
        ci = test.get("ci95")
        if sig:
            return "contradicted"
        if ci and -EQUIV <= ci[0] and ci[1] <= EQUIV:
            return "supported"
        return "not shown"
    if kind == "none":
        return "supported" if sig else "not shown"
    want = 1 if kind == "above 0" else -1
    if sig and sign(est) == want:
        return "supported"
    if sig and sign(est) == -want:
        return "contradicted"
    return "not shown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--results", type=Path, default=root / "results")
    ap.add_argument("--out", type=Path, default=root / "results/planned")
    a = ap.parse_args()
    R = a.results

    tests: dict[str, dict] = {}
    loo: dict[str, dict] = {}

    # A1
    h12 = list(csv.DictReader((R / "h12/h12_runs.csv").open(encoding="utf-8")))
    for kind in ("behavior", "assay"):
        for b in MARKERS:
            col = f"{kind}_{b}_slope"

            def a1(rows, col=col):
                return welch([num(r[col]) for r in rows if r["arm"] == "std-hap"],
                             [num(r[col]) for r in rows if r["arm"] == "std-dip"])
            name = f"A1 {kind} {b}"
            tests[name] = {**a1(h12), "prediction": "above 0",
                           "test": "Welch, situation haploid minus situation diploid, raw slope"}
            seeds = sorted({int(r["seed"]) for r in h12})
            loo[name] = {s: a1([r for r in h12 if int(r["seed"]) != s])["estimate"] for s in seeds}

    # A3
    h3 = list(csv.DictReader((R / "h3/h3_by_marker_runs.csv").open(encoding="utf-8")))
    for mode in ("conserve", "interpret"):
        for b in MARKERS:
            col = f"{b}_diff"

            def a3(rows, col=col, mode=mode):
                return welch([num(r[col]) for r in rows if r["mode"] == mode and r["arm"] == "pred"],
                             [num(r[col]) for r in rows if r["mode"] == mode and r["arm"] == "nopred"])
            name = f"A3 {b} {mode}"
            pred = {"flee": "above 0", "rally": "below 0", "freeze": "none"}[b]
            tests[name] = {**a3(h3), "prediction": pred,
                           "test": "Welch, predator minus no predator, real-minus-shadow slope"}
            seeds = sorted({int(r["seed"]) for r in h3})
            loo[name] = {s: a3([r for r in h3 if int(r["seed"]) != s])["estimate"] for s in seeds}

    # A5
    h5 = [r for r in csv.DictReader((R / "h5/h5_runs.csv").open(encoding="utf-8"))
          if r["mode"] == "interpret" and r["run"].startswith("h3-interpret-")]
    for label, field, pred in (("lost", "persist_lost", "below 0"),
                               ("gained", "persist_gained", "below 0"),
                               ("kept", "persist_kept", "zero"),
                               ("distance", "distance_change", "below 0")):
        def a5(rows, field=field):
            return paired([num(r[f"real_{field}"]) for r in rows], [num(r[f"shadow_{field}"]) for r in rows])
        name = f"A5 {label}"
        tests[name] = {**a5(h5), "prediction": pred,
                       "test": f"paired t, real minus shadow, {field}, interpret H3 runs"}
        seeds = sorted({seed_of(r["run"]) for r in h5})
        loo[name] = {s: a5([r for r in h5 if seed_of(r["run"]) != s])["estimate"] for s in seeds}

    assert len(tests) == FAMILY, len(tests)
    adj = holm({k: t.get("p", float("nan")) for k, t in tests.items()}, FAMILY)
    for k, t in tests.items():
        t.setdefault("p", float("nan"))
        t["p_holm"] = adj[k]
        t["reading"] = read(t)
        t["leave_one_seed_out"] = loo[k]
        flips = [s for s, e in loo[k].items() if sign(e) != sign(t["estimate"])]
        t["fragile"] = (t["reading"] == "supported" and t["prediction"] != "zero" and bool(flips))
        t["sign_flips_without_seed"] = flips
    if tests["A5 kept"]["reading"] != "supported":
        for k in ("A5 lost", "A5 gained"):
            tests[k]["note"] = "the kept-marker control is not supported, so this can't be read as selection on function"

    # A2
    explore = json.loads((R / "h12/h12_explore.json").read_text(encoding="utf-8"))["loci per check"]
    share = json.loads((R / "h12/a2_danger_share.json").read_text(encoding="utf-8"))
    a2: dict = {}
    for arm in A2_ARMS:
        runs = [r for r in explore if r.startswith(f"h12-{arm}-")]
        checks = sorted({c for r in runs for c in explore[r]})
        row = {"runs": len(runs), "more than one locus": {}}
        for c in checks:
            ci = mean_ci([explore[r][c]["share_multi"] for r in runs if c in explore[r]])
            ci["no choice"] = bool("ci95" in ci and ci["ci95"][1] < 0.05)
            row["more than one locus"][c] = ci
        pd = mean_ci([share[r]["predator_defense_share"] for r in share if share[r]["arm"] == arm])
        pd["single gene"] = bool("ci95" in pd and pd["ci95"][0] > 0.90)
        row["danger predator-defense share"] = pd
        row["H2 null attributable to the configuration"] = bool(
            pd["single gene"] and all(row["more than one locus"].get(c, {}).get("no choice")
                                      for c in A2_RULE_CHECKS))
        a2[arm] = row

    a.out.mkdir(parents=True, exist_ok=True)
    out = {"plan": "d641daad141b8d3354cd8b670556ae18d17a3215b902c6fc4da4ce42e2195d0a",
           "family": FAMILY, "alpha": ALPHA, "tests": tests, "A2": a2}
    (a.out / "planned_tests.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with (a.out / "planned_tests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "prediction", "estimate", "ci_low", "ci_high", "p", "p_holm", "reading", "fragile"])
        for k, t in tests.items():
            ci = t.get("ci95") or [float("nan")] * 2
            w.writerow([k, t["prediction"], t["estimate"], ci[0], ci[1], t["p"], t["p_holm"],
                        t["reading"], t["fragile"]])

    print(f"Planned tests, one family of {FAMILY}, Holm at {ALPHA}.")
    for k, t in tests.items():
        ci = t.get("ci95")
        cis = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "[n/a]"
        print(f"  {k:24s} {t['estimate']:+.3f} {cis}  p={t['p']:.3g}  holm={t['p_holm']:.3g}  "
              f"pred {t['prediction']:8s} -> {t['reading']}{', fragile' if t['fragile'] else ''}")
    print("A2 (descriptive).")
    for arm, row in a2.items():
        pd = row["danger predator-defense share"]
        print(f"  {arm}: danger predator-defense share {pd.get('mean', float('nan')):.3f} "
              f"{pd.get('ci95')} single gene {pd['single gene']}")
        for c, v in row["more than one locus"].items():
            print(f"     {c:9s} more than one locus {v.get('mean', float('nan')):.3f} {v.get('ci95')} "
                  f"no choice {v['no choice']}")
        print(f"     H2 null attributable to the configuration: {row['H2 null attributable to the configuration']}")


if __name__ == "__main__":
    main()
