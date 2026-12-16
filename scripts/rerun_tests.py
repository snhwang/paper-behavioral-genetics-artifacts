#!/usr/bin/env python3
"""The rerun's tests: one family of 24, Holm-corrected, from the per-run tables.

Written 2026-12-13 for ALife design/rerun-plan-2026-12-12.md (sha256 f1538010),
"The tests". Every test with a predicted direction is in one family:

- H1 (7), standard haploid arm, seeds 1 to 18. Genotype, parents minus random
  breeders, and the null-corrected parent-offspring slope of flee, rally and
  freeze in behavior and in the assay. One-sample t against 0, predicted above.
- H1b (6), change 4. The raw parent-offspring slope, standard haploid minus
  standard diploid, for the same six measures. Welch, predicted above 0 (test
  A1 of the paper).
- H2 (1), configuration B, seeds 31 to 42. The within-creature share,
  expression by situation minus fixed description. Welch, predicted above 0.
- H3 (4), change 3, the four H3 cells at seeds 1 to 30. The slope of a
  marker's share among births, real minus shadow, predator cells minus
  no-predator cells, per rule. Welch (test A3 of the paper). Flee predicted
  above 0, rally below.
- H4a (2). The dominant cross's F2 against 3:1 in each predator situation
  (chi-square). Predicted to fit: supported if the adjusted p is not below
  0.05, contradicted if it is.
- A5 (4), the interpret H3 runs at seeds 1 to 30. Paired t, real minus shadow
  within a run, on the share of mutants still carried at the end (lost an
  action marker, gained one, kept them) and the change in mean pairwise
  distance per locus. Lost, gained, and distance predicted below 0. Kept is the
  control, supported if the adjusted p is not below 0.05 and the 95% interval
  lies within plus or minus 0.05.

Holm's step-down adjustment over the 24 (planned_tests.holm, a p value that
cannot be computed counts as 1). Readings are planned_tests.read, with "fit"
added for H4a. A supported directional test whose estimate changes sign when
any one seed is left out is marked fragile, as in the paper.

Reported here but not in the family: freeze in H3 under each rule (no
predicted direction), and A2 in the standard haploid arm (the share of
creature-check pairs decided by more than one locus, and the danger check's
predator-defense share), as means with 95% intervals.

The script reads only tables the analyses wrote. It checks that each has the
runs the plan fixes, and that its H1 values are those h12_analysis.py put in
its summary.

Usage: python scripts/rerun_tests.py --results results-rerun --out results-rerun/tests
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from h12_analysis import mean_ci as one_sample, welch
from planned_tests import holm, mean_ci, num, paired, read, seed_of, sign

PLAN = "f1538010 (ALife design/rerun-plan-2026-12-12.md), amendments b0c7eea0 and 5f9b219b"
FAMILY = 24
ALPHA = 0.05
MARKERS = ("flee", "rally", "freeze")
H12_SEEDS, H3_SEEDS, B_SEEDS = set(range(1, 19)), set(range(1, 31)), set(range(31, 43))


def rows_of(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"rerun_tests: {msg}")


def norm_one(d: dict) -> dict:
    out = {"estimate": d.get("mean", float("nan")), "n": d.get("n")}
    if "ci95" in d:
        out["ci95"] = d["ci95"]
    if "p_vs_0" in d and not math.isnan(d["p_vs_0"]):
        out["p"] = d["p_vs_0"]
    return out


def read_fit(t: dict) -> str:
    return "contradicted" if t["p_holm"] < ALPHA else "supported"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R = a.results
    tests: dict[str, dict] = {}
    loo: dict[str, dict] = {}

    # H1 and H1b, from h12_analysis.py's per-run table.
    h12 = rows_of(R / "h12/h12_runs.csv")
    for arm in ("std-hap", "std-dip"):
        seeds = sorted(int(r["seed"]) for r in h12 if r["arm"] == arm)
        need(set(seeds) == H12_SEEDS and len(seeds) == 18, f"{arm}: seeds {seeds}, not 1 to 18 once each")
    need({r["arm"] for r in h12} == {"std-hap", "std-dip"}, "h12_runs.csv has other arms")
    summary = json.loads((R / "h12/h12_summary.json").read_text(encoding="utf-8"))
    need(summary.get("h1b") == "raw", "h12_summary.json was not made with --h1b raw")

    def hap(rows, col):
        return [num(r[col]) for r in rows if r["arm"] == "std-hap"]

    h1_cols = [("H1 genotype", "genotype_diff", summary["H1 genotype (std-hap)"])]
    for kind, label in (("behavior", "H1 behavior"), ("assay", "H1 common garden")):
        key = f"{label} (std-hap)"
        for b in MARKERS:
            h1_cols.append((f"{label} {b}", f"{kind}_{b}_diff", summary[key][b]))
    for name, col, saved in h1_cols:
        def h1(rows, col=col):
            return norm_one(one_sample(hap(rows, col)))
        t = h1(h12)
        need(abs(t["estimate"] - saved["mean"]) < 1e-12 and abs(t.get("p", 1) - saved.get("p_vs_0", 1)) < 1e-12,
             f"{name}: recomputed {t}, h12_summary.json has {saved}")
        tests[name] = {**t, "prediction": "above 0", "source": "h12/h12_runs.csv",
                       "test": f"one-sample t against 0, {col}, standard haploid"}
        loo[name] = {s: h1([r for r in h12 if int(r["seed"]) != s])["estimate"] for s in sorted(H12_SEEDS)}
    for kind in ("behavior", "assay"):
        for b in MARKERS:
            col = f"{kind}_{b}_slope"

            def h1b(rows, col=col):
                return welch(hap(rows, col), [num(r[col]) for r in rows if r["arm"] == "std-dip"])
            name = f"H1b {kind} {b}"
            tests[name] = {**h1b(h12), "prediction": "above 0", "source": "h12/h12_runs.csv",
                           "test": f"Welch, standard haploid minus standard diploid, raw slope {col}"}
            loo[name] = {s: h1b([r for r in h12 if int(r["seed"]) != s])["estimate"] for s in sorted(H12_SEEDS)}

    # H2 in configuration B, from h2b_analysis.py --rerun.
    h2b = rows_of(R / "h2b/h2b_runs.csv")
    for arm in ("std-hap", "fixed-hap"):
        seeds = sorted(int(r["seed"]) for r in h2b if r["arm"] == arm)
        need(set(seeds) == B_SEEDS and len(seeds) == 12, f"B {arm}: seeds {seeds}, not 31 to 42 once each")

    def h2(rows):
        return welch([num(r["within_switch"]) for r in rows if r["arm"] == "std-hap"],
                     [num(r["within_switch"]) for r in rows if r["arm"] == "fixed-hap"])
    tests["H2 within a creature"] = {**h2(h2b), "prediction": "above 0", "source": "h2b/h2b_runs.csv",
                                     "test": "Welch, expression by situation minus fixed description, configuration B"}
    loo["H2 within a creature"] = {s: h2([r for r in h2b if int(r["seed"]) != s])["estimate"] for s in sorted(B_SEEDS)}

    # H3 per marker, from h3_by_marker.py.
    h3 = rows_of(R / "h3/h3_by_marker_runs.csv")
    for mode in ("conserve", "interpret"):
        for arm in ("pred", "nopred"):
            seeds = sorted(int(r["seed"]) for r in h3 if r["mode"] == mode and r["arm"] == arm)
            need(set(seeds) == H3_SEEDS and len(seeds) == 30, f"H3 {mode} {arm}: seeds {seeds}, not 1 to 30 once each")
    outside: dict[str, dict] = {}
    for mode in ("conserve", "interpret"):
        for b in MARKERS:
            col = f"{b}_diff"

            def a3(rows, col=col, mode=mode):
                return welch([num(r[col]) for r in rows if r["mode"] == mode and r["arm"] == "pred"],
                             [num(r[col]) for r in rows if r["mode"] == mode and r["arm"] == "nopred"])
            name = f"H3 {b} {mode}"
            t = {**a3(h3), "source": "h3/h3_by_marker_runs.csv",
                 "test": "Welch, predator minus no predator, real-minus-shadow slope of the marker's share"}
            if b == "freeze":
                outside[name] = {**t, "prediction": "none", "note": "reported, not in the family"}
                continue
            tests[name] = {**t, "prediction": "above 0" if b == "flee" else "below 0"}
            loo[name] = {s: a3([r for r in h3 if int(r["seed"]) != s])["estimate"] for s in sorted(H3_SEEDS)}

    # H4a, from h4_crosses_062.py.
    crosses = json.loads((R / "h4/crosses.json").read_text(encoding="utf-8"))
    need(crosses["metadata"].get("script") == "h4_crosses_062.py", "h4/crosses.json is not h4_crosses_062.py's")
    phen = crosses["crosses"]["dominant"]["summary"]["phenotypes"]
    for situation in ("predator_near", "predator_far"):
        t = phen[situation]["dominant_3_1"]
        name = f"H4a 3:1 {situation}"
        tests[name] = {"estimate": t.get("chi2"), "p": t.get("p"), "n": t.get("n"),
                       "observed": t.get("observed"), "expected": t.get("expected"),
                       "prediction": "fit", "source": "h4/crosses.json",
                       "test": "chi-square of the dominant cross's F2 against 3:1"}
        loo[name] = {}

    # A5, from h5_analysis.py --h3-only.
    h5 = [r for r in rows_of(R / "h5/h5_runs.csv") if r["mode"] == "interpret" and r["run"].startswith("h3-interpret-")]
    for cell in ("h3-interpret-pred", "h3-interpret-nopred"):
        seeds = sorted(seed_of(r["run"]) for r in h5 if r["run"].rsplit("-s", 1)[0] == cell)
        need(set(seeds) == H3_SEEDS and len(seeds) == 30, f"A5 {cell}: seeds {seeds}, not 1 to 30 once each")
    for label, field, pred in (("lost", "persist_lost", "below 0"), ("gained", "persist_gained", "below 0"),
                               ("kept", "persist_kept", "zero"), ("distance", "distance_change", "below 0")):
        def a5(rows, field=field):
            return paired([num(r[f"real_{field}"]) for r in rows], [num(r[f"shadow_{field}"]) for r in rows])
        name = f"A5 {label}"
        tests[name] = {**a5(h5), "prediction": pred, "source": "h5/h5_runs.csv",
                       "test": f"paired t, real minus shadow, {field}, interpret H3 runs"}
        loo[name] = {s: a5([r for r in h5 if seed_of(r["run"]) != s])["estimate"] for s in sorted(H3_SEEDS)}

    need(len(tests) == FAMILY, f"{len(tests)} tests, not {FAMILY}")
    adj = holm({k: t.get("p", float("nan")) for k, t in tests.items()}, FAMILY)
    for k, t in tests.items():
        t.setdefault("p", float("nan"))
        t["p_holm"] = adj[k]
        t["reading"] = read_fit(t) if t["prediction"] == "fit" else read(t)
        t["leave_one_seed_out"] = loo[k]
        flips = [s for s, e in loo[k].items() if sign(e) != sign(t["estimate"])]
        t["sign_flips_without_seed"] = flips
        t["fragile"] = (t["reading"] == "supported" and t["prediction"] in ("above 0", "below 0") and bool(flips))
    if tests["A5 kept"]["reading"] != "supported":
        for k in ("A5 lost", "A5 gained"):
            tests[k]["note"] = "the kept-marker control is not supported, so this can't be read as selection on function"

    # A2 in the standard haploid arm (descriptive).
    explore = json.loads((R / "h12/h12_explore.json").read_text(encoding="utf-8"))["loci per check"]
    share = json.loads((R / "h12/a2_danger_share.json").read_text(encoding="utf-8"))
    runs = sorted(r for r in explore if r.startswith("h12-std-hap-"))
    need(len(runs) == 18, f"h12_explore.json has {len(runs)} standard haploid runs")
    checks = sorted({c for r in runs for c in explore[r]})
    a2 = {"runs": len(runs),
          "more than one locus": {c: mean_ci([explore[r][c]["share_multi"] for r in runs if c in explore[r]])
                                  for c in checks},
          "danger predator-defense share": mean_ci([v["predator_defense_share"] for v in share.values()
                                                    if v["arm"] == "std-hap"])}

    a.out.mkdir(parents=True, exist_ok=True)
    out = {"plan": PLAN, "family": FAMILY, "alpha": ALPHA, "tests": tests,
           "outside_the_family": outside, "A2 (std-hap, descriptive)": a2}
    (a.out / "rerun_tests.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with (a.out / "rerun_tests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "prediction", "estimate", "ci_low", "ci_high", "n", "p", "p_holm", "reading", "fragile"])
        for k, t in tests.items():
            ci = t.get("ci95") or [float("nan")] * 2
            w.writerow([k, t["prediction"], t["estimate"], ci[0], ci[1], t.get("n"), t["p"], t["p_holm"],
                        t["reading"], t["fragile"]])
        for k, t in outside.items():
            ci = t.get("ci95") or [float("nan")] * 2
            w.writerow([k, "none", t["estimate"], ci[0], ci[1], t.get("n"), t.get("p"), "", "outside the family", ""])

    print(f"The rerun's tests, one family of {FAMILY}, Holm at {ALPHA}. Plan {PLAN}.")
    for k, t in list(tests.items()) + list(outside.items()):
        ci = t.get("ci95")
        cis = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "[n/a]"
        holm_p = f"holm={t['p_holm']:.3g}" if "p_holm" in t else "not in the family"
        est = t["estimate"] if t["estimate"] is not None else float("nan")
        print(f"  {k:28s} {est:+.3f} {cis}  p={t.get('p', float('nan')):.3g}  {holm_p}  "
              f"pred {t['prediction']:8s} -> {t.get('reading', '')}{', fragile' if t.get('fragile') else ''}")
    print(f"A2, standard haploid arm, {a2['runs']} runs (descriptive):")
    pd = a2["danger predator-defense share"]
    print(f"  danger predator-defense share {pd.get('mean', float('nan')):.3f} {pd.get('ci95')}")
    for c, v in a2["more than one locus"].items():
        print(f"  {c:9s} more than one locus {v.get('mean', float('nan')):.3f} {v.get('ci95')}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
