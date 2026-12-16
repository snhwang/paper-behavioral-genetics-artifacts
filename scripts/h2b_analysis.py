#!/usr/bin/env python3
"""Amendment 6 of the final-runs plan: H2 in configuration B.

Written 2026-12-07, before any configuration B run exists. Reading order:

1. Sameness, from each log's "metadata" block alone, before any outcome is
   read. Each B log is compared with the first set's seed-1 log of its arm
   (h12-std-hap-s1 or h12-fixed-hap-s1). Every field must be equal except the
   seed (which must be the one in the run's name), the founder file's path and
   sha256 (which must be configuration B's), and the fixed physiology (which
   the founder file sets). The physiology must be the same in all B logs, and
   it is compared with the values founders_b_check.py computed. Any other
   difference stops the script with status 1 before anything is computed.
2. H2's two named tests, unchanged: h12_analysis.h2_run per run and
   h12_analysis.welch between the arms (expression by situation minus fixed
   description). The two tests form one family, Holm-corrected. Supported if
   the adjusted p is below 0.05 and the difference is above 0, contradicted if
   below 0.05 and below 0, not shown otherwise. A supported test whose sign
   flips when any one seed (both of its runs) is left out is marked fragile.
3. A2 in configuration B: per run and check, the share of (life, check) pairs
   decided by more than one locus (h12_explore.loci_per_check), and the danger
   check's predator-defense share (a2_danger_share.danger_share), each as a
   mean with its 95% interval per arm. A check offers a choice in the runs if
   the lower bound of its more-than-one-locus share with expression by
   situation is above 5%.

No H1 quantity is computed. The run is the unit, and each arm has one run per
seed, so intervals within an arm are across seeds.

Usage:
  python scripts/h2b_analysis.py --first DIR --logs DIR --seeds 31-42 --out DIR
  python scripts/h2b_analysis.py --known-answer --logs DIR_OF_FIRST_SET --out DIR
The second form runs steps 2 and 3 on the first set's H2 logs (seeds 1 to 6,
no sameness step) and compares every per-run value with the committed outputs
in results-final/h12, to show the code computes what the first set reported.

--rerun (added 2026-12-13) is for the rerun on BEAR 0.6.2 (ALife
design/rerun-plan-2026-12-12.md). --first is then the rerun's H1 folder, which
has no fixed haploid arm, so both arms of B are compared with its
h12-std-hap-s1, and the fixed arm may differ in "expression" too. The
within-creature share is H2's one test, with its raw p. Its Holm correction is
across the rerun's family of 24 (scripts/rerun_tests.py), not here. The epoch
effect is a description, an estimate and interval with no p value.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from a2_danger_share import danger_share  # noqa: E402
from h12_analysis import h2_run, holm, mean_ci, welch  # noqa: E402
from h12_explore import loci_per_check  # noqa: E402

ARMS = ("std-hap", "fixed-hap")
TESTS = {"H2 epoch effect": "epoch_v", "H2 within a creature": "within_switch"}
CHECKS = ("danger", "hunger", "weather", "breeding", "general")
CHOICE_BOUND = 0.05
ALPHA = 0.05
ALLOWED = ("seed", "founder_alleles.path", "founder_alleles.sha256")


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def metadata(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return flat(json.load(f).get("metadata") or {})


def sameness(first: Path, logs: Path, seeds: list[int], founders_b: Path, expected: Path,
             rerun: bool = False) -> dict:
    b_sha = lf_sha256(founders_b)
    want = {f"physiology_values.{k}": v["B_here"]
            for k, v in json.loads(expected.read_text(encoding="utf-8"))["physiology"].items()}
    report: dict = {"founders_B_sha256": b_sha, "runs": {}, "physiology": None}
    failed, phys = [], {}
    for arm in ARMS:
        ref = metadata(first / f"h12-{'std-hap' if rerun else arm}-s1.json")
        allowed = ALLOWED + (("expression",) if rerun and arm == "fixed-hap" else ())
        for s in seeds:
            name = f"h12-{arm}-s{s}"
            path = logs / f"{name}.json"
            if not path.exists():
                report["runs"][name] = ["log missing"]
                failed.append(name)
                continue
            m = metadata(path)
            problems = []
            for k in sorted(set(ref) | set(m)):
                if k in allowed or k.startswith("physiology_values."):
                    continue
                if ref.get(k, "<missing>") != m.get(k, "<missing>"):
                    problems.append(f"{k}: {'reference' if rerun else 'first set'} {ref.get(k, '<missing>')!r}, "
                                    f"this run {m.get(k, '<missing>')!r}")
            if rerun and m.get("expression") != {"std-hap": "situational", "fixed-hap": "fixed"}[arm]:
                problems.append(f"expression {m.get('expression')!r} in the {arm} arm")
            if m.get("seed") != s:
                problems.append(f"seed: name says {s}, metadata says {m.get('seed')!r}")
            if m.get("founder_alleles.sha256") != b_sha:
                problems.append(f"founder file sha256 {m.get('founder_alleles.sha256')!r}, B is {b_sha}")
            phys[name] = {k: v for k, v in m.items() if k.startswith("physiology_values.")}
            report["runs"][name] = problems
            if problems:
                failed.append(name)
    values = {json.dumps(v, sort_keys=True) for v in phys.values()}
    if len(values) > 1:
        failed.append("physiology differs between B logs")
    if phys:
        one = next(iter(phys.values()))
        report["physiology"] = {"same_in_all_B_logs": len(values) == 1,
                                "max_abs_diff_from_check": max(abs(one[k] - want[k]) for k in want)}
    report["differing"] = failed
    return report


def read_runs(logs: Path, seeds: list[int]) -> list[dict]:
    rows = []
    for s in seeds:
        for arm in ARMS:
            name = f"h12-{arm}-s{s}"
            log = json.loads((logs / f"{name}.json").read_text(encoding="utf-8"))
            row = {"run": name, "arm": arm, "seed": s, **h2_run(log)}
            for check, v in loci_per_check(log).items():
                row[f"multi_{check}"] = v["share_multi"]
                row[f"pairs_{check}"] = v["pairs"]
            ds = danger_share(log)
            row["danger_decisions"] = ds["danger_decisions"]
            row["predator_defense_share"] = ds["predator_defense_share"]
            rows.append(row)
            print(f"  {name}: epoch V {row['epoch_v']:.4f}, within {row['within_switch']:.4f}", flush=True)
    return rows


def vals(rows, arm, key, skip_seed=None):
    return [r.get(key, float("nan")) for r in rows if r["arm"] == arm and r["seed"] != skip_seed]


def analyse_rerun(rows: list[dict], seeds: list[int]) -> dict:
    """The rerun: the within-creature share as the test, the epoch effect as a description."""
    out = {}
    for label, key in TESTS.items():
        w = welch(vals(rows, "std-hap", key), vals(rows, "fixed-hap", key))
        loo = [welch(vals(rows, "std-hap", key, s), vals(rows, "fixed-hap", key, s))["estimate"] for s in seeds]
        out[label] = {**w, "cells": {arm: mean_ci(vals(rows, arm, key)) for arm in ARMS},
                      "leave_one_seed_out_estimates": loo}
    epoch = out["H2 epoch effect"]
    for k in ("p", "df"):
        epoch.pop(k, None)
    within = out["H2 within a creature"]
    within["prediction"] = "above 0"
    within["note"] = "raw p. Holm across the family of 24 is in rerun_tests.py"
    return {"tests": {"H2 within a creature": within}, "descriptions": {"H2 epoch effect": epoch},
            "A2": a2_block(rows)}


def a2_block(rows: list[dict]) -> dict:
    a2 = {}
    for arm in ARMS:
        a2[arm] = {"multi": {c: mean_ci(vals(rows, arm, f"multi_{c}")) for c in CHECKS},
                   "predator_defense_share": mean_ci(vals(rows, arm, "predator_defense_share"))}
    a2["choice_in_runs"] = {c: bool(a2["std-hap"]["multi"][c].get("ci95", [0])[0] > CHOICE_BOUND)
                            for c in CHECKS}
    return a2


def analyse(rows: list[dict], seeds: list[int]) -> dict:
    tests = {}
    for label, key in TESTS.items():
        w = welch(vals(rows, "std-hap", key), vals(rows, "fixed-hap", key))
        loo = [welch(vals(rows, "std-hap", key, s), vals(rows, "fixed-hap", key, s))["estimate"] for s in seeds]
        tests[label] = {**w, "cells": {arm: mean_ci(vals(rows, arm, key)) for arm in ARMS},
                        "leave_one_seed_out_estimates": loo}
    adj = holm({k: v.get("p", float("nan")) for k, v in tests.items()})
    for label, t in tests.items():
        t["p_holm"] = adj.get(label, float("nan"))
        est = t["estimate"]
        if t["p_holm"] < ALPHA and est > 0:
            t["reading"] = "supported"
            if any((e > 0) != (est > 0) for e in t["leave_one_seed_out_estimates"]):
                t["reading"] = "supported, fragile"
        elif t["p_holm"] < ALPHA:
            t["reading"] = "contradicted"
        else:
            t["reading"] = "not shown"
    a2 = {}
    for arm in ARMS:
        a2[arm] = {"multi": {c: mean_ci(vals(rows, arm, f"multi_{c}")) for c in CHECKS},
                   "predator_defense_share": mean_ci(vals(rows, arm, "predator_defense_share"))}
    a2["choice_in_runs"] = {c: bool(a2["std-hap"]["multi"][c].get("ci95", [0])[0] > CHOICE_BOUND)
                            for c in CHECKS}
    return {"tests": tests, "A2": a2}


def known_answer(rows: list[dict]) -> list[str]:
    """Every per-run value against the first set's committed outputs."""
    base = ROOT / "results-final" / "h12"
    csv_rows = {r["run"]: r for r in csv.DictReader((base / "h12_runs.csv").open(encoding="utf-8"))}
    explore = json.loads((base / "h12_explore.json").read_text(encoding="utf-8"))["loci per check"]
    share = json.loads((base / "a2_danger_share.json").read_text(encoding="utf-8"))
    bad = []
    for r in rows:
        for key in ("epoch_v", "within_switch"):
            if abs(r[key] - float(csv_rows[r["run"]][key])) > 1e-12:
                bad.append(f"{r['run']} {key}")
        for check, v in explore[r["run"]].items():
            if abs(r[f"multi_{check}"] - v["share_multi"]) > 1e-12:
                bad.append(f"{r['run']} multi_{check}")
        if abs(r["predator_defense_share"] - share[r["run"]]["predator_defense_share"]) > 1e-12:
            bad.append(f"{r['run']} predator_defense_share")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first", type=Path, help="the first set's logs (for the sameness step)")
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--seeds", default="31-42", help="first-last")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--founders-b", type=Path, default=ROOT / "founders" / "founders_B.json")
    ap.add_argument("--expected-physiology", type=Path, default=ROOT / "founders" / "founders_B_check.json")
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.known_answer:
        seeds = list(range(1, 7))
    else:
        lo, hi = (int(x) for x in a.seeds.split("-"))
        seeds = list(range(lo, hi + 1))
        if a.first is None:
            ap.error("--first is needed for the sameness step")
        same = sameness(a.first, a.logs, seeds, a.founders_b, a.expected_physiology, rerun=a.rerun)
        (a.out / "h2b_sameness.json").write_text(json.dumps(same, indent=1), encoding="utf-8")
        for name in same["differing"]:
            print(f"DIFFERS {name}: {same['runs'].get(name)}")
        if same["differing"]:
            print("Stop. Set the differing runs aside and tell Scott before anything is read.")
            sys.exit(1)
        print(f"sameness: all {len(same['runs'])} logs match the {'reference' if a.rerun else 'first set'}'s in every field but the seed, "
              f"the founder file and its physiology{' (and expression in the fixed arm)' if a.rerun else ''}. "
              f"Physiology {same['physiology']}")

    rows = read_runs(a.logs, seeds)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("run", "arm", "seed"), k))
    with (a.out / "h2b_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if a.rerun:
        result = {"plan": "ALife rerun plan 2026-12-12 (f1538010)", "seeds": seeds, "known_answer": False,
                  **analyse_rerun(rows, seeds)}
    else:
        result = {"plan": "final-runs plan, amendment 6", "seeds": seeds, "known_answer": a.known_answer,
                  **analyse(rows, seeds)}
    if a.known_answer:
        result["known_answer_mismatches"] = known_answer(rows)
    (a.out / "h2b_summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    for label, t in result["tests"].items():
        ci = t.get("ci95", [float("nan")] * 2)
        tail = (f" Holm p={t['p_holm']:.3g}: {t['reading']}" if "p_holm" in t else " (raw p)")
        print(f"{label}: {t['estimate']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] p={t.get('p', float('nan')):.3g}{tail}")
    for label, t in result.get("descriptions", {}).items():
        ci = t.get("ci95", [float("nan")] * 2)
        print(f"{label} (description): {t['estimate']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    for arm in ARMS:
        m = result["A2"][arm]["multi"]
        print(f"A2 {arm}: more than one locus " + ", ".join(
            f"{c} {m[c].get('mean', float('nan')):.3f}" for c in CHECKS)
            + f"; predator-defense share {result['A2'][arm]['predator_defense_share'].get('mean', float('nan')):.3f}")
    print("A2 choice in the runs (lower bound above 5%, expression by situation):", result["A2"]["choice_in_runs"])
    if a.known_answer:
        bad = result["known_answer_mismatches"]
        print("known answer:", "every per-run value matches results-final/h12" if not bad else f"MISMATCH {bad}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
