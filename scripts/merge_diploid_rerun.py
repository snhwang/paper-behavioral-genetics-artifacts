#!/usr/bin/env python3
"""The diploid arm before and after diploid founders, and the pooled H5 and
drift summaries recomputed with the rerun.

Per-run values of the runs not rerun come from the saved results (results/h5,
results/known_answer), computed before eight H3 logs were lost on 2026-10-18.
The rerun diploid arm comes from results/diploid_founders. Summaries are means
of per-run values, so they can be recomputed from these alone.

Usage: scripts/merge_diploid_rerun.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from known_answer import mean_ci

R = Path(__file__).resolve().parents[1] / "results"
new = {r["run"]: r for r in json.loads((R / "diploid_founders/diploid_founders_runs.json").read_text())}
h5_old = json.loads((R / "h5/h5_runs.json").read_text())
ka_old = list(csv.DictReader((R / "known_answer/known_answer_runs.csv").open()))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def f(d):
    if "ci95" not in d:
        return f"{d.get('mean', float('nan')):+.3f}"
    return f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


out = {}
print("== diploid arm, single-allele founders (before) against diploid founders (after)")
pairs = [("real_id_F_born", "real_id_F_born"), ("shadow_id_F_born", "shadow_id_F_born"),
         ("real_id_F_generation1", "real_id_F_generation1"), ("shadow_id_F_generation1", "shadow_id_F_generation1"),
         ("Ne_uncorrected", "Ne_uncorrected"), ("Ne_corrected", "Ne_corrected")]
dip_old = [r for r in ka_old if r["cell"] == "h12-std-dip"]
for k_old, k_new in pairs:
    b = mean_ci([num(r[k_old]) for r in dip_old])
    a = mean_ci([num(r.get(k_new)) for r in new.values()])
    out[f"diploid {k_new}"] = {"before": b, "after": a}
    print(f"   {k_new:26s} before {f(b):28s} after {f(a)}")
for k in ("real_misregulated_action", "real_misregulated_condition", "shadow_misregulated_action",
          "real_distinct_ratio", "real_distance_change"):
    b = mean_ci([r[k] for r in h5_old if r["run"].startswith("h12-std-dip")])
    a = mean_ci([new[r][f"h5_{k}"] for r in new])
    out[f"diploid h5 {k}"] = {"before": b, "after": a}
    print(f"   h5 {k:23s} before {f(b):28s} after {f(a)}")

print("== H5, conserve pool (30 runs), with the rerun diploid arm")
pool = [r for r in h5_old if r["mode"] == "conserve" and not r["run"].startswith("h12-std-dip")]
for k in ("real_misregulated_action", "real_misregulated_condition", "shadow_misregulated_action",
          "shadow_misregulated_condition", "real_distinct_ratio", "real_distance_change",
          "shadow_distinct_ratio", "shadow_distance_change", "real_persist_kept", "shadow_persist_kept"):
    vals = [r[k] for r in pool] + [new[r][f"h5_{k}"] for r in new]
    before = mean_ci([r[k] for r in h5_old if r["mode"] == "conserve"])
    after = mean_ci(vals)
    out[f"h5 conserve {k}"] = {"before": before, "after": after, "runs": len(vals)}
    print(f"   {k:30s} before {f(before):28s} after {f(after)}  ({len(vals)} runs)")
(R / "diploid_founders/merged_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
