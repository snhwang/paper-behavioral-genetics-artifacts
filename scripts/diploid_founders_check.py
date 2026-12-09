#!/usr/bin/env python3
"""The diploid arm rerun with diploid founders (bear-dev 73bb685): the
known-answer tests and H5 measures that use it, on its six runs alone.

The other runs' values are in results/known_answer and results/h5, computed
before. Eight H3 logs they used were lost on 2026-10-18, so the pooled
analyses cannot be recomputed in full here. This script reports the diploid
arm on its own, beside its values from the single-allele founders.

Usage: scripts/diploid_founders_check.py [--log-dir DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from h12_analysis import build_lives
from known_answer import drift, hardy_weinberg, mean_ci

RUNS = [f"h12-std-dip-s{s}" for s in range(1, 7)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "Work/behavioral-genetics-logs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/diploid_founders")
    a = ap.parse_args()
    from h5_analysis import Embeddings, analyse
    embed = Embeddings()
    rows = []
    for name in RUNS:
        log = json.loads((a.log_dir / f"{name}.json").read_text(encoding="utf-8"))
        meta = log.get("metadata") or {}
        lives, _ = build_lives(log)
        row = {"run": name, "ploidy": meta.get("ploidy")}
        row.update(hardy_weinberg(log, lives))
        row.update(drift(lives, 2))
        pops = [s.get("population") for s in log.get("snapshots") or [] if s.get("population")]
        row["census_mean"] = float(np.mean(pops)) if pops else float("nan")
        h5 = analyse(log, embed)
        row.update({f"h5_{k}": v for k, v in h5.items() if not isinstance(v, dict)})
        rows.append(row)
        print(f"  {name}: done")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "diploid_founders_runs.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    keys = [k for k in rows[0] if k not in ("run", "ploidy", "founder_alleles_per_locus")
            and isinstance(rows[0][k], (int, float))]
    summary = {k: mean_ci([r[k] for r in rows]) for k in keys}
    (a.out / "diploid_founders_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def f(d):
        if "ci95" not in d:
            return f"{d.get('mean', float('nan')):+.3f}"
        return f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
    print("founder alleles per locus:", sorted({n for r in rows for n in r["founder_alleles_per_locus"]}))
    for k in ("real_id_F_founders", "real_id_F_generation1", "real_id_F_born", "shadow_id_F_founders",
              "shadow_id_F_born", "real_markers_F_born", "shadow_markers_F_born",
              "Ne_uncorrected", "Ne_corrected", "census_mean",
              "h5_real_misregulated_action", "h5_real_misregulated_condition",
              "h5_shadow_misregulated_action", "h5_real_distinct_ratio", "h5_real_distance_change"):
        print(f"   {k:32s} {f(summary[k])}")


if __name__ == "__main__":
    main()
