#!/usr/bin/env python3
"""H3, EXPLORATORY (not named before the runs): real-minus-shadow slopes per defense marker.

The named H3 outcome pools every defense marker. The secondary test found the
predator selecting among them, against rally and for flee, so this asks
whether each marker's share moves in the real genome against the shadow. It was
written after the named results were seen (2026-10-13) and is reported as
exploratory.

Per run and marker (flee, rally, freeze): the share of births whose
predator-defense allele carries it, in ten time bins, its slope per 10,000
ticks in each genome, and real minus shadow. Per cell, the mean with a 95%
interval. Per mode, the predation effect (predation minus none) with each
cell's own variance (Welch and Satterthwaite).

--seeds picks the runs (default 1 to 6, the first set). Added 2026-11-28 for
amendment 4. No measure changed, and the default gives the first set's
per-run table value for value.

Usage: scripts/h3_by_marker.py [--log-dir DIR] [--out DIR] [--seeds 1 2 3 4 5 6]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from h3_analysis import ARMS, BINS, MODES, markers, slope

TYPES = ("flee", "rally", "freeze")


def run_slopes(path: Path) -> dict:
    log = json.loads(path.read_text(encoding="utf-8"))
    n_ticks = (log.get("metadata") or {}).get("n_ticks") or 30000
    edges = np.linspace(0, n_ticks, BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2 / 10000.0
    births = log.get("birth_log") or []
    ticks = np.array([b.get("tick", 0) for b in births], dtype=float)
    idx = np.clip(np.searchsorted(edges, ticks, side="right") - 1, 0, BINS - 1)
    n = np.bincount(idx, minlength=BINS)
    out = {}
    for genome, key in (("real", "child_genotype"), ("shadow", "child_shadow_genotype")):
        sets = [markers(b.get(key)) for b in births]
        for t in TYPES:
            k = np.bincount(idx, weights=np.array([t in m for m in sets], dtype=float), minlength=BINS)
            share = np.where(n > 0, k / np.maximum(n, 1), np.nan)
            out[f"{t}_{genome}"] = slope(centers, share)
    for t in TYPES:
        out[f"{t}_diff"] = out[f"{t}_real"] - out[f"{t}_shadow"]
    return out


def mean_ci(v: np.ndarray) -> dict:
    m = float(v.mean())
    if len(v) < 2 or np.ptp(v) < 1e-12:
        return {"mean": m, "ci95": [m, m], "p_vs_0": float("nan")}
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return {"mean": m, "ci95": [m - h, m + h], "p_vs_0": float(stats.ttest_1samp(v, 0.0).pvalue)}


def welch(a: np.ndarray, b: np.ndarray) -> dict:
    est = float(a.mean() - b.mean())
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = float(np.sqrt(va + vb))
    if se == 0:
        return {"estimate": est, "ci95": [est, est], "p": float("nan")}
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = float(stats.t.ppf(0.975, df) * se)
    return {"estimate": est, "ci95": [est - h, est + h], "p": float(2 * stats.t.sf(abs(est / se), df)),
            "df": float(df)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "Work/behavioral-genetics-logs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/h3")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    a = ap.parse_args()
    rows = []
    for s in a.seeds:
        for mode in MODES:
            for arm in ARMS:
                name = f"h3-{mode}-{arm}-s{s}"
                rows.append({"run": name, "mode": mode, "arm": arm, "seed": s,
                             **run_slopes(a.log_dir / f"{name}.json")})
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "h3_by_marker_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"exploratory": True, "cells": {}, "predation effect": {}}
    print("EXPLORATORY. Real-minus-shadow slope of each marker's share, per 10,000 ticks.")
    for t in TYPES:
        for mode in MODES:
            cell = {arm: np.array([r[f"{t}_diff"] for r in rows if r["mode"] == mode and r["arm"] == arm])
                    for arm in ARMS}
            for arm in ARMS:
                summary["cells"][f"{t}, {mode}, {arm}"] = mean_ci(cell[arm])
            eff = welch(cell["pred"], cell["nopred"])
            summary["predation effect"][f"{t}, {mode}"] = eff
            p, q = summary["cells"][f"{t}, {mode}, pred"], summary["cells"][f"{t}, {mode}, nopred"]
            print(f"  {t:6s} {mode:9s} predator {p['mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]"
                  f"  none {q['mean']:+.3f} [{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}]"
                  f"  effect {eff['estimate']:+.3f} [{eff['ci95'][0]:+.3f}, {eff['ci95'][1]:+.3f}] p={eff['p']:.2g}")
    (a.out / "h3_by_marker_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
