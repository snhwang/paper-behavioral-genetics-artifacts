#!/usr/bin/env python3
"""H3: does selection slow the loss of defense markers?

The tests were named before the runs (paper repo design/experiments.md, H3,
commit 93df958). The unit is the run.

Per run:
- the share of births whose predator-defense allele carries any defense marker
  (flee, rally or freeze), in the real and in the shadow genome, in ten equal
  time bins;
- its slope over time (per 10,000 ticks, least squares over the bins);
- the real slope minus the shadow slope, paired within the run.

Across runs: a linear model of the real-minus-shadow slope on mode, predation
and their interaction. The interaction is the H3 test. Effects with 95%
confidence intervals. Every headline number is recomputed leaving each seed
out. Sensitivity, not the named test: the same model with the seed as a block.

Secondary, in the predation arms: for each defense class (carries flee, carries
rally, carries freeze, carries none), its share among predator victims minus its
share among other deaths, per run, then across runs.

Per-run and per-bin arrays go to CSV beside the summary, so any number can be
recomputed.

Usage: scripts/h3_analysis.py [--log-dir DIR] [--out DIR] [--seeds 1 2 3 4 5 6]
       scripts/h3_analysis.py --run NAME:MODE:ARM:SEED ...   (any logs, for testing)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

LOCUS = "predator_defense"
DEFENSE = re.compile(r"\[!(flee|rally|freeze)\]")
CLASSES = ("flee", "rally", "freeze", "none")
BINS = 10
MODES = ("conserve", "interpret")
ARMS = ("pred", "nopred")


def markers(genotype: dict | None) -> set[str]:
    """The defense markers a creature's alleles at the locus carry."""
    found: set[str] = set()
    for allele in (genotype or {}).get(LOCUS) or []:
        found.update(DEFENSE.findall(allele.get("text", "")))
    return found


def slope(x: np.ndarray, y: np.ndarray) -> float:
    ok = ~np.isnan(y)
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def analyse_run(path: Path) -> dict:
    log = json.loads(path.read_text(encoding="utf-8"))
    n_ticks = (log.get("metadata") or {}).get("n_ticks") or 30000
    edges = np.linspace(0, n_ticks, BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2 / 10000.0
    births = log.get("birth_log") or []
    ticks = np.array([b.get("tick", 0) for b in births], dtype=float)
    idx = np.clip(np.searchsorted(edges, ticks, side="right") - 1, 0, BINS - 1)
    out = {"births": len(births), "bins": []}
    for genome, key in (("real", "child_genotype"), ("shadow", "child_shadow_genotype")):
        has = np.array([bool(markers(b.get(key))) for b in births], dtype=float)
        n = np.bincount(idx, minlength=BINS)
        k = np.bincount(idx, weights=has, minlength=BINS)
        share = np.where(n > 0, k / np.maximum(n, 1), np.nan)
        out[f"{genome}_slope"] = slope(centers, share)
        out[f"{genome}_first"] = float(share[0])
        out[f"{genome}_last"] = float(share[-1])
        out["bins"] += [{"genome": genome, "bin": i, "births": int(n[i]), "share": float(share[i])}
                        for i in range(BINS)]
    out["diff"] = out["real_slope"] - out["shadow_slope"]
    deaths = log.get("death_log") or []
    victims = [markers(d.get("genotype")) for d in deaths if d.get("cause") == "predator"]
    others = [markers(d.get("genotype")) for d in deaths if d.get("cause") != "predator"]
    out["predator_deaths"] = len(victims)
    for c in CLASSES:
        def share_of(group):
            if not group:
                return float("nan")
            return sum((not m) if c == "none" else (c in m) for m in group) / len(group)
        out[f"victims_{c}"] = share_of(victims)
        out[f"others_{c}"] = share_of(others)
        out[f"excess_{c}"] = out[f"victims_{c}"] - out[f"others_{c}"]
    return out


def ols(y: np.ndarray, X: np.ndarray, names: list[str]) -> dict:
    """Least squares with t-based 95% intervals."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df = len(y) - X.shape[1]
    s2 = float(resid @ resid) / df
    cov = s2 * np.linalg.inv(X.T @ X)
    tcrit = stats.t.ppf(0.975, df)
    res = {"n": int(len(y)), "df": int(df), "coef": {}}
    for i, name in enumerate(names):
        se = float(np.sqrt(cov[i, i]))
        t = float(beta[i]) / se if se > 0 else float("nan")
        res["coef"][name] = {"estimate": float(beta[i]), "se": se,
                             "ci95": [float(beta[i] - tcrit * se), float(beta[i] + tcrit * se)],
                             "p": float(2 * stats.t.sf(abs(t), df))}
    res["_cov"], res["_beta"], res["_tcrit"] = cov, beta, tcrit
    return res


def contrast(fit: dict, vector: list[float]) -> dict:
    v = np.array(vector, dtype=float)
    est = float(v @ fit["_beta"])
    se = float(np.sqrt(v @ fit["_cov"] @ v))
    t = est / se if se > 0 else float("nan")
    return {"estimate": est, "se": se,
            "ci95": [est - fit["_tcrit"] * se, est + fit["_tcrit"] * se],
            "p": float(2 * stats.t.sf(abs(t), fit["df"]))}


def model(rows: list[dict], block: bool = False) -> dict:
    """real-minus-shadow slope ~ interpret + pred + interpret:pred (+ seed blocks)."""
    y = np.array([r["diff"] for r in rows])
    interp = np.array([r["mode"] == "interpret" for r in rows], dtype=float)
    pred = np.array([r["arm"] == "pred" for r in rows], dtype=float)
    cols = [np.ones(len(rows)), interp, pred, interp * pred]
    names = ["intercept (conserve, no predator)", "interpret", "predation", "interpret x predation"]
    if block:
        seeds = sorted({r["seed"] for r in rows})
        for s in seeds[1:]:
            cols.append(np.array([r["seed"] == s for r in rows], dtype=float))
            names.append(f"seed {s}")
    fit = ols(y, np.column_stack(cols), names)
    pad = [0.0] * (len(names) - 4)
    fit["predation within interpret"] = contrast(fit, [0, 0, 1, 1] + pad)
    fit["predation within conserve"] = contrast(fit, [0, 0, 1, 0] + pad)
    for k in ("_cov", "_beta", "_tcrit"):
        fit.pop(k)
    return fit


def welch_interaction(rows: list[dict]) -> dict:
    """The interaction as a difference of the four cell means, with each cell's own
    variance and Satterthwaite's degrees of freedom. A robustness check beside the
    named model: under conserve both cells are exactly 0 by construction, so a
    pooled variance overstates the degrees of freedom."""
    weights = {("interpret", "pred"): 1, ("interpret", "nopred"): -1,
               ("conserve", "pred"): -1, ("conserve", "nopred"): 1}
    est, var, df_den = 0.0, 0.0, 0.0
    for (mode, arm), w in weights.items():
        v = np.array([r["diff"] for r in rows if r["mode"] == mode and r["arm"] == arm], dtype=float)
        if len(v) < 2:
            return {"estimate": float("nan")}
        est += w * float(v.mean())
        term = float(v.var(ddof=1)) / len(v)
        var += term
        df_den += term ** 2 / (len(v) - 1)
    if var == 0:
        return {"estimate": est, "se": 0.0}
    df = var ** 2 / df_den
    se = float(np.sqrt(var))
    h = float(stats.t.ppf(0.975, df) * se)
    return {"estimate": est, "se": se, "df": float(df), "ci95": [est - h, est + h],
            "p": float(2 * stats.t.sf(abs(est / se), df))}


def cell_summary(rows: list[dict], key: str) -> dict:
    out = {}
    for mode in MODES:
        for arm in ARMS:
            v = np.array([r[key] for r in rows if r["mode"] == mode and r["arm"] == arm], dtype=float)
            v = v[~np.isnan(v)]
            if len(v) == 0:
                continue
            m = float(v.mean())
            if len(v) > 1 and np.ptp(v) > 1e-12:
                se = float(v.std(ddof=1) / np.sqrt(len(v)))
                h = float(stats.t.ppf(0.975, len(v) - 1) * se)
                p = float(stats.ttest_1samp(v, 0.0).pvalue)
            elif len(v) > 1:
                h, p = 0.0, float("nan")   # every run the same: no spread to test
            else:
                h, p = float("nan"), float("nan")
            out[f"{mode}, {arm}"] = {"n": int(len(v)), "mean": m, "ci95": [m - h, m + h], "p_vs_0": p}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "Work/behavioral-genetics-logs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/h3")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--run", nargs="+", default=None, metavar="NAME:MODE:ARM:SEED",
                    help="Analyse these logs instead of the H3 campaign's (for testing).")
    a = ap.parse_args()
    if a.run:
        specs = [tuple(s.split(":")) for s in a.run]
    else:
        specs = [(f"h3-{m}-{arm}-s{s}", m, arm, str(s)) for s in a.seeds for m in MODES for arm in ARMS]

    rows, bins = [], []
    for name, mode, arm, seed in specs:
        r = analyse_run(a.log_dir / f"{name}.json")
        for b in r.pop("bins"):
            bins.append({"run": name, **b})
        rows.append({"run": name, "mode": mode, "arm": arm, "seed": int(seed), **r})

    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "h3_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (a.out / "h3_bins.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bins[0]))
        w.writeheader()
        w.writerows(bins)

    seeds = sorted({r["seed"] for r in rows})
    summary = {
        "runs": len(rows),
        "seeds": seeds,
        "cells, real minus shadow slope": cell_summary(rows, "diff"),
        "cells, real slope": cell_summary(rows, "real_slope"),
        "cells, shadow slope": cell_summary(rows, "shadow_slope"),
        "model": model(rows),
        "model with seed blocks (sensitivity)": model(rows, block=True) if len(seeds) > 1 else None,
        "interaction with unequal variances (robustness)": welch_interaction(rows),
        "leave one seed out, interaction": {},
        "secondary, victims minus other deaths": {
            c: cell_summary([r for r in rows if r["arm"] == "pred"], f"excess_{c}") for c in CLASSES},
    }
    if len(seeds) > 2:
        for s in seeds:
            fit = model([r for r in rows if r["seed"] != s])
            summary["leave one seed out, interaction"][f"without seed {s}"] = fit["coef"]["interpret x predation"]
    (a.out / "h3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    i = summary["model"]["coef"]["interpret x predation"]
    print(f"{len(rows)} runs, seeds {seeds}. Outputs in {a.out}")
    print("real-minus-shadow slope of the share carrying a defense marker, per 10,000 ticks:")
    for cell, v in summary["cells, real minus shadow slope"].items():
        print(f"  {cell:22s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  n={v['n']}")
    print(f"H3, interpret x predation: {i['estimate']:+.3f} [{i['ci95'][0]:+.3f}, {i['ci95'][1]:+.3f}], "
          f"p = {i['p']:.3g}, df = {summary['model']['df']}")
    wi = summary["interaction with unequal variances (robustness)"]
    if "ci95" in wi:
        print(f"  unequal variances: {wi['estimate']:+.3f} [{wi['ci95'][0]:+.3f}, {wi['ci95'][1]:+.3f}], "
              f"p = {wi['p']:.3g}, df = {wi['df']:.1f}")
    for k, v in summary["leave one seed out, interaction"].items():
        print(f"  {k}: {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}], p = {v['p']:.3g}")


if __name__ == "__main__":
    main()
