#!/usr/bin/env python3
"""H1 and H2: heritability, ploidy, and regulation.

The tests were named before the runs (paper repo design/experiments.md, "H1
and H2: production design", commit ba706a7). The unit is the run. Creatures
are linked by name and lifetime: a name is unique among the living, so the
k-th life under a name runs from its k-th start to its k-th end, and a child's
parent is the holder of that name alive at the child's birth tick.

Per run:
- H1 genotype: the share of a child's loci whose allele one of its parents
  carries, minus the same share for two breeders alive at its birth, drawn at
  random (the time-matched null), averaged over children.
- H1 behavior: for flee, rally and freeze, a creature's share of its
  danger-check decisions whose markers include it (creatures with at least 5).
  The slope of offspring on midparent, minus the mean slope over 20 draws of
  time-matched random parents.
- H1 common garden: the same for whether the marker is among those the
  creature acts on in the assay's predator-near situation.
- H2 epoch effect: per check, Cramer's V between epoch and the markers a
  decision acted on, averaged over checks weighted by decisions.
- H2 within a creature: among creatures that decided in one check in at least
  two epochs, the share whose usual markers differed between epochs.

Across runs: H1 in the standard haploid arm (mean with a 95% interval and a
one-sample t test, Holm across the three behaviors); H1b, standard haploid
against standard diploid (Welch); H2, standard haploid against fixed haploid
(Welch). H1b uses the per-run null-corrected slope, the H1 quantity.

Per-run values go to CSV beside the summary.

Added 2026-12-13 for the rerun on BEAR 0.6.2 (ALife
design/rerun-plan-2026-12-12.md): --arms picks the arms (the rerun has no fixed
haploid arm in the original genome, so H2 is left out when that arm is), and
--h1b raw makes H1b the difference in raw slopes, the plan's change 4. The
defaults are the paper's.

Usage: scripts/h12_analysis.py [--log-dir DIR] [--out DIR] [--seeds 1 2 3 4 5 6]
       [--arms std-hap std-dip] [--h1b null|raw]
       scripts/h12_analysis.py --run NAME:ARM:SEED ...   (any logs, for testing)
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ARMS = ("std-hap", "fixed-hap", "std-dip")
BEHAVIORS = ("flee", "rally", "freeze")
MIN_DANGER = 5
NULL_DRAWS = 20
MARK = re.compile(r"\[!(flee|rally|freeze)\]")


# --- lives -----------------------------------------------------------------------------


class Life:
    __slots__ = ("name", "start", "end", "record", "generation")

    def __init__(self, name, start, end, record):
        self.name, self.start, self.end, self.record = name, start, end, record
        self.generation = record.get("generation", 0)


def build_lives(log: dict) -> tuple[list[Life], dict[str, list[Life]]]:
    """Pair each name's starts with its ends in order. Founders start at 0."""
    final = log.get("final") or {}
    records = (log.get("death_log") or []) + (final.get("survivors") or [])
    ends = defaultdict(list)
    for r in records:
        ends[r["name"]].append((r.get("tick", 0), r))
    starts = defaultdict(list)
    for r in records:
        if r.get("generation", 0) == 0:
            starts[r["name"]].append(0)
    for b in log.get("birth_log") or []:
        starts[b["child_name"]].append(b.get("tick", 0))
    lives, by_name = [], defaultdict(list)
    for name in ends:
        s = sorted(starts.get(name, []))
        e = sorted(ends[name], key=lambda x: x[0])
        for start, (end, rec) in zip(s, e):
            life = Life(name, start, end, rec)
            lives.append(life)
            by_name[name].append(life)
    return lives, by_name


def alive(by_name: dict[str, list[Life]], name: str, tick: float) -> Life | None:
    for life in by_name.get(name, ()):
        if life.start <= tick <= life.end:
            return life
    return None


# --- phenotypes ------------------------------------------------------------------------


def danger_shares(log: dict, by_name) -> dict[int, dict[str, float]]:
    """Per life (by id), the share of danger decisions carrying each behavior."""
    counts: dict[int, Counter] = defaultdict(Counter)
    for a in log.get("action_log") or []:
        if a.get("decided_by") != "danger":
            continue
        life = alive(by_name, a.get("creature"), a.get("tick", 0))
        if life is None:
            continue
        marks = set(MARK.findall(" ".join(((a.get("checks") or {}).get("danger") or {}).get("markers") or [])))
        c = counts[id(life)]
        c["n"] += 1
        for b in BEHAVIORS:
            c[b] += b in marks
    return {k: {b: c[b] / c["n"] for b in BEHAVIORS}
            for k, c in counts.items() if c["n"] >= MIN_DANGER}


def assay_marks(life: Life) -> dict[str, float] | None:
    near = (life.record.get("assay") or {}).get("predator_near")
    if near is None:
        return None
    marks = set(MARK.findall(" ".join(near)))
    return {b: float(b in marks) for b in BEHAVIORS}


# --- H1 --------------------------------------------------------------------------------


def slope(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def h1_run(log: dict, seed: int) -> dict:
    lives, by_name = build_lives(log)
    rng = random.Random(f"h1-null-{seed}")
    shares = danger_shares(log, by_name)
    breeders = {id(l) for l in lives if (l.record.get("children") or l.record.get("offspring"))}
    starts = sorted(lives, key=lambda l: l.start)
    families = []   # (child, parent a, parent b, birth tick)
    for b in log.get("birth_log") or []:
        t = b.get("tick", 0)
        child = next((l for l in by_name.get(b["child_name"], ()) if l.start == t), None)
        pa, pb = alive(by_name, b.get("parent_a"), t), alive(by_name, b.get("parent_b"), t)
        if child and pa and pb:
            families.append((child, pa, pb, t))

    def pool_at(t):
        """Breeders alive at tick t."""
        return [l for l in starts if l.start <= t <= l.end and id(l) in breeders]

    pools = {t: pool_at(t) for t in {f[3] for f in families}}
    out = {"children": len(families)}

    # genotype
    def shared(child, pa, pb):
        g = child.record.get("genotype") or {}
        ga, gb = pa.record.get("genotype") or {}, pb.record.get("genotype") or {}
        loci = [k for k in g if g[k]]
        if not loci:
            return float("nan")
        hit = 0
        for k in loci:
            parent_ids = {a.get("id") for a in (ga.get(k) or []) + (gb.get(k) or [])}
            hit += any(a.get("id") in parent_ids for a in g[k])
        return hit / len(loci)

    real, null = [], []
    for child, pa, pb, t in families:
        pool = [l for l in pools[t] if l is not child]
        if len(pool) < 2:
            continue
        ra, rb = rng.sample(pool, 2)
        real.append(shared(child, pa, pb))
        null.append(shared(child, ra, rb))
    out["genotype_diff"] = float(np.nanmean(np.array(real) - np.array(null))) if real else float("nan")

    # behavior and common garden
    for kind, pheno in (("behavior", lambda l: shares.get(id(l))), ("assay", assay_marks)):
        trios = [(pheno(c), pheno(a), pheno(b), t) for c, a, b, t in families]
        for beh in BEHAVIORS:
            rows = [(c[beh], (a[beh] + b[beh]) / 2) for c, a, b, _ in trios if c and a and b]
            s_real = slope([m for _, m in rows], [o for o, _ in rows])
            null_slopes = []
            for _ in range(NULL_DRAWS):
                nrows = []
                for (c, a, b, t), (child, *_rest) in zip(trios, families):
                    if not c:
                        continue
                    pool = [l for l in pools[t] if l is not child and pheno(l)]
                    if len(pool) < 2:
                        continue
                    ra, rb = rng.sample(pool, 2)
                    pa_, pb_ = pheno(ra), pheno(rb)
                    nrows.append((c[beh], (pa_[beh] + pb_[beh]) / 2))
                null_slopes.append(slope([m for _, m in nrows], [o for o, _ in nrows]))
            out[f"{kind}_{beh}_n"] = len(rows)
            out[f"{kind}_{beh}_slope"] = s_real
            out[f"{kind}_{beh}_null"] = float(np.nanmean(null_slopes)) if null_slopes else float("nan")
            out[f"{kind}_{beh}_diff"] = s_real - out[f"{kind}_{beh}_null"]
    return out


# --- H2 --------------------------------------------------------------------------------


def cramers_v(table: np.ndarray) -> float:
    table = table[table.sum(1) > 0][:, table.sum(0) > 0]
    if min(table.shape) < 2:
        return 0.0
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def h2_run(log: dict) -> dict:
    lives, by_name = build_lives(log)
    per_check = defaultdict(Counter)                   # check -> (epoch, markers) counts
    per_life = defaultdict(lambda: defaultdict(Counter))   # (life, check) -> epoch -> markers
    for a in log.get("action_log") or []:
        check = a.get("decided_by")
        if not check:
            continue
        marks = tuple(sorted(((a.get("checks") or {}).get(check) or {}).get("markers") or []))
        epoch = a.get("epoch")
        per_check[check][(epoch, marks)] += 1
        life = alive(by_name, a.get("creature"), a.get("tick", 0))
        if life is not None:
            per_life[(id(life), check)][epoch][marks] += 1
    vs, weights = [], []
    for check, counts in per_check.items():
        epochs = sorted({e for e, _ in counts})
        marks = sorted({m for _, m in counts})
        table = np.array([[counts.get((e, m), 0) for m in marks] for e in epochs], float)
        vs.append(cramers_v(table))
        weights.append(table.sum())
    eligible = switched = 0
    for by_epoch in per_life.values():
        if len(by_epoch) < 2:
            continue
        eligible += 1
        usual = {e: c.most_common(1)[0][0] for e, c in by_epoch.items()}
        switched += len(set(usual.values())) > 1
    return {"epoch_v": float(np.average(vs, weights=weights)) if vs else float("nan"),
            "within_switch": switched / eligible if eligible else float("nan"),
            "within_eligible": eligible}


# --- across runs -----------------------------------------------------------------------


def mean_ci(v) -> dict:
    v = np.array([x for x in v if not np.isnan(x)], float)
    if len(v) < 2:
        return {"n": int(len(v)), "mean": float(v.mean()) if len(v) else float("nan")}
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    h = float(stats.t.ppf(0.975, len(v) - 1) * se)
    p = float(stats.ttest_1samp(v, 0.0).pvalue) if se > 0 else float("nan")
    return {"n": int(len(v)), "mean": m, "ci95": [m - h, m + h], "p_vs_0": p}


def welch(a, b) -> dict:
    a = np.array([x for x in a if not np.isnan(x)], float)
    b = np.array([x for x in b if not np.isnan(x)], float)
    if len(a) < 2 or len(b) < 2:
        return {"estimate": float("nan")}
    est = float(a.mean() - b.mean())
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = float(np.sqrt(va + vb))
    if se == 0:
        return {"estimate": est}
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = float(stats.t.ppf(0.975, df) * se)
    return {"estimate": est, "ci95": [est - h, est + h], "df": float(df),
            "p": float(2 * stats.t.sf(abs(est / se), df)), "n": [int(len(a)), int(len(b))]}


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted((p, k) for k, p in ps.items() if not np.isnan(p))
    out, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, p * (len(items) - i)))
        out[k] = running
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "Work/behavioral-genetics-logs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/h12")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--run", nargs="+", default=None, metavar="NAME:ARM:SEED",
                    help="Analyse these logs instead of the campaign's (for testing).")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--h1b", choices=("null", "raw"), default="null",
                    help="H1b on the null-corrected slopes (the paper's) or on the raw slopes (the rerun's)")
    a = ap.parse_args()
    arms = [arm for arm in ARMS if arm in a.arms]
    specs = ([tuple(s.split(":")) for s in a.run] if a.run else
             [(f"h12-{arm}-s{s}", arm, str(s)) for s in a.seeds for arm in arms])

    rows = []
    for name, arm, seed in specs:
        log = json.loads((a.log_dir / f"{name}.json").read_text(encoding="utf-8"))
        row = {"run": name, "arm": arm, "seed": int(seed), **h1_run(log, int(seed))}
        if arm in ("std-hap", "fixed-hap"):
            row.update(h2_run(log))
        rows.append(row)
        print(f"  {name}: {row['children']} children linked")

    a.out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("run", "arm", "seed"), k))
    with (a.out / "h12_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    arm_vals = lambda arm, key: [r.get(key, float("nan")) for r in rows if r["arm"] == arm]
    # The paper's defaults write the summary as before, key for key.
    options = {} if (arms == list(ARMS) and a.h1b == "null") else {"arms": arms, "h1b": a.h1b}
    s = {"runs": len(rows), **options,
         "H1 genotype (std-hap)": mean_ci(arm_vals("std-hap", "genotype_diff")),
         "H1 behavior (std-hap)": {}, "H1 common garden (std-hap)": {}, "H1b (std-hap minus std-dip)": {}}
    if "fixed-hap" in arms:
        s.update({
         "H2 epoch effect (std-hap minus fixed-hap)": welch(arm_vals("std-hap", "epoch_v"),
                                                            arm_vals("fixed-hap", "epoch_v")),
         "H2 within a creature (std-hap minus fixed-hap)": welch(arm_vals("std-hap", "within_switch"),
                                                                 arm_vals("fixed-hap", "within_switch")),
         "H2 cells": {arm: {"epoch_v": mean_ci(arm_vals(arm, "epoch_v")),
                            "within_switch": mean_ci(arm_vals(arm, "within_switch"))}
                      for arm in ("std-hap", "fixed-hap")}})
    h1b_col = "diff" if a.h1b == "null" else "slope"
    for kind, label in (("behavior", "H1 behavior (std-hap)"), ("assay", "H1 common garden (std-hap)")):
        for b in BEHAVIORS:
            s[label][b] = mean_ci(arm_vals("std-hap", f"{kind}_{b}_diff"))
            s["H1b (std-hap minus std-dip)"][f"{kind} {b}"] = welch(arm_vals("std-hap", f"{kind}_{b}_{h1b_col}"),
                                                                    arm_vals("std-dip", f"{kind}_{b}_{h1b_col}"))
        adj = holm({b: s[label][b].get("p_vs_0", float("nan")) for b in BEHAVIORS})
        for b in BEHAVIORS:
            s[label][b]["p_holm_within_behaviors"] = adj.get(b, float("nan"))
    (a.out / "h12_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")

    def fmt(d):
        if "ci95" not in d:
            return f"{d.get('mean', d.get('estimate', float('nan'))):+.3f} (too few runs)"
        est = d.get("mean", d.get("estimate"))
        p = d.get("p_vs_0", d.get("p"))
        return f"{est:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] p={p:.3g}"
    print(f"{len(rows)} runs. Outputs in {a.out}")
    print("H1 genotype, parents minus random breeders:", fmt(s["H1 genotype (std-hap)"]))
    for label in ("H1 behavior (std-hap)", "H1 common garden (std-hap)"):
        for b in BEHAVIORS:
            print(f"{label} {b}: {fmt(s[label][b])}")
    for k, v in s["H1b (std-hap minus std-dip)"].items():
        print(f"H1b ({a.h1b} slopes) {k}: {fmt(v)}")
    if "fixed-hap" in arms:
        print("H2 epoch effect:", fmt(s["H2 epoch effect (std-hap minus fixed-hap)"]))
        print("H2 within a creature:", fmt(s["H2 within a creature (std-hap minus fixed-hap)"]))


if __name__ == "__main__":
    main()
