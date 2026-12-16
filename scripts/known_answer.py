#!/usr/bin/env python3
"""Known-answer tests: Hardy-Weinberg, neutral drift, the breeder's equation and
the Price equation, on the logs already made.

Named 2026-10-18 before any was computed (paper repo design/experiments.md,
"Known-answer tests", commit f0f664f). The unit is the run.

- Hardy-Weinberg (h12 std-dip): per birth cohort (ten time bins) and locus,
  F = 1 - Ho/He, with He = (n/(n-1))(1 - sum p^2) from the cohort's own allele
  frequencies, alleles identified by id and by marker set. Real and shadow.
  Founders carried one allele per locus in diploid runs until bear-dev
  73bb685, so generation 1 was the check. From 73bb685 on, founders carry two
  alleles drawn independently, and are checked too.
- Neutral drift (every conserve run, shadow genome, marker sets): Nei and
  Tajima's Fc between the founders and each generation cohort, less the
  sampling terms 1/m0 + 1/mt (m gene copies), fitted to 1 - (1 - 1/M)^t, where
  M = c Ne gene copies (c = 1 haploid, 2 diploid). Also uncorrected, since
  cohorts are complete censuses rather than samples.
- Breeder's equation (real genome, assay phenotype, h12 std-hap and the H3
  conserve runs): per generation cohort, S = offspring-weighted mean minus plain
  mean, R = offspring's mean minus the cohort's mean; realized heritability is
  the slope of R on S. Against the parent-offspring slope of the same run.
- Price equation (the four H3 cells): per cohort, for carrying flee, rally,
  freeze and on(danger) at the predator-defense locus, the change from parents
  to offspring = selection Cov(w, z)/mean w + transmission E(w (z' - z))/mean w.
  Real and shadow.

Usage: scripts/known_answer.py [--log-dir DIR] [--out DIR]
       [--h3-seeds 1 ... 30] [--h12-seeds 1 ... 18] [--h12-arms std-hap std-dip]

The seed and arm options were added 2026-12-13 for the rerun on BEAR 0.6.2
(ALife design/rerun-plan-2026-12-12.md), which has the H3 cells at seeds 1 to
30 and the standard haploid and diploid arms at seeds 1 to 18, and no fixed
haploid arm. The defaults are the paper's first set (seeds 1 to 6, every arm).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from h12_analysis import alive, build_lives, h1_run

MARKER = re.compile(r"\[![a-z_]+(?:\([^)]*\))?\]")
PRICE_TRAITS = ("[!flee]", "[!rally]", "[!freeze]", "[!on(danger)]")
ASSAY = ("flee", "rally", "freeze")
BINS = 10


def mean_ci(v) -> dict:
    v = np.array([x for x in v if x is not None and not np.isnan(x)], float)
    if len(v) == 0:
        return {"n": 0}
    m = float(v.mean())
    if len(v) < 2 or np.ptp(v) == 0:
        return {"n": int(len(v)), "mean": m}
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return {"n": int(len(v)), "mean": m, "ci95": [m - h, m + h],
            "p_vs_0": float(stats.ttest_1samp(v, 0.0).pvalue)}


def marker_set(text: str) -> str:
    return " ".join(sorted(set(MARKER.findall(text or "")))) or "none"


def link(log, by_name):
    """(child life or None, parent a life, parent b life, birth record) per birth."""
    out = []
    for b in log.get("birth_log") or []:
        t = b.get("tick", 0)
        child = next((l for l in by_name.get(b["child_name"], ()) if l.start == t), None)
        pa, pb = alive(by_name, b.get("parent_a"), t), alive(by_name, b.get("parent_b"), t)
        if pa and pb:
            out.append((child, pa, pb, b))
    return out


# --- Hardy-Weinberg ------------------------------------------------------------------


def het_stats(genotypes: list[tuple[str, str]]) -> tuple[float, float, int] | None:
    n_ind = len(genotypes)
    if n_ind < 10:
        return None
    copies = [a for g in genotypes for a in g]
    n = len(copies)
    p = np.array(list(Counter(copies).values()), float) / n
    he = (n / (n - 1)) * (1.0 - float((p ** 2).sum()))
    if he <= 0:
        return None
    ho = float(np.mean([g[0] != g[1] for g in genotypes]))
    return ho, he, n_ind


def hardy_weinberg(log, lives) -> dict:
    out = {}
    births = log.get("birth_log") or []
    n_ticks = (log.get("metadata") or {}).get("n_ticks") or 30000
    edges = np.linspace(0, n_ticks, BINS + 1)
    founders = [l for l in lives if l.generation == 0]
    for genome, bkey, rkey in (("real", "child_genotype", "genotype"),
                               ("shadow", "child_shadow_genotype", "shadow_genotype")):
        for ident in ("id", "markers"):
            key = (lambda a: a.get("id")) if ident == "id" else (lambda a: marker_set(a.get("text", "")))

            def cohort_f(genos_by_locus):
                fs, ws = [], []
                for genos in genos_by_locus.values():
                    r = het_stats(genos)
                    if r:
                        ho, he, n = r
                        fs.append(1 - ho / he)
                        ws.append(n)
                return (float(np.average(fs, weights=ws)) if fs else float("nan"))

            per_bin = []
            for i in range(BINS):
                cohort = [b for b in births if edges[i] <= b.get("tick", 0) < edges[i + 1]
                          or (i == BINS - 1 and b.get("tick", 0) == edges[-1])]
                gl = defaultdict(list)
                for b in cohort:
                    for locus, alleles in (b.get(bkey) or {}).items():
                        if len(alleles) == 2:
                            gl[locus].append((key(alleles[0]), key(alleles[1])))
                per_bin.append(cohort_f(gl))
            # The check. Founders carry one allele per locus, even in diploid runs,
            # so the planned founder check is impossible. Their children carry one
            # founder allele from each parent, and founder alleles were drawn per
            # locus independently, so generation 1 should sit at Hardy-Weinberg.
            gl = defaultdict(list)
            for b in births:
                if b.get("generation") != 1:
                    continue
                for locus, alleles in (b.get(bkey) or {}).items():
                    if len(alleles) == 2:
                        gl[locus].append((key(alleles[0]), key(alleles[1])))
            out[f"{genome}_{ident}_F_born"] = float(np.nanmean(per_bin))
            out[f"{genome}_{ident}_F_generation1"] = cohort_f(gl)
            # The planned check, possible once founders carry two alleles
            # (bear-dev 73bb685): founders drawn per allele independently.
            fl = defaultdict(list)
            for l in founders:
                for locus, alleles in (l.record.get(rkey) or {}).items():
                    if len(alleles) == 2:
                        fl[locus].append((key(alleles[0]), key(alleles[1])))
            out[f"{genome}_{ident}_F_founders"] = cohort_f(fl) if fl else float("nan")
    out["founder_alleles_per_locus"] = sorted({len(v) for l in founders
                                               for v in (l.record.get("genotype") or {}).values()})
    return out


# --- neutral drift -------------------------------------------------------------------


def nei_tajima(x: dict, y: dict) -> float:
    classes = set(x) | set(y)
    vals = []
    for c in classes:
        a, b = x.get(c, 0.0), y.get(c, 0.0)
        den = (a + b) / 2 - a * b
        if den > 0:
            vals.append((a - b) ** 2 / den)
    return float(np.mean(vals)) if vals else float("nan")


def drift(lives, ploidy_copies: int) -> dict:
    by_gen = defaultdict(list)
    for l in lives:
        by_gen[l.generation].append(l)
    loci = sorted({k for l in by_gen.get(0, []) for k in (l.record.get("shadow_genotype") or {})})

    def freqs(group, locus):
        copies = [marker_set(a.get("text", "")) for l in group
                  for a in (l.record.get("shadow_genotype") or {}).get(locus) or []]
        c = Counter(copies)
        n = len(copies)
        return ({k: v / n for k, v in c.items()}, n) if n else ({}, 0)

    base = {locus: freqs(by_gen[0], locus) for locus in loci}
    ts, fc_corr, fc_raw = [], [], []
    for t in sorted(g for g in by_gen if g > 0):
        if len(by_gen[t]) < 20:
            continue
        vals_c, vals_r = [], []
        for locus in loci:
            p0, m0 = base[locus]
            pt, mt = freqs(by_gen[t], locus)
            if not m0 or not mt:
                continue
            f = nei_tajima(p0, pt)
            if np.isnan(f):
                continue
            vals_r.append(f)
            vals_c.append(f - 1.0 / m0 - 1.0 / mt)
        if vals_r:
            ts.append(t)
            fc_raw.append(float(np.mean(vals_r)))
            fc_corr.append(float(np.mean(vals_c)))

    def fit(fs):
        t = np.array(ts, float)
        f = np.clip(np.array(fs, float), -1, 0.999)
        if len(t) < 3:
            return float("nan")
        loss = lambda logm: float(((f - (1 - (1 - 1 / np.exp(logm)) ** t)) ** 2).sum())
        r = optimize.minimize_scalar(loss, bounds=(np.log(1.01), np.log(1e5)), method="bounded")
        return float(np.exp(r.x) / ploidy_copies)

    return {"drift_generations": len(ts), "Ne_corrected": fit(fc_corr), "Ne_uncorrected": fit(fc_raw),
            "census": None}


# --- breeder's and Price ------------------------------------------------------------------


def families(linked):
    """Per parent life: its children's birth records and child lives."""
    kids = defaultdict(list)
    for child, pa, pb, b in linked:
        kids[id(pa)].append((child, b))
        kids[id(pb)].append((child, b))
    return kids


def assay_value(life, beh) -> float | None:
    near = (life.record.get("assay") or {}).get("predator_near")
    if near is None:
        return None
    return float(f"[!{beh}]" in near)


def breeders(lives, kids) -> dict:
    out = {}
    by_gen = defaultdict(list)
    for l in lives:
        by_gen[l.generation].append(l)
    for beh in ASSAY:
        S, R = [], []
        for g, group in by_gen.items():
            z = [(l, assay_value(l, beh)) for l in group]
            z = [(l, v) for l, v in z if v is not None]
            if len(z) < 10:
                continue
            w = np.array([len(kids.get(id(l), ())) for l, _ in z], float)
            zz = np.array([v for _, v in z], float)
            child_vals = []
            for l, _ in z:
                for child, _b in kids.get(id(l), ()):
                    if child is not None:
                        v = assay_value(child, beh)
                        if v is not None:
                            child_vals.append(v)
            if w.sum() < 10 or len(child_vals) < 10:
                continue
            S.append(float((w * zz).sum() / w.sum() - zz.mean()))
            R.append(float(np.mean(child_vals) - zz.mean()))
        out[f"{beh}_cohorts"] = len(S)
        out[f"{beh}_realized_h2"] = (float(np.polyfit(S, R, 1)[0])
                                     if len(S) >= 3 and np.ptp(S) > 0 else float("nan"))
        out[f"{beh}_mean_S"] = float(np.mean(S)) if S else float("nan")
        out[f"{beh}_mean_R"] = float(np.mean(R)) if R else float("nan")
    return out


def price(lives, kids) -> dict:
    out = {}
    by_gen = defaultdict(list)
    for l in lives:
        by_gen[l.generation].append(l)
    for genome, rkey, bkey in (("real", "genotype", "child_genotype"),
                               ("shadow", "shadow_genotype", "child_shadow_genotype")):
        for trait in PRICE_TRAITS:
            carries = lambda geno: float(any(trait in a.get("text", "")
                                             for a in (geno or {}).get("predator_defense") or []))
            sel, trans, wts = [], [], []
            for g, group in by_gen.items():
                w, z, zp = [], [], []
                for l in group:
                    k = kids.get(id(l), ())
                    w.append(len(k))
                    z.append(carries(l.record.get(rkey)))
                    zp.append(np.mean([carries(b.get(bkey)) for _c, b in k]) if k else 0.0)
                w, z, zp = np.array(w, float), np.array(z, float), np.array(zp, float)
                if len(group) < 10 or w.sum() < 10:
                    continue
                wbar = w.mean()
                s = float(np.mean(w * z) / wbar - z.mean())             # Cov(w, z) / mean w
                tr = float(np.mean(w * (zp - z)) / wbar)                 # E(w (z' - z)) / mean w
                sel.append(s)
                trans.append(tr)
                wts.append(w.sum())
            name = trait.strip("[!]").replace("(", "_").replace(")", "")
            out[f"{genome}_{name}_selection"] = float(np.average(sel, weights=wts)) if sel else float("nan")
            out[f"{genome}_{name}_transmission"] = float(np.average(trans, weights=wts)) if trans else float("nan")
    return out


# --- main -------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "Work/behavioral-genetics-logs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/known_answer")
    ap.add_argument("--h3-seeds", type=int, nargs="+", default=list(range(1, 7)))
    ap.add_argument("--h12-seeds", type=int, nargs="+", default=list(range(1, 7)))
    ap.add_argument("--h12-arms", nargs="+", choices=("std-hap", "fixed-hap", "std-dip"),
                    default=["std-hap", "fixed-hap", "std-dip"])
    a = ap.parse_args()
    runs = []
    for s in sorted(set(a.h3_seeds) | set(a.h12_seeds)):
        if s in a.h3_seeds:
            for mode in ("conserve", "interpret"):
                for arm in ("pred", "nopred"):
                    runs.append((f"h3-{mode}-{arm}-s{s}", f"h3-{mode}-{arm}", s))
        if s in a.h12_seeds:
            for arm in ("std-hap", "fixed-hap", "std-dip"):
                if arm in a.h12_arms:
                    runs.append((f"h12-{arm}-s{s}", f"h12-{arm}", s))
    rows = []
    for name, cell, seed in runs:
        log = json.loads((a.log_dir / f"{name}.json").read_text(encoding="utf-8"))
        lives, by_name = build_lives(log)
        linked = link(log, by_name)
        kids = families(linked)
        diploid = cell == "h12-std-dip"
        conserve = "interpret" not in cell
        row = {"run": name, "cell": cell, "seed": seed}
        pops = [sn.get("population") for sn in log.get("snapshots") or [] if sn.get("population")]
        row["census_mean"] = float(np.mean(pops)) if pops else float("nan")
        if diploid:
            row.update(hardy_weinberg(log, lives))
        if conserve:
            d = drift(lives, 2 if diploid else 1)
            d["census"] = row["census_mean"]
            row.update(d)
        if cell in ("h12-std-hap", "h3-conserve-pred", "h3-conserve-nopred"):
            row.update({f"breeders_{k}": v for k, v in breeders(lives, kids).items()})
            h1 = h1_run(log, seed)
            for beh in ASSAY:
                row[f"breeders_{beh}_parent_offspring"] = h1[f"assay_{beh}_slope"]
        if cell.startswith("h3-"):
            row.update({f"price_{k}": v for k, v in price(lives, kids).items()})
        rows.append(row)
        print(f"  {name}: done")

    a.out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("run", "cell", "seed"), k))
    with (a.out / "known_answer_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def cells_of(prefixes):
        return [r for r in rows if any(r["cell"] == p for p in prefixes)]

    summary = {"hardy_weinberg (h12-std-dip)": {}, "drift (conserve, shadow)": {}, "breeders": {}, "price": {}}
    dip = cells_of(["h12-std-dip"])
    summary["hardy_weinberg (h12-std-dip)"]["founder_alleles_per_locus"] = sorted(
        {n for r in dip for n in r["founder_alleles_per_locus"]})
    for k in sorted(k for k in dip[0] if "_F_" in k):
        summary["hardy_weinberg (h12-std-dip)"][k] = mean_ci([r[k] for r in dip])
    for label, cells in (("haploid", ["h3-conserve-pred", "h3-conserve-nopred", "h12-std-hap", "h12-fixed-hap"]),
                         ("diploid", ["h12-std-dip"])):
        sub = cells_of(cells)
        summary["drift (conserve, shadow)"][label] = {
            "Ne_corrected": mean_ci([r["Ne_corrected"] for r in sub]),
            "Ne_uncorrected": mean_ci([r["Ne_uncorrected"] for r in sub]),
            "census": mean_ci([r["census_mean"] for r in sub]),
            "Ne_over_census_corrected": mean_ci([r["Ne_corrected"] / r["census_mean"] for r in sub])}
    for cell in ("h12-std-hap", "h3-conserve-pred", "h3-conserve-nopred"):
        sub = cells_of([cell])
        summary["breeders"][cell] = {
            beh: {"realized_h2": mean_ci([r[f"breeders_{beh}_realized_h2"] for r in sub]),
                  "parent_offspring": mean_ci([r[f"breeders_{beh}_parent_offspring"] for r in sub]),
                  "realized_minus_parent_offspring": mean_ci(
                      [r[f"breeders_{beh}_realized_h2"] - r[f"breeders_{beh}_parent_offspring"] for r in sub]),
                  "mean_S": mean_ci([r[f"breeders_{beh}_mean_S"] for r in sub])}
            for beh in ASSAY}
    for cell in ("h3-conserve-pred", "h3-conserve-nopred", "h3-interpret-pred", "h3-interpret-nopred"):
        sub = cells_of([cell])
        summary["price"][cell] = {k[len("price_"):]: mean_ci([r[k] for r in sub])
                                  for k in sorted(sub[0]) if k.startswith("price_")}
    (a.out / "known_answer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def f(d):
        if "ci95" not in d:
            return f"{d.get('mean', float('nan')):+.3f}"
        return f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
    print("== Hardy-Weinberg, F = 1 - Ho/He (diploid runs)")
    for k, v in summary["hardy_weinberg (h12-std-dip)"].items():
        print(f"   {k:28s} {v if isinstance(v, list) else f(v)}")
    print("== Neutral drift, effective population size from the conserve shadow")
    for label, v in summary["drift (conserve, shadow)"].items():
        print(f"   {label}: Ne corrected {f(v['Ne_corrected'])}, uncorrected {f(v['Ne_uncorrected'])}, "
              f"census {f(v['census'])}, Ne/census {f(v['Ne_over_census_corrected'])}")
    print("== Breeder's equation, realized heritability (slope of R on S) against parent-offspring")
    for cell, behs in summary["breeders"].items():
        for beh, v in behs.items():
            print(f"   {cell:20s} {beh:6s} realized {f(v['realized_h2'])}  parent-offspring "
                  f"{f(v['parent_offspring'])}  mean S {f(v['mean_S'])}")
    print("== Price equation, selection and transmission per generation")
    for cell, terms in summary["price"].items():
        for trait in ("flee", "rally", "freeze", "on_danger"):
            line = []
            for g in ("real", "shadow"):
                line.append(f"{g} sel {f(terms[f'{g}_{trait}_selection'])} trans {f(terms[f'{g}_{trait}_transmission'])}")
            print(f"   {cell:20s} {trait:9s} " + " | ".join(line))


if __name__ == "__main__":
    main()
