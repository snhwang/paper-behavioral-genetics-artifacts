#!/usr/bin/env python3
"""H5: what the two mutation modes do to a gene.

Measures named 2026-10-14 (paper repo design/experiments.md, H5, commit
dae1776), after the production runs but before any was computed on their logs.
The unit is the run. Data: the H3 runs (conserve and interpret) and the H1/H2
runs (conserve). No new runs.

Per run:
- Spectrum: per genome, the share of mutations that changed any action marker,
  any condition, and that left the allele with no action marker; per marker,
  loss and gain counts.
- Misregulation (conserve): the share of marker placements whose meaning score
  is below 0.60, for action markers and for conditions.
- Bias: in the shadow genome mutation acts alone. Per marker, the share of
  loci carrying it among the shadow founders and among the shadow survivors,
  and the change.
- Selection on mutants: the share of mutant alleles still carried by a
  survivor at the end, by kind (lost an action marker, gained one, kept them),
  real and shadow.
- Variety: per locus, the distinct prose texts (markers stripped) and the mean
  pairwise cosine distance (bge-base) among the alleles survivors carry,
  against the founders at that locus, real and shadow.

Across runs: per mode, the mean with a 95% interval.

--seeds picks the seeds (default 1 to 6, the first set), and --h3-only leaves
out the H1/H2 runs, which the replication set of amendment 4 does not have.
Added 2026-11-28. No measure changed, and the defaults give the first set's
per-run tables value for value.

Usage: scripts/h5_analysis.py [--log-dir DIR] [--out DIR] [--seeds 1 2 3 4 5 6] [--h3-only]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

MARKER = re.compile(r"\[![a-z_]+(?:\([^)]*\))?\]")
MISREGULATED = 0.60


def runs(seeds=(1, 2, 3, 4, 5, 6), h12: bool = True) -> list[tuple[str, str]]:
    out = []
    for s in seeds:
        for arm in ("pred", "nopred"):
            out.append((f"h3-conserve-{arm}-s{s}", "conserve"))
            out.append((f"h3-interpret-{arm}-s{s}", "interpret"))
        if h12:
            for arm in ("std-hap", "fixed-hap", "std-dip"):
                out.append((f"h12-{arm}-s{s}", "conserve"))
    return out


def split(markers):
    s = set(markers)
    return {m for m in s if not m.startswith("[!on(")}, {m for m in s if m.startswith("[!on(")}


def prose(text: str) -> str:
    return " ".join(MARKER.sub("", text or "").split())


def mean_ci(v) -> dict:
    v = np.array([x for x in v if x is not None and not np.isnan(x)], float)
    if len(v) == 0:
        return {"n": 0}
    m = float(v.mean())
    if len(v) < 2 or np.ptp(v) == 0:
        return {"n": int(len(v)), "mean": m, "ci95": [m, m]}
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return {"n": int(len(v)), "mean": m, "ci95": [m - h, m + h]}


class Embeddings:
    """bge-base on the CPU, cached by text, unit vectors."""

    def __init__(self):
        from bear.retriever import Embedder
        self.model = Embedder(model_name="BAAI/bge-base-en-v1.5", device="cpu")
        self.cache: dict[str, np.ndarray] = {}

    def __call__(self, texts: list[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            vecs = np.asarray(self.model.embed(todo), float)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            self.cache.update(zip(todo, vecs))
        return np.array([self.cache[t] for t in texts])


def mean_pairwise_distance(vecs: np.ndarray) -> float:
    if len(vecs) < 2:
        return float("nan")
    sims = vecs @ vecs.T
    iu = np.triu_indices(len(vecs), 1)
    return float(1.0 - sims[iu].mean())


def analyse(log: dict, embed: Embeddings) -> dict:
    final = log.get("final") or {}
    survivors = final.get("survivors") or []
    records = (log.get("death_log") or []) + survivors
    founders = [r for r in records if r.get("generation", 0) == 0]
    out: dict = {}
    by_genome = defaultdict(list)
    for m in log.get("mutation_log") or []:
        by_genome[m.get("genome", "real")].append(m)
    for genome, key in (("real", "genotype"), ("shadow", "shadow_genotype")):
        muts = by_genome.get(genome, [])
        n = len(muts) or 1
        act_changed = cond_changed = no_action = 0
        lost, gained = Counter(), Counter()
        place = {"action": [], "condition": []}
        kinds = []
        for m in muts:
            a0, c0 = split(m.get("markers_before") or [])
            a1, c1 = split(m.get("markers_after") or [])
            act_changed += a0 != a1
            cond_changed += c0 != c1
            no_action += bool(a0) and not a1
            lost.update((a0 | c0) - (a1 | c1))
            gained.update((a1 | c1) - (a0 | c0))
            kinds.append((m.get("to"), "lost" if a0 - a1 else "gained" if a1 - a0 else "kept"))
            for p in m.get("placements") or []:
                if p.get("meaning") is None:
                    continue
                marker = p.get("marker") or ""
                place["condition" if marker.startswith("[!on(") else "action"].append(p["meaning"])
        out[f"{genome}_mutations"] = len(muts)
        out[f"{genome}_action_changed"] = act_changed / n
        out[f"{genome}_condition_changed"] = cond_changed / n
        out[f"{genome}_left_no_action"] = no_action / n
        out[f"{genome}_lost"] = dict(lost)
        out[f"{genome}_gained"] = dict(gained)
        for k, v in place.items():
            out[f"{genome}_misregulated_{k}"] = (sum(x < MISREGULATED for x in v) / len(v)) if v else None
            out[f"{genome}_placements_{k}"] = len(v)
        carried = {a.get("id") for r in survivors for alleles in (r.get(key) or {}).values() for a in alleles}
        for kind in ("lost", "gained", "kept"):
            ids = [i for i, k in kinds if k == kind]
            out[f"{genome}_persist_{kind}"] = (sum(i in carried for i in ids) / len(ids)) if ids else None
            out[f"{genome}_count_{kind}"] = len(ids)

        def marker_shares(recs):
            c, total = Counter(), 0
            for r in recs:
                for alleles in (r.get(key) or {}).values():
                    for a in alleles:
                        total += 1
                        c.update(set(MARKER.findall(a.get("text", ""))))
            return {k: v / total for k, v in c.items()} if total else {}
        start, end = marker_shares(founders), marker_shares(survivors)
        out[f"{genome}_marker_change"] = {k: end.get(k, 0.0) - start.get(k, 0.0) for k in set(start) | set(end)}

        variety = {}
        loci = sorted({locus for r in founders for locus in (r.get(key) or {})})
        for locus in loci:
            row = {}
            for label, recs in (("founders", founders), ("end", survivors)):
                texts = [prose(a.get("text", "")) for r in recs for a in (r.get(key) or {}).get(locus) or []]
                texts = [t for t in texts if t]
                row[f"{label}_distinct"] = len(set(texts))
                row[f"{label}_distance"] = mean_pairwise_distance(embed(texts)) if texts else float("nan")
            variety[locus] = row
        out[f"{genome}_variety"] = variety
        out[f"{genome}_distinct_ratio"] = float(np.nanmean(
            [v["end_distinct"] / v["founders_distinct"] for v in variety.values() if v["founders_distinct"]]))
        out[f"{genome}_distance_change"] = float(np.nanmean(
            [v["end_distance"] - v["founders_distance"] for v in variety.values()]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "Work/behavioral-genetics-logs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/h5")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--h3-only", action="store_true", help="leave out the H1/H2 runs")
    a = ap.parse_args()
    embed = Embeddings()
    rows = []
    for name, mode in runs(a.seeds, h12=not a.h3_only):
        log = json.loads((a.log_dir / f"{name}.json").read_text(encoding="utf-8"))
        rows.append({"run": name, "mode": mode, **analyse(log, embed)})
        print(f"  {name}: {rows[-1]['real_mutations']} real, {rows[-1]['shadow_mutations']} shadow mutations")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "h5_runs.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    flat = [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows]
    with (a.out / "h5_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)

    summary: dict = {}
    scalar = [k for k in flat[0] if k not in ("run", "mode")]
    for mode in ("conserve", "interpret"):
        sub = [r for r in rows if r["mode"] == mode]
        summary[mode] = {"runs": len(sub), **{k: mean_ci([r[k] for r in sub]) for k in scalar}}
        for genome in ("real", "shadow"):
            markers = sorted({m for r in sub for m in r[f"{genome}_marker_change"]})
            summary[mode][f"{genome}_marker_change"] = {
                m: mean_ci([r[f"{genome}_marker_change"].get(m, 0.0) for r in sub]) for m in markers}
            lost, gained = Counter(), Counter()
            for r in sub:
                lost.update(r[f"{genome}_lost"])
                gained.update(r[f"{genome}_gained"])
            summary[mode][f"{genome}_lost_total"] = dict(lost.most_common())
            summary[mode][f"{genome}_gained_total"] = dict(gained.most_common())
    (a.out / "h5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def f(d):
        if not d or "mean" not in d:
            return "n/a"
        return f"{d['mean']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"
    for mode in ("conserve", "interpret"):
        s = summary[mode]
        print(f"== {mode}, {s['runs']} runs")
        for g in ("real", "shadow"):
            print(f"  {g}: action changed {f(s[f'{g}_action_changed'])}, condition changed "
                  f"{f(s[f'{g}_condition_changed'])}, left with no action {f(s[f'{g}_left_no_action'])}")
            print(f"     misregulated placements: action {f(s[f'{g}_misregulated_action'])}, "
                  f"condition {f(s[f'{g}_misregulated_condition'])}")
            print(f"     mutants carried at the end: lost {f(s[f'{g}_persist_lost'])}, gained "
                  f"{f(s[f'{g}_persist_gained'])}, kept {f(s[f'{g}_persist_kept'])}")
            print(f"     variety: distinct texts end/founders {f(s[f'{g}_distinct_ratio'])}, "
                  f"pairwise distance change {f(s[f'{g}_distance_change'])}")
            top_l = list(s[f"{g}_lost_total"].items())[:4]
            top_g = list(s[f"{g}_gained_total"].items())[:4]
            print(f"     most lost {top_l}; most gained {top_g}")


if __name__ == "__main__":
    main()
