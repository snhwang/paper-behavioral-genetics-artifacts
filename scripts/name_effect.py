#!/usr/bin/env python3
"""How much do the names embedded with a creature's genes change what it does?
(amendment 3)

Written 2026-11-23. The plan is paper-behavioral-genetics-ALife/design/
final-runs-plan.md (d641daad) with amendments 1 to 3. Amendment 3 says why
this exists and how each number is read.

What the simulator does (bear-dev 73bb685). The retriever embeds a gene
together with its tags. A founder's genes are tagged with the founder's name
(gene_engine.build_corpus). A bred creature's genes keep the tags they had in
the parent and gain the child's name (bear.evolution.breed), and a mutated
gene keeps its tags (_mutate_corpus). So each gene copy carries the names of
every creature it has passed through, founder first. A bred creature's index
also holds one persona entry whose text is its name. No query selects by name
and each creature has its own index, so the names have no job in retrieval.
They are still part of the text that retrieval compares with the situation.

What this measures. For every creature a final run logged (death record or
survivor record), it rebuilds an index from the creature's expressed genes
with no name in any tag and no persona entry, and runs the simulator's own
common-garden assay under the run's logged settings. It compares that with the
assay the run logged, which was made with all the names in place. The
difference is what the names changed. It changes no bear-dev code and calls no
language model.

The check. A founder's real index is known exactly: its genes tagged with its
own name. So for founders the script also rebuilds the index with the name and
must reproduce the logged assay in all seven situations.

Measures, per run.
- N1. The share of assay decisions that differ without names: in the two
  predator situations, in all seven, and in each one, for founders and for
  bred creatures.
- N1b. The share of creatures whose H1 assay phenotype differs (flee, rally or
  freeze among the markers acted on when the predator is near).
- N1 by generation. The same shares in five generation bins. A gene copy gains
  one name each time it is inherited, so the generation stands for the number
  of names a creature's genes carry.
- N2, for the std-hap and std-dip arms. H1's common-garden slope
  (h12_analysis.h1_run, null-corrected) recomputed with every creature's assay
  taken without names, against the original.
- A bound on length. The embedding model reads at most a fixed number of
  tokens, and the names come before the sentence. The script counts the tokens
  of the longest header, the run's longest name once for every generation plus
  one, and the run's longest gene sentence. If that is under the model's limit,
  no gene sentence was cut off in that run.

Revision 1 (2026-11-23), after job 582. That job reproduced 1,236 of 1,260
founders, so by amendment 3 nothing in it is read. Two things in the rebuild
were not what the runs did (jobs 588, 591 and 593, founders only).
- Physiology. The final runs fixed physiology, and the simulator then gives
  every creature a plain skill set, so no skill tag enters the description of
  its situation. The first version read skills from the gait gene. The rebuild
  now sets physiology to what the run logged, through the simulator's own
  configure_physiology and apply_physiology.
- Health. The assay does not reset health, and a creature below half health
  has two more tags in the description of its situation. A creature that died
  of damage was logged at health 0 or less, so it is rebuilt at health 0. For
  a death of old age and for a survivor the health at logging is not known.
  Those are rebuilt at full health and at health 0. A founder passes the check
  if either gives the logged assay. A decision counts as changed by the names
  only if it differs from the logged one at both, and the decisions that
  differ at one health only are counted apart (health_dependent).

Usage (on dgx1):
  BEAR_TREE=~/Work/bear-dev-alife HF_HUB_OFFLINE=1 $PY scripts/name_effect.py \\
      --log-dir $LOG_DIR --out results-final/name_effect_r1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h12_analysis import BEHAVIORS, MARK, h1_run  # noqa: E402
import release_settings  # noqa: E402

PREDATOR = ("predator_near", "predator_far")
H1_ARMS = ("std-hap", "std-dip")
CELLS = ("h3-conserve-pred", "h3-conserve-nopred", "h3-interpret-pred", "h3-interpret-nopred",
         "h12-std-hap", "h12-fixed-hap", "h12-std-dip")
GROUPS = ("founder", "bred")
# Deaths the simulator causes by taking health to 0 (sim.py: a creature dies when
# its health or its vitality runs out, and only old age takes vitality).
DAMAGE_CAUSES = ("fight", "predator", "starvation", "weather")
GEN_BINS = (("g0", 0, 0), ("g1_5", 1, 5), ("g6_10", 6, 10), ("g11_20", 11, 20), ("g21plus", 21, 10**9))


def gen_bin(generation: int) -> str:
    return next(label for label, lo, hi in GEN_BINS if lo <= generation <= hi)


def load_sim(bear_tree: Path):
    """The pinned simulator modules."""
    os.chdir(bear_tree)
    sys.path.insert(0, str(bear_tree))
    from bear import Config, Corpus, EmbeddingBackend, Retriever
    from bear.retriever import Embedder
    from examples.evolutionary_ecosystem.server import brain, gene_engine as ge, sim
    # Public BEAR 0.6.1 needs three options to behave as the tag did (release_settings.py).
    print(f"bear tree: {release_settings.apply(ge, brain)}", flush=True)
    return Config, Corpus, EmbeddingBackend, Retriever, Embedder, brain, ge, sim


class Assay:
    """The common-garden assay of a creature rebuilt from its expressed genes,
    the way the simulator builds a retriever (app._make_retriever)."""

    def __init__(self, mods, embedding_model: str):
        Config, self.Corpus, EmbeddingBackend, self.Retriever, Embedder, self.brain, self.ge, self.sim = mods
        self.config = Config(embedding_backend=EmbeddingBackend.NUMPY,
                             embedding_model=embedding_model, mandatory_tags=[],
                             **release_settings.retrieval_kwargs(self.ge))
        self.embedder = Embedder(embedding_model)
        self.situations = tuple(self.brain.ASSAY_SITUATIONS)
        self._skills: dict[str, object] = {}

    def configure(self, meta: dict) -> None:
        """Set the switches the assay reads to what the run logged."""
        td = meta.get("template_defaults")
        ex = meta.get("expression")
        if td not in ("on", "off") or ex not in self.brain.EXPRESSION_MODES:
            raise SystemExit(f"the log does not record template_defaults and expression: {td!r}, {ex!r}")
        self.brain.configure_template_defaults(td == "on")
        self.brain.EXPRESSION_MODE = ex
        kind, values = meta.get("physiology"), meta.get("physiology_values")
        if kind == "fixed" and values:
            self.sim.configure_physiology(self.ge.Physiology(
                strengths=dict(values["strengths"]), stats=self.ge.EntityStats(**values["stats"]),
                speed_base=float(values["speed_base"])))
        elif kind == "genetic":
            self.sim.configure_physiology(None)
        else:
            raise SystemExit(f"the log does not record its physiology: {kind!r}")
        self.full_health = float(self.sim.Creature(id="x", name="x", x=0.0, y=0.0).hp)

    def healths(self, record: dict, survivor: bool) -> tuple[float, ...]:
        """The health a creature may have had when its assay was logged."""
        if not survivor and record.get("cause") in DAMAGE_CAUSES:
            return (0.0,)
        return (self.full_health, 0.0)

    def skills(self, genes: dict):
        key = genes.get("movement_style", "")
        if key not in self._skills:
            self._skills[key] = self.ge.extract_skills(genes, self.embedder)
        return self._skills[key]

    def __call__(self, name: str, genes: dict, with_name: bool, hp: float) -> dict[str, list[str]]:
        """The markers the creature acts on in each situation, at health ``hp``.
        ``with_name`` builds the index a founder has, each gene tagged with
        ``name``. Without it, no tag holds a name."""
        corpus = self.ge.build_corpus(name, genes)
        if not with_name:
            bare = self.Corpus()
            for inst in corpus:
                tags = [t for t in inst.tags if t != name]
                assert len(tags) == len(inst.tags) - 1, "expected the name once among a gene's tags"
                bare.add(inst.model_copy(update={"tags": tags}))
            corpus = bare
        retriever = self.Retriever(corpus, config=self.config)
        retriever._embedder = self.embedder
        retriever.build_index()
        self.last = (retriever, corpus)
        creature = self.sim.Creature(id=name, name=name, x=0.0, y=0.0, genes=genes,
                                     skills=self.skills(genes), corpus=corpus, retriever=retriever)
        self.sim.apply_physiology(creature)     # as app._make_creature does
        creature.hp = hp
        return {s: self.brain.behavioral_markers(inst)
                for s, inst in self.brain.assay_decisions(creature).items()}


def token_bound(assay: Assay, recs: list[dict]) -> dict:
    """An upper bound on the tokens of any gene's embedded text in this run: the
    longest header without names, the longest name once per generation plus
    one, and the longest gene sentence. Needs the model's tokenizer. Returns
    what it could not get as None."""
    try:
        model = assay.embedder._model
        tok, limit = model.tokenizer, int(model.max_seq_length)
        count = lambda text: len(tok.tokenize(text))
        retriever, corpus = assay.last
        header = max(count(retriever._instruction_text(i)[:-len(i.content)]) for i in corpus)
        name = max(count(r["name"] + ",") for r in recs)
        sentence = max(count(t) for r in recs for t in (r.get("genes") or {}).values() if t)
        depth = max((r.get("generation") or 0) for r in recs) + 1
        bound = header + depth * name + sentence + 2
        return {"token_limit": limit, "token_bound": bound, "tokens_header": header,
                "tokens_longest_name": name, "tokens_longest_sentence": sentence, "names_at_most": depth}
    except Exception as e:  # the tokenizer is the model's own, and reaching it is not part of BEAR's interface
        return {"token_limit": None, "token_bound": None, "token_bound_error": repr(e)}


def records_of(log: dict) -> list[dict]:
    """Every creature the run logged, in the order build_lives reads them."""
    return (log.get("death_log") or []) + ((log.get("final") or {}).get("survivors") or [])


def h1_pheno(markers: list[str]) -> tuple:
    marks = set(MARK.findall(" ".join(markers)))
    return tuple(b in marks for b in BEHAVIORS)


def run_one(path: Path, assay: Assay, max_creatures: int | None) -> tuple[dict, dict]:
    """One run: the row of per-run numbers and the per-creature detail."""
    t0 = time.time()
    log = json.loads(path.read_text(encoding="utf-8"))
    meta = log.get("metadata") or {}
    assay.configure(meta)
    recs = records_of(log)
    if max_creatures:
        recs = recs[:max_creatures]
    sits = assay.situations

    n = {g: 0 for g in GROUPS}
    cells = {g: {s: 0 for s in sits} for g in GROUPS}
    any_changed = {g: 0 for g in GROUPS}
    pheno_changed = {g: 0 for g in GROUPS}
    founders_ok = 0
    two_healths = health_dependent = 0
    by_gen = {label: {"n": 0, "predator": 0, "all7": 0} for label, _, _ in GEN_BINS}
    detail = []
    survivors = {id(r) for r in ((log.get("final") or {}).get("survivors") or [])}
    for r in recs:
        group = "founder" if (r.get("generation") or 0) == 0 else "bred"
        logged = r.get("assay") or {}
        healths = assay.healths(r, id(r) in survivors)
        two_healths += len(healths) > 1
        entry = {"name": r["name"], "tick": r.get("tick"), "generation": r.get("generation"),
                 "healths": list(healths)}
        if group == "founder":
            own = [assay(r["name"], r["genes"], with_name=True, hp=hp) for hp in healths]
            ok = any(all(o[s] == logged.get(s) for s in sits) for o in own)
            founders_ok += ok
            entry["founder_reproduced"] = bool(ok)
            if not ok:
                entry["with_name"] = own
                entry["logged"] = {s: logged.get(s) for s in sits}
        bare = [assay(r["name"], r["genes"], with_name=False, hp=hp) for hp in healths]
        # Changed by the names: differs from the logged decision at every health
        # the creature may have had. Differs at one only: counted apart.
        changed = [s for s in sits if all(b[s] != logged.get(s) for b in bare)]
        unsure = [s for s in sits if s not in changed and any(b[s] != logged.get(s) for b in bare)]
        health_dependent += len(unsure)
        near_logged = logged.get("predator_near") or []
        near = bare[-1]["predator_near"] if "predator_near" in changed else near_logged
        n[group] += 1
        any_changed[group] += bool(changed)
        pheno_changed[group] += h1_pheno(near) != h1_pheno(near_logged)
        for s in changed:
            cells[group][s] += 1
        g = by_gen[gen_bin(r.get("generation") or 0)]
        g["n"] += 1
        g["predator"] += sum(s in PREDATOR for s in changed)
        g["all7"] += len(changed)
        entry["changed"] = {s: {"logged": logged.get(s), "without_names": [b[s] for b in bare]} for s in changed}
        if unsure:
            entry["health_dependent"] = {s: {"logged": logged.get(s), "without_names": [b[s] for b in bare]}
                                         for s in unsure}
        entry["_bare_near"] = near
        detail.append(entry)

    cell = next((c for c in CELLS if path.stem.startswith(c + "-")), "other")
    row = {"run": path.stem, "cell": cell, "ploidy": meta.get("ploidy"), "expression": meta.get("expression"),
           "template_defaults": meta.get("template_defaults"), "records": len(recs),
           "founders": n["founder"], "founders_reproduced": founders_ok, "bred": n["bred"],
           "physiology": meta.get("physiology"), "records_at_two_healths": two_healths,
           "health_dependent_decisions": health_dependent,
           "health_dependent_share": health_dependent / (len(sits) * len(recs)) if recs else None}

    def shares(prefix: str, groups) -> None:
        m = sum(n[g] for g in groups)
        if not m:
            return
        tot = {s: sum(cells[g][s] for g in groups) for s in sits}
        row[f"{prefix}_predator"] = sum(tot[s] for s in PREDATOR) / (len(PREDATOR) * m)
        row[f"{prefix}_all7"] = sum(tot.values()) / (len(sits) * m)
        row[f"{prefix}_any"] = sum(any_changed[g] for g in groups) / m
        row[f"{prefix}_h1_pheno"] = sum(pheno_changed[g] for g in groups) / m
        if prefix == "n1":
            for s in sits:
                row[f"n1_{s}"] = tot[s] / m

    shares("n1", GROUPS)
    shares("founder", ("founder",))
    shares("bred", ("bred",))
    for label, g in by_gen.items():
        row[f"{label}_n"] = g["n"]
        if g["n"]:
            row[f"{label}_predator"] = g["predator"] / (len(PREDATOR) * g["n"])
            row[f"{label}_all7"] = g["all7"] / (len(sits) * g["n"])
    row.update(token_bound(assay, recs))

    # N2: H1's common-garden slope with every creature's assay taken without names.
    arm = cell[len("h12-"):] if cell.startswith("h12-") else None
    if not max_creatures and (arm in H1_ARMS or cell == "other"):
        run_seed = int(meta.get("seed", 0))
        original = h1_run(log, run_seed)
        kept = [r.get("assay") for r in recs]
        for r, d in zip(recs, detail):
            r["assay"] = {**(r.get("assay") or {}), "predator_near": d["_bare_near"]}
        bare_res = h1_run(log, run_seed)
        for r, a in zip(recs, kept):
            r["assay"] = a
        for b in BEHAVIORS:
            row[f"n2_{b}_original"] = original[f"assay_{b}_diff"]
            row[f"n2_{b}_without_names"] = bare_res[f"assay_{b}_diff"]
            row[f"n2_{b}_change"] = bare_res[f"assay_{b}_diff"] - original[f"assay_{b}_diff"]
    for d in detail:
        d.pop("_bare_near")
    row["seconds"] = round(time.time() - t0, 1)
    return row, {"run": path.stem, "metadata": {k: meta.get(k) for k in
                 ("seed", "ploidy", "expression", "template_defaults", "marker_mode", "epoch", "physiology")},
                 "creatures": detail}


def mean_ci(values) -> dict:
    v = np.array([x for x in values if x is not None and not np.isnan(x)], float)
    if len(v) < 2:
        return {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None, "ci95": None}
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"n": int(len(v)), "mean": float(v.mean()), "ci95": [float(v.mean() - half), float(v.mean() + half)],
            "min": float(v.min()), "max": float(v.max())}


def summarize(rows: list[dict], situations) -> dict:
    out = {"runs": len(rows),
           "founder_check": {"founders": sum(r["founders"] for r in rows),
                             "reproduced": sum(r["founders_reproduced"] for r in rows),
                             "runs_with_a_failure": [r["run"] for r in rows
                                                     if r["founders_reproduced"] != r["founders"]]},
           "creatures": sum(r["records"] for r in rows),
           "health": {"records_at_two_healths": sum(r["records_at_two_healths"] for r in rows),
                      "health_dependent_decisions": sum(r["health_dependent_decisions"] for r in rows),
                      "share_per_run": mean_ci([r["health_dependent_share"] for r in rows])}}
    keys = ["n1_predator", "n1_all7", "n1_any", "n1_h1_pheno", *[f"n1_{s}" for s in situations],
            "founder_predator", "founder_all7", "bred_predator", "bred_all7"]
    out["all_runs"] = {k: mean_ci([r.get(k, float("nan")) for r in rows]) for k in keys}
    out["by_cell"] = {c: {k: mean_ci([r.get(k, float("nan")) for r in rows if r["cell"] == c])
                          for k in ("n1_predator", "n1_all7", "n1_h1_pheno")}
                      for c in sorted({r["cell"] for r in rows})}
    out["by_generation"] = {label: {"creatures": sum(r.get(f"{label}_n", 0) for r in rows),
                                    "predator": mean_ci([r.get(f"{label}_predator", float("nan")) for r in rows]),
                                    "all7": mean_ci([r.get(f"{label}_all7", float("nan")) for r in rows])}
                            for label, _, _ in GEN_BINS}
    bounds = [r["token_bound"] for r in rows if r.get("token_bound") is not None]
    limits = [r["token_limit"] for r in rows if r.get("token_limit") is not None]
    out["length"] = {"token_limit": min(limits) if limits else None,
                     "largest_bound": max(bounds) if bounds else None,
                     "runs_over_the_limit": [r["run"] for r in rows if r.get("token_bound") is not None
                                             and r["token_bound"] > r["token_limit"]],
                     "runs_without_a_bound": [r["run"] for r in rows if r.get("token_bound") is None]}
    up = (out["all_runs"]["n1_predator"]["ci95"] or [None, None])[1]
    out["reading"] = {"n1_predator_upper_bound": up, "small": bool(up is not None and up < 0.05)}
    n2 = [r for r in rows if "n2_flee_change" in r]
    if n2:
        out["n2"] = {c: {b: {q: mean_ci([r[f"n2_{b}_{q}"] for r in n2 if r["cell"] == c])
                             for q in ("original", "without_names", "change")}
                         for b in BEHAVIORS}
                     for c in sorted({r["cell"] for r in n2})}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, required=True, dest="log_dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", nargs="*", default=None,
                    help="Log file stems. Default: every h3-*.json and h12-*.json in --log-dir.")
    ap.add_argument("--max-creatures", type=int, default=None, dest="max_creatures",
                    help="For testing only. Skips N2.")
    ap.add_argument("--embedding-model", default="BAAI/bge-base-en-v1.5", dest="embedding_model")
    a = ap.parse_args()
    a.log_dir, a.out = a.log_dir.resolve(), a.out.resolve()
    bear_tree = Path(os.environ.get("BEAR_TREE") or sys.exit("set BEAR_TREE")).resolve()
    stems = a.runs or sorted(p.stem for pat in ("h3-*.json", "h12-*.json") for p in a.log_dir.glob(pat))
    if not stems:
        raise SystemExit(f"no run logs in {a.log_dir}")

    assay = Assay(load_sim(bear_tree), a.embedding_model)
    (a.out / "per_run").mkdir(parents=True, exist_ok=True)
    rows = []
    for stem in stems:
        row, detail = run_one(a.log_dir / f"{stem}.json", assay, a.max_creatures)
        rows.append(row)
        (a.out / "per_run" / f"{stem}.json").write_text(json.dumps(detail, separators=(",", ":")), encoding="utf-8")
        print(f"{stem}: {row['records']} creatures, founders reproduced {row['founders_reproduced']}/{row['founders']}, "
              f"differ without names: predator {row.get('n1_predator', float('nan')):.4f}, "
              f"all seven {row.get('n1_all7', float('nan')):.4f}, H1 phenotype {row.get('n1_h1_pheno', float('nan')):.4f}, "
              f"{row['seconds']} s", flush=True)

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out / "name_effect_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = {"settings": {"embedding_model": a.embedding_model, "max_creatures": a.max_creatures,
                            "situations": list(assay.situations)},
               **summarize(rows, assay.situations)}
    (a.out / "name_effect.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    fc = summary["founder_check"]
    print("== the check: a founder rebuilt with its name must give the logged assay")
    print(f"  {fc['reproduced']} of {fc['founders']} founders, runs with a failure: {fc['runs_with_a_failure'] or 'none'}")
    print(f"== health at logging: {summary['health']}")
    print("== N1. Share of assay decisions that differ without names (mean across runs, 95% interval)")
    for k, v in summary["all_runs"].items():
        print(f"  {k}: {v}")
    print(f"  reading: {summary['reading']}")
    print("== N1 by generation (a gene copy gains one name each time it is inherited)")
    for label, v in summary["by_generation"].items():
        print(f"  {label}: {v}")
    print(f"== length: {summary['length']}")
    if "n2" in summary:
        print("== N2. H1 common-garden slope, null-corrected: original, without names, and the change")
        for c, per in summary["n2"].items():
            for b in BEHAVIORS:
                print(f"  {c} {b}: {per[b]}")


if __name__ == "__main__":
    main()
