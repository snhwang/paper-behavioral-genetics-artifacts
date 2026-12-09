#!/usr/bin/env python3
"""Does fixed physiology explain the founders that failed amendment 3's check?

Written 2026-11-23. The final runs used --physiology fixed. Under it the
simulator gives every new creature the same stats and a plain skill set
(sim.apply_physiology), so no creature has a skill tag in the description of
its situation. name_effect.py (job 582) rebuilt creatures with the skills read
from their gait gene (gene_engine.extract_skills), which is what the simulator
does only when physiology is genetic. A creature with a sneaking gait then had
a "skill_sneak" tag that the run never gave it.

The test. Every founder of the 42 final runs is rebuilt with its own name and
with physiology set as its run logged it, through the simulator's own
configure_physiology and apply_physiology. It is assayed at full health and at
health 0 (name_effect_diagnose.py found one founder that needs health 0). The
logged assay is compared with both, by cause of death.

It also prints the skills the cross harness (analysis/crosses.py) gave the
creatures of the H4 crosses, from the background genome recorded in
results-final/h4-rerun/crosses.json. The harness reads skills from the gait
gene whatever the physiology setting.

Founders only. It computes none of the amendment's measures.

Usage (on dgx1):
  BEAR_TREE=~/Work/bear-dev-alife HF_HUB_OFFLINE=1 $PY scripts/name_effect_diagnose3.py \\
      --log-dir $LOG_DIR --crosses results-final/h4-rerun/crosses.json \\
      --out results-final/name_effect/diagnose_physiology.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from name_effect import Assay, load_sim, records_of  # noqa: E402


def configure_physiology(assay: Assay, meta: dict) -> None:
    """Set physiology to what the run logged, the way the simulator sets it."""
    kind, values = meta.get("physiology"), meta.get("physiology_values")
    if kind == "fixed" and values:
        ge = assay.ge
        assay.sim.configure_physiology(ge.Physiology(
            strengths=dict(values["strengths"]), stats=ge.EntityStats(**values["stats"]),
            speed_base=float(values["speed_base"])))
    elif kind == "genetic":
        assay.sim.configure_physiology(None)
    else:
        raise SystemExit(f"the log does not record its physiology: {kind!r}")


def assay_at(assay: Assay, name: str, genes: dict, hp: float) -> dict[str, list[str]]:
    corpus = assay.ge.build_corpus(name, genes)
    retriever = assay.Retriever(corpus, config=assay.config)
    retriever._embedder = assay.embedder
    retriever.build_index()
    creature = assay.sim.Creature(id=name, name=name, x=0.0, y=0.0, genes=genes,
                                  skills=assay.skills(genes), corpus=corpus, retriever=retriever)
    assay.sim.apply_physiology(creature)
    creature.hp = hp
    return {s: assay.brain.behavioral_markers(inst)
            for s, inst in assay.brain.assay_decisions(creature).items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--crosses", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--embedding-model", default="BAAI/bge-base-en-v1.5")
    args = ap.parse_args()
    log_dir, crosses, out = args.log_dir.resolve(), args.crosses.resolve(), args.out.resolve()
    assay = Assay(load_sim(Path(os.environ["BEAR_TREE"]).resolve()), args.embedding_model)
    full = float(assay.sim.Creature(id="x", name="x", x=0.0, y=0.0).hp)

    background = (json.loads(crosses.read_text(encoding="utf-8")).get("metadata") or {}).get("background") or {}
    cross_skills = assay.ge.extract_skills(background, assay.embedder).to_dict()
    print("H4 crosses, gait gene of the shared background:", background.get("movement_style"))
    print("H4 crosses, skills the harness read from it:", cross_skills)

    table = collections.Counter()
    gait = collections.Counter()
    rows = []
    kinds = ("both", "only_full", "only_zero", "neither")
    for path in sorted(list(log_dir.glob("h3-*.json")) + list(log_dir.glob("h12-*.json"))):
        log = json.loads(path.read_text(encoding="utf-8"))
        meta = log.get("metadata") or {}
        assay.configure(meta)
        configure_physiology(assay, meta)
        survivors = {id(r) for r in ((log.get("final") or {}).get("survivors") or [])}
        count = collections.Counter()
        for r in records_of(log):
            if (r.get("generation") or 0) != 0:
                continue
            logged = r.get("assay") or {}
            cause = "survivor" if id(r) in survivors else (r.get("cause") or "none")
            from_gait = assay.skills(r["genes"]).to_dict()
            gait[tuple(k for k, v in from_gait.items() if v is True)] += 1
            at_full = assay_at(assay, r["name"], r["genes"], full)
            at_zero = assay_at(assay, r["name"], r["genes"], 0.0)
            sits = assay.situations
            m_full = all(at_full[s] == logged.get(s) for s in sits)
            m_zero = all(at_zero[s] == logged.get(s) for s in sits)
            kind = ("both" if m_full and m_zero else "only_full" if m_full
                    else "only_zero" if m_zero else "neither")
            table[(cause, kind)] += 1
            count[kind] += 1
            if kind != "both":
                rows.append({"run": path.stem, "name": r["name"], "tick": r.get("tick"), "cause": cause,
                             "matches": kind, "logged": {s: logged.get(s) for s in sits},
                             "at_full": at_full, "at_zero": at_zero})
        print(f"{path.stem}: " + ", ".join(f"{k} {count[k]}" for k in kinds), flush=True)

    causes = sorted({c for c, _ in table})
    print("== founders by cause of death and which rebuilt assay the logged one matches")
    print("  cause            " + "  ".join(f"{k:>9}" for k in kinds))
    for c in causes:
        print(f"  {c:<16} " + "  ".join(f"{table[(c, k)]:>9}" for k in kinds))
    total = {k: sum(table[(c, k)] for c in causes) for k in kinds}
    print(f"  {'all':<16} " + "  ".join(f"{total[k]:>9}" for k in kinds))
    print("== skills name_effect.py read from the gait gene of the founders (the runs gave none)")
    for skills, n in sorted(gait.items(), key=lambda kv: -kv[1]):
        print(f"  {', '.join(skills) or 'none':<40} {n}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "cross_background_gait": background.get("movement_style"), "cross_skills": cross_skills,
        "table": {c: {k: table[(c, k)] for k in kinds} for c in causes}, "total": total,
        "founder_gait_skills": {", ".join(k) or "none": v for k, v in gait.items()},
        "founders_not_matching_both": rows,
    }, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
