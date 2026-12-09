#!/usr/bin/env python3
"""The danger check's ranking for the founders that failed amendment 3's check.

Written 2026-11-23, after name_effect_diagnose.py showed that health at
logging explains 1 of the 24 failures. For each founder that job 582 did not
reproduce, this rebuilds it with its own name and prints the danger check's
candidates in the two predator situations, with their scores, so the margin
between the gene the run logged and the gene the rebuild chose can be seen.
It also prints the same ranking with the name left out, and how much a text's
vector moves when it is encoded alone and not in a batch.

Founders only. It computes none of the amendment's measures.

Usage (on dgx1):
  BEAR_TREE=~/Work/bear-dev-alife HF_HUB_OFFLINE=1 $PY scripts/name_effect_diagnose2.py \\
      --log-dir $LOG_DIR --per-run results-final/name_effect/per_run
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from name_effect import Assay, load_sim, records_of  # noqa: E402


def build(assay: Assay, name: str, genes: dict, with_name: bool):
    corpus = assay.ge.build_corpus(name, genes)
    if not with_name:
        bare = assay.Corpus()
        for inst in corpus:
            bare.add(inst.model_copy(update={"tags": [t for t in inst.tags if t != name]}))
        corpus = bare
    retriever = assay.Retriever(corpus, config=assay.config)
    retriever._embedder = assay.embedder
    retriever.build_index()
    creature = assay.sim.Creature(id=name, name=name, x=0.0, y=0.0, genes=genes,
                                  skills=assay.skills(genes), corpus=corpus, retriever=retriever)
    return creature, retriever, corpus


def ranking(assay: Assay, creature, situation: str):
    brain = assay.brain
    world, c, _ = brain._assay_world(creature, situation)
    agent = brain.CreatureAgent(c.id, creature.retriever, None, random.Random(0))
    other, d = agent._nearest_other(world)
    state = brain.CheckState(agent, c, world, other, d)
    check = brain.CHECK_BY_NAME["danger"]
    cands = brain.CREATURE_CHECKS.candidates(creature.retriever, state, check)
    query, ctx = check.ask(state)
    rows = [((s.instruction.metadata or {}).get("gene_category"),
             (s.instruction.metadata or {}).get("situation_idx"),
             round(float(s.final_score), 5), round(float(s.similarity), 5), bool(s.scope_match),
             brain.behavioral_markers(s.instruction)) for s in cands]
    return query, list(ctx.tags), rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--per-run", type=Path, required=True)
    ap.add_argument("--embedding-model", default="BAAI/bge-base-en-v1.5")
    args = ap.parse_args()
    log_dir, per_run = args.log_dir.resolve(), args.per_run.resolve()
    assay = Assay(load_sim(Path(os.environ["BEAR_TREE"]).resolve()), args.embedding_model)

    cfg = assay.config.model_dump() if hasattr(assay.config, "model_dump") else vars(assay.config)
    print("config:", {k: v for k, v in cfg.items()
                      if any(w in k for w in ("weight", "boost", "threshold", "prior", "scope", "tag"))})

    shown_query = False
    for path in sorted(per_run.glob("*.json")):
        detail = json.loads(path.read_text(encoding="utf-8"))
        failed = [c for c in detail["creatures"] if c.get("founder_reproduced") is False]
        if not failed:
            continue
        log = json.loads((log_dir / f"{detail['run']}.json").read_text(encoding="utf-8"))
        assay.configure(log.get("metadata") or {})
        recs = records_of(log)
        for f in failed:
            r = next(x for x in recs if x["name"] == f["name"] and x.get("tick") == f["tick"]
                     and (x.get("generation") or 0) == 0)
            print(f"\n== {detail['run']} {r['name']} (died {r.get('cause')}, tick {r.get('tick')}, "
                  f"desire {r.get('desire')})")
            print("   predator_defense:", r["genes"].get("predator_defense"))
            print("   stealth:", r["genes"].get("stealth"))
            for with_name in (True, False):
                creature, retriever, corpus = build(assay, r["name"], r["genes"], with_name)
                for situation in ("predator_near", "predator_far"):
                    query, tags, rows = ranking(assay, creature, situation)
                    if not shown_query:
                        print("   query:", repr(query))
                        print("   context tags:", tags)
                    logged = (r.get("assay") or {}).get(situation)
                    print(f"   {'with name' if with_name else 'no name  '} {situation}: logged {logged}")
                    for row in rows[:4]:
                        print("      ", row)
                shown_query = True
            # How far a text's vector moves between a batch and a single call.
            creature, retriever, corpus = build(assay, r["name"], r["genes"], True)
            texts = [retriever._instruction_text(i) for i in corpus]
            batch = np.asarray(assay.embedder.embed(texts))
            worst = 0.0
            for k in (0, len(texts) // 2, len(texts) - 1):
                single = np.asarray(assay.embedder.embed([texts[k]]))[0]
                a, b = batch[k], single
                worst = max(worst, 1.0 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
            print(f"   batch against single encoding, largest 1 - cosine: {worst:.2e}")


if __name__ == "__main__":
    main()
