#!/usr/bin/env python3
"""Why did 24 founders fail the check of amendment 3 (job 582)?

Written 2026-11-23. Amendment 3 says that if a founder fails the check, the
cause is found before anything is read. This script tests one cause on the
founders only. It reads no bred creature and computes none of the amendment's
measures.

The suspected cause. The simulator's common-garden assay copies a creature
into a scratch world and resets its place, mood, happiness, energy, breeding
cooldown and rage (brain._assay_world). It does not reset health. The tags
that describe a creature's situation gain "danger" and "survival" when its
health is below 50 (CreatureAgent.build_context). A run logs the assay when a
creature dies, so a creature that died of damage was tested at health 0 or
less. name_effect.py rebuilt every creature at full health.

The test. Every founder of the 42 final runs is rebuilt with its own name, as
in the check, and assayed twice, at full health and at health 0. The logged
assay is compared with both, by cause of death.

Usage (on dgx1):
  BEAR_TREE=~/Work/bear-dev-alife HF_HUB_OFFLINE=1 $PY scripts/name_effect_diagnose.py \\
      --log-dir $LOG_DIR --out results-final/name_effect/diagnose_health.json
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


def assay_at(assay: Assay, name: str, genes: dict, hp: float) -> dict[str, list[str]]:
    """The founder's assay, its genes tagged with its name, at health ``hp``."""
    corpus = assay.ge.build_corpus(name, genes)
    retriever = assay.Retriever(corpus, config=assay.config)
    retriever._embedder = assay.embedder
    retriever.build_index()
    creature = assay.sim.Creature(id=name, name=name, x=0.0, y=0.0, genes=genes,
                                  skills=assay.skills(genes), corpus=corpus, retriever=retriever)
    creature.hp = hp
    return {s: assay.brain.behavioral_markers(inst)
            for s, inst in assay.brain.assay_decisions(creature).items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--embedding-model", default="BAAI/bge-base-en-v1.5")
    args = ap.parse_args()

    log_dir = args.log_dir.resolve()
    out = args.out.resolve()
    assay = Assay(load_sim(Path(os.environ["BEAR_TREE"]).resolve()), args.embedding_model)
    full = float(assay.sim.Creature(id="x", name="x", x=0.0, y=0.0).hp)
    print(f"a new creature's health is {full}")

    table = collections.Counter()
    rows = []
    for path in sorted(list(log_dir.glob("h3-*.json")) + list(log_dir.glob("h12-*.json"))):
        log = json.loads(path.read_text(encoding="utf-8"))
        assay.configure(log.get("metadata") or {})
        survivors = {id(r) for r in ((log.get("final") or {}).get("survivors") or [])}
        n = both = only_full = only_zero = neither = 0
        for r in records_of(log):
            if (r.get("generation") or 0) != 0:
                continue
            logged = r.get("assay") or {}
            cause = "survivor" if id(r) in survivors else (r.get("cause") or "none")
            at_full = assay_at(assay, r["name"], r["genes"], full)
            at_zero = assay_at(assay, r["name"], r["genes"], 0.0)
            sits = assay.situations
            m_full = all(at_full[s] == logged.get(s) for s in sits)
            m_zero = all(at_zero[s] == logged.get(s) for s in sits)
            kind = ("both" if m_full and m_zero else "only_full" if m_full
                    else "only_zero" if m_zero else "neither")
            table[(cause, kind)] += 1
            n += 1
            both += kind == "both"
            only_full += kind == "only_full"
            only_zero += kind == "only_zero"
            neither += kind == "neither"
            if kind != "both":
                rows.append({"run": path.stem, "name": r["name"], "tick": r.get("tick"),
                             "cause": cause, "matches": kind,
                             "differs_between_healths": [s for s in sits if at_full[s] != at_zero[s]],
                             "logged": {s: logged.get(s) for s in sits},
                             "at_full": at_full, "at_zero": at_zero})
        print(f"{path.stem}: {n} founders, logged assay matches both {both}, "
              f"only full health {only_full}, only health 0 {only_zero}, neither {neither}", flush=True)

    causes = sorted({c for c, _ in table})
    kinds = ("both", "only_full", "only_zero", "neither")
    print("== founders by cause of death and which rebuilt assay the logged one matches")
    print("  cause            " + "  ".join(f"{k:>9}" for k in kinds))
    for c in causes:
        print(f"  {c:<16} " + "  ".join(f"{table[(c, k)]:>9}" for k in kinds))
    total = {k: sum(table[(c, k)] for c in causes) for k in kinds}
    print(f"  {'all':<16} " + "  ".join(f"{total[k]:>9}" for k in kinds))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "full_health": full,
        "table": {c: {k: table[(c, k)] for k in kinds} for c in causes},
        "total": total,
        "founders_not_matching_both": rows,
    }, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
