#!/usr/bin/env python3
"""H4 in the rerun on BEAR 0.6.2: the crosses, the founder pairs, and the worded pairs.

Written 2026-12-13 for ALife design/rerun-plan-2026-12-12.md (sha256 f1538010),
change 2 and "Before the runs", item 4. For the rerun it takes the place of
h4_crosses_rerun.py, whose parts B and C put run names into the match. The
rerun has no names in the match, so the plan keeps part A only.

1. The framework's crosses (examples/evolutionary_ecosystem/analysis/crosses.py,
   main_async) with the settings of the rerun's runs: template defaults off,
   fixed physiology, no names in the match, the current retrieval and predator
   situation (release_settings.apply_rerun). This gives H4a, the dominant
   cross against 3:1 in each predator situation, the tied cross, and H4b over
   the founder pairs: every flee-only founder allele at predator defense with
   every rally-only one, as tied heterozygotes in both orders.
2. H4b again over the worded pairs (runs repo founders/h4_worded_alleles.json,
   approved by Scott on 13 Dec 2026). Each founder allele of the pairs is
   replaced by its worded form, and the pairs are crossed in the same order.
   The file names each founder allele by its text under BEAR 0.6.1. The script
   matches each to the founder alleles crosses.py draws, and stops if the order
   is not the file's.

A pair is situational when its deciding allele differs between the two
predator situations, in both orders (crosses.py's definition). The script also
lists, per pair, the allele that decided in each situation and order.

Seeds are the paper's: 20261003 for the crosses and the founder pairs,
background 0, 200 F2. The worded pairs draw from their own generator, seeded
"worded-20261003", so the founder pairs' results do not depend on them. No
language model.

Usage:
  BEAR_TREE=~/Work/bear-rerun BEAR_FOUNDER_ALLELES=founders/founders_reviewed.json \\
  HF_HUB_OFFLINE=1 python scripts/h4_crosses_062.py --out results-rerun/h4
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import release_settings  # noqa: E402

PREDATOR = ("predator_near", "predator_far")
WORDED = HERE.parent / "founders" / "h4_worded_alleles.json"


def load(bear_tree: Path):
    """The pinned simulator modules, with the rerun's settings."""
    os.chdir(bear_tree)
    sys.path.insert(0, str(bear_tree))
    from examples.evolutionary_ecosystem.server import brain, gene_engine as ge, sim
    brain.configure_template_defaults(False)
    settings = release_settings.apply_rerun(ge, brain)
    assert settings["mode"] == "rerun" and settings["template_defaults"] is False, settings
    path = bear_tree / "examples/evolutionary_ecosystem/analysis/crosses.py"
    spec = importlib.util.spec_from_file_location("alife_crosses", path)
    crosses = importlib.util.module_from_spec(spec)
    sys.modules["alife_crosses"] = crosses
    spec.loader.exec_module(crosses)
    assert crosses.brain is brain and crosses.ge is ge, "crosses.py must use the configured modules"
    return brain, ge, sim, crosses


def worded_lists(ge, crosses, worded: dict) -> tuple[list[str], list[str], dict]:
    """The worded flee and rally alleles, in the order of crosses.py's founder alleles."""
    flees, rallies = crosses.test_alleles()
    ge.configure_predator_situation("0.6.1")
    try:
        flees_old, rallies_old = crosses.test_alleles()
    finally:
        ge.configure_predator_situation("current")
    assert ge.PREDATOR_SITUATION == "current"
    out, match = [], {}
    for kind, now, old in (("flee", flees, flees_old), ("rally", rallies, rallies_old)):
        entries = worded[kind]
        if len(entries) != len(now) or len(old) != len(now):
            raise SystemExit(f"{len(entries)} worded {kind} alleles, {len(now)} founder ones")
        texts = []
        for i, e in enumerate(entries):
            if e["founder_text"].strip() not in old:
                raise SystemExit(f"worded {e['key']}: its founder text is not a founder {kind} allele")
            j = old.index(e["founder_text"].strip())
            if j != i:
                raise SystemExit(f"worded {e['key']} is founder {kind} allele {j}, not {i}, so the order differs")
            if e["id"] != ge.allele_id(e["text"]):
                raise SystemExit(f"worded {e['key']}: id {e['id']} is not the id of its text")
            texts.append(e["text"])
            match[e["key"]] = {"founder_id_0_6_2": ge.allele_id(now[j]), "founder_id_0_6_1": ge.allele_id(old[j]),
                               "worded_id": e["id"], "index": j}
        out.append(texts)
    return out[0], out[1], match


def per_pair(rows: list[dict], n_pairs: int, wilson) -> dict:
    """Per pair, the allele that decided in each predator situation, by order."""
    pairs, situational, order_dependent = {}, 0, 0
    for i in range(n_pairs):
        by_order = {r["order"]: tuple(r["decided"][s] for s in PREDATOR) for r in rows if r["pair"] == i}
        sit = all(set(d) == {"flee", "rally"} for d in by_order.values())
        dep = len(set(by_order.values())) > 1
        situational += sit
        order_dependent += dep
        first = next(r for r in rows if r["pair"] == i)
        pairs[i] = {"flee": first["flee"], "rally": first["rally"], "decided (near, far)": by_order,
                    "situational_both_orders": sit, "order_dependent": dep}
    return {"n_pairs": n_pairs, "situational_both_orders": situational,
            "situational_ci95": wilson(situational, n_pairs), "order_dependent": order_dependent,
            "order_dependent_ci95": wilson(order_dependent, n_pairs), "pairs": pairs}


async def run(a, ge, sim, crosses) -> dict:
    args = argparse.Namespace(
        seed=a.seed, background_seed=a.background_seed, n_f2=a.n_f2, max_pairs=None,
        embedding_model=a.embedding_model, physiology="fixed", template_defaults="off",
        names_in_match="off", retrieval="current", predator_situation="current")
    result = await crosses.main_async(args)
    # main_async leaves fixed physiology configured. The worded pairs use the same.
    phys = sim.FIXED_PHYSIOLOGY.to_dict()
    assert phys == result["metadata"]["physiology_values"]
    background = await ge.generate_npc_genes(None, random.Random(a.background_seed))
    assert background == result["metadata"]["background"], "the background genome differs from main_async's"

    raw = WORDED.read_bytes()
    worded = json.loads(raw)
    w_flees, w_rallies, match = worded_lists(ge, crosses, worded)
    rng = random.Random(f"worded-{a.seed}")
    with tempfile.TemporaryDirectory() as cache_dir:
        assay = crosses.Assayer(a.embedding_model, cache_dir)
        worded_pairs = await crosses.run_pairs(background, w_flees, w_rallies, assay, rng, None)
    assert sim.FIXED_PHYSIOLOGY.to_dict() == phys

    result["founder_pairs"] = per_pair(result["pairs"]["rows"], result["pairs"]["n_pairs"], crosses.wilson)
    result["worded_pairs"] = {
        "file": {"path": "founders/h4_worded_alleles.json",
                 "sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
                 "approved": worded.get("approved")},
        "generator_seed": f"worded-{a.seed}",
        "alleles": match,
        **worded_pairs,
        "summary": per_pair(worded_pairs["rows"], worded_pairs["n_pairs"], crosses.wilson),
    }
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-f2", type=int, default=200, dest="n_f2")
    ap.add_argument("--seed", type=int, default=20261003)
    ap.add_argument("--background-seed", type=int, default=0, dest="background_seed")
    ap.add_argument("--embedding-model", default="BAAI/bge-base-en-v1.5", dest="embedding_model")
    a = ap.parse_args()
    a.out = a.out.resolve()

    bear_tree = Path(os.environ.get("BEAR_TREE") or sys.exit("set BEAR_TREE")).resolve()
    brain, ge, sim, crosses = load(bear_tree)
    result = asyncio.run(run(a, ge, sim, crosses))
    result["metadata"]["settings"] = release_settings.settings(ge, brain)
    result["metadata"]["script"] = "h4_crosses_062.py"

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "crosses.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    print(f"settings: {result['metadata']['settings']}")
    print("== H4a and the tied cross")
    crosses.report(result)
    for label, s in (("founder pairs", result["founder_pairs"]), ("worded pairs", result["worded_pairs"]["summary"])):
        print(f"== H4b, {label}: situational in both orders {s['situational_both_orders']}/{s['n_pairs']}, "
              f"95% CI {s['situational_ci95']}; order changes the deciding allele "
              f"{s['order_dependent']}/{s['n_pairs']}")
        for i, p in s["pairs"].items():
            print(f"    pair {i} ({p['flee']} x {p['rally']}): {p['decided (near, far)']}")
    print(f"wrote {a.out / 'crosses.json'}")


if __name__ == "__main__":
    main()
