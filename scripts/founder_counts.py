#!/usr/bin/env python3
"""The founder alleles that can act, by locus, in both founder files (Table 7).

Written 2026-12-09 under ALife design/untraced-numbers-plan-2026-12-09.md
(sha256 66340df5), approved by Scott on 9 Dec ("1. run it"). Section 4.3 says
48 of the 86 founder alleles carry an action marker in the original founder
genome and 55 in configuration B, and Table 7 gives the count by locus. Those
numbers were counted by hand. This script counts them with the code of the
runs, at the tree it is given. No language model and no encoder.

1. Each founder file is read by the simulator's loader (ge.load_founder_alleles)
   and each allele is built as founders carry it (ge._founder, which adds the
   locus's founder condition).
2. The gait locus (movement_style) is left out, as Section 4.3 does, which
   leaves 86 alleles at 10 loci.
3. An allele can act if it carries a marker outside brain.NON_BEHAVIORAL_MARKERS
   (mood, effect, thought, on), the rule brain.decision_text uses.
4. For each locus, the alleles that can act and the conditions they carry
   (ge.gene_conditions), and the same over all its alleles.
5. The counts are compared with the paper's (PAPER below). A difference is
   reported, not corrected here.

Usage: python founder_counts.py TREE ORIGINAL.json B.json OUT.json
TREE is a bear-dev tree (the tag alife-final-runs) or the BEAR 0.6.1 release
candidate. On the release, scripts/release_settings.py sets its three options.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

tree, path_a, path_b, path_out = sys.argv[1:5]
path_a, path_b, path_out = (os.path.abspath(p) for p in (path_a, path_b, path_out))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["BEAR_MARKER_MODE"] = "conserve"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_settings  # noqa: E402
tree = os.path.realpath(tree)
sys.path.insert(0, tree)
os.chdir(tree)

from examples.evolutionary_ecosystem.server import brain, gene_engine as ge  # noqa: E402

assert os.path.realpath(ge.__file__).startswith(tree), ge.__file__
WHICH = release_settings.apply(ge, brain)

PLAN = "ALife design/untraced-numbers-plan-2026-12-09.md (sha256 66340df5)"
# Table 7's order, which is also the order of its rows.
LOCI = ["predator_defense", "stealth", "climate_survival", "foraging", "mating",
        "social_style", "reaction_pattern", "territorial", "personality", "sensory"]
LEFT_OUT = ge.MOVEMENT_CATEGORY
# The paper's numbers (Section 4.3 and Table 7, ALife 2e30501): alleles that can
# act, by locus, and for B the conditions Table 7 names.
PAPER = {
    "original": {"total": 48, "of": 86, "by_locus": {
        "predator_defense": 9, "stealth": 7, "climate_survival": 5, "foraging": 8, "mating": 5,
        "social_style": 5, "reaction_pattern": 4, "territorial": 5, "personality": 0, "sensory": 0}},
    "B": {"total": 55, "of": 86, "by_locus": {
        "predator_defense": 9, "stealth": 7, "climate_survival": 5, "foraging": 8, "mating": 5,
        "social_style": 5, "reaction_pattern": 4, "territorial": 7, "personality": 0, "sensory": 5},
        "conditions": {"territorial": {"hunger": 4}, "sensory": {"danger": 5}}},
    "check": {"predator_defense": "danger", "stealth": "danger", "climate_survival": "weather",
              "foraging": "hunger", "mating": "breeding", "social_style": "general",
              "reaction_pattern": "general", "territorial": "general", "personality": "general",
              "sensory": "general"},
}


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def actions(text: str) -> list[str]:
    """The markers of ``text`` that make it act, as brain.decision_text decides."""
    return [f"{c}({a})" if a is not None else c
            for c, a in brain.parse_markers(text) if c not in brain.NON_BEHAVIORAL_MARKERS]


def condition_key(conds: list[str]) -> str:
    return "+".join(conds) if conds else "none"


def count(path: str) -> dict:
    ge.configure_founder_alleles(ge.load_founder_alleles(path), source={"path": path})
    rows = json.load(open(path, encoding="utf-8"))["alleles"]
    pool = {(a["category"], a["text"]) for a in ge.founder_allele_pool()}
    in_file = {(r["category"], r["text"]) for r in rows}
    index: Counter = Counter()
    alleles = []
    for r in rows:
        cat = r["category"]
        i = index[cat]
        index[cat] += 1
        if cat == LEFT_OUT:
            continue
        text = ge._founder(r["text"], cat)
        acts = actions(text)
        alleles.append({"category": cat, "index": i, "can_act": bool(acts), "actions": acts,
                        "conditions": ge.gene_conditions(text), "text": text})
    by_locus = {}
    for locus in LOCI:
        mine = [a for a in alleles if a["category"] == locus]
        entry = ge.FOUNDER_CONDITIONS.get(locus)
        by_locus[locus] = {
            "check": entry[0] if entry else "general",
            "alleles": len(mine),
            "can_act": sum(a["can_act"] for a in mine),
            "can_act_by_condition": dict(sorted(Counter(
                condition_key(a["conditions"]) for a in mine if a["can_act"]).items())),
            "all_by_condition": dict(sorted(Counter(condition_key(a["conditions"]) for a in mine).items())),
        }
    other = sorted({a["category"] for a in alleles} - set(LOCI))
    return {
        "file": os.path.basename(path),
        "sha256": sha256(path),
        "pool_equals_file": pool == in_file,
        "loci_outside_table_7": other,
        "alleles": len(alleles),
        "can_act": sum(a["can_act"] for a in alleles),
        "by_locus": by_locus,
        "per_allele": alleles,
    }


def against_paper(name: str, got: dict) -> dict:
    want = PAPER[name]
    out = {
        "total": got["can_act"] == want["total"] and got["alleles"] == want["of"],
        "by_locus_differs": {k: {"paper": v, "script": got["by_locus"][k]["can_act"]}
                             for k, v in want["by_locus"].items() if got["by_locus"][k]["can_act"] != v},
        "check_differs": {k: {"paper": v, "script": got["by_locus"][k]["check"]}
                          for k, v in PAPER["check"].items() if got["by_locus"][k]["check"] != v},
    }
    if "conditions" in want:
        out["conditions_differ"] = {
            k: {"paper": v, "script": got["by_locus"][k]["can_act_by_condition"]}
            for k, v in want["conditions"].items()
            if any(got["by_locus"][k]["can_act_by_condition"].get(c) != n for c, n in v.items())}
    out["all_match"] = out["total"] and not any(
        out[k] for k in ("by_locus_differs", "check_differs", "conditions_differ") if k in out)
    return out


def main() -> None:
    result = {"script": "founder_counts.py", "plan": PLAN,
              "rule": "can act = carries a marker outside brain.NON_BEHAVIORAL_MARKERS "
                      f"{sorted(brain.NON_BEHAVIORAL_MARKERS)}, as brain.decision_text",
              "left_out": LEFT_OUT, "loci": LOCI}
    for name, path in (("original", path_a), ("B", path_b)):
        result[name] = count(path)
    result["paper"] = PAPER
    result["against_paper"] = {name: against_paper(name, result[name]) for name in ("original", "B")}
    os.makedirs(os.path.dirname(path_out), exist_ok=True)
    with open(path_out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"tree {tree} ({WHICH})")
    for name in ("original", "B"):
        r = result[name]
        print(f"{name} ({r['file']}, sha256 {r['sha256'][:8]}): {r['can_act']} of {r['alleles']} can act, "
              f"pool equals file {r['pool_equals_file']}")
        for locus in LOCI:
            b = r["by_locus"][locus]
            print(f"  {locus:17} {b['check']:9} {b['can_act']} of {b['alleles']}  {b['can_act_by_condition']}")
        print(f"  against the paper: {result['against_paper'][name]}")
    print(f"wrote {path_out}")


if __name__ == "__main__":
    main()
