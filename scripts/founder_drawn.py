#!/usr/bin/env python3
"""The founder alleles that founders draw: how many can act, and their misregulation.

Written 2026-12-16 under ALife design/founder-drawn-plan-2026-12-16.md, for
Section 4.3 ("43 of the 77 alleles that founders draw carry an action marker",
"In B, 50 of the 77 can act"), Table 7 (the same by locus, with each locus's
check and, in B, the conditions of territorial and sensory), and Table 11's
caption ("For the 77 alleles the founders draw, it was 30% and 3%"). Those
numbers were derived by hand from
founder_counts.json and founder_misregulation.json, which cover all 86 alleles
of the founder files. This script computes them. No language model and no
encoder.

1. The alleles founders draw are taken from the code of the runs
   (ge.generate_npc_genes): at each locus but mating, the allele of every
   gene-bank archetype (ge._get_gene_bank()), and at mating, ge._MATING_GENES.
   The script checks that every archetype carries every locus, so that the
   fallback allele (ge._FALLBACK_GENES) is never drawn, and that this set is
   the set of founder-file rows whose sources name gene_bank[...] or
   mating[...]. The gait locus (movement_style) is left out, as in Section 4.3.
2. For each founder file, each allele is built as founders carry it
   (ge.load_founder_alleles, then ge._founder), and it can act if it carries a
   marker outside brain.NON_BEHAVIORAL_MARKERS, the rule of founder_counts.py.
   By locus, the check each founder allele answers (ge.FOUNDER_CONDITIONS) and
   the conditions of the alleles that can act (ge.gene_conditions) are given,
   as founder_counts.py gives them for all 86.
3. Misregulation is read from job 2245's output
   (results-rerun/founders/founder_misregulation.json, the original founder
   genome on BEAR 0.6.2), keeping the placements of the drawn alleles by locus
   and index. A placement is misregulated if its meaning score is below that
   file's threshold (0.60), for action markers and then for conditions. The
   scores within 0.005 of 0.60 are counted too, as that script does.
4. The results are compared with the paper's (PAPER below). A difference is
   reported, not corrected here.

Usage: python founder_drawn.py TREE ORIGINAL.json B.json MISREGULATION.json OUT.json
TREE is the BEAR 0.6.2 tree of the rerun (~/Work/bear-rerun at v0.6.2).
scripts/release_settings.apply_rerun sets its options.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

tree, path_a, path_b, path_mis, path_out = sys.argv[1:6]
path_a, path_b, path_mis, path_out = (os.path.abspath(p) for p in (path_a, path_b, path_mis, path_out))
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
SETTINGS = release_settings.apply_rerun(ge, brain)

PLAN = "ALife design/founder-drawn-plan-2026-12-16.md"
LEFT_OUT = ge.MOVEMENT_CATEGORY
# The paper's numbers (ALife body.tex at 7d42764, Section 4.3, Table 7, and Table 11's caption).
# Table 7: by locus, (check, drawn, can act in the original, can act in B).
TABLE_7 = {"predator_defense": ("danger", 8, 8, 8), "stealth": ("danger", 8, 6, 6),
           "climate_survival": ("weather", 8, 4, 4), "foraging": ("hunger", 8, 7, 7),
           "mating": ("breeding", 5, 5, 5), "social_style": ("general", 8, 4, 4),
           "reaction_pattern": ("general", 8, 4, 4), "territorial": ("general", 8, 5, 7),
           "personality": ("general", 8, 0, 0), "sensory": ("general", 8, 0, 5)}
PAPER = {"drawn": 77, "can_act": {"original": 43, "B": 50},
         "table_7": {k: list(v) for k, v in TABLE_7.items()},
         "table_7_B_conditions": {"territorial": {"hunger": 4}, "sensory": {"danger": 5}},
         "misregulated_percent": {"action": 30, "condition": 3}}


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def actions(text: str) -> list[str]:
    """The markers of ``text`` that make it act, as brain.decision_text decides."""
    return [f"{c}({a})" if a is not None else c
            for c, a in brain.parse_markers(text) if c not in brain.NON_BEHAVIORAL_MARKERS]


def drawn_by_code() -> set[tuple[str, str]]:
    """(locus, original text) of every allele generate_npc_genes can give a founder."""
    bank = ge._get_gene_bank()
    assert bank, "the gene bank did not load"
    loci = [c for c in ge.GENE_CATEGORIES if c not in ("mating", LEFT_OUT)]
    missing = [(k, c) for k, arch in enumerate(bank) for c in loci if not arch.get(c)]
    assert not missing, f"archetypes without a locus, which would draw the fallback: {missing}"
    out = {(c, arch[c]) for arch in bank for c in loci}
    out |= {("mating", t) for t in ge._MATING_GENES}
    return out


def rows_of(path: str, drawn: set[tuple[str, str]]) -> list[dict]:
    """The founder file's alleles, gait left out, indexed as founder_counts.py indexes them."""
    rows = json.load(open(path, encoding="utf-8"))["alleles"]
    index: Counter = Counter()
    out = []
    for r in rows:
        cat = r["category"]
        i = index[cat]
        index[cat] += 1
        if cat == LEFT_OUT:
            continue
        by_source = any(s.startswith(("gene_bank[", "mating[")) for s in r["sources"])
        out.append({"category": cat, "index": i, "text": r["text"], "sources": r["sources"],
                    "drawn": (cat, r["text"]) in drawn, "drawn_by_source": by_source})
    return out


def count(path: str, drawn: set[tuple[str, str]]) -> dict:
    ge.configure_founder_alleles(ge.load_founder_alleles(path), source={"path": path})
    rows = rows_of(path, drawn)
    disagree = [(r["category"], r["index"]) for r in rows if r["drawn"] != r["drawn_by_source"]]
    for r in rows:
        built = ge._founder(r["text"], r["category"])
        r["can_act"] = bool(actions(built))
        r["conditions"] = ge.gene_conditions(built)
    mine = [r for r in rows if r["drawn"]]
    by_locus = {}
    for cat in sorted({r["category"] for r in rows}):
        here = [r for r in mine if r["category"] == cat]
        entry = ge.FOUNDER_CONDITIONS.get(cat)
        by_locus[cat] = {"check": entry[0] if entry else "general", "drawn": len(here),
                         "can_act": sum(r["can_act"] for r in here),
                         "can_act_by_condition": dict(sorted(Counter(
                             "+".join(r["conditions"]) or "none" for r in here if r["can_act"]).items()))}
    return {
        "file": os.path.basename(path), "sha256": sha256(path),
        "alleles": len(rows), "drawn": len(mine), "can_act": sum(r["can_act"] for r in mine),
        "not_drawn": [{"category": r["category"], "index": r["index"], "sources": r["sources"],
                       "can_act": r["can_act"]} for r in rows if not r["drawn"]],
        "code_and_sources_disagree": disagree,
        "by_locus": by_locus,
        "drawn_keys": [(r["category"], r["index"]) for r in mine],
    }


def misregulation(path: str, keys: set[tuple[str, int]], original_sha: str) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    assert d["sha256"] == original_sha, "job 2245 measured another founder file"
    thr = d["threshold"]
    out = {"file": os.path.basename(path), "sha256": sha256(path), "measured_file_sha256": d["sha256"],
           "settings": d.get("settings"), "threshold": thr}
    for kind in ("action", "condition"):
        here = [p for p in d["per_placement"] if p["kind"] == kind and (p["category"], p["index"]) in keys]
        every = [p for p in d["per_placement"] if p["kind"] == kind]
        bad = sum(p["meaning"] < thr for p in here)
        out[kind] = {"placements": len(here), "misregulated": bad,
                     "share_misregulated": bad / len(here) if here else None,
                     "within_0.005_of_threshold": sum(abs(p["meaning"] - thr) <= 0.005 for p in here),
                     "all_86": {"placements": len(every),
                                "misregulated": sum(p["meaning"] < thr for p in every)}}
    return out


def main() -> None:
    drawn = drawn_by_code()
    result = {"script": "founder_drawn.py", "plan": PLAN, "tree": tree, "settings": SETTINGS,
              "founder_draw": ge.FOUNDER_DRAW, "archetypes": len(ge._get_gene_bank()),
              "mating_alleles": len(ge._MATING_GENES), "left_out": LEFT_OUT,
              "rule": "can act = carries a marker outside brain.NON_BEHAVIORAL_MARKERS "
                      f"{sorted(brain.NON_BEHAVIORAL_MARKERS)}, as brain.decision_text"}
    for name, path in (("original", path_a), ("B", path_b)):
        result[name] = count(path, drawn)
    keys = {tuple(k) for k in result["original"]["drawn_keys"]}
    assert keys == {tuple(k) for k in result["B"]["drawn_keys"]}, "the two files draw different rows"
    result["misregulation"] = misregulation(path_mis, keys, result["original"]["sha256"])
    m = result["misregulation"]
    o, b = result["original"]["by_locus"], result["B"]["by_locus"]
    got = {"drawn": result["original"]["drawn"],
           "can_act": {n: result[n]["can_act"] for n in ("original", "B")},
           "table_7": {k: [o[k]["check"], o[k]["drawn"], o[k]["can_act"], b[k]["can_act"]] for k in TABLE_7},
           "table_7_B_conditions": {k: {c: b[k]["can_act_by_condition"].get(c, 0) for c in v}
                                    for k, v in PAPER["table_7_B_conditions"].items()},
           "misregulated_percent": {k: round(100 * m[k]["share_misregulated"]) for k in ("action", "condition")}}
    result["paper"] = PAPER
    result["script_values"] = got
    result["matches_paper"] = got == PAPER
    os.makedirs(os.path.dirname(path_out), exist_ok=True)
    with open(path_out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"tree {tree} ({SETTINGS.get('mode')}), founder draw {ge.FOUNDER_DRAW}, "
          f"{result['archetypes']} archetypes, {result['mating_alleles']} mating alleles")
    for name in ("original", "B"):
        r = result[name]
        print(f"{name} ({r['file']}, sha256 {r['sha256'][:8]}): {r['can_act']} of {r['drawn']} drawn can act "
              f"({r['alleles']} in the file); code and sources disagree on {r['code_and_sources_disagree']}")
        print(f"  not drawn: {[(x['category'], x['index'], x['sources']) for x in r['not_drawn']]}")
        print(f"  by locus: {r['by_locus']}")
    for kind in ("action", "condition"):
        k = m[kind]
        print(f"misregulated {kind}: {k['misregulated']} of {k['placements']} "
              f"({100 * k['share_misregulated']:.1f}%), within 0.005 of {m['threshold']}: "
              f"{k['within_0.005_of_threshold']}; all 86: {k['all_86']}")
    for k in TABLE_7:
        mark = "" if got["table_7"][k] == PAPER["table_7"][k] else "   <- differs"
        print(f"  table 7 {k:17} script {got['table_7'][k]}  paper {PAPER['table_7'][k]}{mark}")
    print(f"  B conditions script {got['table_7_B_conditions']}  paper {PAPER['table_7_B_conditions']}")
    print(f"script {dict((k, v) for k, v in got.items() if not k.startswith('table_7'))}")
    print(f"paper  {dict((k, v) for k, v in PAPER.items() if not k.startswith('table_7'))}")
    print(f"matches the paper: {result['matches_paper']}")
    print(f"wrote {path_out}")


if __name__ == "__main__":
    main()
