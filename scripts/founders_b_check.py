#!/usr/bin/env python3
"""Configuration B's founder file, checked at the paper's code (amendment 6).

Run at bear-dev tag alife-final-runs (73bb685), offline, with BGE-base. No
language model.

1. B loads through the simulator's own loader (ge.load_founder_alleles), which
   refuses a marker outside the table.
2. The texts founders carry (ge._founder, with founder conditions) differ
   between A (founders_reviewed.json) and B in exactly the alleles B lists.
3. Fixed physiology (ge.founder_physiology, as app.py computes it at startup)
   under A and under B. A must give the values the first set's logs record,
   which shows the computation is the simulator's. B's values are the ones B's
   runs will log, up to the last digit on another machine.

Usage: python founders_b_check.py TREE A.json B.json LOGGED_PHYSIOLOGY.json OUT.json
LOGGED_PHYSIOLOGY.json holds a first-set log's metadata "physiology_values".
"""

from __future__ import annotations

import json
import os
import sys

tree, path_a, path_b, path_logged, path_out = sys.argv[1:6]
path_a, path_b, path_logged, path_out = (os.path.abspath(p) for p in (path_a, path_b, path_logged, path_out))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["BEAR_MARKER_MODE"] = "conserve"
tree = os.path.realpath(tree)
sys.path.insert(0, tree)
os.chdir(tree)

from bear import Config, EmbeddingBackend  # noqa: E402
from bear.retriever import Embedder  # noqa: E402
from examples.evolutionary_ecosystem.server import gene_engine as ge, sim  # noqa: E402

assert os.path.realpath(ge.__file__).startswith(tree), ge.__file__
MODEL = "BAAI/bge-base-en-v1.5"


def founder_texts() -> dict[tuple[str, str], str]:
    """Every pool allele as a founder carries it, keyed by (category, gene-bank text)."""
    return {(a["category"], a["text"]): ge._founder(a["text"], a["category"]) for a in ge.founder_allele_pool()}


def physiology(path: str, embedder, config) -> dict:
    ge.configure_founder_alleles(ge.load_founder_alleles(path), source={"path": path})
    return ge.founder_physiology(embedder, config, list(sim.PHYSIOLOGY_PROBES.values())).to_dict()


def main() -> None:
    out: dict = {"tree": tree}
    b = json.load(open(path_b, encoding="utf-8"))
    listed = {(c["category"], c["index"]) for c in b["configuration_b"]["changed"]}

    ge.configure_founder_alleles(ge.load_founder_alleles(path_a))
    texts_a = founder_texts()
    ge.configure_founder_alleles(ge.load_founder_alleles(path_b))      # 1. loads and validates
    texts_b = founder_texts()
    differ = sorted(k for k in texts_a if texts_a[k] != texts_b[k])
    rows: dict[str, list[dict]] = {}
    for row in b["alleles"]:
        rows.setdefault(row["category"], []).append(row)
    differ_idx = set()
    for cat, text in differ:
        idx = next(i for i, r in enumerate(rows[cat]) if r["text"] == text)
        differ_idx.add((cat, idx))
    out["founder_texts_differ"] = sorted(f"{c} {i}" for c, i in differ_idx)
    out["differ_equals_listed"] = differ_idx == listed
    print("2. founder texts that differ:", out["founder_texts_differ"], "equal to the list:", out["differ_equals_listed"])

    config = Config(embedding_backend=EmbeddingBackend.NUMPY, embedding_model=MODEL, mandatory_tags=[])
    embedder = Embedder(MODEL)
    phys_a = physiology(path_a, embedder, config)
    phys_b = physiology(path_b, embedder, config)
    logged = json.load(open(path_logged, encoding="utf-8"))

    def flat(d, p=""):
        o = {}
        for k, v in d.items():
            o.update(flat(v, f"{p}{k}.") if isinstance(v, dict) else {f"{p}{k}": v})
        return o

    fa, fb, fl = flat(phys_a), flat(phys_b), flat(logged)
    out["physiology"] = {k: {"logged_first_set": fl.get(k), "A_here": fa[k], "B_here": fb[k],
                             "B_minus_A": round(fb[k] - fa[k], 4)} for k in sorted(fa)}
    out["A_reproduces_logged"] = all(abs(fa[k] - fl[k]) <= 0.0001 for k in fa)
    out["A_max_abs_diff_from_logged"] = max(abs(fa[k] - fl[k]) for k in fa)
    for k, v in out["physiology"].items():
        print(f"  {k:60s} logged {v['logged_first_set']}  A {v['A_here']}  B {v['B_here']}  B-A {v['B_minus_A']:+.4f}")
    print("3. A reproduces the logged values:", out["A_reproduces_logged"],
          "max difference", out["A_max_abs_diff_from_logged"])
    json.dump(out, open(path_out, "w"), indent=1)
    print("wrote", path_out)


main()
