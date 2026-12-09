#!/usr/bin/env python3
"""H4 controlled crosses, rerun under amendment 2 of the final-runs plan.

Written 2026-11-21. The plan is paper-behavioral-genetics-ALife/design/
final-runs-plan.md (d641daad) with amendments 1 and 2. Amendment 2 says why
this exists and how each part is read.

Why. The first H4 run (Slurm job 58) used bear-dev's analysis/crosses.py as
the README gives it. That script never turns template defaults off, and they
are on by default (brain.TEMPLATE_DEFAULTS). The 42 runs had them off, and the
paper says they are off everywhere. Also, the pairs analysis names its two
heterozygotes "H<i>-flee_first" and "H<i>-rally_first". A creature's name is
embedded with each of its genes, so allele order and name were confounded, and
those two names contain the words under test.

This script changes no bear-dev code. It loads crosses.py from the pinned
worktree (tag alife-final-runs) and calls its own functions, after calling
brain.configure_template_defaults(False), which is all that the simulator's
--template-defaults off does.

Part A. The crosses exactly as crosses.py runs them (dominant, tied, pairs),
with template defaults off. Same seeds, so the same F2 genotypes as job 58.
Part B. The ten tied pairs in both allele orders, each pair under one name for
both orders ("H<i>"). Order is the only difference.
Part C. The ten tied pairs in one order (flee first) under 22 names: the two
names of part A, and 20 founder names taken from a final run's log, which the
language model wrote. Name is the only difference.

Usage (on dgx1):
  BEAR_TREE=~/Work/bear-dev-alife BEAR_FOUNDER_ALLELES=.../founders_reviewed.json \\
  HF_HUB_OFFLINE=1 $PY scripts/h4_crosses_rerun.py --out results-final/h4-rerun \\
      --names-from $LOG_DIR/h12-std-hap-s1.json --previous results-final/h4/crosses.json
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_settings  # noqa: E402

PREDATOR = ("predator_near", "predator_far")


def load(bear_tree: Path):
    """The pinned simulator modules, with template defaults off."""
    os.chdir(bear_tree)
    sys.path.insert(0, str(bear_tree))
    from examples.evolutionary_ecosystem.server import brain, gene_engine as ge
    brain.configure_template_defaults(False)
    assert brain.TEMPLATE_DEFAULTS is False
    # Public BEAR 0.6.1 needs three options to behave as the tag did (release_settings.py).
    print(f"bear tree: {release_settings.apply(ge, brain)}", flush=True)
    path = bear_tree / "examples/evolutionary_ecosystem/analysis/crosses.py"
    spec = importlib.util.spec_from_file_location("alife_crosses", path)
    crosses = importlib.util.module_from_spec(spec)
    sys.modules["alife_crosses"] = crosses
    spec.loader.exec_module(crosses)
    assert crosses.brain is brain, "crosses.py must use the brain module that was configured"
    return brain, ge, crosses


def founder_names(log_path: Path, n: int) -> list[str]:
    """The first ``n`` founder names of a run, in alphabetical order."""
    log = json.loads(log_path.read_text(encoding="utf-8"))
    records = (log.get("death_log") or []) + ((log.get("final") or {}).get("survivors") or [])
    names = sorted({r["name"] for r in records if r.get("generation", 0) == 0})
    if len(names) < n:
        raise SystemExit(f"{log_path} has {len(names)} founder names, {n} needed")
    return names[:n]


def decided(row: dict) -> tuple[str, str]:
    return tuple(row["decided"][s] for s in PREDATOR)


def summarize_b(rows: list[dict], n_pairs: int, wilson) -> dict:
    per_pair, situational, order_dependent = {}, 0, 0
    for i in range(n_pairs):
        by_order = {r["order"]: decided(r) for r in rows if r["pair"] == i}
        sit = all(set(d) == {"flee", "rally"} for d in by_order.values())
        dep = len(set(by_order.values())) > 1
        situational += sit
        order_dependent += dep
        per_pair[i] = {"decided (near, far)": by_order, "situational_both_orders": sit, "order_dependent": dep}
    return {"n_pairs": n_pairs, "situational_both_orders": situational,
            "situational_ci95": wilson(situational, n_pairs),
            "order_dependent": order_dependent, "order_dependent_ci95": wilson(order_dependent, n_pairs),
            "pairs": per_pair}


def summarize_c(rows: list[dict], n_pairs: int, test_names: int, wilson) -> dict:
    per_pair, name_dependent, test_differ, minority = {}, 0, 0, []
    for i in range(n_pairs):
        mine = [r for r in rows if r["pair"] == i]
        test, run = mine[:test_names], mine[test_names:]
        counts = {s: dict(Counter(r["decided"][s] for r in run)) for s in PREDATOR}
        dep = any(len(c) > 1 for c in counts.values())
        diff = len({decided(r) for r in test}) > 1
        name_dependent += dep
        test_differ += diff
        minority += [(len(run) - max(c.values())) / len(run) for c in counts.values()]
        per_pair[i] = {"run names, deciding allele": counts, "name_dependent": dep,
                       "test names (flee_first, rally_first)": [decided(r) for r in test],
                       "test_names_differ": diff}
    return {"n_pairs": n_pairs, "run_names": len(rows) // n_pairs - test_names,
            "name_dependent": name_dependent, "name_dependent_ci95": wilson(name_dependent, n_pairs),
            "mean_minority_share": sum(minority) / len(minority),
            "test_names_differ": test_differ, "pairs": per_pair}


def compare(previous: dict, now: dict) -> dict:
    out = {}
    for cross in ("dominant", "tied"):
        p, n = previous["crosses"][cross]["summary"], now["crosses"][cross]["summary"]
        out[cross] = {
            "genotypes_same": p["genotypes"] == n["genotypes"],
            "predator_counts_same": all(p["phenotypes"][s]["counts"] == n["phenotypes"][s]["counts"]
                                        for s in PREDATOR),
            "other_situations": {s: {"job 58": p["phenotypes"][s]["counts"], "now": n["phenotypes"][s]["counts"]}
                                 for s in p["phenotypes"] if s not in PREDATOR}}
    out["pairs"] = {"job 58": previous["pairs"]["situational"], "now": now["pairs"]["situational"],
                    "rows_same": [decided(a) == decided(b)
                                  for a, b in zip(previous["pairs"]["rows"], now["pairs"]["rows"])]}
    return out


async def run(a, ge, crosses) -> tuple[dict, dict]:
    # Part A: crosses.py's own run, unchanged.
    # The release's crosses.py reads --physiology. The tag's crosses never set
    # physiology, which is the release's "genetic".
    release_args = {"physiology": "genetic"} if release_settings.is_release(ge) else {}
    args = argparse.Namespace(seed=a.seed, background_seed=a.background_seed, n_f2=a.n_f2,
                              max_pairs=a.max_pairs, embedding_model=a.embedding_model, **release_args)
    part_a = await crosses.main_async(args)
    part_a["metadata"]["template_defaults"] = "off"

    background = await ge.generate_npc_genes(None, random.Random(a.background_seed))
    flees, rallies = crosses.test_alleles()
    pairs = [(f, r) for f in flees for r in rallies][:a.max_pairs]
    ploidy = crosses.PLOIDY["tied"]
    rng = random.Random(a.seed)
    names = founder_names(a.names_from, a.n_names)
    with tempfile.TemporaryDirectory() as cache_dir:
        assay = crosses.Assayer(a.embedding_model, cache_dir)

        async def het(i: int, flee: str, rally: str, order: str, name: str) -> dict:
            pf = crosses.parent(f"F{i}", background, flee, 0.5)
            pr = crosses.parent(f"R{i}", background, rally, 0.5)
            first, second = (pf, pr) if order == "flee_first" else (pr, pf)
            child = await crosses.offspring(first, second, name, ploidy, rng)
            rec = crosses.record(child, "F1", assay(child, ploidy), flee, rally)
            return {"pair": i, "order": order, "flee": ge.allele_id(flee),
                    "rally": ge.allele_id(rally), **rec}

        rows_b = [await het(i, f, r, order, f"H{i}")
                  for i, (f, r) in enumerate(pairs) for order in ("flee_first", "rally_first")]
        rows_c = [await het(i, f, r, "flee_first", name)
                  for i, (f, r) in enumerate(pairs)
                  for name in [f"H{i}-flee_first", f"H{i}-rally_first", *names]]
    extra = {
        "metadata": {"template_defaults": "off", "names_from": str(a.names_from), "run_names": names,
                     "seed": a.seed, "background_seed": a.background_seed},
        "B same name, both orders": {"summary": summarize_b(rows_b, len(pairs), crosses.wilson), "rows": rows_b},
        "C one order, many names": {"summary": summarize_c(rows_c, len(pairs), 2, crosses.wilson), "rows": rows_c},
    }
    return part_a, extra


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--names-from", type=Path, required=True, dest="names_from",
                    help="A final run's log. Its first founder names, sorted, are the run names of part C.")
    ap.add_argument("--n-names", type=int, default=20, dest="n_names")
    ap.add_argument("--previous", type=Path, default=None, help="Job 58's crosses.json, to compare with.")
    ap.add_argument("--n-f2", type=int, default=200, dest="n_f2")
    ap.add_argument("--seed", type=int, default=20261003)
    ap.add_argument("--background-seed", type=int, default=0, dest="background_seed")
    ap.add_argument("--max-pairs", type=int, default=None, dest="max_pairs")
    ap.add_argument("--embedding-model", default="BAAI/bge-base-en-v1.5", dest="embedding_model")
    a = ap.parse_args()
    a.out, a.names_from = a.out.resolve(), a.names_from.resolve()
    previous = json.loads(a.previous.resolve().read_text(encoding="utf-8")) if a.previous else None

    bear_tree = Path(os.environ.get("BEAR_TREE") or sys.exit("set BEAR_TREE")).resolve()
    _, ge, crosses = load(bear_tree)
    part_a, extra = asyncio.run(run(a, ge, crosses))
    if previous is not None:
        extra["A against job 58"] = compare(previous, part_a)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "crosses.json").write_text(json.dumps(part_a, indent=1), encoding="utf-8")
    (a.out / "pairs_names.json").write_text(json.dumps(extra, indent=1), encoding="utf-8")

    print("== Part A. The crosses, template defaults off")
    crosses.report(part_a)
    if previous is not None:
        c = extra["A against job 58"]
        for cross in ("dominant", "tied"):
            print(f"  {cross}: same F2 genotypes as job 58: {c[cross]['genotypes_same']}, "
                  f"same counts in the predator situations: {c[cross]['predator_counts_same']}")
        print(f"  pairs: {sum(c['pairs']['rows_same'])} of {len(c['pairs']['rows_same'])} heterozygotes decide as in job 58")
    b = extra["B same name, both orders"]["summary"]
    print("== Part B. Same name, both orders")
    print(f"  situational in both orders: {b['situational_both_orders']}/{b['n_pairs']}, 95% CI {b['situational_ci95']}")
    print(f"  order changes the deciding allele: {b['order_dependent']}/{b['n_pairs']}, 95% CI {b['order_dependent_ci95']}")
    for i, p in b["pairs"].items():
        print(f"    pair {i}: {p['decided (near, far)']}")
    c = extra["C one order, many names"]["summary"]
    print(f"== Part C. One order, {c['run_names']} run names")
    print(f"  a run name changes the deciding allele: {c['name_dependent']}/{c['n_pairs']}, 95% CI {c['name_dependent_ci95']}")
    print(f"  mean share of names in the minority: {c['mean_minority_share']:.3f}")
    print(f"  the two test names decide differently: {c['test_names_differ']}/{c['n_pairs']}")
    for i, p in c["pairs"].items():
        print(f"    pair {i}: {p['run names, deciding allele']}  test names {p['test names (flee_first, rally_first)']}")


if __name__ == "__main__":
    main()
