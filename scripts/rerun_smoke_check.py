"""The smoke check of the ALife rerun (paper repo design/rerun-plan-2026-12-12.md,
revision 1, and its amendment 1). Written 2026-12-13.

Run from the BEAR tree the runs use (~/Work/bear-rerun, tag v0.6.2), with
BEAR_FOUNDER_ALLELES set to the founder file, after the smoke job's runs:

    python scripts/rerun_smoke_check.py --tree ~/Work/bear-rerun \
        --log-dir ~/Work/behavioral-genetics-logs-rerun/smoke \
        --manifest runs/manifest-rerun-smoke.jsonl \
        --paper-log-dir ~/Work/behavioral-genetics-logs-final

It checks, and exits non-zero if any check fails:
1. the code: the tree is at the expected commit, and its predator texts and
   founder sentence are the plan's,
2. each smoke run: its manifest entry (commit, clean tree, the four explicit
   options, an unrestarted model server), that it reached its tick limit with no
   failed breeding, and its metadata,
3. the predator queries each run logged, against the hashes of the new texts and
   of the 0.6.1 texts (a run whose predator never comes must log none),
4. inheritance: two founders bred through the simulator's own inheritance, and
   their child bred again, carry no name in any gene copy's tags and no persona,
   and the gated predator copies carry the new gate tags,
5. founders: the founders a run's seed draws are rebuilt offline, in the
   simulator's order, and every founder genome seen in the smoke run, and every
   one seen in the paper's run of the same name (its sentence "is near" read as
   "appears"), must be among them,
and prints each run's fixed physiology beside the paper's, for the register.

Revised 2026-12-13 after the first smoke job (2040). That version failed two
runs without a predator for logging no predator queries, and it compared
founders only with the paper's founders still alive at its first snapshot
(tick 500), so a founder that lived longer in the rerun had nothing to match.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
from pathlib import Path

EXPECTED_COMMIT = "d0b6fd5fafb792ae3452587533e95d20b4e876fa"
PLAN_NEAR = "A predator is attacking, right beside me."
PLAN_FAR = "A predator is approaching, still some distance away."
OLD_NEAR = "A predator is attacking at close range!"
OLD_FAR = "A predator is attacking near!"
QUESTION = "Do I flee, hide, freeze, or rally others to defend?"
SENTENCE_NEW = "It acts on this when a predator appears"
SENTENCE_OLD = "It acts on this when a predator is near"
EXPLICIT = [("--predator-situation", "current"), ("--names-in-match", "off"),
            ("--assay-health", "reset"), ("--retrieval", "current")]

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        failures.append(what)


def qid(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def founder_genomes(log: dict) -> list[dict]:
    """Every distinct generation-0 genome in the log's snapshots."""
    seen, out = set(), []
    for snap in log.get("snapshots", []):
        for c in snap.get("per_creature", []):
            if c.get("generation") != 0:
                continue
            key = json.dumps(c.get("genes", {}), sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(c.get("genes", {}))
    return out


def as_rerun(genes: dict) -> str:
    """A paper founder's genome with its 0.6.1 founder sentence read as 0.6.2's."""
    return json.dumps({k: v.replace(SENTENCE_OLD, SENTENCE_NEW) for k, v in genes.items()},
                      sort_keys=True)


def founder_sequence(ge, meta: dict) -> list[dict]:
    """The founders a run's seed draws, in order, as the simulator draws them
    (app.py, _add_one_creature and _make_creature). All of it comes from one
    stream seeded "founders-<seed>": each founder's genes, a diploid founder's
    second genes, its dominance scores (founder_genome), then six draws for its
    place, mood, heading, life span and energy. Names come from another stream."""
    ge.configure_founder_draw(meta.get("founder_draw", "locus"))
    ge.configure_predator_situation(meta.get("predator_situation", "current"))
    rng = random.Random(f"founders-{meta['seed']}")
    ploidy = meta.get("ploidy", "haploid")

    async def draw() -> list[dict]:
        out = []
        for i in range(int(meta["n_creatures"])):
            genes = await ge.generate_npc_genes(None, rng)
            genes_b = await ge.generate_npc_genes(None, rng) if ploidy != "haploid" else None
            _, expressed = ge.founder_genome(f"F{i}", genes, rng, ploidy=ploidy, genes_b=genes_b)
            for _ in range(6):
                rng.random()
            out.append(expressed)
        return out

    return asyncio.run(draw())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--paper-log-dir", required=True)
    a = ap.parse_args()
    tree = Path(a.tree).expanduser().resolve()
    os.chdir(tree)
    sys.path.insert(0, str(tree))
    from bear.corpus import Corpus  # noqa: F401,E402
    from examples.evolutionary_ecosystem.server import brain, epochs, gene_engine as ge  # noqa: E402

    print("1. The code")
    head = os.popen(f"git -C {tree} rev-parse HEAD").read().strip()
    check(head == EXPECTED_COMMIT, f"the tree is at {EXPECTED_COMMIT[:7]} (found {head[:7]})")
    check(os.popen(f"git -C {tree} status --porcelain").read().strip() == "", "the tree is clean")
    q = brain.PREDATOR_QUERIES["current"]
    check(q[True] == PLAN_NEAR and q[False] == PLAN_FAR, "the current predator texts are the plan's")
    sentences = {k: v[1] for k, v in ge.FOUNDER_CONDITIONS.items() if k in ("predator_defense", "stealth")}
    check(all(s == SENTENCE_NEW for s in sentences.values()),
          f"the founder sentence at predator defense and stealth is \"{SENTENCE_NEW}\" ({sentences})")

    ge.configure_founders_from_env()
    new_ids, old_ids = set(), set()
    for e in epochs.EPOCHS:
        for w in epochs.WEATHER_TYPES:
            ctx = f" [Epoch: {e.name}, Weather: {w}]"
            for t in (PLAN_NEAR, PLAN_FAR):
                new_ids.add(qid(f"{t} {QUESTION}{ctx}"))
            for t in (OLD_NEAR, OLD_FAR):
                old_ids.add(qid(f"{t} {QUESTION}{ctx}"))

    manifest = {}
    for line in Path(a.manifest).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            manifest[row["name"]] = row

    logs = sorted(Path(a.log_dir).glob("*.json"))
    logs = [p for p in logs if not p.name.startswith("server-")]
    check(len(logs) > 0, f"the smoke job left run logs in {a.log_dir} ({len(logs)})")
    for p in logs:
        name = p.stem
        print(f"\n2 and 3. Run {name}")
        row = manifest.get(name)
        check(row is not None, "it is in the smoke manifest")
        if row:
            check(str(row.get("bear_dev_commit", "")).startswith(EXPECTED_COMMIT[:7]),
                  f"manifest commit {str(row.get('bear_dev_commit'))[:7]}")
            check(row.get("tree_clean") in (True, 1, "1", "true"), "manifest: clean tree")
            args = row.get("run_args", [])
            args = args if isinstance(args, list) else str(args).split()
            for opt, val in EXPLICIT:
                check(any(args[i] == opt and args[i + 1] == val for i in range(len(args) - 1)),
                      f"run arguments carry {opt} {val}")
            ms = row.get("model_server", {})
            check(ms.get("restarted") in (False, 0, "false") and ms.get("before") == ms.get("after"),
                  "the model server was not restarted or replaced")
        stdout = p.with_suffix(".stdout")
        text = stdout.read_text(encoding="utf-8", errors="replace") if stdout.exists() else ""
        check("Tick limit" in text and "reached" in text, "it reached its tick limit")
        check("Breeding failed" not in text, "no breeding failed")
        log = json.loads(p.read_text(encoding="utf-8"))
        meta = log.get("metadata", {})
        if "predator_situation" in meta:
            check(meta["predator_situation"] == "current", "metadata: predator_situation current")
        for key, val in (("names_in_match", "off"), ("assay_health", "reset")):
            if key in meta:
                check(str(meta[key]).lower() in (val, "false" if val == "off" else val),
                      f"metadata: {key} {meta[key]}")
        n_new = n_old = n_other = 0
        for act in log.get("action_log", []):
            for chk, rec in (act.get("checks") or {}).items():
                if chk != "danger" or not rec.get("query"):
                    continue
                if rec["query"] in new_ids:
                    n_new += 1
                elif rec["query"] in old_ids:
                    n_old += 1
                else:
                    n_other += 1
        interval = float((meta.get("sim_params") or {}).get("predator_interval", 0) or 0)
        if interval >= 1e8:
            check(n_new == 0 and n_old == 0 and n_other == 0,
                  f"no predator comes, and no danger queries were logged "
                  f"({n_new} new, {n_old} 0.6.1, {n_other} other)")
        else:
            check(n_new > 0 and n_old == 0 and n_other == 0,
                  f"danger queries: {n_new} with the new texts, {n_old} with the 0.6.1 texts, "
                  f"{n_other} other")
        seq = founder_sequence(ge, meta)
        drawn = {json.dumps(g, sort_keys=True) for g in seq}
        ours = founder_genomes(log)
        m_ours = sum(json.dumps(g, sort_keys=True) in drawn for g in ours)
        check(len(ours) > 0 and m_ours == len(ours),
              f"founders: {m_ours} of the {len(ours)} founder genomes seen in the run are among "
              f"the {len(seq)} its seed draws")
        paper = Path(a.paper_log_dir) / f"{name}.json"
        if paper.exists():
            plog = json.loads(paper.read_text(encoding="utf-8"))
            theirs = founder_genomes(plog)
            m_theirs = sum(as_rerun(g) in drawn for g in theirs)
            check(len(theirs) > 0 and m_theirs == len(theirs),
                  f"founders: {m_theirs} of the {len(theirs)} founder genomes seen in the paper's "
                  f"{name} are among them, its \"is near\" read as \"appears\"")
            both = {json.dumps(g, sort_keys=True) for g in ours} | {as_rerun(g) for g in theirs}
            print(f"  founders seen in either run: {len(both)} of {len(seq)}")
            print(f"  physiology, rerun: {meta.get('physiology_values')}")
            print(f"  physiology, paper: {plog.get('metadata', {}).get('physiology_values')}")
        else:
            check(False, f"the paper's log {paper} exists to compare founders")

    print("\n4. Inheritance, under the runs' settings")
    ge.configure_names_in_match(False)
    ge.configure_predator_situation("current")
    rng = random.Random(1)

    async def breed():
        names = ["Alder", "Birch", "Cedar", "Dogwood", "Elm"]
        found = {}
        for n in names[:3]:
            g = await ge.generate_npc_genes(None, rng)
            found[n] = (ge.build_corpus(n, g), g)
        out = []
        for ploidy in ("haploid", "diploid_dominant"):
            (ca, ga), (cb, gb), (cc, gc) = found["Alder"], found["Birch"], found["Cedar"]
            c1, g1 = await ge.inherit_genome((ca, cb), (ga, gb), ("Alder", "Birch"), "Dogwood",
                                             recombination="locus", ploidy=ploidy,
                                             mutation_rate=0.0, llm=None, rng=rng)
            c2, g2 = await ge.inherit_genome((c1, cc), (g1, gc), ("Dogwood", "Cedar"), "Elm",
                                             recombination="locus", ploidy=ploidy,
                                             mutation_rate=0.0, llm=None, rng=rng)
            out.append((ploidy, found, c1, c2))
        return names, out

    names, bred = asyncio.run(breed())
    lowered = {n.lower() for n in names}
    for ploidy, found, c1, c2 in bred:
        for label, corpus in (("child", c1), ("grandchild", c2)):
            insts = list(corpus)
            bad = [i.id for i in insts
                   if lowered & {t.lower() for t in list(i.tags) + list(getattr(i.scope, "tags", []) or [])}]
            persona = [i.id for i in insts if getattr(i.type, "value", i.type) == "persona"]
            check(not bad, f"{ploidy} {label}: no name in any copy's tags ({len(insts)} copies, {len(bad)} with a name)")
            check(not persona, f"{ploidy} {label}: no persona entry ({len(persona)})")
            gated = {t for i in insts for t in getattr(i.scope, "tags", []) or []
                     if t in ("predator_far", "predator_near", "flee", "rally")}
            check(gated == {"predator_far", "predator_near"}, f"{ploidy} {label}: gate tags {sorted(gated)}")
    # The detector itself: with names switched on, it must find them.
    ge.configure_names_in_match(True)
    _, bred_on = asyncio.run(breed())
    ge.configure_names_in_match(False)
    found_on = sum(1 for _, _, c1, _ in bred_on for i in c1
                   if lowered & {t.lower() for t in list(i.tags) + list(getattr(i.scope, "tags", []) or [])})
    check(found_on > 0, f"control: with names on, the detector finds them ({found_on} copies)")
    g = bred[0][1]["Alder"][1]
    for locus in ("predator_defense", "stealth"):
        t = g.get(locus, "")
        has_own = t.count("[!on(") > 1 or (t.count("[!on(") == 1 and SENTENCE_NEW not in t)
        check(SENTENCE_NEW in t or has_own, f"founder {locus} carries the new sentence or its own condition")
        check(SENTENCE_OLD not in t, f"founder {locus} does not carry \"{SENTENCE_OLD}\"")

    print(f"\n{'PASSED' if not failures else 'FAILED'}: {len(failures)} check(s) failed")
    for f in failures:
        print(f"  - {f}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
