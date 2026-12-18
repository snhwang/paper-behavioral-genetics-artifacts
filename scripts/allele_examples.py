#!/usr/bin/env python3
"""Alleles as logged: three examples chosen by a fixed rule, for a table in the paper.

Written 2026-12-18 under ALife design/allele-examples-plan-2026-12-18.md. A
review (ALife design/review-1ea2a87-2026-12-18.md, item A1) noted that the paper
says its genes can be read but prints almost none. Scott, 18 Dec 2026: "1 yes".
No language model and no encoder. Every score is read as the runs logged it or
as job 2245 measured it for the founders.

The rule, fixed in the plan before any log went through this script:

A. Conserve. In the H3 set's cell with the conserve rule and predation, seeds in
   order from 1, the first mutation in log order with all of:
   - real genome, locus predator_defense;
   - the parent is a founder allele (its id is carried by a creature of
     generation 0 in the same log) and matches exactly one predator-defense
     allele of the founder file;
   - an action marker whose placement in that founder allele has a meaning
     score of at least 0.60 (job 2245) and whose placement in the mutant has a
     meaning score below 0.60 (the mutation record);
   - the texts of parent and mutant are in the log.
B. Interpret. In the cell with the interpret rule and predation, seeds in order
   from 1, the first mutation in log order with all of:
   - real genome, locus predator_defense;
   - the parent is a founder allele, as in A;
   - the parent carries [!on(danger)] and the mutant does not;
   - the texts of parent and mutant are in the log.
C. The worded pair. The first of the ten worded pairs, in the order of
   crosses.json, whose heterozygote acts differently with a distant and with a
   close predator. Its two worded alleles are printed as approved.

A founder allele in a log carries its founder sentence and its markers placed
by clause. It is matched to the founder file by its words alone: markers and
founder sentences removed, case and punctuation ignored.

Usage:
  python allele_examples.py --log-dir DIR --founders founders/founders_reviewed.json \
      --misregulation results-rerun/founders/founder_misregulation.json \
      --worded founders/h4_worded_alleles.json --crosses results-rerun/h4/crosses.json \
      --out results-rerun/examples/allele_examples.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

PLAN = "ALife design/allele-examples-plan-2026-12-18.md"
LOCUS = "predator_defense"
THRESHOLD = 0.60
SEEDS = range(1, 31)
MARKER = re.compile(r"\[![a-z_]+(?:\([^)]*\))?\]")
# The founder sentences of the runs' code and of the earlier code (see
# mutation_direction.py). Only their words are removed, so either form matches.
FOUNDER_SENTENCE = re.compile(
    r"It acts on this when (?:a predator (?:appears|is near)|the weather turns harsh|hungry"
    r"|a partner is ready to mate)\s*\.?", re.I)
GENOMES = ("genotype", "shadow_genotype")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def words(text: str) -> str:
    t = FOUNDER_SENTENCE.sub(" ", MARKER.sub(" ", text))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t.lower()).split())


def is_action(marker: str) -> bool:
    return not marker.startswith("[!on(")


def records(log: dict) -> list[dict]:
    return (log.get("death_log") or []) + ((log.get("final") or {}).get("survivors") or [])


def texts_and_founders(log: dict) -> tuple[dict[str, str], set[str]]:
    text, founders = {}, set()
    for r in records(log):
        for key in GENOMES:
            for copies in (r.get(key) or {}).values():
                for a in copies or []:
                    if a.get("id") and a.get("text") is not None:
                        text[a["id"]] = a["text"]
                        if r.get("generation") == 0 and key == "genotype":
                            founders.add(a["id"])
    return text, founders


def founder_rows(path: Path) -> list[dict]:
    """The founder file's predator-defense rows, with their index within the locus."""
    rows = json.loads(path.read_text(encoding="utf-8"))["alleles"]
    out, i = [], 0
    for r in rows:
        if r["category"] == LOCUS:
            out.append({"index": i, "text": r["text"], "sources": r.get("sources"), "words": words(r["text"])})
            i += 1
    return out


def founder_meaning(path: Path) -> dict[tuple[int, str], float]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {(p["index"], p["marker"]): p["meaning"] for p in d["per_placement"]
            if p["category"] == LOCUS and p["meaning"] is not None}


def match_founder(text: str, rows: list[dict]) -> dict | None:
    hits = [r for r in rows if r["words"] == words(text)]
    return hits[0] if len(hits) == 1 else None


def pick(log_dir: Path, mode: str, test, rows, meaning) -> dict | None:
    for seed in SEEDS:
        path = log_dir / f"h3-{mode}-pred-s{seed}.json"
        if not path.exists():
            raise SystemExit(f"missing log {path}")
        log = json.loads(path.read_text(encoding="utf-8"))
        if (log.get("metadata") or {}).get("marker_mode") != mode:
            raise SystemExit(f"{path.name} is not a {mode} log")
        text, founders = texts_and_founders(log)
        for n, m in enumerate(log.get("mutation_log") or []):
            if m.get("genome", "real") != "real" or m.get("locus") != LOCUS:
                continue
            if m.get("from") not in founders:
                continue
            t0, t1 = text.get(m.get("from")), text.get(m.get("to"))
            if t0 is None or t1 is None:
                continue
            row = match_founder(t0, rows)
            if row is None:
                continue
            why = test(m, row, meaning)
            if why is None:
                continue
            return {"log": path.name, "log_sha256": sha256(path), "seed": seed,
                    "mutation_index": n, "mutation": m,
                    "founder_file_index": row["index"], "founder_file_sources": row["sources"],
                    "founder_file_text": row["text"],
                    "parent_text": t0, "mutant_text": t1, "why": why}
    return None


def conserve_test(m, row, meaning):
    out = []
    for p in m.get("placements") or []:
        mk, score = p.get("marker"), p.get("meaning")
        if mk is None or score is None or not is_action(mk):
            continue
        before = meaning.get((row["index"], mk))
        if before is not None and before >= THRESHOLD and score < THRESHOLD:
            out.append({"marker": mk, "founder_meaning": before, "mutant_meaning": score})
    return out or None


def interpret_test(m, row, meaning):
    before, after = m.get("markers_before") or [], m.get("markers_after") or []
    if "[!on(danger)]" in before and "[!on(danger)]" not in after:
        return {"lost": "[!on(danger)]",
                "gained": sorted(set(after) - set(before)),
                "lost_all": sorted(set(before) - set(after))}
    return None


def worded_pair(worded: Path, crosses: Path) -> dict | None:
    w = json.loads(worded.read_text(encoding="utf-8"))
    by_id = {a["id"]: a for a in w["flee"] + w["rally"]}
    rows = json.loads(crosses.read_text(encoding="utf-8"))["worded_pairs"]["rows"]
    for r in sorted(rows, key=lambda r: (r["pair"], r["order"])):
        d = r["decided"]
        if d.get("predator_near") != d.get("predator_far"):
            same = [x for x in rows if x["pair"] == r["pair"]]
            return {"pair": r["pair"],
                    "decided": {x["order"]: {"predator_far": x["decided"].get("predator_far"),
                                             "predator_near": x["decided"].get("predator_near")}
                                for x in same},
                    "flee": {k: by_id[r["flee"]][k] for k in ("key", "id", "founder_id", "founder_text", "text")},
                    "rally": {k: by_id[r["rally"]][k] for k in ("key", "id", "founder_id", "founder_text", "text")}}
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--founders", type=Path, required=True)
    ap.add_argument("--misregulation", type=Path, required=True)
    ap.add_argument("--worded", type=Path, required=True)
    ap.add_argument("--crosses", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    rows = founder_rows(a.founders)
    meaning = founder_meaning(a.misregulation)
    result = {
        "script": "allele_examples.py",
        "script_sha256": sha256(Path(__file__)),
        "plan": PLAN,
        "inputs": {k: {"path": str(p), "sha256": sha256(p)} for k, p in
                   (("founders", a.founders), ("misregulation", a.misregulation),
                    ("worded", a.worded), ("crosses", a.crosses))},
        "log_dir": str(a.log_dir),
        "threshold": THRESHOLD,
        "A_conserve": pick(a.log_dir, "conserve", conserve_test, rows, meaning),
        "B_interpret": pick(a.log_dir, "interpret", interpret_test, rows, meaning),
        "C_worded_pair": worded_pair(a.worded, a.crosses),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for k in ("A_conserve", "B_interpret", "C_worded_pair"):
        v = result[k]
        if v is None:
            print(f"{k}: none found")
        elif k == "C_worded_pair":
            print(f"{k}: pair {v['pair']}, {v['flee']['key']} x {v['rally']['key']}")
        else:
            print(f"{k}: {v['log']} mutation {v['mutation_index']}, founder row {v['founder_file_index']}, {v['why']}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
