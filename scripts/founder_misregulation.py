#!/usr/bin/env python3
"""The founders' misregulation: how well each founder allele's words mean its markers.

Written 2026-12-09 under ALife design/untraced-numbers-plan-2026-12-09.md
(sha256 66340df5), approved by Scott on 9 Dec ("1. run it"). Table 11's caption
and Section 5.7 compare the misregulation of mutated alleles with the founders'.
The founders' value came from pilot P7 (7 Oct), at an earlier commit and with
other founders. This script measures it for the founders of the reported runs,
with the code of the runs, at the tree it is given. No language model.

For each of the 86 alleles of the founder file (the gait locus left out, as in
Section 4.3), built as founders carry it (ge.load_founder_alleles, then
ge._founder):
- the prose is the allele with its markers stripped (ge._strip_markers), as
  mutation hands the model,
- the source is the allele itself,
- the markers are placed by the runs' conserve rule (ge._place, which calls
  bear.marker_code.place_markers), with the runs' encoder
  (BAAI/bge-base-en-v1.5, built as the app builds it), and the meaning score of
  each is read as the runs logged it (rounded to 4 places).
This is the measure h5_analysis.py reads from the placements of mutated alleles,
applied to alleles that never mutated. As there, a placement is misregulated if
its meaning score is below 0.60, and markers that begin "[!on(" are conditions,
all others action markers. ge._place records placements only for the op
"mutate", so it is called with that op. Nothing is mutated.

The encoder runs on the CPU here. The runs placed markers on dgx1's GPU, so a
score may differ in its last places. The output counts the scores within 0.005
of 0.60, which are the only ones such a difference could move across it.

Usage: python founder_misregulation.py TREE FOUNDERS.json OUT.json [--rerun]
TREE is a bear-dev tree (the tag alife-final-runs) or the BEAR 0.6.1 release
candidate. On the release, scripts/release_settings.py sets its three options.

--rerun (added 2026-12-15 for the rerun on BEAR 0.6.2, ALife
design/rerun-plan-2026-12-12.md) sets the rerun's settings instead
(release_settings.apply_rerun). The one that changes placement is the
predator situation: amendment 1A of that plan makes the founder condition
sentence of the predator-defense and stealth alleles "It acts on this when a
predator appears", so the founders' condition placements are measured again.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

tree, path_founders, path_out = sys.argv[1:4]
RERUN_MODE = "--rerun" in sys.argv[4:]
path_founders, path_out = os.path.abspath(path_founders), os.path.abspath(path_out)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["BEAR_MARKER_MODE"] = "conserve"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_settings  # noqa: E402
tree = os.path.realpath(tree)
sys.path.insert(0, tree)
os.chdir(tree)

from bear.retriever import Embedder  # noqa: E402
from examples.evolutionary_ecosystem.server import brain, gene_engine as ge  # noqa: E402

assert os.path.realpath(ge.__file__).startswith(tree), ge.__file__
if RERUN_MODE:
    release_settings.apply_rerun(ge, brain)
    WHICH = "rerun"
else:
    WHICH = release_settings.apply(ge, brain)
SETTINGS = release_settings.settings(ge, brain)

PLAN = "ALife design/untraced-numbers-plan-2026-12-09.md (sha256 66340df5)"
MODEL = "BAAI/bge-base-en-v1.5"
MISREGULATED = 0.60       # as h5_analysis.py
NEAR = 0.005
LEFT_OUT = ge.MOVEMENT_CATEGORY


def kind(marker: str) -> str:
    return "condition" if marker.startswith("[!on(") else "action"   # as h5_analysis.py


def summary(scores: list[float]) -> dict:
    if not scores:
        return {"placements": 0}
    low = sum(s < MISREGULATED for s in scores)
    return {
        "placements": len(scores),
        "misregulated": low,
        "share_misregulated": low / len(scores),
        "median_meaning": statistics.median(scores),
        "within_0.005_of_0.60": sum(abs(s - MISREGULATED) < NEAR for s in scores),
    }


def main() -> None:
    ge.configure_founder_alleles(ge.load_founder_alleles(path_founders), source={"path": path_founders})
    ge.configure_marker_placement(Embedder(MODEL))
    rows = json.load(open(path_founders, encoding="utf-8"))["alleles"]
    index: Counter = Counter()
    placements, no_markers, alleles = [], 0, 0
    for r in rows:
        cat = r["category"]
        i = index[cat]
        index[cat] += 1
        if cat == LEFT_OUT:
            continue
        alleles += 1
        founder = ge._founder(r["text"], cat)
        prose = ge._strip_markers(founder)
        placed = ge._place("mutate", cat, prose, founder)
        recorded = ge._PLACEMENTS.pop(placed, [])
        if not recorded:
            no_markers += 1
        for p in recorded:
            placements.append({"category": cat, "index": i, "marker": p["marker"], "kind": kind(p["marker"]),
                               "meaning": p["meaning"], "fit": p["fit"], "source": p["source"]})
    scored = [p for p in placements if p["meaning"] is not None]
    result = {
        "script": "founder_misregulation.py",
        "plan": PLAN,
        "file": os.path.basename(path_founders),
        "sha256": hashlib.sha256(Path(path_founders).read_bytes()).hexdigest(),
        "tree": WHICH,
        "settings": SETTINGS,
        "encoder": MODEL,
        "device": "cpu",
        "threshold": MISREGULATED,
        "left_out": LEFT_OUT,
        "alleles": alleles,
        "alleles_without_markers": no_markers,
        "placements_without_meaning_score": len(placements) - len(scored),
        "summary": {k: summary([p["meaning"] for p in scored if p["kind"] == k]) for k in ("action", "condition")},
        "by_marker": {m: summary([p["meaning"] for p in scored if p["marker"] == m])
                      for m in sorted({p["marker"] for p in scored})},
        "per_placement": placements,
    }
    os.makedirs(os.path.dirname(path_out), exist_ok=True)
    with open(path_out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"tree {tree} ({WHICH})")
    print(f"{result['file']} (sha256 {result['sha256'][:8]}): {alleles} alleles, {no_markers} without markers, "
          f"{len(placements)} placements, {len(placements) - len(scored)} without a meaning score")
    for k, s in result["summary"].items():
        print(f"  {k}: {s}")
    print(f"wrote {path_out}")


if __name__ == "__main__":
    main()
