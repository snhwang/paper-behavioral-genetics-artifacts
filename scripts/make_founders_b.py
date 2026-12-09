#!/usr/bin/env python3
"""Configuration B's founder file, for the H2 runs of amendment 6.

Configuration B is the founder file of the first set (founders_reviewed.json)
with 12 alleles reworded: draft 6 of H2 stage 1 (paper repo
design/h2-stage1/b_draft_v6.json, commit 4b76adb), which Scott approved on
7 Dec 2026 ("ok. proceed", stage 2 of design/h2-choice-proposal-2026-11-26.md).
Nothing else changes. The simulator reads only each row's "text" (the gene
bank's allele) and "interpreted" (the text founders carry), so a changed row
gets the draft's text as "interpreted", keeps the first set's text under
"configuration_b.a_interpreted", and has "markers_after" set to the markers of
its new text. The draft is keyed by an allele's position among its locus's
rows, as stage 1 keyed it.

The file is written as founders_reviewed.json is (two-space indent, UTF-8,
LF, a final newline), so its diff against that file shows only the changes.

Usage: python scripts/make_founders_b.py DRAFT.json [--out founders/founders_B.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "founders" / "founders_reviewed.json"
MARKER = re.compile(r"\[![^\]]+\]")


def lf_sha256(path: Path) -> str:
    """The sha256 of the file as git stores it (LF endings)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("draft", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "founders" / "founders_B.json")
    a = ap.parse_args()

    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    draft = json.loads(a.draft.read_text(encoding="utf-8"))
    by_cat: dict[str, list[dict]] = {}
    for row in data["alleles"]:
        by_cat.setdefault(row["category"], []).append(row)

    changed = []
    for cat, edits in draft.items():
        if cat.startswith("_"):
            continue
        for index, new in sorted(edits.items(), key=lambda kv: int(kv[0])):
            row = by_cat[cat][int(index)]
            assert all(not s.startswith("fallback[") for s in row["sources"]), (cat, index, row["sources"])
            row["configuration_b"] = {"a_interpreted": row["interpreted"], "draft": 6}
            row["interpreted"] = new
            row["markers_after"] = MARKER.findall(new)
            changed.append({"category": cat, "index": int(index), "sources": row["sources"]})

    data["configuration_b"] = {
        "what": "Configuration B for H2 (amendment 6 of the final-runs plan): the first set's founder file "
                "with the alleles listed here reworded. Nothing else differs.",
        "from": "founders/founders_reviewed.json",
        "from_sha256": lf_sha256(SOURCE),
        "draft": "paper-behavioral-genetics-ALife design/h2-stage1/b_draft_v6.json (commit 4b76adb)",
        "draft_sha256": lf_sha256(a.draft),
        "approved": "Scott, 7 Dec 2026, \"ok. proceed\", after reviewing draft 6 "
                    "(design/h2-stage1/review-B-draft6.md), stage 2 of design/h2-choice-proposal-2026-11-26.md",
        "changed": changed,
    }
    a.out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {a.out}: {len(changed)} alleles changed, sha256 {lf_sha256(a.out)}")


if __name__ == "__main__":
    main()
