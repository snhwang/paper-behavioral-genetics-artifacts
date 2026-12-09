#!/usr/bin/env python3
"""List every place where two JSON files hold different values.

Written 2026-12-06 for the release check (ALife design/
release-check-plan-2026-12-06.md, sha256 5ed7f991), which lists differences
"by file and field". Key order is ignored, as in same_json.py. Values must be
equal exactly, with no tolerance. Exit 0 if nothing differs, 1 otherwise.

Usage: python scripts/json_diff.py COMMITTED.json NEW.json [--max 50]
"""

from __future__ import annotations

import argparse
import json


def walk(a, b, path: str, out: list[tuple[str, str]]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p = f"{path}.{k}"
            if k not in a:
                out.append((p, f"only in the new file: {short(b[k])}"))
            elif k not in b:
                out.append((p, f"only in the committed file: {short(a[k])}"))
            else:
                walk(a[k], b[k], p, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"length {len(a)} committed, {len(b)} new"))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
    elif a != b or type(a) is not type(b):
        if not (isinstance(a, float) and isinstance(b, float) and a != a and b != b):  # NaN equals NaN here
            out.append((path, f"committed {short(a)}, new {short(b)}"))


def short(v) -> str:
    s = json.dumps(v)
    return s if len(s) <= 120 else s[:117] + "..."


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("committed")
    ap.add_argument("new")
    ap.add_argument("--max", type=int, default=50, help="How many differences to print.")
    a = ap.parse_args()
    with open(a.committed, encoding="utf-8") as f:
        x = json.load(f)
    with open(a.new, encoding="utf-8") as f:
        y = json.load(f)
    out: list[tuple[str, str]] = []
    walk(x, y, "$", out)
    if not out:
        print(f"same values: {a.new}")
        return
    print(f"{len(out)} differences: {a.committed} against {a.new}")
    for p, d in out[: a.max]:
        print(f"  {p}: {d}")
    if len(out) > a.max:
        print(f"  ... and {len(out) - a.max} more")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
