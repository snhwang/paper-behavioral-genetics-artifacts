#!/usr/bin/env python3
"""Compare two CSV tables cell by cell, leaving out named columns.

Written 2026-12-06 for the release check (ALife design/
release-check-plan-2026-12-06.md, sha256 5ed7f991). name_effect.py writes each
run's wall time in a column named "seconds", which differs on every run, so
that column is left out. Every other cell must be equal as text. Exit 0 if
nothing differs, 1 otherwise, listing the differences.

Usage: python scripts/csv_same.py COMMITTED.csv NEW.csv --ignore seconds
"""

from __future__ import annotations

import argparse
import csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("committed")
    ap.add_argument("new")
    ap.add_argument("--ignore", nargs="*", default=[], help="Columns to leave out.")
    ap.add_argument("--max", type=int, default=50)
    a = ap.parse_args()
    with open(a.committed, newline="", encoding="utf-8") as f:
        x = list(csv.DictReader(f))
    with open(a.new, newline="", encoding="utf-8") as f:
        y = list(csv.DictReader(f))
    out: list[str] = []
    cols_x = list(x[0].keys()) if x else []
    cols_y = list(y[0].keys()) if y else []
    if cols_x != cols_y:
        out.append(f"columns differ: {cols_x} against {cols_y}")
    if len(x) != len(y):
        out.append(f"rows: {len(x)} committed, {len(y)} new")
    for i, (r, s) in enumerate(zip(x, y)):
        for c in cols_x:
            if c in a.ignore:
                continue
            if r.get(c) != s.get(c):
                out.append(f"row {i + 2}, {c}: committed {r.get(c)!r}, new {s.get(c)!r}")
    if not out:
        print(f"same cells, {a.ignore or 'no column'} left out: {a.new}")
        return
    print(f"{len(out)} differences: {a.committed} against {a.new}")
    for line in out[: a.max]:
        print(f"  {line}")
    if len(out) > a.max:
        print(f"  ... and {len(out) - a.max} more")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
