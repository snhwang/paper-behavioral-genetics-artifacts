#!/usr/bin/env python3
"""Exit 0 if two JSON files hold the same values, whatever the order of keys.

Written 2026-11-28 for amendment 4's check that h5_analysis.py's seed option
changes no value. h5_runs.json has dictionaries (markers lost, gained and
changed per run) built from Python sets, so their key order changes from one
process to the next while every value stays the same. Test job 814 showed
this. The CSV tables and the summaries are compared byte for byte instead.

Usage: python scripts/same_json.py A.json B.json
"""

import json
import sys


def canonical(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return json.dumps(json.load(f), sort_keys=True)


if __name__ == "__main__":
    a, b = sys.argv[1], sys.argv[2]
    if canonical(a) != canonical(b):
        print(f"values differ: {a} and {b}")
        sys.exit(1)
    print(f"same values, key order aside: {a} and {b}")
