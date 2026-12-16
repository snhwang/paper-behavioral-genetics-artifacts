#!/usr/bin/env python3
"""Section 5.1's facts about the 162 reported runs, from their manifest lines and logs.

Written 2026-12-09 under ALife design/untraced-numbers-plan-2026-12-09.md
(sha256 66340df5), approved by Scott on 9 Dec ("1. run it"). Section 5.1 says
every run reached its last tick with no breeding lost to a model failure and
no birth lost at the population ceiling, and that all 162 ran on one machine
against one inference server on a second, with one model, revision, and
sampling. Those statements were read from the records by hand. This script
reads them from the records. No framework code and no model.

The 162 logs are those of release/zenodo-v3-logs.tsv (the Zenodo v3 bundle,
job 1899). Each log's manifest line is the one whose log has the same sha256,
as scripts/zenodo_v3_bundle.py matched them. The checks:

- each log has exactly one manifest line, and its size and sha256 are those
  listed,
- one host, one bear-dev commit with a clean tree, one model, one sampling,
  and one model server container that did not restart,
- each run exited 0 with no failed breeding (manifest.py counts "Breeding
  failed" in the run's output),
- each log's final.discarded_births is 0,
- each log's last snapshot is at its last tick (metadata.n_ticks).

The last check is not on the plan's list. It is what "reached its last tick"
means, and exit 0 alone does not show it. For information, the output also
lists every other manifest line with a reported run's name, such as earlier
attempts. It is not a check.

Usage: python run_facts.py RUNS_REPO WORK_DIR OUT.json
       [--list TSV] [--manifest JSONL] [--sets NAME=COUNT ...]
WORK_DIR holds the log folders the list names (dgx1's ~/Work).

The three options were added on 2026-12-13 for the rerun on BEAR 0.6.2 (ALife
design/rerun-plan-2026-12-12.md). The rerun's analysis job writes its own list
of the 180 logs in the same format, and its runs are in
runs/manifest-rerun.jsonl. The defaults are the paper's.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

PLAN = "ALife design/untraced-numbers-plan-2026-12-09.md (sha256 66340df5)"
SETS = {"first-set": 42, "replication": 96, "configuration-B": 24}


def read_log(path: str) -> dict:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    with open(path, encoding="utf-8") as f:
        log = json.load(f)
    final = log.get("final") or {}
    snaps = log.get("snapshots") or []
    meta = log.get("metadata") or {}
    return {
        "bytes": os.path.getsize(path),
        "sha256": h.hexdigest(),
        "discarded_births": final.get("discarded_births"),
        "last_snapshot_tick": snaps[-1].get("tick") if snaps else None,
        "n_ticks": meta.get("n_ticks"),
    }


def distinct(values) -> list:
    return sorted({json.dumps(v, sort_keys=True) for v in values})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs_repo")
    ap.add_argument("work")
    ap.add_argument("path_out")
    ap.add_argument("--list", help="default: RUNS_REPO/release/zenodo-v3-logs.tsv")
    ap.add_argument("--manifest", help="default: RUNS_REPO/runs/manifest.jsonl")
    ap.add_argument("--sets", nargs="+", metavar="NAME=COUNT", help="default: the paper's three sets")
    a = ap.parse_args()
    runs_repo, work, path_out = a.runs_repo, a.work, a.path_out
    sets = dict(SETS) if not a.sets else {k: int(v) for k, v in (x.split("=") for x in a.sets)}
    with open(a.list or os.path.join(runs_repo, "release", "zenodo-v3-logs.tsv"), encoding="utf-8") as f:
        listed = list(csv.DictReader(f, delimiter="\t"))
    with open(a.manifest or os.path.join(runs_repo, "runs", "manifest.jsonl"), encoding="utf-8") as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    by_sha: dict[str, list[dict]] = {}
    for d in manifest:
        for lg in d.get("logs", []):
            by_sha.setdefault(lg["sha256"], []).append(d)

    paths = [os.path.join(work, r["folder_on_dgx1"], r["file"]) for r in listed]
    with ProcessPoolExecutor(4) as ex:
        logs = list(ex.map(read_log, paths, chunksize=1))

    runs = []
    for r, lg in zip(listed, logs):
        lines = by_sha.get(r["sha256"], [])
        d = lines[0] if len(lines) == 1 else {}
        meta = d.get("metadata") or {}
        runs.append({
            "set": r["set"], "file": r["file"], "manifest_lines": len(lines),
            "size_and_sha256_as_listed": str(lg["bytes"]) == r["bytes"] and lg["sha256"] == r["sha256"],
            "name": d.get("name"), "host": d.get("host"), "bear_dev_commit": d.get("bear_dev_commit"),
            "tree_clean": d.get("tree_clean"), "exit_status": d.get("exit_status"),
            "failed_breedings": d.get("failed_breedings"), "model_server": d.get("model_server"),
            "llm": meta.get("llm"), "rewrite_sampling": meta.get("rewrite_sampling"),
            "founder_file_sha256": (meta.get("founder_alleles") or {}).get("sha256"),
            "started": d.get("started"), "finished": d.get("finished"),
            "discarded_births": lg["discarded_births"], "last_snapshot_tick": lg["last_snapshot_tick"],
            "n_ticks": lg["n_ticks"],
        })

    servers = [r["model_server"] or {} for r in runs]
    checks = {
        f"{sum(sets.values())} logs, {' + '.join(str(v) for v in sets.values())} by set":
            len(runs) == sum(sets.values()) and Counter(r["set"] for r in runs) == Counter(sets),
        "one manifest line per log": all(r["manifest_lines"] == 1 for r in runs),
        "size and sha256 as listed": all(r["size_and_sha256_as_listed"] for r in runs),
        "one host": len({r["host"] for r in runs}) == 1,
        "one bear-dev commit, clean tree": len({r["bear_dev_commit"] for r in runs}) == 1
                                           and all(r["tree_clean"] is True for r in runs),
        "one model": len(distinct(r["llm"] for r in runs)) == 1,
        "one sampling": len(distinct(r["rewrite_sampling"] for r in runs)) == 1,
        "one model server container, never restarted": len(distinct(servers)) == 1
                                                       and all(s.get("restarted") is False for s in servers),
        "every run exited 0": all(r["exit_status"] == 0 for r in runs),
        "no failed breeding": all(r["failed_breedings"] == 0 for r in runs),
        "no discarded birth": all(r["discarded_births"] == 0 for r in runs),
        "last snapshot at the last tick": all(
            r["last_snapshot_tick"] is not None and r["last_snapshot_tick"] == r["n_ticks"] for r in runs),
    }
    names = {r["name"] for r in runs}
    reported = {r["sha256"] for r in listed}
    other_lines = [
        {"name": d["name"], "started": d.get("started"), "host": d.get("host"),
         "bear_dev_commit": d.get("bear_dev_commit"), "exit_status": d.get("exit_status"),
         "failed_breedings": d.get("failed_breedings"), "logs": [lg["file"] for lg in d.get("logs", [])]}
        for d in manifest
        if d.get("name") in names and not any(lg["sha256"] in reported for lg in d.get("logs", []))]
    result = {
        "script": "run_facts.py",
        "plan": PLAN,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "values": {
            "hosts": sorted({str(r["host"]) for r in runs}),
            "bear_dev_commits": sorted({str(r["bear_dev_commit"]) for r in runs}),
            "models": distinct(r["llm"] for r in runs),
            "samplings": distinct(r["rewrite_sampling"] for r in runs),
            "model_servers": distinct(servers),
            "founder_files_by_set": {s: dict(Counter(r["founder_file_sha256"] for r in runs if r["set"] == s))
                                     for s in sets},
            "n_ticks": sorted({r["n_ticks"] for r in runs}),
            "first_started": min(r["started"] or "~" for r in runs),
            "last_finished": max(r["finished"] or "" for r in runs),
        },
        "other_manifest_lines_with_a_reported_name": {
            "note": "For information, not a check: manifest lines that carry a reported run's name "
                    f"but none of the {len(runs)} logs, such as earlier attempts or earlier campaigns.",
            "count": len(other_lines),
            "by_commit_host_exit": {k: v for k, v in sorted(Counter(
                f"{(o['bear_dev_commit'] or '')[:7]} {o['host']} exit {o['exit_status']}"
                for o in other_lines).items())},
            "lines": other_lines,
        },
        "runs": runs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path_out)), exist_ok=True)
    with open(path_out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    for k, v in checks.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    for k, v in result["values"].items():
        print(f"  {k}: {v}")
    print(f"other manifest lines with a reported name: {len(other_lines)}, "
          f"{result['other_manifest_lines_with_a_reported_name']['by_commit_host_exit']}")
    print(f"all checks pass: {result['all_checks_pass']}")
    print(f"wrote {path_out}")


if __name__ == "__main__":
    main()
