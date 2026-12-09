#!/usr/bin/env python3
"""Append one run's record to the manifest: what produced its logs, and their checksums.

Called by run_sim.sh after the simulation exits. See README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
from datetime import datetime
from pathlib import Path

# The log metadata worth repeating in the manifest, so runs can be listed
# without opening their logs.
METADATA_KEYS = ("seed", "n_ticks", "n_creatures", "recombination", "ploidy", "mutation_rate",
                 "marker_mode", "speech", "llm", "shadow", "founder_alleles", "marker_table",
                 "sim_params", "epoch", "rewrite_sampling")

# Lines in a run's output that mean the model failed it. A breeding that fails
# loses its child, so a run with any is set aside and rerun (the model server
# crashed during the H3 runs of 2026-10-12).
FAILED_BREEDING = "Breeding failed"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def log_files(log_dir: Path, name: str) -> list[Path]:
    """The run's log, or its chunks (``<name>_01.json`` ...) under --chunk-size."""
    single = log_dir / f"{name}.json"
    if single.exists():
        return [single]
    return sorted(log_dir.glob(f"{name}_[0-9][0-9].json"))


def log_metadata(files: list[Path]) -> dict:
    """The simulation's own metadata, from the last file (chunk metadata repeats it)."""
    if not files:
        return {}
    try:
        meta = json.loads(files[-1].read_text(encoding="utf-8")).get("metadata", {})
    except (OSError, ValueError):
        return {}
    return {k: meta[k] for k in METADATA_KEYS if k in meta}


def server_restarted(before: str, after: str) -> bool | None:
    """Whether the model server's container changed during the run, or None
    when either reading found no container (run_sim.sh server_state)."""
    unread = ("no container", "not found")
    if not before or not after or any(u in s for u in unread for s in (before, after)):
        return None
    return before != after


def failed_breedings(log_dir: Path, name: str) -> int | None:
    """How many breedings the run's output says failed, or None without output."""
    out = log_dir / f"{name}.stdout"
    try:
        with out.open(encoding="utf-8", errors="replace") as f:
            return sum(FAILED_BREEDING in line for line in f)
    except OSError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--log-dir", required=True, type=Path)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--dirty", required=True, type=int)
    ap.add_argument("--started", required=True)
    ap.add_argument("--status", required=True, type=int)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--server-before", default="")
    ap.add_argument("--server-after", default="")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    run_args = a.args[1:] if a.args[:1] == ["--"] else a.args

    files = log_files(a.log_dir, a.name)
    entry = {
        "name": a.name,
        "started": a.started,
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "bear_dev_commit": a.commit,
        "tree_clean": a.dirty == 0,
        "run_args": run_args,
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("BEAR_")},
        "exit_status": a.status,
        "failed_breedings": failed_breedings(a.log_dir, a.name),
        # The model server's container before and after: created time and
        # Docker restart count. Different means it went down during the run.
        # Unknown (None) when either could not be read.
        "model_server": {"before": a.server_before or None, "after": a.server_after or None,
                         "restarted": server_restarted(a.server_before, a.server_after)},
        "logs": [{"file": f.name, "bytes": f.stat().st_size, "sha256": sha256(f)} for f in files],
        "metadata": log_metadata(files),
    }
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    with a.manifest.open("a", encoding="utf-8") as out:
        out.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"manifest: {a.name}, {len(files)} log file(s), exit {a.status}")


if __name__ == "__main__":
    main()
