"""Bundle the 162 reported logs for version 3 of the Zenodo logs record
(10.5281/zenodo.21151213). Run by scripts/zenodo_v3_bundle_job.sh on dgx1.
Written 2026-12-08, at Scott's word: "Yes prepare the logs for the new version."

Steps, stopping at the first failure:
1. Every log listed in release/zenodo-v3-logs.tsv is in its folder with the
   listed size and sha256.
2. No log and no manifest line holds an email address. If one does, the job
   stops with exit 3 before it writes anything, and names the files. It also
   counts, without stopping, the private address, the home path and the host
   names, which are left as recorded.
3. One archive per set, each unpacking into a folder named after its set, with
   no user or group names in it.
4. Each archive is read back, and every log in it is hashed against the list.
5. manifest.jsonl (the 162 runs' lines), logs.tsv, SHA256SUMS-logs, README.md,
   and SHA256SUMS.

The logs are only read. Standard library only.
"""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

WORK = os.path.expanduser("~/Work")
RUNS = os.path.join(WORK, "paper-behavioral-genetics-runs")
LIST = os.path.join(RUNS, "release", "zenodo-v3-logs.tsv")
README = os.path.join(RUNS, "release", "zenodo-v3-README.md")
MANIFEST = os.path.join(RUNS, "runs", "manifest.jsonl")
OUT = os.path.join(WORK, "alife-zenodo-v3")
SETS = {"first-set": 42, "replication": 96, "configuration-B": 24}
ARCHIVE = {s: f"logs-{s}.tar.gz" for s in SETS}

EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
COUNTED = {
    "private address": re.compile(rb"192\.168\.\d+\.\d+"),
    "home path": re.compile(rb"/home/[A-Za-z0-9_-]+"),
    "host spark-94a7": re.compile(rb"spark-94a7"),
    "host spark-3627": re.compile(rb"spark-3627"),
}


def say(*a):
    print(*a, flush=True)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def scan(path):
    data = open(path, "rb").read()
    emails = [m.group(0).split(b"@", 1)[1].decode("ascii", "replace") for m in EMAIL.finditer(data)]
    counts = {k: len(p.findall(data)) for k, p in COUNTED.items()}
    return emails, counts


def read_back(s, rows):
    """Hash every member of a set's archive, in a stream, against the list."""
    want = {f"{s}/{r['file']}": r for r in rows}
    seen = {}
    with tarfile.open(os.path.join(OUT, ARCHIVE[s]), "r|gz") as t:
        for m in t:
            if not m.isfile():
                return f"{s}: member {m.name} is not a file"
            if m.uname or m.gname or m.uid or m.gid:
                return f"{s}: member {m.name} carries an owner"
            h = hashlib.sha256()
            f = t.extractfile(m)
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
            seen[m.name] = (m.size, h.hexdigest())
    if set(seen) != set(want):
        return f"{s}: members differ from the list ({len(seen)} against {len(want)})"
    bad = [n for n, (size, h) in seen.items()
           if str(size) != want[n]["bytes"] or h != want[n]["sha256"]]
    return f"{s}: {len(bad)} members differ, first {bad[0]}" if bad else None


def main():
    rows = list(csv.DictReader(open(LIST, encoding="utf-8"), delimiter="\t"))
    by_set = {s: [r for r in rows if r["set"] == s] for s in SETS}
    if len(rows) != 162 or any(len(by_set[s]) != n for s, n in SETS.items()):
        sys.exit(f"the list has {len(rows)} logs, not 42, 96 and 24 by set")
    if len({r["file"] for r in rows}) != len(rows):
        sys.exit("a file name appears twice in the list")
    for r in rows:
        r["path"] = os.path.join(WORK, r["folder_on_dgx1"], r["file"])

    say("=== 1. Sizes and sha256 of the 162 logs")
    for r in rows:
        if not os.path.isfile(r["path"]):
            sys.exit(f"missing: {r['path']}")
        if str(os.path.getsize(r["path"])) != r["bytes"]:
            sys.exit(f"size differs: {r['path']}")
    with ThreadPoolExecutor(8) as ex:
        sums = list(ex.map(sha256_of, [r["path"] for r in rows]))
    bad = [r["file"] for r, h in zip(rows, sums) if h != r["sha256"]]
    if bad:
        sys.exit(f"sha256 differs for {len(bad)} logs: {', '.join(bad[:5])}")
    say(f"all 162 match the list ({sum(int(r['bytes']) for r in rows) / 1e9:.2f} GB)")

    say("=== 2. Email addresses, and what is left as recorded")
    by_name = {r["file"]: r for r in rows}
    lines = {}
    for line in open(MANIFEST, encoding="utf-8"):
        d = json.loads(line)
        for lg in d.get("logs", []):
            r = by_name.get(lg["file"])
            if r and lg["sha256"] == r["sha256"]:
                lines.setdefault(lg["file"], []).append(line.rstrip("\n"))
    wrong = [f for f in by_name if len(lines.get(f, [])) != 1]
    if wrong:
        sys.exit(f"{len(wrong)} logs lack exactly one manifest line, first {wrong[0]}")
    manifest = "\n".join(lines[r["file"]][0] for r in rows) + "\n"
    with ProcessPoolExecutor(4) as ex:
        scans = list(ex.map(scan, [r["path"] for r in rows]))
    found = [(r["file"], e) for r, (e, _) in zip(rows, scans) if e]
    m_emails, m_counts = EMAIL.findall(manifest.encode()), {
        k: len(p.findall(manifest.encode())) for k, p in COUNTED.items()}
    if found or m_emails:
        for f, e in found:
            say(f"  {f}: {len(e)} address(es), domains {sorted(set(e))}")
        if m_emails:
            say(f"  manifest lines: {len(m_emails)} address(es)")
        say("STOP: an email address is in the files to publish. Nothing was written.")
        sys.exit(3)
    say("no email address in the 162 logs or their manifest lines")
    for s in SETS:
        tot = {k: sum(c[k] for r, (_, c) in zip(rows, scans) if r["set"] == s) for k in COUNTED}
        say(f"  {s} logs, left as recorded: " + ", ".join(f"{k} {v}" for k, v in tot.items()))
    say("  manifest lines, left as recorded: " + ", ".join(f"{k} {v}" for k, v in m_counts.items()))

    say("=== 3. One archive per set")
    free = shutil.disk_usage(WORK).free
    if free < 40e9:
        sys.exit(f"only {free / 1e9:.0f} GB free in {WORK}")
    os.makedirs(OUT)
    procs = []
    for s in SETS:
        folders = {r["folder_on_dgx1"] for r in by_set[s]}
        if len(folders) != 1:
            sys.exit(f"{s} spans {len(folders)} folders")
        files = sorted(r["file"] for r in by_set[s])
        out = open(os.path.join(OUT, ARCHIVE[s]), "wb")
        tar = subprocess.Popen(
            ["tar", "-C", os.path.join(WORK, folders.pop()), "--transform", f"s,^,{s}/,",
             "--owner=0", "--group=0", "--numeric-owner", "-cf", "-", *files],
            stdout=subprocess.PIPE)
        gz = subprocess.Popen(["gzip", "-n", "-6"], stdin=tar.stdout, stdout=out)
        tar.stdout.close()
        procs.append((s, tar, gz, out))
    for s, tar, gz, out in procs:
        if gz.wait() or tar.wait():
            sys.exit(f"{s}: tar or gzip failed")
        out.close()
        say(f"{ARCHIVE[s]}: {os.path.getsize(os.path.join(OUT, ARCHIVE[s])) / 1e9:.2f} GB")

    say("=== 4. Reading each archive back")
    with ProcessPoolExecutor(3) as ex:
        errs = list(ex.map(read_back, SETS, [by_set[s] for s in SETS]))
    if any(errs):
        sys.exit("; ".join(e for e in errs if e))
    say("every archive holds exactly its set's logs, with the listed sizes and sha256")

    say("=== 5. Manifest, list, sums and README")
    with open(os.path.join(OUT, "manifest.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(manifest)
    with open(os.path.join(OUT, "logs.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("set\tfile\tbytes\tsha256\n")
        for r in rows:
            f.write(f"{r['set']}\t{r['file']}\t{r['bytes']}\t{r['sha256']}\n")
    with open(os.path.join(OUT, "SHA256SUMS-logs"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(f"{r['sha256']}  {r['set']}/{r['file']}\n")
    with open(README, "rb") as src, open(os.path.join(OUT, "README.md"), "wb") as dst:
        dst.write(src.read())
    names = [*ARCHIVE.values(), "manifest.jsonl", "logs.tsv", "SHA256SUMS-logs", "README.md"]
    with open(os.path.join(OUT, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
        for n in names:
            f.write(f"{sha256_of(os.path.join(OUT, n))}  {n}\n")
    for n in sorted(os.listdir(OUT)):
        say(f"  {os.path.getsize(os.path.join(OUT, n)):>14,}  {n}")
    say(f"the bundle is in {OUT}, {len(os.listdir(OUT))} files")


if __name__ == "__main__":
    main()
