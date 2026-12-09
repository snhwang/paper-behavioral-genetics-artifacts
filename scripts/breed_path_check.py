"""Which code path made each birth in the paper's runs? Written 2026-12-07.

Why. BEAR PM found that the physiology breed probe never reads the mating gene
(ALife design/DECISIONS.md, 6 Dec). Scott asked on 7 Dec whether this affects
results. At the tag alife-final-runs, the probe's value enters breeding only in
sim._check_breeding, the autonomous fallback, which runs only when
world.autonomous_breeding is on. The live runner (run.py --ticks N, which
--shadow on requires) turns it on only with --bear-disabled. Every other mating
goes through the brain's breeding check (brain.py), which logs
"server.brain BREED <a> + <b>" when a pair mates. The fallback logs nothing.

What this checks. For every run, each birth's parent pair in birth_log must
match a BREED line from server.brain in the run's stdout. If any birth has no
such line, it came from the fallback. Matings still pending at the last tick
leave a BREED line with no birth, so BREED lines may exceed births.

Usage (dgx1, reads the logs only):
    python3 -I scripts/breed_path_check.py ~/Work/behavioral-genetics-logs-final \
        ~/Work/behavioral-genetics-logs-h3-all
Symlinks are followed and each run is counted once. Exits 1 if any birth has no
matching BREED line.
"""
import collections
import glob
import json
import os
import re
import sys

PAT = re.compile(r" server\.brain BREED (.+?) \+ (.+?)\s*$")


def main(dirs: list[str]) -> int:
    seen: set[str] = set()
    gaps = collections.Counter()
    unmatched_runs = []
    births_total = 0
    for d in dirs:
        for j in sorted(glob.glob(os.path.join(d, "h*.json"))):
            rj = os.path.realpath(j)
            if rj in seen:
                continue
            seen.add(rj)
            with open(rj) as f:
                log = json.load(f)
            pairs = collections.Counter()
            with open(rj[:-5] + ".stdout", errors="replace") as f:
                for line in f:
                    m = PAT.search(line)
                    if m:
                        pairs[frozenset((m.group(1), m.group(2)))] += 1
            births = collections.Counter(
                frozenset((b["parent_a"], b["parent_b"])) for b in log["birth_log"])
            n_births = sum(births.values())
            births_total += n_births
            gaps[sum(pairs.values()) - n_births] += 1
            extra = births - pairs
            if extra:
                unmatched_runs.append((os.path.basename(rj), sum(extra.values())))
            disc = log.get("final", {}).get("discarded_births")
            if disc:
                print(f"{os.path.basename(rj)}: discarded_births {disc}")
    print(f"distinct runs: {len(seen)}")
    print(f"births: {births_total}")
    print("BREED lines minus births, number of runs:",
          dict(sorted(gaps.items())))
    print(f"runs with a birth whose parents have no BREED line: {len(unmatched_runs)}")
    for name, n in unmatched_runs:
        print(f"  {name}: {n}")
    return 1 if unmatched_runs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
