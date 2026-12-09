"""Which runs of one seed start from the same founder genotypes? Written 2026-12-07.

Why. The manuscript said "Arms with the same seed start from the same founders"
of the second campaign. While extracting H2 founders for stage 1, the alife
session found the diploid arm's founders differ. This compares, for every seed,
the founder genotypes (allele ids at every locus, gen-0 records of death_log and
final survivors) across cells. Names are not compared, since the model names the
founders of each run.

Usage (dgx1, reads the logs only):
    python3 -I scripts/founder_sharing_check.py ~/Work/behavioral-genetics-logs-final \
        ~/Work/behavioral-genetics-logs-h3-all
"""
import json
import os
import sys


def founders(path: str) -> list[tuple]:
    with open(path) as f:
        log = json.load(f)
    recs = [d for d in log["death_log"] if d.get("generation") == 0]
    recs += [d for d in (log["final"].get("survivors") or []) if d.get("generation") == 0]
    return sorted(tuple(sorted((locus, tuple(sorted(c["id"] for c in copies)))
                               for locus, copies in r["genotype"].items())) for r in recs)


def main(first: str, h3_all: str) -> None:
    print("Second campaign (first set), seeds 1 to 6")
    for s in range(1, 7):
        g = {arm: founders(os.path.join(first, f"h12-{arm}-s{s}.json"))
             for arm in ("std-hap", "fixed-hap", "std-dip")}
        h3 = founders(os.path.join(first, f"h3-conserve-pred-s{s}.json"))
        print(f"  seed {s}: std-hap = fixed-hap {g['std-hap'] == g['fixed-hap']}, "
              f"std-hap = std-dip {g['std-hap'] == g['std-dip']}, "
              f"std-hap = H3 conserve-pred {g['std-hap'] == h3}, founders {len(g['std-hap'])}")
    print("H3, four cells, seeds 1 to 30")
    differ = []
    for s in range(1, 31):
        cells = [founders(os.path.join(h3_all, f"h3-{c}-s{s}.json"))
                 for c in ("conserve-pred", "conserve-nopred", "interpret-pred", "interpret-nopred")]
        if any(c != cells[0] for c in cells):
            differ.append(s)
    print(f"  seeds whose four cells differ in founder genotypes: {differ}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
