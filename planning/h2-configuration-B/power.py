"""H2 stage 3 planning: the seed count, from stage 1 and the first set.

Planning only. Two projections of what configuration B adds to each named H2
measure, and the power of Welch's test (two-sided, alpha 0.05) for several
numbers of seeds per arm.

- Within a creature. Per seed, the stage 1 share of founders whose usual
  markers differ between epochs, in danger and in hunger (predict.py's
  measure), weighted by the first set's eligible (life, check) pairs in those
  checks. This is added to the first set's standard-arm value. The fixed arm
  stays as in the first set, since stage 1 finds no switching under the fixed
  description. The spread across seeds is the first set's plus the spread of
  the projected addition across stage 1's six seeds, and is also shown doubled
  for drift and selection over 30 generations.
- Epoch effect. Per check, the stage 1 V of danger and hunger combined with
  the first set's V of that check, two ways. "Root" adds the squares
  (independent sources of association). "Sum" adds the values, which is an
  upper bound. Each check is weighted by its share of decisions in the first
  set, as h12_analysis.py weights them.

    python power.py MEASURE_B.json.gz FOUNDERS.json POOL.json DRAFT.json BY_CHECK.json OUT.json
"""
import collections
import gzip
import json
import math
import re
import sys

import numpy as np
from scipy import stats

MARK = re.compile(r"\[!([^\]]+)\]")
SEEDS_PER_ARM = (6, 12, 18, 24)


def markers(text):
    return tuple(sorted(m for m in MARK.findall(text or "") if not m.startswith("on(")))


meas = json.load(gzip.open(sys.argv[1], "rt", encoding="utf-8"))
src = json.load(open(sys.argv[2], encoding="utf-8"))
pool = json.load(open(sys.argv[3], encoding="utf-8"))["alleles"]
draft = json.load(open(sys.argv[4], encoding="utf-8"))
first = json.load(open(sys.argv[5]))
rows = collections.defaultdict(list)
for r in pool:
    rows[r["category"]].append(r)


def gene_text(cat, logged):
    for i, r in enumerate(rows[cat]):
        if logged == r["interpreted"] or logged.startswith(r["interpreted"]):
            return (draft.get(cat) or {}).get(str(i), logged)
    return logged


genes = {(run, fr["name"]): {c: gene_text(c, g) for c, g in fr["genes"].items()}
         for run, r in src["runs"].items() for fr in r["founders"]}

# Stage 1, by seed: share of founders whose usual markers differ between epochs.
switch = collections.defaultdict(lambda: collections.defaultdict(list))   # check -> run -> [0/1]
stage1_v = {}
for check in ("danger", "hunger"):
    sits = meas["situations"][check]
    table = collections.Counter()
    for c in meas["creatures"]:
        g = genes[(c["run"], c["name"])]
        by_epoch = collections.defaultdict(collections.Counter)
        for s, rec in zip(sits, c["checks"][check]["situational"]):
            m = markers(g.get(rec["decided"])) if rec["decided"] else ("none",)
            by_epoch[s["epoch"]][m] += 1
            table[(s["epoch"], m)] += 1
        usual = {e: cnt.most_common(1)[0][0] for e, cnt in by_epoch.items()}
        switch[check][c["run"]].append(len(set(usual.values())) > 1)
    epochs = sorted({e for e, _ in table})
    marks = sorted({m for _, m in table})
    t = np.array([[table.get((e, m), 0) for m in marks] for e in epochs], float)
    chi2 = float(((t - np.outer(t.sum(1), t.sum(0)) / t.sum()) ** 2 / (np.outer(t.sum(1), t.sum(0)) / t.sum())).sum())
    stage1_v[check] = math.sqrt(chi2 / (t.sum() * (min(t.shape) - 1)))

std = {k: v for k, v in first.items() if k.startswith("h12-std-hap")}
fix = {k: v for k, v in first.items() if k.startswith("h12-fixed-hap")}


def mean(xs):
    return sum(xs) / len(xs)


elig = {c: mean([v["checks"][c]["eligible"] for v in std.values()]) for c in ("danger", "hunger")}
elig_all = mean([sum(x["eligible"] for x in v["checks"].values()) for v in std.values()])
added = []
for run in sorted(switch["danger"]):
    add = sum(elig[c] * mean(switch[c][run]) for c in ("danger", "hunger")) / elig_all
    added.append(add)
std_within = [v["pooled"]["within_switch"] for v in std.values()]
fix_within = [v["pooled"]["within_switch"] for v in fix.values()]
delta_within = mean(added) + mean(std_within) - mean(fix_within)
sd_std_b = math.sqrt(np.var(std_within, ddof=1) + np.var(added, ddof=1))
sd_fix = float(np.std(fix_within, ddof=1))

# Epoch effect: per-check projection, weighted by decisions in the standard arm.
dec = {c: mean([v["checks"].get(c, {}).get("decisions", 0) for v in std.values()]) for c in
       ("breeding", "danger", "general", "hunger", "weather")}
vcheck = {c: mean([v["checks"][c]["V"] for v in std.values() if c in v["checks"]]) for c in ("danger", "hunger")}
total = sum(dec.values())
dv_root = sum(dec[c] / total * (math.hypot(vcheck[c], stage1_v[c]) - vcheck[c]) for c in ("danger", "hunger"))
dv_sum = sum(dec[c] / total * stage1_v[c] for c in ("danger", "hunger"))
sd_v = math.sqrt((np.var([v["pooled"]["epoch_v"] for v in std.values()], ddof=1)
                  + np.var([v["pooled"]["epoch_v"] for v in fix.values()], ddof=1)) / 2)


def power(delta, sd1, sd2, n):
    """Welch's test, two-sided, alpha 0.05, by the noncentral t."""
    se = math.sqrt(sd1 ** 2 / n + sd2 ** 2 / n)
    df = se ** 4 / ((sd1 ** 2 / n) ** 2 / (n - 1) + (sd2 ** 2 / n) ** 2 / (n - 1))
    tc = stats.t.ppf(0.975, df)
    nc = delta / se
    p = float(1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))
    if math.isnan(p):    # scipy's noncentral t can fail far out. Then the normal limit, which is 1 there.
        p = float(1 - stats.norm.cdf(tc - nc) + stats.norm.cdf(-tc - nc))
    return p


out = {
    "stage1": {"within_by_seed": {c: {r: mean(v) for r, v in sorted(switch[c].items())} for c in switch},
               "V": stage1_v},
    "first_set": {"decisions_std": dec, "V_std": vcheck, "eligible_std": elig, "eligible_all_std": elig_all,
                  "within_std": mean(std_within), "within_fixed": mean(fix_within), "sd_epoch_v": sd_v},
    "within": {"delta": delta_within, "added_by_seed": added, "sd_std_B": sd_std_b, "sd_fixed": sd_fix,
               "power": {}},
    "epoch_v": {"delta_root": dv_root, "delta_sum": dv_sum, "power": {}},
}
for n in SEEDS_PER_ARM:
    w = out["within"]["power"][n] = {}
    for label, d in (("full", delta_within), ("half", delta_within / 2)):
        for k, s in (("sd", 1), ("sd x2", 2)):
            w[f"{label}, {k}"] = round(power(d, sd_std_b * s, sd_fix * s, n), 3)
    out["epoch_v"]["power"][n] = {"root": round(power(dv_root, sd_v, sd_v, n), 3),
                                  "sum": round(power(dv_sum, sd_v, sd_v, n), 3)}
json.dump(out, open(sys.argv[6], "w"), indent=1)
print(json.dumps({k: out[k] for k in ("first_set", "within", "epoch_v")}, indent=1))
print("stage 1 V", stage1_v)
