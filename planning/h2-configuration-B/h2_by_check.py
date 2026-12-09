"""H2 stage 3 planning: the first set's two H2 measures, check by check.

Planning only, not a reported result. For each H2 log of the first set, the
measures of runs repo scripts/h12_analysis.py (h2_run), split by check: the
number of decisions and Cramer's V between epoch and markers, and the
(life, check) pairs eligible for the within-creature measure with the share that
switched. The pooled values are checked against h12_runs.csv.

    python h2_by_check.py RUNS_REPO OUT.json LOG.json [LOG.json ...]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "scripts"))
import h12_analysis as h  # noqa: E402

out = {}
for path in sys.argv[3:]:
    log = json.load(open(path))
    lives, by_name = h.build_lives(log)
    per_check = defaultdict(Counter)
    per_life = defaultdict(lambda: defaultdict(Counter))
    for a in log.get("action_log") or []:
        check = a.get("decided_by")
        if not check:
            continue
        marks = tuple(sorted(((a.get("checks") or {}).get(check) or {}).get("markers") or []))
        epoch = a.get("epoch")
        per_check[check][(epoch, marks)] += 1
        life = h.alive(by_name, a.get("creature"), a.get("tick", 0))
        if life is not None:
            per_life[(id(life), check)][epoch][marks] += 1
    checks = {}
    for check, counts in per_check.items():
        epochs = sorted({e for e, _ in counts})
        marks = sorted({m for _, m in counts})
        table = np.array([[counts.get((e, m), 0) for m in marks] for e in epochs], float)
        checks[check] = {"decisions": int(table.sum()), "V": h.cramers_v(table), "eligible": 0, "switched": 0}
    for (life, check), by_epoch in per_life.items():
        if len(by_epoch) < 2:
            continue
        checks[check]["eligible"] += 1
        usual = {e: c.most_common(1)[0][0] for e, c in by_epoch.items()}
        checks[check]["switched"] += len(set(usual.values())) > 1
    pooled = h.h2_run(log)
    out[Path(path).stem] = {"checks": checks, "pooled": pooled}
    print(Path(path).stem, f"V {pooled['epoch_v']:.4f} within {pooled['within_switch']:.4f}",
          {c: (v["decisions"], round(v["V"], 3), v["eligible"], v["switched"]) for c, v in sorted(checks.items())},
          flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
