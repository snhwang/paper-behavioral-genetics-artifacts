#!/usr/bin/env python3
"""Is the direction of mutation a matter of counting or of form?

Final-runs plan, amendment 5, part D (paper repo
design/final-runs-plan-amendment-5.md, sha256 7743a4ba). Written 2026-11-26 and
tested on the three smoke logs of 13 Nov before any final log went through it.

The paper says that under the interpret rule rewriting loses conditions,
on(danger) about twice as often as any other, and gains freeze more often than
any other action. Two simpler accounts are measured here.
- Counting. Two loci carry on(danger) at founding and the other conditions sit
  at one locus each, so a larger fall in the share of loci need not be a higher
  rate of loss.
- Form. Founders carry their condition as a separate last sentence, which a
  rewrite of one to three sentences may drop as a unit.

Data: the mutation records of the interpret runs of H3, real and shadow
genomes. A record gives the locus, the parent and mutant allele ids and the
markers of each. Texts are found by allele id in the genotype records of the
same log.

Per run and genome:
- D1  for each condition, the share of mutations of an allele that carries it
      whose mutant no longer does.
- D2  the same share by form of the parent's condition. Founder form: the
      allele ends with the founder sentence for that check and its marker.
- D3  for each action marker, the share of mutations of an allele that lacks
      it whose mutant carries it.
- D4  the number of sentences in parent and mutant, for mutations that lost a
      condition and for those that kept every condition (descriptive).

Then by seed: the runs of a seed are averaged, and differences are taken within
a seed, with a 95% t interval across seeds. No p value.

Usage:
  python scripts/mutation_direction.py --log-dir $LOG_DIR --out results-final/mutation_direction
  (--glob picks the logs, default h3-interpret-*.json)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from scipy import stats

CHECKS = ("danger", "weather", "hunger", "breeding")
# The sentence a founder's condition is written as (bear-dev 73bb685,
# gene_engine.FOUNDER_CONDITIONS and with_founder_condition).
FOUNDER_SENTENCE = {
    "danger": "It acts on this when a predator is near",
    "weather": "It acts on this when the weather turns harsh",
    "hunger": "It acts on this when hungry",
    "breeding": "It acts on this when a partner is ready to mate",
}
# BEAR 0.6.2 words the danger sentence for its predator situation "current",
# the rerun's (ALife design/rerun-plan-2026-12-12.md, change 1). A log records
# its predator situation in its metadata. The paper's logs have none and keep
# the sentence above. Added 2026-12-13.
DANGER_SENTENCE = {None: "It acts on this when a predator is near",
                   "0.6.1": "It acts on this when a predator is near",
                   "current": "It acts on this when a predator appears"}
MARKER = re.compile(r"\[![a-z_]+(?:\([^)]*\))?\]")
THIN = 30          # D2 is too thin to read below this many other-form mutations per run on average
GENOMES = (("real", "genotype"), ("shadow", "shadow_genotype"))


def cond(check: str) -> str:
    return f"[!on({check})]"


def founder_form(text: str, check: str, sentences: dict | None = None) -> bool:
    """The allele ends with the founder sentence for this check and its marker."""
    sentence = (sentences or FOUNDER_SENTENCE)[check]
    return " ".join(text.split()).endswith(f"{sentence} {cond(check)}.")


def founder_sentences(log: dict) -> dict:
    """The founder sentences of this log's code, from its predator situation."""
    situation = (log.get("metadata") or {}).get("predator_situation")
    if situation not in DANGER_SENTENCE:
        raise SystemExit(f"unknown predator situation {situation!r} in a log's metadata")
    return {**FOUNDER_SENTENCE, "danger": DANGER_SENTENCE[situation]}


def sentences(text: str) -> int:
    plain = MARKER.sub("", text)
    return sum(1 for s in re.split(r"[.!?]+(?:\s+|$)", plain) if s.strip())


def texts_by_id(log: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    records = (log.get("death_log") or []) + ((log.get("final") or {}).get("survivors") or [])
    for r in records:
        for _, key in GENOMES:
            for copies in (r.get(key) or {}).values():
                for a in copies or []:
                    if a.get("id") and a.get("text") is not None:
                        out[a["id"]] = a["text"]
    return out


def rate(lost: int, n: int):
    return lost / n if n else None


def analyse(log: dict) -> dict:
    text = texts_by_id(log)
    founder = founder_sentences(log)
    # A paper log (no predator situation recorded) gives the same output as before.
    out: dict = ({"danger_founder_sentence": founder["danger"]}
                 if (log.get("metadata") or {}).get("predator_situation") else {})
    for genome, _ in GENOMES:
        muts = [m for m in log.get("mutation_log") or [] if m.get("genome", "real") == genome]
        carry, lost = Counter(), Counter()                 # D1, by check
        f_carry, f_lost = Counter(), Counter()             # D2, by form
        cf_carry, cf_lost = Counter(), Counter()           # D2, by check and form
        lack, gain = Counter(), Counter()                  # D3, by action marker
        sent = defaultdict(list)                           # D4
        no_text = 0
        actions = set()
        for m in muts:
            actions.update(x for x in (m.get("markers_before") or []) + (m.get("markers_after") or [])
                           if not x.startswith("[!on("))
        for m in muts:
            before, after = set(m.get("markers_before") or []), set(m.get("markers_after") or [])
            t0, t1 = text.get(m.get("from")), text.get(m.get("to"))
            had = [c for c in CHECKS if cond(c) in before]
            for c in had:
                gone = cond(c) not in after
                carry[c] += 1
                lost[c] += gone
                form = "unknown" if t0 is None else ("founder" if founder_form(t0, c, founder) else "other")
                f_carry[form] += 1
                f_lost[form] += gone
                cf_carry[(c, form)] += 1
                cf_lost[(c, form)] += gone
            for a in actions:
                if a not in before:
                    lack[a] += 1
                    gain[a] += a in after
            if t0 is None or t1 is None:
                no_text += 1
            elif had:
                kind = "lost" if any(cond(c) not in after for c in had) else "kept"
                sent[kind].append((sentences(t0), sentences(t1)))
        g: dict = {"mutations": len(muts), "mutations_without_text": no_text}
        g["d1"] = {c: {"n": carry[c], "lost": lost[c], "rate": rate(lost[c], carry[c])} for c in CHECKS}
        g["d2"] = {f: {"n": f_carry[f], "lost": f_lost[f], "rate": rate(f_lost[f], f_carry[f])}
                   for f in ("founder", "other", "unknown")}
        g["d2_by_check"] = {f"{c}:{f}": {"n": cf_carry[(c, f)], "lost": cf_lost[(c, f)]}
                            for c in CHECKS for f in ("founder", "other", "unknown") if cf_carry[(c, f)]}
        g["d3"] = {a: {"n": lack[a], "gained": gain[a], "rate": rate(gain[a], lack[a])} for a in sorted(actions)}
        g["d4"] = {k: {"n": len(v), "parent_sentences": sum(x for x, _ in v) / len(v),
                       "mutant_sentences": sum(y for _, y in v) / len(v)} for k, v in sent.items() if v}
        out[genome] = g
    return out


def mean_ci(values) -> dict:
    v = [x for x in values if x is not None and not math.isnan(x)]
    if len(v) < 2:
        return {"n": len(v), "mean": v[0] if v else None}
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    h = stats.t.ppf(0.975, len(v) - 1) * sd / math.sqrt(len(v))
    return {"n": len(v), "mean": m, "ci95": [m - h, m + h]}


def by_seed(rows, value) -> dict[int, float]:
    """The mean, within each seed, of value(row) over the seed's runs. A seed with a missing value is left out."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["seed"]].append(value(r))
    return {s: sum(v) / len(v) for s, v in groups.items() if all(x is not None for x in v)}


def above_zero(ci) -> bool:
    return bool(ci.get("ci95")) and ci["ci95"][0] > 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--glob", default="h3-interpret-*.json")
    a = ap.parse_args()

    rows = []
    for path in sorted(a.log_dir.glob(a.glob)):
        m = re.search(r"^(.*)-s(\d+)$", path.stem)
        if not m:
            raise SystemExit(f"no seed in the name {path.name}")
        log = json.loads(path.read_text(encoding="utf-8"))
        mode = (log.get("metadata") or {}).get("marker_mode")
        if mode != "interpret":
            raise SystemExit(f"{path.name} is a {mode} run. This measure is for interpret runs")
        rows.append({"run": path.stem, "cell": m.group(1), "seed": int(m.group(2)), **analyse(log)})
        r = rows[-1]
        print(f"{path.stem}: {r['real']['mutations']} real, {r['shadow']['mutations']} shadow mutations, "
              f"without text {r['real']['mutations_without_text']} and {r['shadow']['mutations_without_text']}",
              flush=True)
    if not rows:
        raise SystemExit(f"no logs match {a.glob} in {a.log_dir}")
    seeds = sorted({r["seed"] for r in rows})

    summary: dict = {"plan": "final-runs plan, amendment 5, part D", "runs": len(rows), "seeds": seeds,
                     "cells": sorted({r["cell"] for r in rows})}
    if any("danger_founder_sentence" in r for r in rows):
        summary["danger_founder_sentences"] = sorted({r.get("danger_founder_sentence", FOUNDER_SENTENCE["danger"])
                                                      for r in rows})
    for genome, _ in GENOMES:
        s: dict = {}
        # D1
        s["d1_rate"] = {c: mean_ci(by_seed(rows, lambda r, c=c: r[genome]["d1"][c]["rate"]).values()) for c in CHECKS}
        s["d1_danger_minus"] = {
            c: mean_ci(by_seed(rows, lambda r, c=c: None if None in (r[genome]["d1"]["danger"]["rate"], r[genome]["d1"][c]["rate"])
                               else r[genome]["d1"]["danger"]["rate"] - r[genome]["d1"][c]["rate"]).values())
            for c in CHECKS if c != "danger"}
        s["d1_reading"] = ("on(danger) is lost at a higher rate than each other condition"
                           if all(above_zero(v) for v in s["d1_danger_minus"].values())
                           else "conditions are lost at similar rates, or the rates cannot be told apart")
        # D2
        s["d2_rate"] = {f: mean_ci(by_seed(rows, lambda r, f=f: r[genome]["d2"][f]["rate"]).values())
                        for f in ("founder", "other")}
        s["d2_founder_minus_other"] = mean_ci(by_seed(
            rows, lambda r: None if None in (r[genome]["d2"]["founder"]["rate"], r[genome]["d2"]["other"]["rate"])
            else r[genome]["d2"]["founder"]["rate"] - r[genome]["d2"]["other"]["rate"]).values())
        other_per_run = sum(r[genome]["d2"]["other"]["n"] for r in rows) / len(rows)
        s["d2_other_form_mutations_per_run"] = other_per_run
        if other_per_run < THIN:
            s["d2_reading"] = "too thin to read"
        elif above_zero(s["d2_founder_minus_other"]):
            s["d2_reading"] = "conditions in founder form are lost more often"
        else:
            ci = s["d2_founder_minus_other"].get("ci95")
            s["d2_reading"] = ("the form made no measurable difference" if ci and ci[0] <= 0 <= ci[1]
                               else "conditions in founder form are lost less often")
        # D3
        actions = sorted({k for r in rows for k in r[genome]["d3"]})
        s["d3_rate"] = {k: mean_ci(by_seed(rows, lambda r, k=k: (r[genome]["d3"].get(k) or {}).get("rate")).values())
                        for k in actions}
        fz = "[!freeze]"
        if fz in actions:
            s["d3_freeze_minus"] = {
                k: mean_ci(by_seed(rows, lambda r, k=k: None if None in (
                    (r[genome]["d3"].get(fz) or {}).get("rate"), (r[genome]["d3"].get(k) or {}).get("rate"))
                    else r[genome]["d3"][fz]["rate"] - r[genome]["d3"][k]["rate"]).values())
                for k in actions if k != fz}
            s["d3_reading"] = ("freeze is gained at a higher rate than each other action marker"
                               if all(above_zero(v) for v in s["d3_freeze_minus"].values())
                               else "freeze is not gained at a higher rate than every other action marker")
        # D4
        s["d4"] = {kind: {w: mean_ci(by_seed(rows, lambda r, kind=kind, w=w: (r[genome]["d4"].get(kind) or {}).get(w)).values())
                          for w in ("parent_sentences", "mutant_sentences")} for kind in ("lost", "kept")}
        s["mutations"] = sum(r[genome]["mutations"] for r in rows)
        s["mutations_without_text"] = sum(r[genome]["mutations_without_text"] for r in rows)
        summary[genome] = s

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "mutation_direction_runs.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    (a.out / "mutation_direction_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    with (a.out / "mutation_direction_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "cell", "seed", "genome", "mutations", "without_text"]
                   + [f"d1_{c}_{x}" for c in CHECKS for x in ("n", "lost")]
                   + [f"d2_{k}_{x}" for k in ("founder", "other", "unknown") for x in ("n", "lost")])
        for r in rows:
            for genome, _ in GENOMES:
                g = r[genome]
                w.writerow([r["run"], r["cell"], r["seed"], genome, g["mutations"], g["mutations_without_text"]]
                           + [g["d1"][c][x] for c in CHECKS for x in ("n", "lost")]
                           + [g["d2"][k][x] for k in ("founder", "other", "unknown") for x in ("n", "lost")])

    def show(ci) -> str:
        if ci.get("mean") is None:
            return "none"
        tail = f" [{ci['ci95'][0]:+.3f}, {ci['ci95'][1]:+.3f}]" if ci.get("ci95") else ""
        return f"{ci['mean']:+.3f}{tail} (n {ci['n']})"

    print(f"== {len(rows)} runs, seeds {seeds}. The seed is the unit.")
    for genome, _ in GENOMES:
        s = summary[genome]
        print(f"== {genome} genome: {s['mutations']} mutations, {s['mutations_without_text']} without a text")
        print("  D1 loss rate of each condition: " + ", ".join(f"{c} {show(s['d1_rate'][c])}" for c in CHECKS))
        print("  D1 danger minus: " + ", ".join(f"{c} {show(v)}" for c, v in s["d1_danger_minus"].items()))
        print(f"  D1 reading: {s['d1_reading']}")
        print(f"  D2 loss rate by form: founder {show(s['d2_rate']['founder'])}, other {show(s['d2_rate']['other'])}")
        print(f"  D2 founder minus other: {show(s['d2_founder_minus_other'])}, "
              f"other-form mutations per run {s['d2_other_form_mutations_per_run']:.1f}")
        print(f"  D2 reading: {s['d2_reading']}")
        top = sorted(s["d3_rate"].items(), key=lambda kv: -(kv[1].get("mean") or 0))[:8]
        print("  D3 gain rate, highest first: " + ", ".join(f"{k} {show(v)}" for k, v in top))
        if "d3_reading" in s:
            print(f"  D3 reading: {s['d3_reading']}")
        print("  D4 sentences (parent, mutant): " + ", ".join(
            f"{kind} {show(s['d4'][kind]['parent_sentences'])} to {show(s['d4'][kind]['mutant_sentences'])}"
            for kind in ("lost", "kept")))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
