"""Holm across the named tests of H1 to H4, from the saved outputs.

Plan: ALife design/holm-h1-h4-plan-2026-12-11.md, sha256 38978a5c (approved by
Scott on 11 Dec 2026, "Holm plan approved"). The design record names "Holm
across the H1 to H4 family", and the first set's analysis applied Holm only
within H1's three behaviors. This script reads the 18 raw p values of the named
tests from three committed outputs, checks each file's sha256, and adjusts them
with the holm() of h12_analysis.py, the function the first set used. No p value
is recomputed, and no log is read.

As a check that it reads the right keys, it also recomputes the saved
p_holm_within_behaviors of H1 behavior and H1 common garden with the same
function, and stops if one differs.

Usage: python scripts/holm_h1_h4.py <runs repo> <output dir>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h12_analysis import holm  # noqa: E402  the first set's function

PLAN = "38978a5cb0f2995ae405c794f985db0a8e723824bc1ad23c3489df2a612530ad"
INPUTS = {
    "h12": ("results-final/h12/h12_summary.json",
            "2950de9d35c262749a49450af9a1c61b83530742d97b3cd03519a4efad0af870"),
    "h3": ("results-final/h3/h3_summary.json",
           "a630810a3aedf6911264e8f517d79c143fc852f09883aac82d4af9068680116a"),
    "h4": ("results-final/h4-rerun/crosses.json",
           "27817b45415baa80ea4fe01791eb9f1b96ed48da2120b518913a2f8254070d70"),
}
MARKERS = ("flee", "rally", "freeze")


def die(msg: str) -> None:
    sys.exit(f"holm_h1_h4: {msg}")


def load(runs: Path, key: str) -> dict:
    rel, want = INPUTS[key]
    path = runs / rel
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        die(f"{rel} has sha256 {got}, not the planned {want}")
    return json.loads(data)


def family(h12: dict, h3: dict, h4: dict) -> list[tuple[str, str, float]]:
    """The 18 tests in the plan's order: (name, source, raw p)."""
    rows = []
    rows.append(("H1 genotype", "h12", h12["H1 genotype (std-hap)"]["p_vs_0"]))
    for m in MARKERS:
        rows.append((f"H1 behavior {m}", "h12", h12["H1 behavior (std-hap)"][m]["p_vs_0"]))
    for m in MARKERS:
        rows.append((f"H1 common garden {m}", "h12", h12["H1 common garden (std-hap)"][m]["p_vs_0"]))
    h1b = h12["H1b (std-hap minus std-dip)"]
    for measure in ("behavior", "assay"):
        for m in MARKERS:
            rows.append((f"H1b {measure} {m}", "h12", h1b[f"{measure} {m}"]["p"]))
    rows.append(("H2 epoch effect", "h12", h12["H2 epoch effect (std-hap minus fixed-hap)"]["p"]))
    rows.append(("H2 within a creature", "h12", h12["H2 within a creature (std-hap minus fixed-hap)"]["p"]))
    rows.append(("H3 interpret x predation", "h3", h3["model"]["coef"]["interpret x predation"]["p"]))
    phen = h4["crosses"]["dominant"]["summary"]["phenotypes"]
    for situation in ("predator_near", "predator_far"):
        rows.append((f"H4a 3:1 {situation}", "h4", phen[situation]["dominant_3_1"]["p"]))
    return rows


def check_within(h12: dict) -> list[str]:
    """Recompute the saved within-behavior Holm values. Returns the lines printed."""
    lines = []
    for label in ("H1 behavior (std-hap)", "H1 common garden (std-hap)"):
        saved = {m: h12[label][m]["p_holm_within_behaviors"] for m in MARKERS}
        again = holm({m: h12[label][m]["p_vs_0"] for m in MARKERS})
        for m in MARKERS:
            if again[m] != saved[m]:
                die(f"{label} {m}: recomputed {again[m]!r}, saved {saved[m]!r}")
        lines.append(f"check: {label}, within-behavior Holm reproduced exactly")
    return lines


def main() -> None:
    if len(sys.argv) != 3:
        die(__doc__.strip().splitlines()[-1])
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    h12, h3, h4 = load(runs, "h12"), load(runs, "h3"), load(runs, "h4")
    lines = check_within(h12)
    rows = family(h12, h3, h4)
    if len(rows) != 18 or len({r[0] for r in rows}) != 18:
        die(f"expected 18 distinct tests, got {len(rows)}")
    for name, _, p in rows:
        if not (0.0 <= p <= 1.0):
            die(f"{name}: raw p {p!r} is not a probability")
    adj = holm({name: p for name, _, p in rows})
    order = sorted(rows, key=lambda r: r[2])
    rank = {name: i + 1 for i, (name, _, _) in enumerate(order)}
    tests = [{"test": name, "source": INPUTS[src][0], "p_raw": p, "rank": rank[name],
              "p_holm": adj[name], "below_0.05": adj[name] < 0.05} for name, src, p in rows]
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "plan": PLAN,
        "family": len(tests),
        "alpha": 0.05,
        "inputs": {k: {"file": v[0], "sha256": v[1]} for k, v in INPUTS.items()},
        "checks": lines,
        "tests": tests,
    }
    (out / "holm_h1_h4.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    text = [f"Holm across the named tests of H1 to H4, one family of {len(tests)}, plan {PLAN[:8]}."]
    text += lines
    text.append(f"{'test':28s} {'raw p':>12s} {'rank':>4s} {'Holm p':>12s}")
    for t in tests:
        text.append(f"{t['test']:28s} {t['p_raw']:12.4g} {t['rank']:4d} {t['p_holm']:12.4g}"
                    f"{'  below 0.05' if t['below_0.05'] else ''}")
    (out / "holm_h1_h4.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
