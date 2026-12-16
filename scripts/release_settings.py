"""Settings that make public BEAR 0.6.1 behave as the paper's code did.

Written 2026-12-06 for the release check (ALife design/
release-check-plan-2026-12-06.md, sha256 5ed7f991). The runs used bear-dev's
tag alife-final-runs (73bb685). Public BEAR 0.6.1 behaves the same only with
three options, which BEAR PM's audit found (bear-dev
notes/alife_release_check/README.md, c1cd6dc):

- names in the match (the release leaves lineage names out by default),
- retrieval as in BEAR 0.3 (otherwise fixed physiology's breed strength
  changes),
- the assay keeps a creature's health (the release resets it).

At the tag none of these switches exists and each behavior is built in, so
both functions do nothing there. A script calls apply() once, after importing
the example's modules, and spreads retrieval_kwargs() into any Config it
builds itself.

The rerun on BEAR 0.6.2 (ALife design/rerun-plan-2026-12-12.md) reads its logs
with the release's own behavior. apply_rerun(), added 2026-12-13, sets none of
the three options above. It sets each switch to the release's default
explicitly, so a changed default cannot change an analysis, and it adds the
predator situation of 0.6.2. settings() returns what a script ran with, for its
output.
"""

from __future__ import annotations


def is_release(ge) -> bool:
    """True for a tree that has the release's switches (false at the tag)."""
    return hasattr(ge, "configure_retrieval")


def apply(ge, brain) -> str:
    """Set the three options on the release. Returns which tree it found."""
    if not is_release(ge):
        return "tag"
    ge.configure_names_in_match(True)
    ge.configure_retrieval("0.3")
    brain.configure_assay_health("keep")
    assert ge.NAMES_IN_MATCH is True and ge.RETRIEVAL == "0.3" and brain.ASSAY_HEALTH == "keep"
    return "release"


def retrieval_kwargs(ge) -> dict:
    """The Config switches for BEAR 0.3 retrieval on the release, none at the tag."""
    return ge.retrieval_settings() if is_release(ge) else {}


RERUN = {"names_in_match": False, "retrieval": "current", "assay_health": "reset",
         "predator_situation": "current"}


def apply_rerun(ge, brain) -> dict:
    """The rerun's settings, the defaults of BEAR 0.6.2, set explicitly."""
    if not hasattr(ge, "configure_predator_situation"):
        raise SystemExit("the rerun mode needs BEAR 0.6.2 or later (no predator situation switch here)")
    ge.configure_names_in_match(RERUN["names_in_match"])
    ge.configure_retrieval(RERUN["retrieval"])
    brain.configure_assay_health(RERUN["assay_health"])
    ge.configure_predator_situation(RERUN["predator_situation"])
    got = settings(ge, brain)
    assert {k: got[k] for k in RERUN} == RERUN, got
    return got


def settings(ge, brain) -> dict:
    """The switches a script ran with, for its output."""
    if not is_release(ge):
        return {"mode": "tag"}
    out = {"names_in_match": ge.NAMES_IN_MATCH, "retrieval": ge.RETRIEVAL,
           "assay_health": brain.ASSAY_HEALTH,
           "predator_situation": getattr(ge, "PREDATOR_SITUATION", None),
           "template_defaults": brain.TEMPLATE_DEFAULTS}
    rerun = all(out[k] == v for k, v in RERUN.items())
    paper = out["names_in_match"] is True and out["retrieval"] == "0.3" and out["assay_health"] == "keep"
    out["mode"] = "rerun" if rerun else "paper" if paper else "other"
    return out
