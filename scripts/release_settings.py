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
