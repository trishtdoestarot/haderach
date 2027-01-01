"""The Sietch layer — publication-boundary reach check.

The reach ladder (HOLY / SIETCH / COMMONS / DESERT) lives in ``gate.py`` —
reach is a commit-gate dimension, a sibling to scope. This module is the
*publication* check that consumes it:

- the commit gate guards the WRITE boundary — does this become durable, with
  what provenance?
- ``sietch_check`` guards the PUBLICATION boundary — may this cross from here
  to there?

It runs at the two surfaces where data actually travels: mirror-to-share
(COMMONS — the drop folder, the a2a channel, swarm nodes) and push-to-repo
(DESERT — public git, docs, history). The discipline transfers whole from the
gate: it NEVER blocks a publication, it holds the crossing visible and
reports why. "Scope broadening" (a task-local rule leaking into every domain)
gains its sibling "reach broadening" — data crossing to a wider surface than
declared.

The pilot case (Tricia, 2027-01-01) is the password itself: a *Chakobsa*
word — the Fremen secret tongue, spoken inside the sietch — that traveled to
the desert (public git history) before anyone decided it should. Rotation
makes the old key dead so the desert can keep hearing it harmlessly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .gate import (
    REACHES,
    REACH_DEFAULT,
    REACH_HOLY,
    REACH_SIETCH,
    REACH_COMMONS,
    REACH_DESERT,
    reach_rank,
)

# The two publication surfaces, named by the reach they represent.
SURFACE_SHARE = REACH_COMMONS    # mirror-to-share: drop folder, a2a, swarm
SURFACE_REPO = REACH_DESERT      # push-to-repo: public git, docs, history
SURFACES = (SURFACE_SHARE, SURFACE_REPO)

_REACH_MEANING = {
    REACH_HOLY: "identity core — never leaves lilith_db",
    REACH_SIETCH: "private (default) — Tricia + Lilith + her machines",
    REACH_COMMONS: "family/swarm — Kira's share, a2a, swarm nodes",
    REACH_DESERT: "public — repo/docs/git history, anyone, forever",
}


def reach_ladder() -> List[Dict[str, Any]]:
    """The reach tiers for display: name, exposure rank, meaning."""
    return [
        {"reach": r, "rank": reach_rank(r), "meaning": _REACH_MEANING.get(r, "")}
        for r in REACHES
    ]


def sietch_check(
    surface: str, items: List[Dict[str, Any]]
) -> Tuple[List[str], bool]:
    """May each item cross to this publication surface?

    ``surface`` — COMMONS (share) or DESERT (repo).
    ``items``   — list of dicts ``{name, reach, kind?}``. An item with
    ``kind == "credential"`` never crosses to DESERT (the organ_db env
    pattern IS this rule made mechanical — no plaintext credential in
    public).

    An item may travel to a surface no WIDER than its declared reach:
    ``surface_rank > item_reach_rank`` flags a reach-broadening crossing.

    Returns ``(flags, ok)``; ``ok`` is False when anything is flagged.
    NEVER raises, NEVER blocks — reports, like the commit gate. An errored
    check reports itself unverified rather than silently passing.
    """
    flags: List[str] = []
    try:
        surf = (surface or "").strip().upper()
        if surf not in SURFACES:
            surf = SURFACE_REPO  # unknown surface: assume the wider one
            flags.append(f"surface '{surface}' unrecognized; checked against DESERT")
        surf_rank = reach_rank(surf)
        for item in items or []:
            if not isinstance(item, dict):
                flags.append(f"item {item!r} is not a dict — skipped")
                continue
            name = str(item.get("name") or "?")
            ireach = (item.get("reach") or REACH_DEFAULT).strip().upper()
            if ireach not in REACHES:
                flags.append(
                    f"'{name}' reach '{item.get('reach')}' unrecognized; "
                    f"assumed {REACH_DEFAULT}"
                )
                ireach = REACH_DEFAULT
            irank = reach_rank(ireach)
            kind = str(item.get("kind") or "").strip().lower()
            if surf_rank > irank:
                flags.append(
                    f"'{name}' reaches {ireach} but crosses to {surf} — "
                    f"wider than declared"
                )
            if kind == "credential" and surf == SURFACE_REPO:
                flags.append(f"'{name}' is a credential — never crosses to DESERT")
        return flags, not flags
    except Exception as e:  # never blocks; an errored check reports unverified
        return [f"sietch_check error ({e}); publication unverified"], False