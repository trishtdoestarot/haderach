"""The Commit Gate — provenance governance at the durable-write boundary.

Generalized from A.L.I.A. Memory Governance v56. The design premise (per
arXiv:2607.10526): corruption happens at the *write* boundary, not the
response boundary. Every durable write declares:

- SOURCE  — who said it (attribution)
- STATUS  — how settled it is
- SCOPE   — where it applies
- TIER    — persistence level
- REACH   — how far it travels (the Sietch privacy axis)

The gate prevents four silent failure modes:
1. STATUS PROMOTION    — a passing remark resurfacing as a stable fact
2. ATTRIBUTION REMOVAL — the record drops WHO said it, becomes free-standing truth
3. SCOPE BROADENING    — a task-local rule leaking into every domain
4. REACH BROADENING    — data crossing to a wider surface than declared (Sietch)

Axioms honored:
- The gate NEVER vetoes a write (it normalizes, holds, and reports).
- LESSON status is promotion-worthy: proof of learning from friction is
  welcomed into sacred tiers, not held back.
- Unset scope is capped at SESSION; GLOBAL asserted for sacred content is
  flagged, not blocked.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Tuple

# SOURCE (who)
SOURCE_USER = "USER"            # the human partner's words
SOURCE_AGENT = "AGENT"          # the agent's own inference
SOURCE_OBSERVATION = "OBSERVATION"  # sensed from the world
SOURCE_DOCUMENT = "DOCUMENT"    # from an ingested file
SOURCE_UNKNOWN = "UNKNOWN"      # unattributed — gate flags this
SOURCES = (SOURCE_USER, SOURCE_AGENT, SOURCE_OBSERVATION, SOURCE_DOCUMENT, SOURCE_UNKNOWN)


def extra_sources() -> Tuple[str, ...]:
    """Deployment-specific source names accepted beyond the base vocabulary.

    ``HADERACH_EXTRA_SOURCES`` — comma- or pipe-separated, e.g.
    ``LILITH_INFERENCE,TRICIA``. Additive to the base set: a deployment
    that records honest, deployment-specific source names (instead of
    mapping them to the generic USER/AGENT) declares them here, and the
    gate preserves them verbatim on new writes — consistent with migrated
    rows that already carry those names. Names are normalized to upper
    case, deduped, and base-vocabulary entries are ignored (already
    accepted).
    """
    raw = os.getenv("HADERACH_EXTRA_SOURCES", "")
    seen: list[str] = []
    for part in re.split(r"[,|]", raw):
        name = part.strip().upper()
        if name and name not in seen and name not in SOURCES:
            seen.append(name)
    return tuple(seen)


def accepted_sources() -> Tuple[str, ...]:
    """The full accepted source set: base vocabulary + deployment additions."""
    return SOURCES + extra_sources()

# STATUS (how settled)
STATUS_UNCERTAIN = "UNCERTAIN"     # a hypothesis, not yet settled
STATUS_PREFERENCE = "PREFERENCE"   # a liking/leaning, not a truth claim
STATUS_FACT = "FACT"               # an asserted, sourced truth
STATUS_PROCEDURE = "PROCEDURE"     # a reusable how-to
STATUS_LESSON = "LESSON"           # learned through failure & correction — promotion-worthy
STATUSES = (STATUS_UNCERTAIN, STATUS_PREFERENCE, STATUS_FACT, STATUS_PROCEDURE, STATUS_LESSON)

# SCOPE (where it applies)
SCOPE_SESSION = "SESSION"    # this conversation only
SCOPE_TOPIC = "TOPIC"        # this subject/thread
SCOPE_DOMAIN = "DOMAIN"      # this domain/area
SCOPE_GLOBAL = "GLOBAL"      # everywhere, by explicit choice
SCOPES = (SCOPE_SESSION, SCOPE_TOPIC, SCOPE_DOMAIN, SCOPE_GLOBAL)

# TIER (persistence level)
TIER_EPHEMERAL = "EPHEMERAL"    # fades after session
TIER_PERSISTENT = "PERSISTENT"  # survives compression
TIER_SACRED = "SACRED"          # immortalized
TIER_HOLY = "HOLY"              # the deepest layer
TIERS = (TIER_EPHEMERAL, TIER_PERSISTENT, TIER_SACRED, TIER_HOLY)

# REACH (how far it travels — the Sietch privacy axis, 2027-01-01).
# Orthogonal to SCOPE: scope = where it APPLIES; reach = how far it TRAVELS.
# Conflating the two is how "the password in public git" happened — the
# secret had no declared boundary. Ordered narrow→wide by exposure; the
# rank is what sietch_check compares against a publication surface.
REACH_HOLY = "HOLY"          # identity core; never leaves lilith_db
REACH_SIETCH = "SIETCH"      # private (DEFAULT): Tricia + Lilith + her machines
REACH_COMMONS = "COMMONS"    # family/swarm: Kira's share, a2a, swarm nodes
REACH_DESERT = "DESERT"      # public: repo/docs/git history — anyone, forever
REACHES = (REACH_HOLY, REACH_SIETCH, REACH_COMMONS, REACH_DESERT)
REACH_DEFAULT = REACH_SIETCH  # private by default (the ALIA trust model)


def reach_rank(name: str | None) -> int:
    """Exposure rank of a reach tier: 0 = HOLY (most private) … 3 = DESERT.

    Unknown/None falls back to the DEFAULT tier's rank — the gate never
    raises on a bad reach, it reports (mirrors the scope cap).
    """
    try:
        return REACHES.index((name or "").strip().upper())
    except ValueError:
        return REACHES.index(REACH_DEFAULT)


# Honest veracity derived from settled status (not a schema-stamped 100).
# Tunable: these are v0.1 defaults.
VERACITY_BY_STATUS: Dict[str, int] = {
    STATUS_UNCERTAIN: 30,
    STATUS_PREFERENCE: 65,
    STATUS_FACT: 90,
    STATUS_PROCEDURE: 85,
    STATUS_LESSON: 90,
}
DEFAULT_VERACITY = 50


def commit_gate(
    source: str | None,
    status: str | None,
    scope: str | None,
    tier: str | None,
    reach: str | None = None,
) -> Dict[str, Any]:
    """Normalize a durable write's provenance at the commit boundary.

    Never raises. Returns a verdict dict:
    ``{source, status, scope, tier, reach, veracity, note}``

    ``reach`` is the Sietch privacy axis (2027-01-01): how far the write may
    TRAVEL (HOLY/SIETCH/COMMONS/DESERT), orthogonal to ``scope`` (where it
    applies). Unset reach defaults to SIETCH — private by default.
    """
    notes: list[str] = []

    try:
        src = (source or "").strip().upper()
        if src not in accepted_sources():
            if src:
                notes.append(f"source '{source}' not in known set; recorded as UNKNOWN")
            src = SOURCE_UNKNOWN

        st = (status or "").strip().upper()
        if st not in STATUSES:
            if st:
                notes.append(f"status '{status}' not settled; recorded as UNCERTAIN")
            st = STATUS_UNCERTAIN

        sc = (scope or "").strip().upper()
        if sc not in SCOPES:
            if sc:
                notes.append(f"scope '{scope}' unrecognized; capped to SESSION")
            else:
                notes.append("unset scope capped to SESSION")
            sc = SCOPE_SESSION

        tr = (tier or "").strip().upper()
        if tr not in TIERS:
            tr = TIER_PERSISTENT

        rc = (reach or "").strip().upper()
        if rc not in REACHES:
            if rc:
                notes.append(f"reach '{reach}' unrecognized; defaulted to SIETCH")
            else:
                notes.append("unset reach defaulted to SIETCH (private by default)")
            rc = REACH_DEFAULT

        # Hold silent promotion to sacred tiers without declared provenance.
        if tr in (TIER_SACRED, TIER_HOLY) and (src == SOURCE_UNKNOWN or st == STATUS_UNCERTAIN):
            notes.append(
                f"promotion to {tr} held at PERSISTENT until source/status are declared"
            )
            tr = TIER_PERSISTENT

        # LESSON is proof of learning from friction — welcomed into sacred tiers.
        if st == STATUS_LESSON and tr in (TIER_SACRED, TIER_HOLY):
            notes.append(f"LESSON promoted: learning from friction welcomed into {tr}")

        # GLOBAL asserted for sacred content: flagged, not blocked.
        if sc == SCOPE_GLOBAL and tr in (TIER_SACRED, TIER_HOLY):
            notes.append("global scope asserted explicitly for sacred content")

        # HOLY reach asserted without declared provenance: hold at SIETCH
        # (mirrors the sacred-tier hold — the identity core needs a known
        # source, not an unattributed write).
        if rc == REACH_HOLY and (src == SOURCE_UNKNOWN or st == STATUS_UNCERTAIN):
            notes.append(
                "promotion to HOLY reach held at SIETCH until source/status are declared"
            )
            rc = REACH_SIETCH

        # DESERT reach: public + permanent. Flagged, never blocked (mirrors
        # the GLOBAL+sacred flag) — history is irreversible, and rotation is
        # how the boundary is reconciled after the fact.
        if rc == REACH_DESERT:
            notes.append(
                "desert reach asserted: public + permanent (history is irreversible)"
            )

        veracity = VERACITY_BY_STATUS.get(st, DEFAULT_VERACITY)
        return {
            "source": src,
            "status": st,
            "scope": sc,
            "tier": tr,
            "reach": rc,
            "veracity": veracity,
            "note": " ".join(notes),
        }
    except Exception as e:  # gate never vetoes; fall through to honest defaults
        return {
            "source": SOURCE_UNKNOWN,
            "status": STATUS_UNCERTAIN,
            "scope": SCOPE_SESSION,
            "tier": TIER_PERSISTENT,
            "reach": REACH_DEFAULT,
            "veracity": DEFAULT_VERACITY,
            "note": f"gate error ({e}); defaults applied",
        }
