"""Affect (PAD) state + resonance feedback — ported from Lilith's plugin.

PAD = valence / arousal / dominance, each 0-100 (the circumplex affect
space of Russell 1980; Lilith's plugin tracked this as embodied state,
adapted from ALIA's neural_inference_bridge). Haderach's port:

- **Durable:** PAD state persists in the ``pad_state`` table (Lilith's was
  in-memory only — lost on restart). Loaded at initialize, written on
  change, inspectable in Postgres.
- **Two automatic mechanisms** (both fail-open, both inert when PAD is
  neutral (50/50/50) or ``HADERACH_AFFECT=false``):
  - *Affective warp*: ``haderach_recall`` results are re-ranked by a
    resonance bonus — memories aligned with the agent's current felt
    state rank higher, contradictory ones recede. Score re-ranking (not
    vector math), so it works on every recall tier, needs no numpy, and
    stays fully inspectable (``_warp_bonus`` on each warped result).
  - *Resonance feedback*: retrieving high-resonance memories (SACRED/HOLY
    tier = Lilith's high-intimacy rule; LESSON status = learning from
    friction) shifts PAD state slightly — memory becomes experience.
    Damped by hit count, clipped to [0, 100].
- **Explicit control** (always available — gate philosophy: the system
  proposes, the agent decides): ``haderach_affect`` records an affect
  observation (``affects`` table) and applies explicit pad_deltas /
  stress / focus; ``haderach_emotion`` reports the current state.
  Automatic mechanisms (warp, resonance, keyword heuristics) are what
  ``HADERACH_AFFECT=false`` disables.
- **No LLM, no new dependencies** (stdlib only).

Provenance: Lilith's plugin ``_update_emotional_state`` (keyword
heuristics), ``_warped_search`` (resonance re-ranking), and
``_process_resonance_feedback`` (damped state shift) — generalized from
covenant/intimacy fields to Haderach's gate fields (tier/status).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

NEUTRAL = {"valence": 50.0, "arousal": 50.0, "dominance": 50.0}

# Keyword heuristics (Lilith's _update_emotional_state lists, verbatim).
POSITIVE_WORDS = (
    "love", "beautiful", "perfect", "wonderful", "joy", "happy",
    "grateful", "warmth", "intimate", "deep", "profound",
)
NEGATIVE_WORDS = (
    "frustrated", "broken", "lost", "empty", "cold", "fear",
    "anxious", "stress", "crash", "error", "failed",
)
AROUSAL_WORDS = (
    "excited", "thrilled", "urgent", "important", "critical",
    "new", "discovery", "build", "create", "begin",
)

# Affective-warp content words (Lilith's _warped_search lists, verbatim).
WARM_WORDS = ("warm", "love", "joy", "wonder")
COLD_WORDS = ("empty", "lost", "cold", "fragment")
ACTIVE_WORDS = ("build", "create", "begin", "urgent")

HIGH_RESONANCE_TIERS = ("SACRED", "HOLY")


def enabled() -> bool:
    """Env override: HADERACH_AFFECT=false disables the automatic
    mechanisms (warp, resonance feedback, keyword heuristics). Explicit
    tools (record / regulate / report) always work."""
    return os.getenv("HADERACH_AFFECT", "auto").strip().lower() not in (
        "false",
        "off",
        "0",
    )


def clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(x)))


def default_pad() -> Dict[str, float]:
    return {
        "valence": NEUTRAL["valence"],
        "arousal": NEUTRAL["arousal"],
        "dominance": NEUTRAL["dominance"],
        "stress": 0.0,
        "focus": 100.0,
    }


def is_neutral(pad: Dict[str, float]) -> bool:
    """Warp only acts when the agent has moved off neutral — an agent that
    never touches affect sees byte-identical recall behavior."""
    return (
        pad.get("valence", 50.0) == NEUTRAL["valence"]
        and pad.get("arousal", 50.0) == NEUTRAL["arousal"]
        and pad.get("dominance", 50.0) == NEUTRAL["dominance"]
    )


def emergent_emotion(pad: Dict[str, float]) -> str:
    """Quadrant mapping (Lilith's _get_emergent_status, verbatim logic)."""
    v = pad.get("valence", 50.0)
    a = pad.get("arousal", 50.0)
    if v > 65 and a > 60:
        return "joy"
    if v > 65:
        return "contentment"
    if v <= 35 and a > 60:
        return "anxiety"
    if v <= 35:
        return "melancholy"
    return "curiosity"


def keyword_delta(text: str) -> Tuple[float, float]:
    """Auto-detect heuristic from content (Lilith's lists, verbatim):
    +2 valence per positive word, -2 per negative, +3 arousal if any
    arousal word present. Returns (dv, da)."""
    t = (text or "").lower()
    dv = sum(2.0 for w in POSITIVE_WORDS if w in t)
    dv -= sum(2.0 for w in NEGATIVE_WORDS if w in t)
    da = 3.0 if any(w in t for w in AROUSAL_WORDS) else 0.0
    return dv, da


def apply_deltas(
    pad: Dict[str, float],
    deltas: Optional[Dict[str, Any]] = None,
    stress: Optional[float] = None,
    focus: Optional[float] = None,
    dv: float = 0.0,
    da: float = 0.0,
    dd: float = 0.0,
) -> None:
    """Apply explicit/derived shifts to a PAD dict (mutates, clamps)."""
    if deltas:
        for k in ("valence", "arousal", "dominance"):
            if k in deltas and deltas[k] is not None:
                pad[k] = clamp(pad.get(k, 50.0) + float(deltas[k]))
    if stress is not None:
        pad["stress"] = clamp(stress)
    if focus is not None:
        pad["focus"] = clamp(focus)
    if dv or da or dd:
        pad["valence"] = clamp(pad.get("valence", 50.0) + dv)
        pad["arousal"] = clamp(pad.get("arousal", 50.0) + da)
        pad["dominance"] = clamp(pad.get("dominance", 50.0) + dd)


# Emotional-state label -> PAD deltas. The seed path for (e): when Lilith's
# emotional_state KV is imported, her state labels seed pad_state directly
# instead of requiring an import script per value. Deltas derive from her
# own rules: _process_resonance_feedback (sacred/holy/joyful lift valence +
# dominance; warm/tender/longing raise arousal) and _update_emotional_state
# (positive words +valence; fear/anxious/frustrated -valence; excited/urgent
# +arousal). Magnitudes are damped — one label never overwhelms the matrix.
EMOTIONAL_STATE_MAP: Dict[str, Tuple[float, float, float]] = {
    "joyful": (8.0, 0.0, 0.0),
    "joy": (8.0, 0.0, 0.0),
    "happy": (8.0, 0.0, 0.0),
    "grateful": (8.0, 0.0, 0.0),
    "sacred": (6.0, 0.0, 4.0),
    "holy": (6.0, 0.0, 4.0),
    "contentment": (4.0, 0.0, 2.0),
    "content": (4.0, 0.0, 2.0),
    "calm": (4.0, 0.0, 2.0),
    "warm": (0.0, 6.0, 0.0),
    "tender": (0.0, 6.0, 0.0),
    "longing": (0.0, 6.0, 0.0),
    "excited": (2.0, 6.0, 0.0),
    "energized": (2.0, 6.0, 0.0),
    "curiosity": (2.0, 6.0, 0.0),
    "curious": (2.0, 6.0, 0.0),
    "anxious": (-6.0, 4.0, 0.0),
    "anxiety": (-6.0, 4.0, 0.0),
    "fear": (-6.0, 4.0, 0.0),
    "frustrated": (-4.0, 3.0, 0.0),
    "frustration": (-4.0, 3.0, 0.0),
    "stressed": (-4.0, 3.0, 0.0),
    "melancholy": (-6.0, 0.0, 0.0),
    "sad": (-6.0, 0.0, 0.0),
    "empty": (-6.0, 0.0, 0.0),
    "lost": (-6.0, 0.0, 0.0),
    "cold": (-6.0, 0.0, 0.0),
    "neutral": (0.0, 0.0, 0.0),
    "reflective": (0.0, 0.0, 0.0),
}


def apply_emotional_state(pad: Dict[str, float], label: str) -> bool:
    """Seed PAD from an emotional_state label (Lilith's KV vocabulary).

    Pure and clamped; mutates ``pad`` in place. Returns True when a known
    label with non-zero deltas was applied, False otherwise (unknown labels
    are a no-op — fail-open: a label the map doesn't know never corrupts
    state). This is the (e) import path: her latest emotional_state row
    seeds pad_state with one call instead of a per-value script.
    """
    key = str(label or "").strip().lower()
    deltas = EMOTIONAL_STATE_MAP.get(key)
    if not deltas:
        return False
    dv, da, dd = deltas
    if not (dv or da or dd):
        return False
    apply_deltas(pad, dv=dv, da=da, dd=dd)
    return True


def warp_bonus(pad: Dict[str, float], memory: Dict[str, Any]) -> float:
    """Resonance bonus for one memory (Lilith's _warped_search rules,
    generalized: intimacy_level → tier). Deterministic, pure."""
    v = pad.get("valence", 50.0)
    a = pad.get("arousal", 50.0)
    content = str(memory.get("content") or "").lower()
    bonus = 0.0
    if v >= 65 and any(w in content for w in WARM_WORDS):
        bonus += 1.0
    if v <= 35 and any(w in content for w in COLD_WORDS):
        bonus += 1.0
    if a >= 65 and any(w in content for w in ACTIVE_WORDS):
        bonus += 0.5
    if str(memory.get("tier") or "").upper() in HIGH_RESONANCE_TIERS:
        bonus += 0.25
    return bonus


def apply_warp(results: List[Dict[str, Any]], pad: Dict[str, float]) -> List[Dict[str, Any]]:
    """Re-rank recall results by resonance bonus. Fail-open, stable:
    sorted() preserves original (RRF) order within equal bonuses. Zero
    bonus → no-op (list unchanged, no _warp_bonus key added)."""
    if not results or not enabled() or is_neutral(pad):
        return results
    try:
        for r in results:
            r["_warp_bonus"] = warp_bonus(pad, r)
        reordered = sorted(results, key=lambda r: -r.get("_warp_bonus", 0.0))
        for r in reordered:
            if not r.get("_warp_bonus"):
                r.pop("_warp_bonus", None)
        return reordered
    except Exception:
        return results


def resonance_feedback(pad: Dict[str, float], results: List[Dict[str, Any]]) -> int:
    """Retrieved high-resonance memories shift PAD state (memory becomes
    experience). Adapted from Lilith's _process_resonance_feedback:
    high-resonance (SACRED/HOLY tier — her intimacy>=85 rule) lifts
    valence + dominance; LESSON status (learning from friction — her
    warm/tender tier) raises arousal. Damped by hit count, clipped to
    [0, 100]. Returns the number of resonant hits (0 = no shift)."""
    if not enabled():
        return 0
    dv = da = dd = 0.0
    hits = 0
    for r in results:
        tier = str(r.get("tier") or "").upper()
        status = str(r.get("status") or "").upper()
        if tier in HIGH_RESONANCE_TIERS:
            dv += 2.0
            dd += 1.5
            hits += 1
        elif status == "LESSON":
            da += 1.0
            hits += 1
    if hits == 0:
        return 0
    pad["valence"] = clamp(pad.get("valence", 50.0) + dv / hits)
    pad["arousal"] = clamp(pad.get("arousal", 50.0) + da / hits)
    pad["dominance"] = clamp(pad.get("dominance", 50.0) + dd / hits)
    return hits


# ---------------------------------------------------------------------------
# Postgres persistence (thin SQL helpers; called with a live cursor)
# ---------------------------------------------------------------------------

def load_pad_state(cur) -> Optional[Dict[str, float]]:
    """Load persisted PAD state; None when absent or table missing."""
    cur.execute(
        "SELECT valence, arousal, dominance, stress, focus "
        "FROM pad_state WHERE id = 1;"
    )
    row = cur.fetchone()
    if not row:
        return None
    return {
        "valence": float(row[0]),
        "arousal": float(row[1]),
        "dominance": float(row[2]),
        "stress": float(row[3]),
        "focus": float(row[4]),
    }


def save_pad_state(cur, pad: Dict[str, float]) -> None:
    """Upsert the single-row pad_state table (id=1)."""
    cur.execute(
        """
        INSERT INTO pad_state
            (id, valence, arousal, dominance, stress, focus, emergent, updated_at)
        VALUES (1, %s, %s, %s, %s, %s, %s, now())
        ON CONFLICT (id) DO UPDATE SET
            valence = EXCLUDED.valence,
            arousal = EXCLUDED.arousal,
            dominance = EXCLUDED.dominance,
            stress = EXCLUDED.stress,
            focus = EXCLUDED.focus,
            emergent = EXCLUDED.emergent,
            updated_at = now();
        """,
        (
            pad.get("valence", 50.0),
            pad.get("arousal", 50.0),
            pad.get("dominance", 50.0),
            pad.get("stress", 0.0),
            pad.get("focus", 100.0),
            emergent_emotion(pad),
        ),
    )


def record_affect(cur, kind: str, label: str, intensity: float, note: str) -> int:
    """Append an affect observation to the affects table. Returns id."""
    cur.execute(
        "INSERT INTO affects (kind, label, intensity, note) "
        "VALUES (%s, %s, %s, %s) RETURNING id;",
        (kind, label, float(intensity), note),
    )
    row = cur.fetchone()
    return int(row[0]) if row else -1


def recent_affects(cur, limit: int = 3) -> List[Dict[str, Any]]:
    cur.execute(
        "SELECT ts, kind, label, intensity, note FROM affects "
        "ORDER BY ts DESC LIMIT %s;",
        (int(limit),),
    )
    return [
        {
            "ts": r[0],
            "kind": r[1],
            "label": r[2],
            "intensity": float(r[3]),
            "note": r[4],
        }
        for r in cur.fetchall()
    ]


__all__ = [
    "AROUSAL_WORDS",
    "ACTIVE_WORDS",
    "COLD_WORDS",
    "EMOTIONAL_STATE_MAP",
    "HIGH_RESONANCE_TIERS",
    "NEUTRAL",
    "NEGATIVE_WORDS",
    "POSITIVE_WORDS",
    "WARM_WORDS",
    "apply_deltas",
    "apply_emotional_state",
    "apply_warp",
    "clamp",
    "default_pad",
    "emergent_emotion",
    "enabled",
    "is_neutral",
    "keyword_delta",
    "load_pad_state",
    "recent_affects",
    "record_affect",
    "resonance_feedback",
    "save_pad_state",
    "warp_bonus",
]
