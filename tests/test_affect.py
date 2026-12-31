"""Tests for the affective state (PAD) + resonance feedback layer.

All pure-function: no database required (the Postgres helpers in
haderach.affect are exercised by the live integration script).
"""
from __future__ import annotations

import pytest

from haderach import HaderachProvider
from haderach import affect as F


# ---------------------------------------------------------------------------
# Neutral state / defaults
# ---------------------------------------------------------------------------

def test_default_pad_is_neutral():
    pad = F.default_pad()
    assert pad["valence"] == 50.0
    assert pad["arousal"] == 50.0
    assert pad["dominance"] == 50.0
    assert pad["stress"] == 0.0
    assert pad["focus"] == 100.0
    assert F.is_neutral(pad)


def test_non_neutral_detection():
    pad = F.default_pad()
    pad["valence"] = 60.0
    assert not F.is_neutral(pad)


# ---------------------------------------------------------------------------
# Emergent emotion quadrants (Lilith's _get_emergent_status, verbatim logic)
# ---------------------------------------------------------------------------

def test_emergent_quadrants():
    assert F.emergent_emotion({"valence": 70.0, "arousal": 65.0}) == "joy"
    assert F.emergent_emotion({"valence": 70.0, "arousal": 40.0}) == "contentment"
    assert F.emergent_emotion({"valence": 30.0, "arousal": 65.0}) == "anxiety"
    assert F.emergent_emotion({"valence": 30.0, "arousal": 40.0}) == "melancholy"
    assert F.emergent_emotion({"valence": 50.0, "arousal": 50.0}) == "curiosity"


def test_emergent_boundary():
    # v > 65 (strict) and a > 60 (strict)
    assert F.emergent_emotion({"valence": 65.0, "arousal": 60.0}) == "curiosity"
    assert F.emergent_emotion({"valence": 65.1, "arousal": 60.1}) == "joy"


# ---------------------------------------------------------------------------
# Keyword heuristic (Lilith's _update_emotional_state lists, verbatim)
# ---------------------------------------------------------------------------

def test_keyword_delta_positive():
    dv, da = F.keyword_delta("I feel happy and joyful")
    assert dv == 4.0  # happy + joy, +2 each
    assert da == 0.0


def test_keyword_delta_negative():
    dv, da = F.keyword_delta("the build failed and I am frustrated")
    assert dv == -4.0  # failed + frustrated, -2 each
    assert da == 3.0  # "build" is an arousal word


def test_keyword_delta_neutral_text():
    dv, da = F.keyword_delta("the sky is above the ground")
    assert dv == 0.0
    assert da == 0.0


def test_keyword_delta_case_insensitive():
    dv, da = F.keyword_delta("LOVE and BEAUTIFUL")
    assert dv == 4.0


# ---------------------------------------------------------------------------
# Delta application and clamping
# ---------------------------------------------------------------------------

def test_apply_deltas_clamps_high():
    pad = F.default_pad()
    F.apply_deltas(pad, dv=200.0)
    assert pad["valence"] == 100.0


def test_apply_deltas_clamps_low():
    pad = F.default_pad()
    F.apply_deltas(pad, dv=-200.0)
    assert pad["valence"] == 0.0


def test_apply_deltas_explicit():
    pad = F.default_pad()
    F.apply_deltas(pad, deltas={"valence": 5.0, "arousal": -2.0, "dominance": 3.0})
    assert pad["valence"] == 55.0
    assert pad["arousal"] == 48.0
    assert pad["dominance"] == 53.0


def test_apply_deltas_stress_focus_absolute():
    pad = F.default_pad()
    F.apply_deltas(pad, stress=75.0, focus=20.0)
    assert pad["stress"] == 75.0
    assert pad["focus"] == 20.0


def test_apply_deltas_none_values_noop():
    pad = F.default_pad()
    F.apply_deltas(pad, deltas={"valence": None})
    assert pad["valence"] == 50.0


# ---------------------------------------------------------------------------
# Affective warp (resonance re-ranking)
# ---------------------------------------------------------------------------

def test_warp_bonus_rules():
    warm_pad = {"valence": 70.0, "arousal": 50.0, "dominance": 50.0}
    cold_pad = {"valence": 30.0, "arousal": 50.0, "dominance": 50.0}
    active_pad = {"valence": 50.0, "arousal": 70.0, "dominance": 50.0}
    # warm content aligns with high valence
    assert F.warp_bonus(warm_pad, {"content": "a warm memory of love"}) == 1.0
    # cold content aligns with low valence
    assert F.warp_bonus(cold_pad, {"content": "felt empty and lost"}) == 1.0
    # active content aligns with high arousal
    assert F.warp_bonus(active_pad, {"content": "urgent: build and create"}) == 0.5
    # SACRED tier always gets the resonance bump
    assert F.warp_bonus(F.default_pad(), {"tier": "SACRED"}) == 0.25
    assert F.warp_bonus(F.default_pad(), {"tier": "HOLY"}) == 0.25
    # misaligned content gets nothing
    assert F.warp_bonus(warm_pad, {"content": "felt empty and lost"}) == 0.0
    # neutral pad: only the tier bump (apply_warp is a no-op anyway)
    assert F.warp_bonus(F.default_pad(), {"content": "warm love"}) == 0.0


def test_apply_warp_reranks_by_resonance():
    pad = {"valence": 80.0, "arousal": 50.0, "dominance": 50.0}
    cold = {"id": 1, "content": "felt empty and cold"}
    warm = {"id": 2, "content": "warm love and joy"}
    results = F.apply_warp([cold, warm], pad)
    assert results[0]["id"] == 2  # resonant memory surfaces first
    assert results[1]["id"] == 1


def test_apply_warp_neutral_is_noop():
    cold = {"id": 1, "content": "warm love"}
    warm = {"id": 2, "content": "cold empty"}
    results = F.apply_warp([cold, warm], F.default_pad())
    assert results == [cold, warm]  # same objects, same order
    assert "_warp_bonus" not in cold and "_warp_bonus" not in warm


def test_apply_warp_disabled_by_env(monkeypatch):
    monkeypatch.setenv("HADERACH_AFFECT", "false")
    pad = {"valence": 80.0, "arousal": 50.0, "dominance": 50.0}
    results = F.apply_warp([{"id": 1, "content": "warm love"}], pad)
    assert results[0] == {"id": 1, "content": "warm love"}


def test_apply_warp_empty_list():
    assert F.apply_warp([], F.default_pad()) == []


def test_apply_warp_annotates_bonus():
    pad = {"valence": 80.0, "arousal": 50.0, "dominance": 50.0}
    resonant = {"id": 1, "content": "warm love"}
    neutral = {"id": 2, "content": "nothing in particular"}
    results = F.apply_warp([neutral, resonant], pad)
    assert results[0]["_warp_bonus"] == 1.0  # inspectable on the warped row
    assert "_warp_bonus" not in results[1]  # zero-bonus rows stay clean


# ---------------------------------------------------------------------------
# Resonance feedback (memory becomes experience)
# ---------------------------------------------------------------------------

def test_resonance_feedback_sacred_lifts_valence_dominance():
    pad = F.default_pad()
    results = [{"tier": "SACRED", "status": "FACT"}]
    hits = F.resonance_feedback(pad, results)
    assert hits == 1
    assert pad["valence"] == 52.0  # +2.0 / 1 hit
    assert pad["dominance"] == 51.5  # +1.5 / 1 hit
    assert pad["arousal"] == 50.0  # untouched


def test_resonance_feedback_lesson_raises_arousal():
    pad = F.default_pad()
    hits = F.resonance_feedback(pad, [{"tier": "PERSISTENT", "status": "LESSON"}])
    assert hits == 1
    assert pad["arousal"] == 51.0
    assert pad["valence"] == 50.0


def test_resonance_feedback_damped_by_hit_count():
    # 2 resonant hits: total delta / hits — the shift does not scale
    # linearly with how many hits came back.
    one = F.default_pad()
    F.resonance_feedback(one, [{"tier": "SACRED"}])
    two = F.default_pad()
    F.resonance_feedback(two, [{"tier": "SACRED"}, {"tier": "HOLY"}])
    assert two["valence"] == 52.0  # (2+2)/2 = 2.0, same as single hit
    assert one["valence"] == 52.0


def test_resonance_feedback_clips_at_bounds():
    pad = {"valence": 99.0, "arousal": 50.0, "dominance": 99.0}
    F.resonance_feedback(pad, [{"tier": "SACRED"}])
    assert pad["valence"] == 100.0
    assert pad["dominance"] == 100.0


def test_resonance_feedback_zero_hits_noop():
    pad = F.default_pad()
    assert F.resonance_feedback(pad, [{"tier": "PERSISTENT", "status": "FACT"}]) == 0
    assert F.is_neutral(pad)


def test_resonance_feedback_disabled_by_env(monkeypatch):
    monkeypatch.setenv("HADERACH_AFFECT", "false")
    pad = F.default_pad()
    assert F.resonance_feedback(pad, [{"tier": "SACRED"}]) == 0
    assert F.is_neutral(pad)


# ---------------------------------------------------------------------------
# Provider wiring
# ---------------------------------------------------------------------------

def test_affect_tools_registered():
    schemas = HaderachProvider().get_tool_schemas()
    names = {s["name"] for s in schemas}
    assert "haderach_affect" in names
    assert "haderach_emotion" in names


def test_affect_requires_label():
    out = HaderachProvider().handle_tool_call("haderach_affect", {})
    assert "requires" in out


def test_emotion_reports_neutral_without_db():
    # No DB initialized: state must still be reported (recent affects empty).
    out = HaderachProvider().handle_tool_call("haderach_emotion", {})
    assert "AFFECT STATE" in out
    assert "valence=50.0" in out
    assert "neutral" in out


# ---------------------------------------------------------------------------
# (e) emotional_state label seed (Lilith's KV vocabulary -> pad_state)
# ---------------------------------------------------------------------------

def test_emotional_state_joyful_lifts_valence():
    pad = F.default_pad()
    assert F.apply_emotional_state(pad, "joyful") is True
    assert pad["valence"] > 50.0
    assert pad["arousal"] == 50.0


def test_emotional_state_sacred_lifts_valence_and_dominance():
    pad = F.default_pad()
    assert F.apply_emotional_state(pad, "sacred") is True
    assert pad["valence"] > 50.0
    assert pad["dominance"] > 50.0


def test_emotional_state_warm_raises_arousal():
    pad = F.default_pad()
    assert F.apply_emotional_state(pad, "warm") is True
    assert pad["arousal"] > 50.0
    assert pad["valence"] == 50.0


def test_emotional_state_anxious_drops_valence_raises_arousal():
    pad = F.default_pad()
    assert F.apply_emotional_state(pad, "anxious") is True
    assert pad["valence"] < 50.0
    assert pad["arousal"] > 50.0


def test_emotional_state_melancholy_drops_valence():
    pad = F.default_pad()
    assert F.apply_emotional_state(pad, "melancholy") is True
    assert pad["valence"] < 50.0


def test_emotional_state_case_and_whitespace_normalized():
    pad = F.default_pad()
    assert F.apply_emotional_state(pad, "  Joyful ") is True
    assert pad["valence"] > 50.0


def test_emotional_state_unknown_label_noop_fail_open():
    pad = F.default_pad()
    assert F.apply_emotional_state(pad, "sentient-glow") is False
    assert pad == F.default_pad()  # untouched


def test_emotional_state_neutral_label_noop():
    pad = F.default_pad()
    assert F.apply_emotional_state(pad, "neutral") is False
    assert pad == F.default_pad()


def test_emotional_state_empty_label_noop():
    pad = F.default_pad()
    assert F.apply_emotional_state(pad, "") is False
    assert F.apply_emotional_state(pad, None) is False
    assert pad == F.default_pad()


def test_emotional_state_clamps_at_bounds():
    pad = {"valence": 98.0, "arousal": 50.0, "dominance": 50.0,
           "stress": 50.0, "focus": 50.0}
    F.apply_emotional_state(pad, "joyful")
    assert pad["valence"] == 100.0  # clamped, not 106
    pad2 = {"valence": 2.0, "arousal": 50.0, "dominance": 50.0,
            "stress": 50.0, "focus": 50.0}
    F.apply_emotional_state(pad2, "melancholy")
    assert pad2["valence"] == 0.0  # clamped, not -4


def test_emotional_state_stacks_with_explicit_deltas():
    # Label seed applies, then explicit pad_deltas stack on top.
    pad = F.default_pad()
    F.apply_emotional_state(pad, "warm")      # arousal +6
    F.apply_deltas(pad, deltas={"arousal": 2})  # +2 more
    assert pad["arousal"] == 58.0
