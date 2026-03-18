# tests/test_models.py
"""Tests for data models."""
from kokoro_audition.models import Voice, Character, RankedVoice, TimedSegment


def test_voice_creation():
    v = Voice(id="af_bella", gender="female", accent="american", description="warm")
    assert v.id == "af_bella"
    assert v.gender == "female"


def test_character_defaults():
    c = Character(name="Zara", gender="female")
    assert c.age is None
    assert c.accent == "american"
    assert c.sample_lines == []


def test_ranked_voice():
    v = Voice(id="af_bella", gender="female", accent="american", description="warm")
    rv = RankedVoice(voice=v, score=0.9, reasoning="gender+accent match")
    assert rv.score == 0.9


def test_timed_segment():
    ts = TimedSegment(text="Hello", speaker="_narrator", start_s=0.0, end_s=1.5, duration_s=1.5)
    assert ts.end_s - ts.start_s == ts.duration_s
