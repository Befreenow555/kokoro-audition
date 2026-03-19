# tests/test_matcher.py
"""Tests for VoiceMatcher."""
from kokoro_audition.matcher import VoiceMatcher
from kokoro_audition.engine import KokoroEngine
from kokoro_audition.models import Character, RankedVoice


def test_match_filters_by_gender():
    engine = KokoroEngine()
    matcher = VoiceMatcher(engine)
    char = Character(name="Zara", gender="female", accent="american",
                     description="Friendly protagonist")
    results = matcher.match(char)
    assert len(results) >= 3
    assert all(r.voice.gender == "female" for r in results)


def test_match_prefers_accent():
    engine = KokoroEngine()
    matcher = VoiceMatcher(engine)
    char = Character(name="Fen", gender="female", accent="british",
                     description="Soft, dreamy")
    results = matcher.match(char)
    # British accent should score higher
    assert results[0].voice.accent == "british"


def test_match_returns_ranked_voices():
    engine = KokoroEngine()
    matcher = VoiceMatcher(engine)
    char = Character(name="Brix", gender="male", accent="american",
                     description="Deep, authoritative")
    results = matcher.match(char)
    assert all(isinstance(r, RankedVoice) for r in results)
    # Scores should be descending
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_match_max_candidates():
    engine = KokoroEngine()
    matcher = VoiceMatcher(engine, max_candidates=3)
    char = Character(name="Test", gender="female", accent="american")
    results = matcher.match(char)
    assert len(results) <= 3
