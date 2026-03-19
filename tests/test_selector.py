# tests/test_selector.py
"""Tests for VoiceSelector."""
import json
import pytest
from pathlib import Path
from kokoro_audition.selector import VoiceSelector
from kokoro_audition.models import (
    AuditionResult, Character, RankedVoice, Voice,
)


@pytest.fixture
def sample_results():
    v1 = Voice(id="af_bella", gender="female", accent="american", description="Warm")
    v2 = Voice(id="af_heart", gender="female", accent="american", description="Caring")
    char = Character(name="Zara", gender="female", description="Protagonist")
    return [AuditionResult(
        character=char,
        candidates=[
            RankedVoice(voice=v1, score=0.9, reasoning="Best match"),
            RankedVoice(voice=v2, score=0.8, reasoning="Good match"),
        ],
        sample_paths={},
    )]


def test_set_pick(sample_results):
    selector = VoiceSelector()
    selector.load_auditions(sample_results)
    selector.set_pick("Zara", "af_bella")
    assert selector.picks["Zara"]["voice"] == "af_bella"


def test_set_pick_with_postprocess(sample_results):
    selector = VoiceSelector()
    selector.load_auditions(sample_results)
    selector.set_pick("Zara", "af_bella", postprocess={"speed": -5, "pitch": 2})
    assert selector.picks["Zara"]["postprocess"] == {"speed": -5, "pitch": 2}


def test_save_voice_cast(sample_results, tmp_path):
    selector = VoiceSelector()
    selector.load_auditions(sample_results)
    selector.set_pick("Zara", "af_bella")

    out = tmp_path / "voice_cast.json"
    selector.save(str(out), series="TestSeries")

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    assert data["tts_engine"] == "Kokoro (local, GPU)"
    assert "Zara" in data["main_cast"]
    assert data["main_cast"]["Zara"]["voice"] == "af_bella"
    assert "_fallback" in data


def test_unknown_character_raises(sample_results):
    selector = VoiceSelector()
    selector.load_auditions(sample_results)
    with pytest.raises(ValueError):
        selector.set_pick("Unknown", "af_bella")
