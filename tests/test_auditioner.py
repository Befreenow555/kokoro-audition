# tests/test_auditioner.py
"""Tests for Auditioner."""
import pytest
from pathlib import Path
from kokoro_audition.auditioner import Auditioner
from kokoro_audition.engine import KokoroEngine
from kokoro_audition.matcher import VoiceMatcher
from kokoro_audition.models import Character, AuditionResult


def test_audition_single_character(tmp_path):
    engine = KokoroEngine()
    engine.setup()
    matcher = VoiceMatcher(engine, max_candidates=2)
    auditioner = Auditioner(engine, matcher)

    chars = [Character(
        name="Zara",
        gender="female",
        accent="american",
        description="14yo protagonist",
        sample_lines=["I can do this!"],
    )]

    results = auditioner.run(characters=chars, output_dir=str(tmp_path))

    assert len(results) == 1
    assert isinstance(results[0], AuditionResult)
    assert results[0].character.name == "Zara"
    assert len(results[0].sample_paths) > 0
    # WAV files should exist
    for voice_id, wav_path in results[0].sample_paths.items():
        assert wav_path.exists()
        assert wav_path.stat().st_size > 0


def test_audition_creates_directory_structure(tmp_path):
    engine = KokoroEngine()
    engine.setup()
    matcher = VoiceMatcher(engine, max_candidates=2)
    auditioner = Auditioner(engine, matcher)

    chars = [
        Character(name="Zara", gender="female", sample_lines=["Hello"]),
        Character(name="Brix", gender="male", sample_lines=["Hi there"]),
    ]

    results = auditioner.run(characters=chars, output_dir=str(tmp_path))
    assert len(results) == 2
    # Each character should have its own directory
    assert (tmp_path / "Zara").exists()
    assert (tmp_path / "Brix").exists()
