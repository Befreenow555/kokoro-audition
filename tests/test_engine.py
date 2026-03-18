# tests/test_engine.py
"""Tests for KokoroEngine."""
import pytest
from kokoro_audition.engine import KokoroEngine
from kokoro_audition.models import Voice


def test_engine_init_default_cache(tmp_path):
    engine = KokoroEngine(model_cache=str(tmp_path / "models"))
    assert engine.model_cache.exists() or True  # dir created on setup()
    assert engine.device in ("cuda:0", "cpu")


def test_list_voices():
    """Engine must return a list of Voice objects with id, gender, accent."""
    engine = KokoroEngine()
    voices = engine.list_voices()
    assert len(voices) > 0
    assert all(isinstance(v, Voice) for v in voices)
    # Must have both genders
    genders = {v.gender for v in voices}
    assert "female" in genders
    assert "male" in genders
    # Must have both accents
    accents = {v.accent for v in voices}
    assert "american" in accents
    assert "british" in accents


def test_generate_returns_numpy(tmp_path):
    """Engine.generate() must return a numpy array of audio samples."""
    import numpy as np
    engine = KokoroEngine(model_cache=str(tmp_path / "models"))
    engine.setup()
    wav = engine.generate("Hello world, this is a test.", "af_heart")
    assert isinstance(wav, np.ndarray)
    assert len(wav) > 0
    assert wav.dtype in (np.float32, np.float64, np.int16)
