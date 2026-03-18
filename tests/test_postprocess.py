# tests/test_postprocess.py
"""Tests for PostProcessor."""
import numpy as np
import pytest
from kokoro_audition.postprocess import PostProcessor
from kokoro_audition.config import WORKING_SAMPLE_RATE


@pytest.fixture
def sample_audio():
    """Generate a 1-second sine wave at 440Hz."""
    sr = WORKING_SAMPLE_RATE
    t = np.linspace(0, 1.0, sr, dtype=np.float32)
    return np.sin(2 * np.pi * 440 * t)


def test_speed_slower(sample_audio):
    pp = PostProcessor()
    result = pp.apply(sample_audio, speed=-20)
    # 20% slower → longer audio
    assert len(result) > len(sample_audio)


def test_speed_faster(sample_audio):
    pp = PostProcessor()
    result = pp.apply(sample_audio, speed=20)
    # 20% faster → shorter audio
    assert len(result) < len(sample_audio)


def test_normalize(sample_audio):
    pp = PostProcessor()
    quiet = sample_audio * 0.1  # very quiet
    result = pp.apply(quiet, normalize=True)
    assert np.max(np.abs(result)) > np.max(np.abs(quiet))


def test_no_op(sample_audio):
    pp = PostProcessor()
    result = pp.apply(sample_audio)
    np.testing.assert_array_equal(result, sample_audio)


def test_speed_range_validation(sample_audio):
    pp = PostProcessor()
    with pytest.raises(ValueError):
        pp.apply(sample_audio, speed=-60)
    with pytest.raises(ValueError):
        pp.apply(sample_audio, speed=60)


def test_pitch_range_validation(sample_audio):
    pp = PostProcessor()
    with pytest.raises(ValueError):
        pp.apply(sample_audio, pitch=-15)
