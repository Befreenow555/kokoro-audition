# tests/test_media.py
"""Tests for MediaPipeline."""
import wave
import numpy as np
import pytest
from pathlib import Path
from kokoro_audition.media import MediaPipeline
from kokoro_audition.models import TimedSegment
from kokoro_audition.config import WORKING_SAMPLE_RATE


def _make_wav(path: Path, duration_s: float = 1.0):
    """Create a test WAV file."""
    sr = WORKING_SAMPLE_RATE
    samples = np.zeros(int(sr * duration_s), dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_save_segment(tmp_path):
    media = MediaPipeline(preset="audible")
    audio = np.zeros(WORKING_SAMPLE_RATE, dtype=np.float32)  # 1 second
    out = tmp_path / "seg.wav"
    media.save_segment(audio, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_stitch(tmp_path):
    seg1 = tmp_path / "s1.wav"
    seg2 = tmp_path / "s2.wav"
    _make_wav(seg1, 1.0)
    _make_wav(seg2, 1.0)
    out = tmp_path / "chapter.wav"

    media = MediaPipeline(preset="audible")
    media.stitch([seg1, seg2], out)

    assert out.exists()
    with wave.open(str(out), "rb") as wf:
        duration = wf.getnframes() / wf.getframerate()
    assert duration >= 1.9  # ~2 seconds


def test_stitch_with_gap(tmp_path):
    seg1 = tmp_path / "s1.wav"
    seg2 = tmp_path / "s2.wav"
    _make_wav(seg1, 1.0)
    _make_wav(seg2, 1.0)
    out = tmp_path / "chapter.wav"

    media = MediaPipeline(preset="audible")
    media.stitch([seg1, seg2], out, gap_ms=500)

    with wave.open(str(out), "rb") as wf:
        duration = wf.getnframes() / wf.getframerate()
    assert duration >= 2.4  # 2s audio + 0.5s gap


def test_stitch_speaker_change_gap(tmp_path):
    """Speaker changes should insert speaker_change_gap_ms silence."""
    seg1 = tmp_path / "s1.wav"
    seg2 = tmp_path / "s2.wav"
    _make_wav(seg1, 1.0)
    _make_wav(seg2, 1.0)
    out = tmp_path / "chapter.wav"

    media = MediaPipeline(preset="audible")
    media.stitch([seg1, seg2], out, gap_ms=0,
                 speakers=["_narrator", "Zara"],
                 speaker_change_gap_ms=200)

    with wave.open(str(out), "rb") as wf:
        duration = wf.getnframes() / wf.getframerate()
    # 2s audio + 0.2s speaker-change gap
    assert duration >= 2.15


def test_timed_segments_with_speaker_gaps(tmp_path):
    """Timed segments should account for speaker-change gaps in timestamps."""
    seg1 = tmp_path / "s1.wav"
    seg2 = tmp_path / "s2.wav"
    _make_wav(seg1, 1.0)
    _make_wav(seg2, 1.0)

    media = MediaPipeline(preset="audible")
    timed = media.generate_timed_segments(
        [seg1, seg2], speakers=["_narrator", "Zara"], texts=["Hello", "Hi"],
        gap_ms=0, speaker_change_gap_ms=200,
    )
    # Second segment should start after gap
    assert abs(timed[1].start_s - 1.2) < 0.1


def test_encode_mp3(tmp_path):
    wav_path = tmp_path / "chapter.wav"
    _make_wav(wav_path, 2.0)
    mp3_path = tmp_path / "chapter.mp3"

    media = MediaPipeline(preset="audible")
    media.encode(wav_path, mp3_path)

    assert mp3_path.exists()
    assert mp3_path.stat().st_size > 0


def test_generate_timed_segments(tmp_path):
    seg1 = tmp_path / "s1.wav"
    seg2 = tmp_path / "s2.wav"
    _make_wav(seg1, 1.0)
    _make_wav(seg2, 2.0)

    media = MediaPipeline(preset="audible")
    speakers = ["_narrator", "Zara"]
    texts = ["Once upon a time", "I can do this!"]
    timed = media.generate_timed_segments(
        [seg1, seg2], speakers=speakers, texts=texts
    )

    assert len(timed) == 2
    assert timed[0].start_s == 0.0
    assert abs(timed[0].duration_s - 1.0) < 0.1
    assert abs(timed[1].start_s - 1.0) < 0.1
    assert timed[1].speaker == "Zara"


def test_generate_subtitles_srt(tmp_path):
    timed = [
        TimedSegment(text="Narration text.", speaker="_narrator",
                     start_s=0.0, end_s=2.0, duration_s=2.0),
        TimedSegment(text="I can do this!", speaker="Zara",
                     start_s=2.0, end_s=4.5, duration_s=2.5),
    ]
    out = tmp_path / "ch01.en.srt"

    media = MediaPipeline(preset="audible")
    media.generate_subtitles(timed, chapter=1, language="en", format="srt", output_path=out)

    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "Narration text." in content
    assert "[Zara]" in content
    assert "00:00:02,000" in content


def test_generate_subtitles_vtt(tmp_path):
    timed = [
        TimedSegment(text="Hello world.", speaker="_narrator",
                     start_s=0.0, end_s=1.5, duration_s=1.5),
    ]
    out = tmp_path / "ch01.en.vtt"

    media = MediaPipeline(preset="audible")
    media.generate_subtitles(timed, chapter=1, language="en", format="vtt", output_path=out)

    content = out.read_text(encoding="utf-8")
    assert content.startswith("WEBVTT")


def test_cleanup_segments(tmp_path):
    seg_dir = tmp_path / "segments"
    seg_dir.mkdir()
    (seg_dir / "s1.wav").write_bytes(b"\x00" * 100)
    (seg_dir / "s2.wav").write_bytes(b"\x00" * 100)

    media = MediaPipeline(preset="audible")
    media.cleanup_segments(seg_dir)

    assert not list(seg_dir.glob("*.wav"))
