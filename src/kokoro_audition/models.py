# src/kokoro_audition/models.py
"""Data models for kokoro-audition."""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Voice:
    """A Kokoro TTS voice."""
    id: str              # e.g. "af_bella"
    gender: str          # "female" / "male"
    accent: str          # "american" / "british"
    description: str     # Human-readable traits


@dataclass
class Character:
    """A character to find a voice for."""
    name: str
    gender: str
    age: int | None = None
    accent: str = "american"
    description: str = ""
    sample_lines: list[str] = field(default_factory=list)


@dataclass
class RankedVoice:
    """A voice candidate with match score."""
    voice: Voice
    score: float         # 0-1 match confidence
    reasoning: str       # Why this voice fits


@dataclass
class AuditionResult:
    """Result of auditioning voices for a character."""
    character: Character
    candidates: list[RankedVoice]
    sample_paths: dict[str, Path] = field(default_factory=dict)  # voice_id → WAV


@dataclass
class TimedSegment:
    """A text segment with audio timing information."""
    text: str
    speaker: str         # character name or "_narrator"
    start_s: float       # Start time in chapter (seconds)
    end_s: float         # End time in chapter
    duration_s: float    # Segment audio duration


@dataclass
class SubtitleTrack:
    """A subtitle track for a chapter."""
    language: str        # ISO 639-1
    format: str          # "srt" or "vtt"
    chapter: int
    segments: list[TimedSegment] = field(default_factory=list)
