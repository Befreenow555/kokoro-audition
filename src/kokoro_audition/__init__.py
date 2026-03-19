# src/kokoro_audition/__init__.py
"""kokoro-audition — Reusable voice audition and TTS toolkit."""
__version__ = "0.1.0"

from .models import (
    Voice, Character, RankedVoice, AuditionResult,
    TimedSegment, SubtitleTrack,
)
from .config import PRESETS, default_model_cache
from .engine import KokoroEngine
from .postprocess import PostProcessor
from .media import MediaPipeline
from .matcher import VoiceMatcher
from .auditioner import Auditioner
from .selector import VoiceSelector
