# src/kokoro_audition/config.py
"""Default configuration for kokoro-audition."""
import platform
from pathlib import Path


def default_model_cache() -> Path:
    """Platform-appropriate default cache directory."""
    if platform.system() == "Windows":
        base = Path.home() / ".cache"
    else:
        import os
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "kokoro"


# Encoding presets: name → ffmpeg args
PRESETS = {
    "audible": {"format": "mp3", "bitrate": "192k", "sample_rate": 44100},
    "apple": {"format": "aac", "bitrate": "256k", "sample_rate": 44100},
    "spotify": {"format": "ogg", "bitrate": "256k", "sample_rate": 44100},
    "archive": {"format": "flac", "bitrate": None, "sample_rate": 44100},
    "draft": {"format": "mp3", "bitrate": "128k", "sample_rate": 24000},
    "video": {"format": "aac", "bitrate": "256k", "sample_rate": 48000},
}

WORKING_SAMPLE_RATE = 24000  # Kokoro native
WORKING_BIT_DEPTH = 16

# PostProcessor parameter ranges
SPEED_RANGE = (-50, 50)   # percentage
PITCH_RANGE = (-12, 12)   # semitones
