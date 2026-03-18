# src/kokoro_audition/postprocess.py
"""PostProcessor — pitch, speed, and normalization for audio segments."""
import logging
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .config import SPEED_RANGE, PITCH_RANGE, WORKING_SAMPLE_RATE

logger = logging.getLogger(__name__)


class PostProcessor:
    """Apply pitch, speed, and normalization adjustments to audio."""

    def __init__(self, sample_rate: int = WORKING_SAMPLE_RATE):
        self.sample_rate = sample_rate

    def apply(
        self,
        audio: np.ndarray,
        speed: int = 0,
        pitch: int = 0,
        normalize: bool = False,
    ) -> np.ndarray:
        """Apply post-processing to audio.

        Args:
            audio: numpy array of audio samples
            speed: percentage change (-50 to +50). Negative = slower.
            pitch: semitones shift (-12 to +12). Negative = deeper.
            normalize: peak-normalize to -1dBFS

        Returns:
            Processed numpy array
        """
        if speed != 0:
            if not (SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]):
                raise ValueError(f"speed must be {SPEED_RANGE[0]} to {SPEED_RANGE[1]}, got {speed}")
            audio = self._adjust_speed(audio, speed)

        if pitch != 0:
            if not (PITCH_RANGE[0] <= pitch <= PITCH_RANGE[1]):
                raise ValueError(f"pitch must be {PITCH_RANGE[0]} to {PITCH_RANGE[1]}, got {pitch}")
            audio = self._adjust_pitch(audio, pitch)

        if normalize:
            audio = self._normalize(audio)

        return audio

    def _adjust_speed(self, audio: np.ndarray, speed_pct: int) -> np.ndarray:
        """Adjust speed by percentage using scipy interpolation."""
        factor = 1.0 + (speed_pct / 100.0)  # +20 → 1.2x speed
        if factor <= 0:
            factor = 0.1

        from scipy.interpolate import interp1d

        original_length = len(audio)
        new_length = int(original_length / factor)
        if new_length < 1:
            return audio

        x_original = np.linspace(0, 1, original_length)
        x_new = np.linspace(0, 1, new_length)
        interpolator = interp1d(x_original, audio, kind="linear")
        return interpolator(x_new).astype(audio.dtype)

    def _adjust_pitch(self, audio: np.ndarray, semitones: int) -> np.ndarray:
        """Adjust pitch using ffmpeg rubberband filter.

        Falls back to simple resampling if ffmpeg/rubberband unavailable.
        """
        try:
            return self._pitch_via_ffmpeg(audio, semitones)
        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.warning("ffmpeg rubberband unavailable, using simple pitch shift")
            return self._pitch_simple(audio, semitones)

    def _pitch_via_ffmpeg(self, audio: np.ndarray, semitones: int) -> np.ndarray:
        """Use ffmpeg rubberband for high-quality pitch shift."""
        import wave

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "in.wav"
            out_path = Path(tmpdir) / "out.wav"

            self._write_wav(audio, in_path)

            cmd = [
                "ffmpeg", "-y", "-i", str(in_path),
                "-af", f"rubberband=pitch={2 ** (semitones / 12.0)}",
                str(out_path),
            ]
            subprocess.run(cmd, capture_output=True, check=True)

            return self._read_wav(out_path)

    def _pitch_simple(self, audio: np.ndarray, semitones: int) -> np.ndarray:
        """Simple pitch shift via resampling (changes duration slightly)."""
        factor = 2 ** (semitones / 12.0)
        from scipy.interpolate import interp1d

        original_length = len(audio)
        new_length = int(original_length / factor)
        if new_length < 1:
            return audio

        x_original = np.linspace(0, 1, original_length)
        x_new = np.linspace(0, 1, new_length)
        interpolator = interp1d(x_original, audio, kind="linear")
        return interpolator(x_new).astype(audio.dtype)

    def _normalize(self, audio: np.ndarray, target_dbfs: float = -1.0) -> np.ndarray:
        """Peak-normalize audio to target dBFS."""
        peak = np.max(np.abs(audio))
        if peak == 0:
            return audio
        target_linear = 10 ** (target_dbfs / 20.0)
        return (audio * (target_linear / peak)).astype(audio.dtype)

    def _write_wav(self, audio: np.ndarray, path: Path):
        """Write numpy array to WAV file."""
        import wave
        audio_int16 = (audio * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_int16.tobytes())

    def _read_wav(self, path: Path) -> np.ndarray:
        """Read WAV file to numpy array."""
        import wave
        with wave.open(str(path), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
