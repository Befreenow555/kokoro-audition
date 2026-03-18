# src/kokoro_audition/engine.py
"""KokoroEngine — wraps Kokoro TTS for voice generation."""
import logging
from pathlib import Path
from typing import Optional

import numpy as np

from .config import default_model_cache, WORKING_SAMPLE_RATE
from .models import Voice

logger = logging.getLogger(__name__)

# Kokoro voice metadata: id → (gender, accent, description)
# Prefix convention: a=American, b=British, f=female, m=male
_VOICE_META = {
    "af_alloy": ("female", "american", "Neutral, balanced"),
    "af_aoede": ("female", "american", "Warm, melodic"),
    "af_bella": ("female", "american", "Warm, friendly"),
    "af_heart": ("female", "american", "Expressive, caring"),
    "af_jessica": ("female", "american", "Clear, professional"),
    "af_kore": ("female", "american", "Youthful, bright"),
    "af_nicole": ("female", "american", "Smooth, composed"),
    "af_nova": ("female", "american", "Energetic, confident"),
    "af_river": ("female", "american", "Calm, flowing"),
    "af_sarah": ("female", "american", "Gentle, approachable"),
    "af_sky": ("female", "american", "Light, airy"),
    "am_adam": ("male", "american", "Deep, authoritative"),
    "am_echo": ("male", "american", "Resonant, warm"),
    "am_eric": ("male", "american", "Friendly, casual"),
    "am_liam": ("male", "american", "Young, energetic"),
    "am_michael": ("male", "american", "Strong, commanding"),
    "am_onyx": ("male", "american", "Rich, deep"),
    "am_puck": ("male", "american", "Playful, quick"),
    "am_santa": ("male", "american", "Warm, jolly"),
    "bf_alice": ("female", "british", "Refined, composed"),
    "bf_emma": ("female", "british", "Warm, youthful"),
    "bf_isabella": ("female", "british", "Elegant, precise"),
    "bf_lily": ("female", "british", "Soft, gentle"),
    "bm_daniel": ("male", "british", "Steady, articulate"),
    "bm_fable": ("male", "british", "Storytelling, expressive"),
    "bm_george": ("male", "british", "Distinguished, formal"),
    "bm_lewis": ("male", "british", "Thoughtful, measured"),
}


class KokoroEngine:
    """Wraps Kokoro TTS for audio generation with GPU support and CPU fallback."""

    def __init__(self, model_cache: Optional[str] = None):
        self.model_cache = Path(model_cache) if model_cache else default_model_cache()
        self.model_cache.mkdir(parents=True, exist_ok=True)
        self._pipeline = None
        self._device = None

    @property
    def device(self) -> str:
        """Return the active device string."""
        if self._device is None:
            import torch
            if torch.cuda.is_available():
                self._device = "cuda:0"
            else:
                self._device = "cpu"
                logger.warning("CUDA not available — falling back to CPU (10x slower)")
        return self._device

    @property
    def sample_rate(self) -> int:
        return WORKING_SAMPLE_RATE

    def setup(self, verify: bool = False) -> dict:
        """Pre-download models and optionally verify the full environment.

        Returns dict with device, cache size, and verification results.
        """
        import torch
        import shutil

        info = {
            "device": self.device,
            "cuda_available": torch.cuda.is_available(),
            "model_cache": str(self.model_cache),
        }

        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["vram_total_mb"] = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
            free, total = torch.cuda.mem_get_info(0)
            info["vram_free_mb"] = free // (1024 * 1024)

        # Initialize pipeline (triggers model download)
        self._get_pipeline(lang_code="a")

        # Cache size
        cache_size = sum(f.stat().st_size for f in self.model_cache.rglob("*") if f.is_file())
        info["cache_size_mb"] = round(cache_size / (1024 * 1024), 1)

        if verify:
            # Check ffmpeg
            ffmpeg_path = shutil.which("ffmpeg")
            info["ffmpeg_available"] = ffmpeg_path is not None

            if not ffmpeg_path:
                raise RuntimeError(
                    "ffmpeg not found on PATH. Install: winget install Gyan.FFmpeg "
                    "or download from https://ffmpeg.org/download.html"
                )

            # Test generation
            test_wav = self.generate("Testing one two three.", "af_heart")
            info["test_generation"] = "PASS" if len(test_wav) > 0 else "FAIL"

        logger.info("KokoroEngine setup complete: %s", info)
        return info

    def _get_pipeline(self, lang_code: str = "a"):
        """Lazy-init the Kokoro pipeline for the given lang_code (a=American, b=British)."""
        if self._pipeline is None or getattr(self._pipeline, "lang_code", "a") != lang_code:
            import kokoro
            self._pipeline = kokoro.KPipeline(
                lang_code=lang_code,
                repo_id="hexgrad/Kokoro-82M",
                device=self.device,
            )
        return self._pipeline

    def list_voices(self) -> list[Voice]:
        """Return all available English voices with metadata."""
        return [
            Voice(id=vid, gender=meta[0], accent=meta[1], description=meta[2])
            for vid, meta in _VOICE_META.items()
        ]

    def generate(self, text: str, voice_id: str) -> np.ndarray:
        """Generate audio for text using the specified voice.

        Returns numpy array of audio samples at self.sample_rate.
        """
        import torch

        # Set language code based on voice prefix (a=American, b=British)
        lang_code = "a" if voice_id.startswith("a") else "b"
        pipeline = self._get_pipeline(lang_code=lang_code)

        try:
            # Kokoro returns a generator of Result objects that unpack as (graphemes, phonemes, audio)
            audio_chunks = []
            for _gs, _ps, audio in pipeline(text, voice=voice_id):
                if audio is not None:
                    if isinstance(audio, torch.Tensor):
                        audio = audio.cpu().numpy()
                    audio_chunks.append(audio)

            if not audio_chunks:
                raise RuntimeError(f"Kokoro produced no audio for voice {voice_id}")

            return np.concatenate(audio_chunks)

        except torch.cuda.OutOfMemoryError:
            logger.warning("CUDA OOM — clearing cache and retrying on CPU")
            torch.cuda.empty_cache()
            self._device = "cpu"
            self._pipeline = None  # Force re-init on CPU
            return self.generate(text, voice_id)  # Recursive retry on CPU
