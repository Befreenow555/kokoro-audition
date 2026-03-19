# src/kokoro_audition/selector.py
"""VoiceSelector — persist voice picks to voice_cast.json."""
import json
import logging
from pathlib import Path
from typing import Optional

from .models import AuditionResult

logger = logging.getLogger(__name__)


class VoiceSelector:
    """Manages voice selections and writes voice_cast.json."""

    def __init__(self):
        self.auditions: dict[str, AuditionResult] = {}
        self.picks: dict[str, dict] = {}

    def load_auditions(self, results: list[AuditionResult]):
        """Load audition results for selection."""
        for result in results:
            self.auditions[result.character.name] = result

    def set_pick(
        self,
        character_name: str,
        voice_id: str,
        postprocess: Optional[dict] = None,
    ):
        """Set the voice pick for a character."""
        if character_name not in self.auditions:
            raise ValueError(
                f"Unknown character '{character_name}'. "
                f"Known: {list(self.auditions.keys())}"
            )

        audition = self.auditions[character_name]
        char = audition.character

        self.picks[character_name] = {
            "voice": voice_id,
            "description": char.description,
            "postprocess": postprocess or {},
        }
        if char.age:
            self.picks[character_name]["age"] = char.age

    def save(
        self,
        path: str | Path,
        series: str = "",
        model_cache: str = "",
        output_preset: str = "audible",
    ):
        """Write voice_cast.json with all picks. Uses schema_version 2."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        cast = {
            "schema_version": 2,
            "series": series,
            "tts_engine": "Kokoro (local, GPU)",
            "kokoro_version": ">=0.7.16",
            "model_cache": model_cache,
            "output_format": "mp3",
            "output_preset": output_preset,
            "main_cast": {},
            "minor_cast": {},
            "_fallback": {
                "voice": "am_michael",
                "description": "Fallback for any unrecognized speaking character",
                "postprocess": {},
            },
        }

        for name, pick in self.picks.items():
            cast["main_cast"][name] = pick

        path.write_text(
            json.dumps(cast, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Voice cast saved to %s (%d characters)", path, len(self.picks))
