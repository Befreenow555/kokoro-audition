# src/kokoro_audition/auditioner.py
"""Auditioner — orchestrates voice audition workflow."""
import json
import logging
from pathlib import Path
from typing import Callable, Optional

from .engine import KokoroEngine
from .matcher import VoiceMatcher
from .models import AuditionResult, Character

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE = "The stars stretched endlessly above, each one a promise waiting to be kept."


class Auditioner:
    """Orchestrates the audition workflow: match → generate → save."""

    def __init__(self, engine: KokoroEngine, matcher: VoiceMatcher):
        self.engine = engine
        self.matcher = matcher

    def run(
        self,
        characters: list[Character],
        output_dir: str | Path = "auditions",
        sample_text_fn: Optional[Callable[[Character], list[str]]] = None,
    ) -> list[AuditionResult]:
        """Run auditions for all characters.

        For each character:
        1. Match to candidate voices via VoiceMatcher
        2. Generate a WAV sample for each candidate using sample dialogue
        3. Save samples to output_dir/{character_name}/{voice_id}.wav
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results = []

        for char in characters:
            logger.info("Auditioning for %s (%s, %s)", char.name, char.gender, char.accent)

            # Get candidate voices
            candidates = self.matcher.match(char)
            if not candidates:
                logger.warning("No candidates for %s", char.name)
                results.append(AuditionResult(character=char, candidates=[], sample_paths={}))
                continue

            # Get sample text
            if sample_text_fn:
                lines = sample_text_fn(char)
            elif char.sample_lines:
                lines = char.sample_lines
            else:
                lines = [_DEFAULT_SAMPLE]

            sample_text = " ".join(lines)

            # Generate samples
            char_dir = output_dir / char.name
            char_dir.mkdir(parents=True, exist_ok=True)
            sample_paths = {}

            for rv in candidates:
                wav_path = char_dir / f"{rv.voice.id}.wav"
                try:
                    audio = self.engine.generate(sample_text, rv.voice.id)
                    from .media import MediaPipeline
                    media = MediaPipeline()
                    media.save_segment(audio, wav_path)
                    sample_paths[rv.voice.id] = wav_path
                    logger.info("  %s → %s (%.1fs)", rv.voice.id, wav_path,
                                len(audio) / self.engine.sample_rate)
                except Exception as e:
                    logger.error("  %s FAILED: %s", rv.voice.id, e)

            # Save audition metadata
            meta = {
                "character": char.name,
                "gender": char.gender,
                "accent": char.accent,
                "description": char.description,
                "sample_text": sample_text,
                "candidates": [
                    {
                        "voice_id": rv.voice.id,
                        "score": rv.score,
                        "reasoning": rv.reasoning,
                        "sample_wav": str(sample_paths.get(rv.voice.id, "")),
                    }
                    for rv in candidates
                ],
            }
            meta_path = char_dir / "audition.json"
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

            results.append(AuditionResult(
                character=char, candidates=candidates, sample_paths=sample_paths
            ))

        return results
