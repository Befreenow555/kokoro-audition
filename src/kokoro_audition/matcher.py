# src/kokoro_audition/matcher.py
"""VoiceMatcher — match characters to voices by gender, accent, description."""
import logging
from typing import Optional

from .engine import KokoroEngine
from .models import Character, RankedVoice, Voice

logger = logging.getLogger(__name__)


class VoiceMatcher:
    """Match characters to Kokoro voices using rule-based filtering.

    Optionally uses a Claude client for description-based ranking.
    Falls back to rule-based scoring if no Claude client provided.
    """

    def __init__(
        self,
        engine: KokoroEngine,
        claude_client=None,
        max_candidates: int = 5,
    ):
        self.engine = engine
        self.claude_client = claude_client
        self.max_candidates = max_candidates

    def match(self, character: Character) -> list[RankedVoice]:
        """Return ranked voice candidates for a character.

        Filtering:
        1. Gender must match (hard filter)
        2. Accent match scores higher (1.0 vs 0.5)
        3. If Claude client available, re-rank by description fit
        """
        voices = self.engine.list_voices()

        # Hard filter: gender
        pool = [v for v in voices if v.gender == character.gender]
        if not pool:
            logger.warning("No voices match gender '%s', using all voices", character.gender)
            pool = voices

        # Score by accent match
        ranked = []
        for voice in pool:
            if voice.accent == character.accent:
                score = 1.0
                reasoning = f"Gender and accent match ({voice.accent})"
            else:
                score = 0.5
                reasoning = f"Gender match, accent differs ({voice.accent} vs {character.accent})"
            ranked.append(RankedVoice(voice=voice, score=score, reasoning=reasoning))

        # Sort by score descending, then by voice id for determinism
        ranked.sort(key=lambda r: (-r.score, r.voice.id))

        # If Claude client available, re-rank top candidates by description fit
        if self.claude_client and character.description:
            top_n = ranked[: self.max_candidates * 2]
            ranked = self._rerank_with_claude(character, top_n)

        return ranked[: self.max_candidates]

    def _rerank_with_claude(
        self, character: Character, candidates: list[RankedVoice]
    ) -> list[RankedVoice]:
        """Use Claude to re-rank candidates by character description fit."""
        try:
            voice_list = "\n".join(
                f"- {rv.voice.id}: {rv.voice.description} ({rv.voice.accent})"
                for rv in candidates
            )
            prompt = (
                f"Rank these TTS voices for a character named '{character.name}'.\n"
                f"Character: {character.description}\n"
                f"Age: {character.age or 'unknown'}\n"
                f"Gender: {character.gender}, Preferred accent: {character.accent}\n\n"
                f"Available voices:\n{voice_list}\n\n"
                f"Return a JSON array of objects with 'voice_id', 'score' (0-1), "
                f"and 'reasoning' (one sentence). Best voice first."
            )

            import json
            response = self.claude_client.generate(prompt)
            json_str = response[response.find("["):response.rfind("]") + 1]
            rankings = json.loads(json_str)

            voice_map = {rv.voice.id: rv.voice for rv in candidates}
            reranked = []
            for r in rankings:
                vid = r["voice_id"]
                if vid in voice_map:
                    reranked.append(RankedVoice(
                        voice=voice_map[vid],
                        score=float(r["score"]),
                        reasoning=r["reasoning"],
                    ))

            return reranked if reranked else candidates

        except Exception as e:
            logger.warning("Claude re-ranking failed, using rule-based: %s", e)
            return candidates
