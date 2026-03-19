# src/kokoro_audition/media.py
"""MediaPipeline — WAV segment management, stitching, encoding, subtitles."""
import logging
import subprocess
import wave
from pathlib import Path

import numpy as np

from .config import PRESETS, WORKING_SAMPLE_RATE
from .models import TimedSegment

logger = logging.getLogger(__name__)


class MediaPipeline:
    """Manages the audio lifecycle: save, stitch, encode, subtitle, cleanup."""

    def __init__(
        self,
        preset: str = "audible",
        format: str | None = None,
        bitrate: str | None = None,
        sample_rate: int | None = None,
    ):
        if preset and preset in PRESETS:
            cfg = PRESETS[preset]
            self.format = format or cfg["format"]
            self.bitrate = bitrate or cfg["bitrate"]
            self.output_sample_rate = sample_rate or cfg["sample_rate"]
        else:
            self.format = format or "mp3"
            self.bitrate = bitrate or "192k"
            self.output_sample_rate = sample_rate or 44100

        self.working_sample_rate = WORKING_SAMPLE_RATE

    def save_segment(self, audio: np.ndarray, path: Path):
        """Save a numpy audio array as a WAV file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.working_sample_rate)
            wf.writeframes(audio_int16.tobytes())

    def stitch(
        self,
        segment_paths: list[Path],
        output_path: Path,
        gap_ms: int = 0,
        speakers: list[str] | None = None,
        speaker_change_gap_ms: int = 150,
    ):
        """Concatenate WAV segments into a single WAV file.

        Args:
            segment_paths: ordered list of WAV files
            output_path: where to write the combined WAV
            gap_ms: silence gap between same-speaker segments (ms, default 0)
            speakers: speaker per segment — enables speaker-change gap logic
            speaker_change_gap_ms: gap when speaker changes (ms, default 150)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with wave.open(str(output_path), "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(self.working_sample_rate)

            for i, seg_path in enumerate(segment_paths):
                if not seg_path.exists():
                    logger.warning("Segment missing: %s", seg_path)
                    continue
                with wave.open(str(seg_path), "rb") as in_wf:
                    out_wf.writeframes(in_wf.readframes(in_wf.getnframes()))

                # Insert gap between segments (not after last)
                if i < len(segment_paths) - 1:
                    # Determine gap: speaker change → speaker_change_gap_ms, else gap_ms
                    if speakers and i + 1 < len(speakers) and speakers[i] != speakers[i + 1]:
                        actual_gap = speaker_change_gap_ms
                    else:
                        actual_gap = gap_ms

                    if actual_gap > 0:
                        gap_samples = int(self.working_sample_rate * actual_gap / 1000)
                        out_wf.writeframes(np.zeros(gap_samples, dtype=np.int16).tobytes())

    def encode(self, wav_path: Path, output_path: Path, **overrides):
        """Encode a WAV file to the configured output format via ffmpeg."""
        fmt = overrides.get("format", self.format)
        bitrate = overrides.get("bitrate", self.bitrate)
        sr = overrides.get("sample_rate", self.output_sample_rate)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = ["ffmpeg", "-y", "-i", str(wav_path), "-ar", str(sr)]

        if fmt == "mp3":
            cmd += ["-codec:a", "libmp3lame", "-b:a", bitrate]
        elif fmt == "aac":
            cmd += ["-codec:a", "aac", "-b:a", bitrate]
        elif fmt == "ogg":
            cmd += ["-codec:a", "libvorbis", "-b:a", bitrate]
        elif fmt == "flac":
            cmd += ["-codec:a", "flac"]
        else:
            cmd += ["-b:a", bitrate] if bitrate else []

        cmd.append(str(output_path))

        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg encode failed: {result.stderr.decode()[:500]}")

    def generate_timed_segments(
        self,
        segment_paths: list[Path],
        speakers: list[str] | None = None,
        texts: list[str] | None = None,
        gap_ms: int = 0,
        speaker_change_gap_ms: int = 0,
    ) -> list[TimedSegment]:
        """Read WAV durations and produce TimedSegment list with timestamps.

        Accounts for silence gaps between segments (same as stitch() uses)
        so subtitle timestamps match the stitched audio.
        """
        timed = []
        cumulative = 0.0

        for i, seg_path in enumerate(segment_paths):
            if not seg_path.exists():
                continue
            with wave.open(str(seg_path), "rb") as wf:
                duration = wf.getnframes() / wf.getframerate()

            speaker = speakers[i] if speakers and i < len(speakers) else "_narrator"
            text = texts[i] if texts and i < len(texts) else ""

            timed.append(TimedSegment(
                text=text,
                speaker=speaker,
                start_s=cumulative,
                end_s=cumulative + duration,
                duration_s=duration,
            ))
            cumulative += duration

            # Account for gaps between segments (matches stitch behavior)
            if i < len(segment_paths) - 1:
                next_speaker = speakers[i + 1] if speakers and i + 1 < len(speakers) else "_narrator"
                if speaker != next_speaker:
                    cumulative += speaker_change_gap_ms / 1000.0
                elif gap_ms > 0:
                    cumulative += gap_ms / 1000.0

        return timed

    def generate_subtitles(
        self,
        timed_segments: list[TimedSegment],
        chapter: int,
        language: str = "en",
        format: str = "srt",
        output_path: Path | None = None,
    ) -> Path:
        """Generate SRT or VTT subtitle file from timed segments.

        Speaker labels are prefixed as [Name] for non-narrator segments.
        """
        if format == "srt":
            content = self._format_srt(timed_segments)
        elif format == "vtt":
            content = self._format_vtt(timed_segments)
        else:
            raise ValueError(f"Unsupported subtitle format: {format}")

        if output_path is None:
            output_path = Path(f"chapter_{chapter:02d}.{language}.{format}")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
        return output_path

    def cleanup_segments(self, segment_dir: Path):
        """Remove WAV segment files from a directory."""
        segment_dir = Path(segment_dir)
        for wav in segment_dir.glob("*.wav"):
            wav.unlink()

    def _format_srt(self, segments: list[TimedSegment]) -> str:
        """Format segments as SRT subtitle text."""
        lines = []
        for i, seg in enumerate(segments, 1):
            start = self._format_time_srt(seg.start_s)
            end = self._format_time_srt(seg.end_s)
            text = f"[{seg.speaker}] {seg.text}" if seg.speaker != "_narrator" else seg.text
            lines.append(f"{i}\n{start} --> {end}\n{text}\n")
        return "\n".join(lines)

    def _format_vtt(self, segments: list[TimedSegment]) -> str:
        """Format segments as WebVTT subtitle text."""
        lines = ["WEBVTT\n"]
        for i, seg in enumerate(segments, 1):
            start = self._format_time_vtt(seg.start_s)
            end = self._format_time_vtt(seg.end_s)
            text = f"[{seg.speaker}] {seg.text}" if seg.speaker != "_narrator" else seg.text
            lines.append(f"{i}\n{start} --> {end}\n{text}\n")
        return "\n".join(lines)

    @staticmethod
    def _format_time_srt(seconds: float) -> str:
        """Format seconds as HH:MM:SS,mmm for SRT."""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    @staticmethod
    def _format_time_vtt(seconds: float) -> str:
        """Format seconds as HH:MM:SS.mmm for VTT."""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
