"""CLI entry point: python -m kokoro_audition"""
import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(
        prog="kokoro-audition",
        description="Voice audition and TTS toolkit powered by Kokoro",
    )
    sub = parser.add_subparsers(dest="command")

    # setup
    setup_p = sub.add_parser("setup", help="Download models and verify environment")
    setup_p.add_argument("--model-cache", default=None, help="Model cache directory")
    setup_p.add_argument("--verify", action="store_true", help="Verify CUDA, ffmpeg, etc.")

    # voices
    sub.add_parser("voices", help="List available voices")

    # generate
    gen_p = sub.add_parser("generate", help="Generate audio from text")
    gen_p.add_argument("text", help="Text to generate")
    gen_p.add_argument("--voice", default="af_heart", help="Voice ID")
    gen_p.add_argument("--output", default="output.wav", help="Output file")

    # audition
    aud_p = sub.add_parser("audition", help="Run voice auditions for characters")
    aud_p.add_argument("--characters", required=True, help="JSON file with character definitions")
    aud_p.add_argument("--output-dir", default="auditions", help="Output directory")
    aud_p.add_argument("--max-candidates", type=int, default=5, help="Max candidates per character")

    args = parser.parse_args()

    if args.command == "setup":
        from .engine import KokoroEngine
        engine = KokoroEngine(model_cache=args.model_cache) if args.model_cache else KokoroEngine()
        info = engine.setup(verify=args.verify)
        print(json.dumps(info, indent=2))

    elif args.command == "voices":
        from .engine import KokoroEngine
        engine = KokoroEngine()
        for v in engine.list_voices():
            print(f"  {v.id:20s} {v.gender:8s} {v.accent:10s} {v.description}")

    elif args.command == "generate":
        from .engine import KokoroEngine
        from .media import MediaPipeline
        engine = KokoroEngine()
        engine.setup()
        wav = engine.generate(args.text, args.voice)
        media = MediaPipeline()
        from pathlib import Path
        media.save_segment(wav, Path(args.output))
        print(f"Saved: {args.output} ({len(wav) / engine.sample_rate:.1f}s)")

    elif args.command == "audition":
        from .engine import KokoroEngine
        from .matcher import VoiceMatcher
        from .auditioner import Auditioner
        from .models import Character
        import json
        from pathlib import Path

        chars_data = json.loads(Path(args.characters).read_text(encoding="utf-8"))
        characters = [Character(**c) for c in chars_data]

        engine = KokoroEngine()
        engine.setup()
        matcher = VoiceMatcher(engine, max_candidates=args.max_candidates)
        auditioner = Auditioner(engine, matcher)
        results = auditioner.run(characters=characters, output_dir=args.output_dir)

        for r in results:
            print(f"\n  {r.character.name}: {len(r.candidates)} candidates")
            for rv in r.candidates:
                print(f"    {rv.voice.id:20s} score={rv.score:.2f}  {rv.reasoning}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
