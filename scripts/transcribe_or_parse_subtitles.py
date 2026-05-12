from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.json_utils import load_config, resolve_project_path, write_json
from src.subtitle_utils import parse_srt_file, transcribe_with_faster_whisper, transcribe_with_whisper


def filter_to_segment(subtitles: list[dict], start: float, end: float) -> list[dict]:
    filtered = []
    for item in subtitles:
        item_start = float(item["start"])
        item_end = float(item["end"])
        if item_end < start or item_start > end:
            continue
        filtered.append(item)
    return filtered


def shift_subtitles(subtitles: list[dict], offset_seconds: float) -> list[dict]:
    shifted = []
    for item in subtitles:
        row = dict(item)
        row["start"] = round(float(row["start"]) + offset_seconds, 3)
        row["end"] = round(float(row["end"]) + offset_seconds, 3)
        shifted.append(row)
    return shifted


def maybe_shift_generated_segment_subtitles(
    subtitles: list[dict],
    segment_start: float,
    segment_end: float,
) -> list[dict]:
    """Generated SRT files from source_segment.wav are segment-relative."""
    if not subtitles or segment_start <= 0:
        return subtitles
    latest_end = max(float(item["end"]) for item in subtitles)
    segment_duration = segment_end - segment_start
    if latest_end <= segment_duration + 5.0:
        return shift_subtitles(subtitles, segment_start)
    return subtitles


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse subtitles or optionally transcribe audio.")
    parser.add_argument(
        "--transcribe",
        action="store_true",
        help="Use optional Whisper transcription if no SRT file exists.",
    )
    parser.add_argument(
        "--backend",
        choices=["openai", "faster"],
        default="openai",
        help="Whisper backend to use when --transcribe is enabled.",
    )
    parser.add_argument("--model", default="base", help="Whisper model name for optional transcription.")
    parser.add_argument(
        "--subtitle-language",
        default="english",
        choices=["original", "english"],
        help="Use 'english' to extract English text from bilingual subtitles.",
    )
    args = parser.parse_args()

    config = load_config()
    movie_config = config.get("movie", {})
    subtitle_path = resolve_project_path(movie_config.get("local_subtitle_path", "data/raw/shawshank.srt"))
    generated_srt_path = resolve_project_path("data/raw/generated.srt")
    output_path = resolve_project_path("data/processed/subtitles_raw.json")
    segment_start = float(movie_config.get("use_segment_start", 600.0))
    segment_end = float(movie_config.get("use_segment_end", 1200.0))

    if subtitle_path.exists():
        print(f"Parsing subtitle file: {subtitle_path}")
        subtitles = parse_srt_file(subtitle_path, language=args.subtitle_language)
        subtitles = filter_to_segment(subtitles, segment_start, segment_end)
        write_json(subtitles, output_path)
        print(f"Wrote {len(subtitles)} subtitles to: {output_path}")
        return 0

    if generated_srt_path.exists():
        print(f"Parsing existing generated subtitle file: {generated_srt_path}")
        subtitles = parse_srt_file(generated_srt_path, language=args.subtitle_language)
        subtitles = maybe_shift_generated_segment_subtitles(subtitles, segment_start, segment_end)
        subtitles = filter_to_segment(subtitles, segment_start, segment_end)
        write_json(subtitles, output_path)
        print(f"Wrote {len(subtitles)} subtitles to: {output_path}")
        return 0

    if not args.transcribe:
        print("No SRT subtitle file was found.")
        print(f"Expected subtitle path: {subtitle_path}")
        print("Add a legal subtitle file there, or run this script with --transcribe after installing Whisper.")
        print("Example: python scripts/02_transcribe_or_parse_subtitles.py --transcribe --backend openai")
        return 1

    segment_audio_path = resolve_project_path("data/raw/source_segment.wav")
    full_audio_path = resolve_project_path("data/raw/shawshank_24k_mono.wav")
    if segment_audio_path.exists():
        audio_path = segment_audio_path
        add_offset = segment_start
    elif full_audio_path.exists():
        audio_path = full_audio_path
        add_offset = 0.0
    else:
        print("No audio file found for transcription.")
        print("Run scripts/01_extract_audio.py first, or provide a legal subtitle file.")
        return 1

    print(f"Transcribing audio with {args.backend}-whisper: {audio_path}")
    if args.backend == "faster":
        transcribe_with_faster_whisper(audio_path, generated_srt_path, args.model)
    else:
        transcribe_with_whisper(audio_path, generated_srt_path, args.model)

    subtitles = parse_srt_file(generated_srt_path, language=args.subtitle_language)
    if add_offset:
        subtitles = shift_subtitles(subtitles, add_offset)
    subtitles = filter_to_segment(subtitles, segment_start, segment_end)
    write_json(subtitles, output_path)
    print(f"Wrote {len(subtitles)} subtitles to: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
