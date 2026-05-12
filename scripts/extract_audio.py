from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_utils import extract_audio_from_video, extract_audio_segment
from src.json_utils import load_config, resolve_project_path


def main() -> int:
    config = load_config()
    movie_config = config.get("movie", {})
    audio_config = config.get("audio", {})

    sample_rate = int(audio_config.get("sample_rate", 24000))
    video_path = resolve_project_path(movie_config.get("local_video_path", "data/raw/shawshank.mp4"))
    full_wav_path = resolve_project_path("data/raw/shawshank_24k_mono.wav")
    segment_wav_path = resolve_project_path("data/raw/source_segment.wav")
    start = float(movie_config.get("use_segment_start", 600.0))
    end = float(movie_config.get("use_segment_end", 1200.0))

    if video_path.exists():
        print(f"Extracting full 24k mono audio from: {video_path}")
        extract_audio_from_video(video_path, full_wav_path, sample_rate)
        print(f"Wrote: {full_wav_path}")

        print(f"Extracting configured segment {start:.2f}s to {end:.2f}s")
        extract_audio_segment(video_path, segment_wav_path, start, end, sample_rate)
        print(f"Wrote: {segment_wav_path}")
        return 0

    if full_wav_path.exists():
        print(f"No video found, but existing WAV was found: {full_wav_path}")
        if not segment_wav_path.exists():
            print(f"Creating segment WAV from existing full WAV: {start:.2f}s to {end:.2f}s")
            extract_audio_segment(full_wav_path, segment_wav_path, start, end, sample_rate)
            print(f"Wrote: {segment_wav_path}")
        return 0

    if segment_wav_path.exists():
        print(f"No video or full WAV found, but segment WAV exists: {segment_wav_path}")
        print("Continuing is allowed for later steps.")
        return 0

    print("No video or WAV source found.")
    print(f"Expected video: {video_path}")
    print(f"Or existing WAV: {full_wav_path}")
    print("Please prepare legal source media first.")
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
