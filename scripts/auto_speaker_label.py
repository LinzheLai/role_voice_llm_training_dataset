from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment_utils import assign_speaker_to_subtitle, compute_overlap
from src.diarization_utils import (
    load_pyannote_pipeline,
    run_diarization,
    save_diarization_segments,
)
from src.json_utils import load_config, read_json, resolve_project_path


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def total_overlap_seconds(subtitles: list[dict], segments: list[dict]) -> float:
    total = 0.0
    for subtitle in subtitles:
        for segment in segments:
            total += compute_overlap(
                subtitle["start"],
                subtitle["end"],
                segment["start"],
                segment["end"],
            )
    return total


def shift_segments(segments: list[dict], offset_seconds: float) -> list[dict]:
    shifted = []
    for segment in segments:
        shifted.append(
            {
                "start": round(float(segment["start"]) + offset_seconds, 3),
                "end": round(float(segment["end"]) + offset_seconds, 3),
                "speaker": segment["speaker"],
            }
        )
    return shifted


def align_diarization_to_subtitles(
    segments: list[dict],
    subtitles: list[dict],
    movie_segment_start: float,
) -> list[dict]:
    """Use absolute movie timestamps when subtitles are not segment-relative."""
    if not segments or not subtitles or movie_segment_start <= 0:
        return segments

    raw_overlap = total_overlap_seconds(subtitles, segments)
    shifted_segments = shift_segments(segments, movie_segment_start)
    shifted_overlap = total_overlap_seconds(subtitles, shifted_segments)
    if shifted_overlap > raw_overlap:
        print(
            f"Using diarization time offset +{movie_segment_start:.3f}s "
            "to match subtitle timestamps."
        )
        return shifted_segments
    return segments


def main() -> int:
    config = load_config()
    auto_config = config.get("auto_annotation", {})
    if not auto_config:
        raise ValueError("Missing auto_annotation section in config.yaml")

    token_env = str(auto_config.get("hf_token_env", "HF_TOKEN"))
    hf_token = os.environ.get(token_env, "").strip()
    source_audio_path = resolve_project_path(auto_config["source_audio_path"])
    subtitles_path = resolve_project_path(auto_config["subtitles_path"])
    diar_output_path = resolve_project_path(auto_config["diarization_output_path"])
    auto_output_path = resolve_project_path(auto_config["auto_annotation_output_path"])
    min_overlap_ratio = float(auto_config.get("min_overlap_ratio", 0.5))
    confident_overlap_ratio = float(auto_config.get("confident_overlap_ratio", 0.7))
    subtitle_time_padding = float(auto_config.get("subtitle_time_padding", 0.0))
    min_auto_label_duration = float(auto_config.get("min_auto_label_duration", 0.0))
    mixed_speaker_ratio = float(auto_config.get("mixed_speaker_ratio", 0.3))
    max_speakers = auto_config.get("max_speakers")
    max_speakers = int(max_speakers) if max_speakers is not None else None
    movie_segment_start = float(config.get("movie", {}).get("use_segment_start", 0.0))

    print(f"Loading pyannote pipeline with token from ${token_env}")
    pipeline = load_pyannote_pipeline(hf_token)

    print(f"Running diarization on: {source_audio_path}")
    diar_segments = run_diarization(source_audio_path, pipeline, max_speakers=max_speakers)
    save_diarization_segments(diar_segments, diar_output_path)
    print(f"Wrote diarization segments: {diar_output_path}")

    subtitles = read_json(subtitles_path)
    aligned_segments = align_diarization_to_subtitles(
        diar_segments,
        subtitles,
        movie_segment_start,
    )

    auto_output_path.parent.mkdir(parents=True, exist_ok=True)
    review_count = 0
    with auto_output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "index",
                "start",
                "end",
                "text",
                "diar_speaker",
                "confidence",
                "review_required",
                "scene_id",
                "keep",
            ],
        )
        writer.writeheader()
        for subtitle in subtitles:
            assigned = assign_speaker_to_subtitle(
                subtitle,
                aligned_segments,
                min_overlap_ratio=min_overlap_ratio,
                confident_overlap_ratio=confident_overlap_ratio,
                subtitle_time_padding=subtitle_time_padding,
                min_auto_label_duration=min_auto_label_duration,
                mixed_speaker_ratio=mixed_speaker_ratio,
            )
            review_required = bool(assigned["review_required"])
            if review_required:
                review_count += 1
            writer.writerow(
                {
                    "index": subtitle.get("index"),
                    "start": subtitle.get("start"),
                    "end": subtitle.get("end"),
                    "text": subtitle.get("text", ""),
                    "diar_speaker": assigned["diar_speaker"],
                    "confidence": f"{float(assigned['confidence']):.3f}",
                    "review_required": bool_text(review_required),
                    "scene_id": "scene_001",
                    "keep": "true",
                }
            )

    print(f"Wrote auto speaker annotation CSV: {auto_output_path}")
    print(f"Total subtitles: {len(subtitles)}")
    print(f"Review required: {review_count}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
