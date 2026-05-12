from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.json_utils import load_config, resolve_project_path


def truthy(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def load_speaker_map(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"Speaker map file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    mapping = data.get("speaker_map", {})
    if not isinstance(mapping, dict):
        raise ValueError("speaker_map.yaml should contain a 'speaker_map' dictionary.")
    return {str(key).strip(): str(value).strip().upper() for key, value in mapping.items()}


def map_speaker(diar_speaker: str, speaker_map: dict[str, str]) -> tuple[str, bool]:
    diar_speaker = str(diar_speaker).strip()
    if diar_speaker in {"", "UNKNOWN", "MIXED"}:
        return "UNKNOWN", True

    speaker = speaker_map.get(diar_speaker, "UNKNOWN").strip().upper()
    if not speaker or speaker == "UNKNOWN":
        return "UNKNOWN", True
    return speaker, False


def main() -> int:
    config = load_config()
    auto_config = config.get("auto_annotation", {})
    if not auto_config:
        raise ValueError("Missing auto_annotation section in config.yaml")

    input_path = resolve_project_path(auto_config["auto_annotation_output_path"])
    output_path = resolve_project_path(auto_config["final_annotation_output_path"])
    speaker_map_path = resolve_project_path(auto_config["speaker_map_path"])

    if not input_path.exists():
        raise FileNotFoundError(
            f"Auto annotation CSV not found: {input_path}\n"
            "Run: python scripts/03_auto_speaker_label.py"
        )

    speaker_map = load_speaker_map(speaker_map_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_count = 0
    unknown_count = 0
    review_count = 0
    speaker_counts: Counter[str] = Counter()

    with input_path.open("r", newline="", encoding="utf-8-sig") as src, output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as dst:
        reader = csv.DictReader(src)
        required = {
            "index",
            "start",
            "end",
            "text",
            "diar_speaker",
            "confidence",
            "review_required",
            "scene_id",
            "keep",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

        writer = csv.DictWriter(
            dst,
            fieldnames=[
                "index",
                "start",
                "end",
                "text",
                "speaker",
                "diar_speaker",
                "confidence",
                "review_required",
                "scene_id",
                "keep",
            ],
        )
        writer.writeheader()
        for row in reader:
            total_count += 1
            speaker, map_review_required = map_speaker(row.get("diar_speaker", ""), speaker_map)
            review_required = truthy(row.get("review_required", "false")) or map_review_required
            if speaker == "UNKNOWN":
                unknown_count += 1
            if review_required:
                review_count += 1
            speaker_counts[speaker] += 1
            writer.writerow(
                {
                    "index": row.get("index", ""),
                    "start": row.get("start", ""),
                    "end": row.get("end", ""),
                    "text": row.get("text", ""),
                    "speaker": speaker,
                    "diar_speaker": row.get("diar_speaker", ""),
                    "confidence": row.get("confidence", "0.000"),
                    "review_required": bool_text(review_required),
                    "scene_id": row.get("scene_id", "scene_001"),
                    "keep": row.get("keep", "true"),
                }
            )

    print(f"Wrote mapped annotation CSV: {output_path}")
    print(f"Total subtitles: {total_count}")
    print(f"speaker=UNKNOWN: {unknown_count}")
    print(f"review_required=true: {review_count}")
    print("Speaker row counts:")
    for speaker, count in sorted(speaker_counts.items()):
        print(f"- {speaker}: {count}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
