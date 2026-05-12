from __future__ import annotations

import argparse
import csv
import sys
from collections import OrderedDict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.json_utils import load_config, resolve_project_path, write_json
from src.subtitle_utils import clean_subtitle_text, is_sound_effect


def truthy(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build dialogues from a speaker annotation CSV.")
    parser.add_argument(
        "--annotation_csv",
        default="data/processed/speaker_annotation_filled.csv",
        help="Annotation CSV path. Defaults to the original manual filled CSV.",
    )
    parser.add_argument(
        "--include_review_required",
        action="store_true",
        help="Keep rows marked review_required=true when using auto annotations.",
    )
    args = parser.parse_args()

    config = load_config()
    movie_title = config.get("movie", {}).get("title", "The Shawshank Redemption")
    input_path = resolve_project_path(args.annotation_csv)
    output_path = resolve_project_path("data/processed/dialogues.json")

    if not input_path.exists():
        print(f"Missing filled speaker annotation CSV: {input_path}")
        print("Edit a speaker annotation CSV first, or pass --annotation_csv with a valid path.")
        return 1

    scenes: OrderedDict[str, list[dict]] = OrderedDict()
    with input_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"index", "start", "end", "text", "speaker", "scene_id", "keep"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

        for row in reader:
            text = clean_subtitle_text(row.get("text", ""))
            speaker = row.get("speaker", "").strip().upper()
            scene_id = row.get("scene_id", "").strip() or "scene_001"
            if not truthy(row.get("keep", "true")):
                continue
            if not args.include_review_required and truthy(row.get("review_required", "false")):
                continue
            if speaker in {"", "UNKNOWN", "MIXED"}:
                continue
            if not text or is_sound_effect(text):
                continue
            message = {
                "speaker": speaker,
                "text": text,
                "start": round(float(row["start"]), 3),
                "end": round(float(row["end"]), 3),
            }
            scenes.setdefault(scene_id, []).append(message)

    dialogues = []
    for idx, (scene_id, messages) in enumerate(scenes.items(), start=1):
        if not messages:
            continue
        messages = sorted(messages, key=lambda item: (item["start"], item["end"]))
        dialogues.append(
            {
                "movie": movie_title,
                "scene_id": scene_id,
                "dialogue_id": f"dlg_{idx:03d}",
                "messages": messages,
            }
        )

    write_json(dialogues, output_path)
    print(f"Wrote {len(dialogues)} dialogues to: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
