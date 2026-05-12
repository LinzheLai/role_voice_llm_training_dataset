from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.json_utils import read_json, resolve_project_path


def main() -> int:
    subtitles_path = resolve_project_path("data/processed/subtitles_raw.json")
    output_path = resolve_project_path("data/processed/speaker_annotation_template.csv")

    subtitles = read_json(subtitles_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["index", "start", "end", "text", "speaker", "scene_id", "keep"],
        )
        writer.writeheader()
        for row in subtitles:
            writer.writerow(
                {
                    "index": row.get("index"),
                    "start": row.get("start"),
                    "end": row.get("end"),
                    "text": row.get("text"),
                    "speaker": "UNKNOWN",
                    "scene_id": "scene_001",
                    "keep": "true",
                }
            )

    print(f"Wrote speaker annotation template: {output_path}")
    print("Please manually edit speaker names, then save as:")
    print(resolve_project_path("data/processed/speaker_annotation_filled.csv"))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
