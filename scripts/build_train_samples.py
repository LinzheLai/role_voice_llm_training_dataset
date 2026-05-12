from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.json_utils import load_config, read_json, resolve_project_path, write_json


def build_prompt(context_messages: list[dict]) -> str:
    return "\n".join(f"{msg['speaker']}: {msg['text']}" for msg in context_messages)


def main() -> int:
    config = load_config()
    target_speakers = {
        str(name).strip().upper()
        for name in config.get("dataset", {}).get("target_speakers", [])
        if str(name).strip()
    }
    input_path = resolve_project_path("data/processed/dialogues.json")
    output_path = resolve_project_path("data/processed/train_samples.json")

    dialogues = read_json(input_path)
    samples = []
    sample_number = 1

    for dialogue in dialogues:
        messages = dialogue.get("messages", [])
        for response_index in range(1, len(messages)):
            response = messages[response_index]
            target_speaker = str(response.get("speaker", "")).strip().upper()
            if target_speakers and target_speaker not in target_speakers:
                continue

            context_start = max(0, response_index - 3)
            context_messages = messages[context_start:response_index]
            sample_id = f"sample_{sample_number:06d}"
            samples.append(
                {
                    "sample_id": sample_id,
                    "task_type": "role_dialogue_tts",
                    "prompt_text": build_prompt(context_messages),
                    "response_text": response.get("text", ""),
                    "target_speaker": target_speaker,
                    "audio_path": f"audio/{sample_id}.wav",
                    "mel_path": f"mel/{sample_id}.npy",
                    "mel_valid": False,
                    "mel_length": 0,
                    "duration": 0.0,
                    "metadata": {
                        "movie": dialogue.get("movie", config.get("movie", {}).get("title", "")),
                        "scene_id": dialogue.get("scene_id", ""),
                        "dialogue_id": dialogue.get("dialogue_id", ""),
                        "source_start": round(float(response.get("start", 0.0)), 3),
                        "source_end": round(float(response.get("end", 0.0)), 3),
                    },
                }
            )
            sample_number += 1

    write_json(samples, output_path)
    print(f"Wrote {len(samples)} train samples to: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
