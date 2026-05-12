from __future__ import annotations

import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.json_utils import load_config, read_json, read_jsonl, resolve_project_path


def main() -> int:
    config = load_config()
    max_samples = int(config.get("dataset", {}).get("max_samples_to_export", 3))
    processed_dir = resolve_project_path("data/processed")
    audio_dir = resolve_project_path("data/audio")
    mel_dir = resolve_project_path("data/mel")

    required_files = [
        processed_dir / "dialogues.json",
        processed_dir / "train_samples.json",
        processed_dir / "mel_manifest.jsonl",
    ]

    errors = []
    for path in required_files:
        if not path.exists():
            errors.append(f"Missing required file: {path}")

    wav_files = sorted(audio_dir.glob("*.wav"))
    npy_files = sorted(mel_dir.glob("*.npy"))
    if not wav_files:
        errors.append(f"No WAV files found in: {audio_dir}")
    if not npy_files:
        errors.append(f"No NPY files found in: {mel_dir}")

    if errors:
        print("Validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    dialogues = read_json(processed_dir / "dialogues.json")
    samples = read_json(processed_dir / "train_samples.json")
    manifest = read_jsonl(processed_dir / "mel_manifest.jsonl")

    if not isinstance(dialogues, list):
        errors.append("dialogues.json should contain a JSON list.")
    if not isinstance(samples, list):
        errors.append("train_samples.json should contain a JSON list.")

    valid_count = 0
    durations = []
    for sample in samples:
        if not isinstance(sample, dict):
            errors.append("Each train sample should be a JSON object.")
            continue
        if sample.get("mel_valid"):
            valid_count += 1
            durations.append(float(sample.get("duration", 0.0)))
            audio_path = resolve_project_path("data") / sample.get("audio_path", "")
            mel_path = resolve_project_path("data") / sample.get("mel_path", "")
            if not audio_path.exists():
                errors.append(f"Missing audio file for {sample.get('sample_id')}: {audio_path}")
            if not mel_path.exists():
                errors.append(f"Missing MEL file for {sample.get('sample_id')}: {mel_path}")

    manifest_ids = {row.get("sample_id") for row in manifest}
    sample_valid_ids = {sample.get("sample_id") for sample in samples if sample.get("mel_valid")}
    missing_manifest_ids = sample_valid_ids - manifest_ids
    if missing_manifest_ids:
        errors.append(f"Valid samples missing from mel_manifest.jsonl: {sorted(missing_manifest_ids)}")

    if errors:
        print("Validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    average_duration = statistics.mean(durations) if durations else 0.0
    print("Validation passed.")
    print(f"Dialogues: {len(dialogues)}")
    print(f"Train samples: {len(samples)}")
    print(f"Valid MEL samples: {valid_count}")
    print(f"Average valid audio duration: {average_duration:.3f}s")
    print(f"WAV files: {len(wav_files)}")
    print(f"MEL NPY files: {len(npy_files)}")
    if valid_count > max_samples:
        print(
            f"Reminder: max_samples_to_export is {max_samples}. "
            "For submission, keep only 2-3 sample WAV and NPY files unless your teacher asks otherwise."
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
