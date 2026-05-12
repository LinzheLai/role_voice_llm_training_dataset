from __future__ import annotations

import sys
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_utils import duration_seconds, is_valid_clip, load_audio, save_wav, slice_audio
from src.json_utils import load_config, read_json, resolve_project_path, write_json, write_jsonl
from src.mel_utils import audio_to_mel, mel_length, save_mel


def choose_source_audio(segment_start: float) -> tuple[Path, float]:
    segment_path = resolve_project_path("data/raw/source_segment.wav")
    full_path = resolve_project_path("data/raw/shawshank_24k_mono.wav")
    if segment_path.exists():
        return segment_path, segment_start
    if full_path.exists():
        return full_path, 0.0
    raise FileNotFoundError(
        "No source audio found. Run scripts/01_extract_audio.py first or provide data/raw/source_segment.wav."
    )


def main() -> int:
    config = load_config()
    audio_config = config.get("audio", {})
    mel_config = config.get("mel", {})
    movie_config = config.get("movie", {})

    sample_rate = int(audio_config.get("sample_rate", 24000))
    min_duration = float(audio_config.get("min_duration", 0.5))
    max_duration = float(audio_config.get("max_duration", 12.0))
    num_mels = int(mel_config.get("num_mels", 100))
    hop_length = int(mel_config.get("hop_length", 480))
    n_fft = int(mel_config.get("n_fft", 1024))
    mel_frame_rate = float(mel_config.get("mel_frame_rate", 50.0))
    segment_start = float(movie_config.get("use_segment_start", 600.0))

    samples_path = resolve_project_path("data/processed/train_samples.json")
    manifest_path = resolve_project_path("data/processed/mel_manifest.jsonl")
    samples = read_json(samples_path)

    source_audio_path, source_time_offset = choose_source_audio(segment_start)
    print(f"Loading source audio: {source_audio_path}")
    source_audio, source_sr = load_audio(source_audio_path, sample_rate)
    if source_sr != sample_rate:
        raise ValueError(f"Expected sample rate {sample_rate}, got {source_sr}")

    manifest_rows = []
    for sample in tqdm(samples, desc="Cut audio and extract MEL"):
        sample_id = sample["sample_id"]
        metadata = sample.get("metadata", {})
        source_start = float(metadata.get("source_start", 0.0)) - source_time_offset
        source_end = float(metadata.get("source_end", 0.0)) - source_time_offset

        audio_rel_path = Path(sample.get("audio_path") or f"audio/{sample_id}.wav")
        mel_rel_path = Path(sample.get("mel_path") or f"mel/{sample_id}.npy")
        audio_out_path = resolve_project_path("data") / audio_rel_path
        mel_out_path = resolve_project_path("data") / mel_rel_path

        clip = slice_audio(source_audio, sample_rate, source_start, source_end)
        valid, reason, clip_duration = is_valid_clip(
            clip,
            sample_rate,
            min_duration=min_duration,
            max_duration=max_duration,
        )

        sample["audio_path"] = audio_rel_path.as_posix()
        sample["mel_path"] = mel_rel_path.as_posix()
        sample["duration"] = clip_duration
        sample["mel_valid"] = False
        sample["mel_length"] = 0
        sample.setdefault("metadata", {})["validation_reason"] = reason

        if not valid:
            continue

        save_wav(audio_out_path, clip, sample_rate)
        mel = audio_to_mel(clip, sample_rate, num_mels, hop_length, n_fft)
        save_mel(mel_out_path, mel)

        length = mel_length(mel)
        sample["mel_valid"] = True
        sample["mel_length"] = length
        sample["duration"] = duration_seconds(clip, sample_rate)
        sample["metadata"]["validation_reason"] = "ok"
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "audio_path": audio_rel_path.as_posix(),
                "mel_path": mel_rel_path.as_posix(),
                "sample_rate": sample_rate,
                "num_mels": num_mels,
                "mel_frame_rate": mel_frame_rate,
                "mel_length": length,
                "duration": sample["duration"],
                "mel_valid": True,
            }
        )

    write_json(samples, samples_path)
    write_jsonl(manifest_rows, manifest_path)
    print(f"Updated samples: {samples_path}")
    print(f"Wrote {len(manifest_rows)} valid MEL rows to: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
