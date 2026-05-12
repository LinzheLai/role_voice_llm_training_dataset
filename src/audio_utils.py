from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found. Install ffmpeg and make sure the 'ffmpeg' command is on PATH."
        )


def run_command(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Command failed: {' '.join(command)}\n{message}")


def extract_audio_from_video(video_path: Path, wav_path: Path, sample_rate: int) -> None:
    require_ffmpeg()
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            str(wav_path),
        ]
    )


def extract_audio_segment(
    source_path: Path,
    output_path: Path,
    start_seconds: float,
    end_seconds: float,
    sample_rate: int,
) -> None:
    require_ffmpeg()
    if not source_path.exists():
        raise FileNotFoundError(f"Source media file not found: {source_path}")
    if end_seconds <= start_seconds:
        raise ValueError("Segment end time must be greater than start time.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-ss",
            str(start_seconds),
            "-to",
            str(end_seconds),
            "-i",
            str(source_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            str(output_path),
        ]
    )


def load_audio(path: Path, sample_rate: int) -> tuple[np.ndarray, int]:
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'librosa'. Run: pip install -r requirements.txt") from exc

    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    audio, sr = librosa.load(path, sr=sample_rate, mono=True)
    return audio.astype(np.float32), sr


def save_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'soundfile'. Run: pip install -r requirements.txt") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sample_rate, subtype="PCM_16")


def slice_audio(audio: np.ndarray, sample_rate: int, start_seconds: float, end_seconds: float) -> np.ndarray:
    start_index = max(0, int(round(start_seconds * sample_rate)))
    end_index = min(len(audio), int(round(end_seconds * sample_rate)))
    if end_index <= start_index:
        return np.array([], dtype=np.float32)
    return audio[start_index:end_index].astype(np.float32)


def duration_seconds(audio: np.ndarray, sample_rate: int) -> float:
    if sample_rate <= 0:
        return 0.0
    return round(float(len(audio)) / float(sample_rate), 3)


def rms(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))


def is_valid_clip(
    audio: np.ndarray,
    sample_rate: int,
    min_duration: float,
    max_duration: float,
    min_rms: float = 1e-4,
) -> tuple[bool, str, float]:
    duration = duration_seconds(audio, sample_rate)
    if len(audio) == 0:
        return False, "empty audio", duration
    if duration < min_duration:
        return False, f"too short ({duration:.3f}s)", duration
    if duration > max_duration:
        return False, f"too long ({duration:.3f}s)", duration
    if rms(audio) < min_rms:
        return False, "silent or near silent", duration
    if not np.isfinite(audio).all():
        return False, "contains non-finite values", duration
    return True, "ok", duration
