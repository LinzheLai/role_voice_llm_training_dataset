from __future__ import annotations

from pathlib import Path

import numpy as np


def audio_to_mel(
    audio: np.ndarray,
    sample_rate: int,
    num_mels: int,
    hop_length: int,
    n_fft: int,
) -> np.ndarray:
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'librosa'. Run: pip install -r requirements.txt") from exc

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=num_mels,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.astype(np.float32)


def save_mel(path: Path, mel: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, mel)


def mel_length(mel: np.ndarray) -> int:
    if mel.ndim != 2:
        return 0
    return int(mel.shape[1])
