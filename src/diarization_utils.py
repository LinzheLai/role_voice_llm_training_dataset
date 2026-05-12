from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any


PYANNOTE_SAMPLE_RATE = 16000


def load_pyannote_pipeline(hf_token: str):
    """Load the pyannote speaker diarization pipeline.

    The Hugging Face token must come from the environment, never from source
    code. The user also needs to accept the model terms on Hugging Face.
    """
    if not hf_token:
        raise RuntimeError(
            "Missing Hugging Face token. In PowerShell, run: "
            '$env:HF_TOKEN="your_token_here"'
        )

    try:
        warnings.filterwarnings(
            "ignore",
            message=r".*torchcodec is not installed correctly.*",
            category=UserWarning,
        )
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError("Missing dependency. Install it with: pip install pyannote.audio") from exc

    model_name = "pyannote/speaker-diarization-3.1"
    try:
        return Pipeline.from_pretrained(model_name, use_auth_token=hf_token)
    except TypeError:
        # Some pyannote versions renamed use_auth_token to token.
        return Pipeline.from_pretrained(model_name, token=hf_token)


def load_audio_for_pyannote(audio_path: Path) -> dict[str, Any]:
    """Load WAV audio before passing it to pyannote.

    On Windows, pyannote's built-in decoder can fail through torchcodec /
    AudioDecoder. Passing an already loaded waveform avoids that decoder path.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency. Install PyTorch with: pip install torch"
        ) from exc

    torchaudio = None
    torchaudio_error: Exception | None = None
    try:
        import torchaudio as _torchaudio

        torchaudio = _torchaudio
        waveform, sample_rate = torchaudio.load(str(audio_path))
    except Exception as exc:
        torchaudio_error = exc
        waveform = None
        sample_rate = None

    if waveform is None:
        try:
            import soundfile as sf
        except ImportError as exc:
            details = f"\nOriginal torchaudio error: {torchaudio_error!r}" if torchaudio_error else ""
            raise RuntimeError(
                "Failed to load audio with torchaudio, and soundfile is not installed. "
                "Install fallback audio loader with: pip install soundfile"
                f"{details}"
            ) from exc

        try:
            audio_array, sample_rate = sf.read(str(audio_path), always_2d=True, dtype="float32")
        except Exception as exc:
            details = f"\nOriginal torchaudio error: {torchaudio_error!r}" if torchaudio_error else ""
            raise RuntimeError(
                f"Failed to load audio with both torchaudio and soundfile: {audio_path}"
                f"{details}\nSoundfile error: {exc!r}"
            ) from exc

        # soundfile returns [time, channels], pyannote expects [channels, time].
        waveform = torch.from_numpy(audio_array.T.copy())

    if not isinstance(waveform, torch.Tensor):
        waveform = torch.as_tensor(waveform)

    # pyannote expects [channels, time]. torchaudio usually already returns this.
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim != 2:
        raise ValueError(f"Expected waveform with 1 or 2 dimensions, got shape {tuple(waveform.shape)}")

    waveform = waveform.to(dtype=torch.float32)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if int(sample_rate) != PYANNOTE_SAMPLE_RATE:
        if torchaudio is None:
            try:
                import torchaudio as _torchaudio

                torchaudio = _torchaudio
            except ImportError as exc:
                raise RuntimeError(
                    "Audio was loaded successfully, but resampling to 16000 Hz requires torchaudio. "
                    "Install it with: pip install torchaudio"
                ) from exc
        waveform = torchaudio.functional.resample(waveform, orig_freq=int(sample_rate), new_freq=PYANNOTE_SAMPLE_RATE)
        sample_rate = PYANNOTE_SAMPLE_RATE

    return {
        "waveform": waveform.contiguous(),
        "sample_rate": int(sample_rate),
    }


def _segments_from_annotation(annotation: Any) -> list[dict]:
    segments = []
    for turn, _track, speaker in annotation.itertracks(yield_label=True):
        segments.append(
            {
                "start": round(float(turn.start), 3),
                "end": round(float(turn.end), 3),
                "speaker": str(speaker),
            }
        )
    return segments


def _segments_from_serialized(serialized: Any) -> list[dict]:
    if isinstance(serialized, dict):
        rows = serialized.get("diarization") or serialized.get("speaker_diarization") or []
    elif isinstance(serialized, list):
        rows = serialized
    else:
        rows = []

    segments = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        segments.append(
            {
                "start": round(float(row["start"]), 3),
                "end": round(float(row["end"]), 3),
                "speaker": str(row["speaker"]),
            }
        )
    return segments


def extract_diarization_segments(diarization: Any) -> list[dict]:
    """Convert pyannote old/new diarization outputs into plain segments."""
    if hasattr(diarization, "speaker_diarization"):
        annotation = diarization.speaker_diarization
        if hasattr(annotation, "itertracks"):
            return _segments_from_annotation(annotation)

    if hasattr(diarization, "itertracks"):
        return _segments_from_annotation(diarization)

    if hasattr(diarization, "serialize"):
        segments = _segments_from_serialized(diarization.serialize())
        if segments:
            return segments

    segments = _segments_from_serialized(diarization)
    if segments:
        return segments

    raise TypeError(
        "Unsupported pyannote diarization output. Expected Annotation, "
        "DiarizeOutput with speaker_diarization, or serialized diarization rows."
    )


def run_diarization(
    audio_path: Path,
    pipeline: Any,
    max_speakers: int | None = None,
) -> list[dict]:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    audio = load_audio_for_pyannote(audio_path)
    if max_speakers:
        diarization = pipeline(audio, max_speakers=max_speakers)
    else:
        diarization = pipeline(audio)

    segments = extract_diarization_segments(diarization)
    return sorted(segments, key=lambda item: (item["start"], item["end"], item["speaker"]))


def save_diarization_segments(segments: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=2)
        f.write("\n")
