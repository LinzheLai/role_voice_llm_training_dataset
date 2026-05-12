from __future__ import annotations

import re
import subprocess
from datetime import timedelta
from pathlib import Path


SOUND_EFFECT_PATTERNS = [
    re.compile(r"^\s*\[[^\]]+\]\s*$"),
    re.compile(r"^\s*\([^)]+\)\s*$"),
    re.compile(r"^\s*(music|applause|laughter|silence)\s*$", re.IGNORECASE),
]

CJK_PATTERN = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]"
)
CHINESE_PUNCTUATION_PATTERN = re.compile(r"[，。！？、；：“”‘’《》【】（）·]")
ASS_TAG_PATTERN = re.compile(r"\{\\[^}]+\}")
MULTI_SPEAKER_DASH_PATTERN = re.compile(r"\s+[-–—]\s+(?=[A-Za-z'\"])")


def seconds_from_timedelta(value: timedelta) -> float:
    return round(value.total_seconds(), 3)


def clean_subtitle_text(text: str) -> str:
    text = ASS_TAG_PATTERN.sub("", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def read_text_with_fallback(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Cannot decode subtitle file: {path}")


def extract_english_text(text: str) -> str:
    """Extract English from common Chinese-English bilingual subtitles.

    Many bilingual subtitles store Chinese first and English after it in the
    same cue. We remove CJK characters and Chinese punctuation, then clean up
    punctuation fragments left before the English sentence.
    """
    text = ASS_TAG_PATTERN.sub("", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("\n", " ")
    text = CJK_PATTERN.sub(" ", text)
    text = CHINESE_PUNCTUATION_PATTERN.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    # Bilingual cues often leave fragments such as "... English" or "- - English".
    text = re.sub(r"^(?:[-–—]\s*){2,}", "- ", text)
    if not re.match(r"^[-–—]\s+[A-Za-z'\"]", text):
        text = re.sub(r"^[^\w'\"]+(?=[A-Za-z])", "", text)
    text = re.sub(r"^(?:[-–—]\s*){2,}", "- ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_dash_prefixed_dialogue(text: str) -> list[str]:
    """Split cues like '- Hello. - Hi.' into separate utterances.

    Subtitles use a leading dash to show multiple speakers in one time span.
    We only split when the cue starts with a dash so ordinary hyphenated words
    or sentence dashes are left untouched.
    """
    text = clean_subtitle_text(text)
    if not re.match(r"^[-–—]\s+", text):
        return [text] if text else []

    without_leading_dash = re.sub(r"^[-–—]\s+", "", text, count=1).strip()
    parts = [
        part.strip()
        for part in MULTI_SPEAKER_DASH_PATTERN.split(without_leading_dash)
        if part.strip()
    ]
    return parts or ([without_leading_dash] if without_leading_dash else [])


def split_time_span(start: float, end: float, texts: list[str]) -> list[tuple[float, float]]:
    """Allocate subtitle time across split utterances by character length."""
    if len(texts) <= 1:
        return [(round(start, 3), round(end, 3))]

    duration = max(0.0, end - start)
    weights = [max(1, len(text)) for text in texts]
    total_weight = sum(weights)
    spans = []
    cursor = start
    for idx, weight in enumerate(weights):
        if idx == len(weights) - 1:
            next_cursor = end
        else:
            next_cursor = cursor + duration * (weight / total_weight)
        spans.append((round(cursor, 3), round(next_cursor, 3)))
        cursor = next_cursor
    return spans


def is_sound_effect(text: str) -> bool:
    cleaned = clean_subtitle_text(text)
    if not cleaned:
        return True
    return any(pattern.match(cleaned) for pattern in SOUND_EFFECT_PATTERNS)


def parse_srt_file(path: Path, language: str = "original") -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Subtitle file not found: {path}")

    content = read_text_with_fallback(path)
    try:
        import srt
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'srt'. Run: pip install -r requirements.txt") from exc

    subtitles = []
    for item in srt.parse(content):
        if language.lower() in {"en", "eng", "english"}:
            text = extract_english_text(item.content)
        else:
            text = clean_subtitle_text(item.content)
        if not text:
            continue
        start = seconds_from_timedelta(item.start)
        end = seconds_from_timedelta(item.end)
        text_parts = split_dash_prefixed_dialogue(text)
        time_spans = split_time_span(start, end, text_parts)
        for part_index, (part_text, (part_start, part_end)) in enumerate(
            zip(text_parts, time_spans),
            start=1,
        ):
            subtitles.append(
                {
                    "index": int(item.index) if len(text_parts) == 1 else f"{int(item.index)}_{part_index}",
                    "start": part_start,
                    "end": part_end,
                    "text": part_text,
                }
            )
    return subtitles


def write_srt_from_segments(segments: list[dict], output_path: Path) -> None:
    try:
        import srt
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'srt'. Run: pip install -r requirements.txt") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    subtitles = []
    for idx, segment in enumerate(segments, start=1):
        subtitles.append(
            srt.Subtitle(
                index=idx,
                start=timedelta(seconds=float(segment["start"])),
                end=timedelta(seconds=float(segment["end"])),
                content=clean_subtitle_text(str(segment["text"])),
            )
        )
    output_path.write_text(srt.compose(subtitles), encoding="utf-8")


def transcribe_with_whisper(audio_path: Path, output_srt_path: Path, model_name: str = "base") -> Path:
    """Optional transcription helper using openai-whisper if it is installed."""
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError(
            "No SRT file was found and openai-whisper is not installed. "
            "Either add data/raw/shawshank.srt or install whisper manually."
        ) from exc

    model = whisper.load_model(model_name)
    result = model.transcribe(str(audio_path), fp16=False)
    write_srt_from_segments(result.get("segments", []), output_srt_path)
    return output_srt_path


def transcribe_with_faster_whisper(audio_path: Path, output_srt_path: Path, model_name: str = "base") -> Path:
    """Optional transcription helper using faster-whisper if it is installed."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Install it manually or provide an SRT file."
        ) from exc

    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(str(audio_path))
    rows = [{"start": s.start, "end": s.end, "text": s.text} for s in segments]
    write_srt_from_segments(rows, output_srt_path)
    return output_srt_path


def ffmpeg_available() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=False)
        return True
    except FileNotFoundError:
        return False
