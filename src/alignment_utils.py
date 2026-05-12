from __future__ import annotations

from collections import defaultdict


def compute_overlap(a_start, a_end, b_start, b_end) -> float:
    """Return overlap duration in seconds between two time intervals."""
    start = max(float(a_start), float(b_start))
    end = min(float(a_end), float(b_end))
    return max(0.0, end - start)


def assign_speaker_to_subtitle(
    subtitle: dict,
    diar_segments: list[dict],
    min_overlap_ratio: float,
    confident_overlap_ratio: float,
    subtitle_time_padding: float = 0.0,
    min_auto_label_duration: float = 0.0,
    mixed_speaker_ratio: float = 0.3,
) -> dict:
    sub_start = float(subtitle["start"])
    sub_end = float(subtitle["end"])
    subtitle_duration = max(0.0, sub_end - sub_start)
    if subtitle_duration <= 0:
        return {"diar_speaker": "UNKNOWN", "confidence": 0.0, "review_required": True}

    padded_start = max(0.0, sub_start - max(0.0, float(subtitle_time_padding)))
    padded_end = sub_end + max(0.0, float(subtitle_time_padding))
    force_review = subtitle_duration < max(0.0, float(min_auto_label_duration))

    speaker_overlaps: dict[str, float] = defaultdict(float)
    for segment in diar_segments:
        overlap = compute_overlap(padded_start, padded_end, segment["start"], segment["end"])
        if overlap > 0:
            speaker_overlaps[str(segment["speaker"])] += overlap

    if not speaker_overlaps:
        return {"diar_speaker": "UNKNOWN", "confidence": 0.0, "review_required": True}

    ranked = sorted(speaker_overlaps.items(), key=lambda item: item[1], reverse=True)
    best_speaker, best_overlap = ranked[0]
    confidence = min(1.0, best_overlap / subtitle_duration)
    second_ratio = 0.0
    if len(ranked) > 1:
        second_ratio = min(1.0, ranked[1][1] / subtitle_duration)

    if second_ratio >= mixed_speaker_ratio:
        return {
            "diar_speaker": "MIXED",
            "confidence": round(float(confidence), 3),
            "review_required": True,
        }

    if confidence < min_overlap_ratio:
        return {
            "diar_speaker": "UNKNOWN",
            "confidence": round(float(confidence), 3),
            "review_required": True,
        }

    return {
        "diar_speaker": best_speaker,
        "confidence": round(float(confidence), 3),
        "review_required": force_review or confidence < confident_overlap_ratio,
    }
