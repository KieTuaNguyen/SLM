"""
Chunking utilities.

Improved chunking strategy:
- overlapping dialogue windows
- preserves conversational context
- improves semantic retrieval for Shakespeare dialogue
"""

from __future__ import annotations

from typing import Any, Dict, List


Record = Dict[str, Any]
Chunk = Dict[str, Any]


def _get_text(record: Record) -> str:
    """
    Extract text from a record using common field names.
    """

    for key in ["text", "utterance", "excerpt", "content", "passage"]:
        value = record.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    parts = []

    for key in ["speaker", "summary", "modern_summary"]:
        value = record.get(key)

        if isinstance(value, str) and value.strip():
            parts.append(value.strip())

    return " ".join(parts).strip()


def create_chunks(
    records: List[Record],
    window_size: int = 3,
) -> List[Chunk]:
    """
    Create overlapping dialogue-window chunks.

    Each chunk contains nearby utterances
    to preserve conversational context.

    Example window:
        previous utterance
        current utterance
        next utterance
    """

    chunks: List[Chunk] = []

    half_window = window_size // 2

    for i in range(len(records)):

        start = max(0, i - half_window)
        end = min(len(records), i + half_window + 1)

        window_records = records[start:end]

        text_parts = []

        for r in window_records:

            speaker = r.get("speaker", "UNKNOWN")
            text = _get_text(r)

            if text:
                text_parts.append(f"{speaker}: {text}")

        combined_text = "\n".join(text_parts).strip()

        if not combined_text:
            continue

        center = records[i]

        chunk = {
            "chunk_id": (
                center.get("source_id")
                or center.get("id")
                or f"chunk_{i:06d}"
            ),
            "play": center.get(
                "play",
                center.get("play_key", "unknown"),
            ),
            "act": center.get("act", None),
            "scene": center.get("scene", None),
            "speaker": center.get("speaker", None),
            "text": combined_text,
            "metadata": center,
        }

        chunks.append(chunk)

    return chunks


def format_chunk_for_display(chunk: Chunk) -> str:
    """
    Format a retrieved chunk for display.
    """

    play = chunk.get("play", "Unknown play")
    act = chunk.get("act", "?")
    scene = chunk.get("scene", "?")
    speaker = chunk.get("speaker", "")

    header = f"{play}, Act {act}, Scene {scene}"

    if speaker:
        header += f", Speaker: {speaker}"

    return f"[{header}]\n{chunk.get('text', '')}"