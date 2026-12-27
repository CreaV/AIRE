"""Streaming clause splitter & Markdown sanitizer for ultra-low-latency LLM -> TTS pipelining."""

from __future__ import annotations

import re

STRONG_PUNCT = set("。！？!?\n；;")
WEAK_PUNCT = set("，,、：:")


def clean_for_speech(text: str) -> str:
    # Strip markdown code ticks, bold/italic markers, headings, bullet prefixes
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class StreamingClauseSplitter:
    """Emits first short clause aggressively for low TTFA, then full natural sentences."""

    def __init__(self) -> None:
        self._buf = ""
        self._emitted_first = False

    def push(self, delta: str) -> list[str]:
        self._buf += delta
        emitted: list[str] = []
        while True:
            cut_idx = self._find_cut_index()
            if cut_idx <= 0:
                break
            raw = self._buf[:cut_idx]
            self._buf = self._buf[cut_idx:]
            cleaned = clean_for_speech(raw)
            if cleaned:
                emitted.append(cleaned)
                self._emitted_first = True
        return emitted

    def flush(self) -> list[str]:
        cleaned = clean_for_speech(self._buf)
        self._buf = ""
        return [cleaned] if cleaned else []

    def _find_cut_index(self) -> int:
        n = len(self._buf)
        if n == 0:
            return 0
        # Balanced first clause (6-22 chars): still snappy TTFA while giving Qwen3-TTS enough
        # linguistic context for natural, unhurried prosody without rushing 2-char stubs.
        min_first = 6 if not self._emitted_first else 12
        max_len = 22 if not self._emitted_first else 46

        # Look for strong punctuation first
        for i, ch in enumerate(self._buf):
            if ch in STRONG_PUNCT and i + 1 >= min_first:
                return i + 1

        # For first clause (or when buffer grows long), split on weak punctuation
        weak_min = 7 if not self._emitted_first else 20
        for i, ch in enumerate(self._buf):
            if ch in WEAK_PUNCT and i + 1 >= weak_min:
                return i + 1

        # Hard limit fallback (prefer splitting on whitespace for English)
        if n >= max_len:
            space_idx = self._buf.rfind(" ", min_first, max_len)
            if space_idx > 0:
                return space_idx + 1
            return max_len
        return 0
