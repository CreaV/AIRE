"""Streaming clause splitter & Markdown sanitizer for ultra-low-latency LLM -> TTS pipelining."""

from __future__ import annotations

import re
from typing import Optional

STRONG_PUNCT = set("。！？!?\n；;")
WEAK_PUNCT = set("，,、：:")

_CODE_FENCE_RE = re.compile(r"```")
_URL_SPAN_RE = re.compile(r"https?://[^\s，。！？；：、（）《》【】「」\"'<>]*", re.IGNORECASE)
_PARTIAL_URL_TAIL_RE = re.compile(r"https?:(?:/(?:/[^\s，。！？；：、（）《》【】「」\"'<>]*)?)?$", re.IGNORECASE)
_HTTP_PREFIX_RE = re.compile(r"https?$", re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"\d+(?:[:,.]\d+)+")


def clean_for_speech(text: str) -> str:
    # Strip markdown fenced code blocks (closed and trailing unclosed), inline ticks,
    # bold/italic markers, headings, bullet prefixes, links, and raw URLs.
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"```[\s\S]*$", " ", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://[^\s，。！？；：、（）《》【】「」\"'<>]+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([，。！？；：、])", r"\1", text)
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

    def _protected_spans(self) -> tuple[list[tuple[int, int]], Optional[int]]:
        """Return (protected_ranges, open_fence_idx) where splitting must not occur."""
        buf = self._buf
        spans: list[tuple[int, int]] = []
        open_fence_idx: Optional[int] = None

        fences = [m.start() for m in _CODE_FENCE_RE.finditer(buf)]
        for j in range(0, len(fences) - 1, 2):
            spans.append((fences[j], fences[j + 1] + 3))
        if len(fences) % 2 == 1:
            open_fence_idx = fences[-1]

        scan_end = open_fence_idx if open_fence_idx is not None else len(buf)
        prefix = buf[:scan_end]
        for m in _URL_SPAN_RE.finditer(prefix):
            spans.append((m.start(), m.end()))
        tail_m = _PARTIAL_URL_TAIL_RE.search(prefix)
        if tail_m:
            spans.append((tail_m.start(), tail_m.end()))
        for m in _NUM_TOKEN_RE.finditer(prefix):
            spans.append((m.start(), m.end()))
        return spans, open_fence_idx

    @staticmethod
    def _in_spans(idx: int, spans: list[tuple[int, int]]) -> bool:
        for s, e in spans:
            if s <= idx < e:
                return True
        return False

    def _is_protected_punct(self, i: int, ch: str, spans: list[tuple[int, int]]) -> bool:
        if self._in_spans(i, spans):
            return True
        n = len(self._buf)
        if ch in (":", ","):
            # Do not split inside times (14:30), formatted numbers (12,500), or streaming tails ("14:")
            if i > 0 and self._buf[i - 1].isdigit():
                if i + 1 == n or self._buf[i + 1].isdigit():
                    return True
            if ch == ":" and _HTTP_PREFIX_RE.search(self._buf[:i]):
                return True
        return False

    def _find_cut_index(self) -> int:
        n = len(self._buf)
        if n == 0:
            return 0

        spans, open_fence_idx = self._protected_spans()
        if open_fence_idx == 0:
            # Inside an unclosed fenced code block from start of buffer; wait for closing ```
            return 4096 if n >= 4096 else 0

        limit = open_fence_idx if open_fence_idx is not None else n

        # Balanced first clause (6-22 chars): still snappy TTFA while giving Qwen3-TTS enough
        # linguistic context for natural, unhurried prosody without rushing 2-char stubs.
        min_first = 6 if not self._emitted_first else 12
        max_len = 22 if not self._emitted_first else 46

        # Look for strong punctuation first
        for i in range(limit):
            ch = self._buf[i]
            if ch in STRONG_PUNCT and i + 1 >= min_first and not self._is_protected_punct(i, ch, spans):
                return i + 1

        # For first clause (or when buffer grows long), split on weak punctuation
        weak_min = 7 if not self._emitted_first else 20
        for i in range(limit):
            ch = self._buf[i]
            if ch in WEAK_PUNCT and i + 1 >= weak_min and not self._is_protected_punct(i, ch, spans):
                return i + 1

        # Emit speakable prose before an unclosed code fence immediately so TTS doesn't stall
        if open_fence_idx is not None and open_fence_idx > 0:
            if self._buf[:open_fence_idx].strip():
                return open_fence_idx
            return 0

        # Hard limit fallback (prefer splitting on whitespace for English; never slice mid-URL/number/fence)
        if n >= max_len:
            cut = max_len
            for s, e in spans:
                if s < cut < e:
                    if s >= min_first:
                        return s
                    if e < n and e <= max_len + 128:
                        return e
                    if e == n and n < 256:
                        return 0
                    break
            # Avoid cutting right after a digit + ':'/',' at end of buffer
            if cut == n and n >= 2 and self._buf[n - 1] in (":", ",") and self._buf[n - 2].isdigit():
                return 0
            space_idx = self._buf.rfind(" ", min_first, cut)
            if space_idx > 0 and not self._in_spans(space_idx, spans):
                return space_idx + 1
            return cut
        return 0
