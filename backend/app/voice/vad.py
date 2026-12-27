"""CPU-only Silero ONNX Voice Activity Detection (zero GPU VRAM, <0.5ms per 32ms frame)."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import torch
from silero_vad import load_silero_vad

_vad_load_lock = threading.Lock()
_shared_vad_onnx: Any = None


def _get_silero_model():
    global _shared_vad_onnx
    if _shared_vad_onnx is None:
        with _vad_load_lock:
            if _shared_vad_onnx is None:
                _shared_vad_onnx = load_silero_vad(onnx=True)
    return _shared_vad_onnx


class SessionVAD:
    """Stateful 16kHz Silero VAD processor (512 samples = 32ms per window)."""

    FRAME_SAMPLES = 512
    SAMPLE_RATE = 16000

    def __init__(self, threshold: float = 0.45):
        self.threshold = threshold
        self._model = load_silero_vad(onnx=True)
        self._residual = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        self._model.reset_states()
        self._residual = np.zeros(0, dtype=np.float32)

    def process_pcm16(self, pcm16_bytes: bytes) -> list[tuple[float, np.ndarray]]:
        """Process raw int16 16kHz mono bytes; yields (speech_prob, frame_f32) per 32ms frame."""
        if not pcm16_bytes:
            return []
        if len(pcm16_bytes) % 2 != 0:
            pcm16_bytes = pcm16_bytes[:-1]
        arr = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if len(self._residual):
            arr = np.concatenate([self._residual, arr])
        out: list[tuple[float, np.ndarray]] = []
        n_frames = len(arr) // self.FRAME_SAMPLES
        for i in range(n_frames):
            frame = arr[i * self.FRAME_SAMPLES : (i + 1) * self.FRAME_SAMPLES]
            # RMS energy quick gate + Silero ONNX neural speech prob
            rms = float(np.sqrt(np.mean(frame * frame)))
            if rms < 0.003:
                prob = 0.0
            else:
                prob = float(self._model(torch.from_numpy(frame), self.SAMPLE_RATE).item())
            out.append((prob, frame))
        self._residual = arr[n_frames * self.FRAME_SAMPLES :]
        return out
