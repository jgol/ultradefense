from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

SR = 16000
FRAME = 512          # Silero v5 frame at 16 kHz (32 ms)
CONTEXT = 64
FRAME_MS = FRAME * 1000 / SR


class SileroVAD:
    def __init__(self, model_path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.context, frame.reshape(1, -1).astype(np.float32)], axis=1)
        out, self.state = self.session.run(
            None, {"input": x, "state": self.state, "sr": np.array(SR, dtype=np.int64)}
        )
        self.context = x[:, -CONTEXT:]
        return float(out[0, 0])


@dataclass
class SegEvent:
    kind: str                     # "start" | "partial" | "end"
    audio: Optional[np.ndarray]   # utterance audio so far (partial) or complete (end)
    t_start: float                # stream seconds
    t_end: float
    detected_at: float            # time.monotonic() when emitted


class UtteranceSegmenter:
    """Turns a 16 kHz mono stream into utterances using Silero VAD with hysteresis."""

    def __init__(
        self,
        vad: SileroVAD,
        threshold: float = 0.5,
        min_speech_ms: int = 250,
        min_silence_ms: int = 700,
        pre_roll_ms: int = 300,
        max_utterance_s: float = 45.0,
        partial_every_s: float = 4.0,
    ):
        self.vad = vad
        self.threshold = threshold
        self.min_speech_frames = max(1, int(round(min_speech_ms / FRAME_MS)))
        self.min_silence_frames = max(1, int(round(min_silence_ms / FRAME_MS)))
        self.max_frames = int(max_utterance_s * SR / FRAME)
        self.partial_every_s = partial_every_s
        ring_len = int(round(pre_roll_ms / FRAME_MS)) + self.min_speech_frames
        self.ring: deque[np.ndarray] = deque(maxlen=max(1, ring_len))
        self.pending = np.zeros(0, dtype=np.float32)
        self.n_frames = 0
        self.in_speech = False
        self.speech_run = 0
        self.silence_run = 0
        self.buf: list[np.ndarray] = []
        self.t_start = 0.0
        self.last_partial_t = 0.0
        self.last_prob = 0.0

    @property
    def stream_time(self) -> float:
        return self.n_frames * FRAME / SR

    def feed(self, chunk: np.ndarray) -> list[SegEvent]:
        events: list[SegEvent] = []
        if chunk.size == 0:
            return events
        self.pending = np.concatenate([self.pending, chunk.astype(np.float32, copy=False)])
        while self.pending.size >= FRAME:
            frame, self.pending = self.pending[:FRAME], self.pending[FRAME:]
            ev = self._step(frame)
            if ev is not None:
                events.append(ev)
        return events

    def _step(self, frame: np.ndarray) -> Optional[SegEvent]:
        prob = self.vad(frame)
        self.last_prob = prob
        self.n_frames += 1
        now = self.stream_time
        if not self.in_speech:
            self.ring.append(frame)
            self.speech_run = self.speech_run + 1 if prob >= self.threshold else 0
            if self.speech_run >= self.min_speech_frames:
                self.in_speech = True
                self.silence_run = 0
                self.buf = list(self.ring)
                self.ring.clear()
                self.t_start = now - len(self.buf) * FRAME / SR
                self.last_partial_t = now
                return SegEvent("start", None, self.t_start, now, time.monotonic())
            return None

        self.buf.append(frame)
        self.silence_run = self.silence_run + 1 if prob < (self.threshold - 0.15) else 0
        if self.silence_run >= self.min_silence_frames or len(self.buf) >= self.max_frames:
            keep_tail = max(0, len(self.buf) - self.silence_run + int(200 / FRAME_MS))
            audio = np.concatenate(self.buf[:keep_tail] if keep_tail > 0 else self.buf)
            ev = SegEvent("end", audio, self.t_start, now - self.silence_run * FRAME / SR, time.monotonic())
            self.in_speech = False
            self.speech_run = 0
            self.silence_run = 0
            self.buf = []
            return ev
        if self.partial_every_s > 0 and now - self.last_partial_t >= self.partial_every_s:
            self.last_partial_t = now
            return SegEvent("partial", np.concatenate(self.buf), self.t_start, now, time.monotonic())
        return None
