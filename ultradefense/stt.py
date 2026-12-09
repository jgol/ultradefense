from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np

SR_ONE_SECOND = 16000

HALLUCINATIONS = {
    "thank you.", "thank you", "thanks for watching!", "thanks for watching.", "bye.", "you", ".",
    "thank you very much.", "subtitles by the amara.org community", "thanks for watching",
}


_REPEAT_RE = re.compile(r"(\b[\w' ]{1,40}?[.,!?]?\s)(?:\1){3,}", re.I)


def collapse_repeats(text: str) -> str:
    """Whisper loops on unclear audio ("So close. So close. So close. …" ran to the token limit on 2026-11-16):
    keep a phrase repeated four or more times once."""
    return _REPEAT_RE.sub(lambda m: m.group(1), text + " ").strip()


class Transcriber:
    """mlx-whisper wrapper tuned for short utterances: single pass, no temperature fallback, no timestamps, and the
    decoder capped at max_tokens_per_s tokens per second of audio so a repetition loop cannot run to 448 tokens.
    Measured idle on the M2 (2026-11-16): about 0.9 s per call whatever the clip length, the encoder pass dominating."""

    def __init__(self, model: str, models_dir: Path, language: str = "en", vocabulary: Iterable[str] = (),
                 max_tokens_per_s: float = 10.0, without_timestamps: bool = True):
        local = models_dir / model.split("/")[-1]
        self.model_path = str(local) if (local / "config.json").exists() else model
        self.language = language
        self.max_tokens_per_s = float(max_tokens_per_s or 0)
        self.without_timestamps = bool(without_timestamps)
        vocab = [v.strip() for v in vocabulary if v and v.strip()]
        self.prompt = "Doctoral praxis defense committee question. " + (", ".join(vocab) + "." if vocab else "")
        self.loaded = False

    def warmup(self) -> None:
        self.transcribe(np.zeros(SR_ONE_SECOND, dtype=np.float32), force=True)
        self.loaded = True

    def transcribe(self, audio: np.ndarray, force: bool = False) -> str:
        import mlx_whisper

        if audio.size < 1600:
            return ""
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms < 1e-4 and not force:
            return ""
        extra = {}
        if self.without_timestamps:
            extra["without_timestamps"] = True
        if self.max_tokens_per_s > 0:
            extra["sample_len"] = int(min(448, self.max_tokens_per_s * audio.size / SR_ONE_SECOND + 24))
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.model_path,
            language=self.language,
            task="transcribe",
            initial_prompt=self.prompt,
            fp16=True,
            temperature=0.0,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            verbose=None,
            **extra,
        )
        text = collapse_repeats((result.get("text") or "").strip())
        segments = result.get("segments") or []
        if segments:
            no_speech = float(np.mean([s.get("no_speech_prob", 0.0) for s in segments]))
            if no_speech > 0.75 and len(text) < 40:
                return ""
        if text.lower() in HALLUCINATIONS:
            return ""
        return text

