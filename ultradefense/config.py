from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULTS: dict[str, Any] = {
    "audio": {"source": "system", "process_name": None, "bundle_ids": ["us.zoom.xos", "us.zoom.caphost", "com.microsoft.teams2", "com.cisco.webexmeetingsapp"], "exclude": []},
    "stt": {
        "min_clip_s": 1.5, "slow_s": 3.0, "max_tokens_per_s": 10, "without_timestamps": True,
        "model": "mlx-community/whisper-large-v3-turbo",
        "language": "en",
        "partial_every_s": 0,
        "vocabulary": [],
    },
    "vad": {
        "threshold": 0.5,
        "min_speech_ms": 250,
        "min_silence_ms": 700,
        "pre_roll_ms": 300,
        "max_utterance_s": 45,
    },
    "trigger": {"mode": "auto", "hotkey": "<cmd>+<shift>+<space>", "context_seconds": 90, "min_words": 4, "threshold": 0.35, "merge_gap_s": 2.5, "min_relevance": 0.47, "remarks": True, "remark_relevance": 0.68, "remark_bank_sim": 0.65, "followups": True, "followup_s": 300, "followup_max_words": 8, "defer_while_talking": True},
    "slides": {"min_similarity": 0.5},
    "answer": {
        "live_model": "claude-haiku-5-5",
        "speed": "standard",
        "fallback_model": "",
        "offline_model": "claude-opus-5-5",
        "max_cues": 7,
        "max_tokens": 700,
        "timeout_s": 10,
        "bank_threshold": 0.82,
    },
    "retrieval": {"embedding_model": "BAAI/bge-small-en-v1.5", "top_k": 6, "chunk_chars": 1800, "chunk_overlap": 250},
    "panel": {"position": "bottom-right", "width": 600, "height": 810, "font_size": 15, "opacity": 0.92, "show_question": True, "history": 3, "instant_prepared": False, "dim_after_s": 90},
}


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


class Config:
    def __init__(self, data: dict[str, Any]):
        self._d = data

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        data = copy.deepcopy(DEFAULTS)
        path = path or (ROOT / "config.yaml")
        if path.exists():
            with open(path, encoding="utf-8") as fh:
                _deep_update(data, yaml.safe_load(fh) or {})
        return cls(data)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._d
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self._d
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    @property
    def root(self) -> Path:
        return ROOT

    @property
    def corpus_dir(self) -> Path:
        return ROOT / "corpus"

    @property
    def data_dir(self) -> Path:
        d = ROOT / "data"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def models_dir(self) -> Path:
        d = ROOT / "models"
        d.mkdir(parents=True, exist_ok=True)
        return d
