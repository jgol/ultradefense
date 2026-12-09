from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path


class EventLog:
    """Append-only JSONL log of transcript, retrieval, answers and latency marks."""

    def __init__(self, data_dir: Path, name: str = "session"):
        logs = data_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        self.path = logs / f"{name}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
        self._lock = threading.Lock()
        self._fh = open(self.path, "a", encoding="utf-8")

    def event(self, kind: str, **fields) -> None:
        rec = {"t": time.time(), "mono": time.monotonic(), "kind": kind, **fields}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            try:
                self._fh.close()
            except Exception:
                pass
