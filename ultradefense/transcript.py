from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class Utterance:
    t_start: float   # stream seconds
    t_end: float
    text: str
    wall: float      # time.monotonic() when finalized


class Transcript:
    def __init__(self, max_items: int = 1000):
        self.items: list[Utterance] = []
        self.partial = ""
        self.max_items = max_items
        self._lock = threading.Lock()

    def add(self, text: str, t_start: float, t_end: float) -> Utterance:
        u = Utterance(t_start, t_end, text, time.monotonic())
        with self._lock:
            self.items.append(u)
            if len(self.items) > self.max_items:
                self.items = self.items[-self.max_items:]
            self.partial = ""
        return u

    def set_partial(self, text: str) -> None:
        with self._lock:
            self.partial = text

    def last(self) -> Optional[Utterance]:
        with self._lock:
            return self.items[-1] if self.items else None

    def merged_tail(self, gap_s: float, max_items: int = 6) -> str:
        """Last utterance plus any earlier ones separated by pauses shorter than gap_s (a question with pauses)."""
        with self._lock:
            items = self.items[-max_items:]
        if not items:
            return ""
        out = [items[-1].text]
        for prev, cur in zip(reversed(items[:-1]), reversed(items[1:])):
            if cur.t_start - prev.t_end <= gap_s:
                out.insert(0, prev.text)
            else:
                break
        return " ".join(out)

    def window(self, seconds: float) -> str:
        now = time.monotonic()
        with self._lock:
            recent = [u.text for u in self.items if now - u.wall <= seconds]
        return " ".join(recent).strip()

    def tail(self, n: int = 6) -> str:
        with self._lock:
            lines = [u.text for u in self.items[-n:]]
            partial = self.partial
        if partial:
            lines.append(partial + " …")
        return "\n".join(lines)

    def clear(self) -> None:
        with self._lock:
            self.items.clear()
            self.partial = ""
