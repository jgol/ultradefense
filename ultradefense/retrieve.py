from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .corpus import CorpusIndex

STOP = set(
    "the a an of to in and or is are was were be been being for on with by at from that this these those it its "
    "as what how why when which who whom do does did can could would should will have has had about your you we "
    "our their there so if then than into over under between also just very really think know say said one two".split()
)


@dataclass
class Hit:
    id: int
    source: str
    kind: str
    heading: str
    page: Optional[int]
    text: str
    score: float

    @property
    def label(self) -> str:
        loc = f" p.{self.page}" if self.page else ""
        head = f" · {self.heading}" if self.heading else ""
        return f"{self.kind} · {self.source}{head}{loc}"


def fts_query(text: str, max_terms: int = 24) -> str:
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-']+", text.lower())
    toks = [t for t in toks if t not in STOP and len(t) > 1]
    seen: list[str] = []
    for t in toks:
        if t not in seen:
            seen.append(t)
    return " OR ".join(f'"{t}"' for t in seen[:max_terms])


class Retriever:
    def __init__(self, data_dir: Path, embedder):
        self.index = CorpusIndex(data_dir)
        if not self.index.exists():
            raise FileNotFoundError("no corpus index; run `ultradefense ingest` first")
        self.conn = self.index.connect()
        self.emb = np.load(self.index.emb_path)
        self.ids = np.load(self.index.ids_path)
        self.embedder = embedder
        self._emb_norm = np.linalg.norm(self.emb, axis=1) if len(self.emb) else np.zeros(0, dtype=np.float32)
        self._emb_norm[self._emb_norm == 0] = 1.0
        self._q_cache: Optional[tuple[str, np.ndarray]] = None
        kinds = {int(r[0]): r[1] for r in self.conn.execute("SELECT id, kind FROM chunks").fetchall()}
        self.kinds = np.array([kinds.get(int(i), "") for i in self.ids]) if len(self.ids) else np.zeros(0, dtype=str)
        self._passage = self.kinds != "slides"  # slides are pointed to, not quoted as passages

    def slide_for(self, query: str) -> Optional[tuple[Hit, float]]:
        """The deck page that best matches the question, with its cosine similarity. None when there is no deck."""
        mask = ~self._passage
        if not mask.any():
            return None
        qv = self._qvec(query)
        sims = (self.emb[mask] @ qv) / self._emb_norm[mask]
        i = int(np.argmax(sims))
        cid = int(self.ids[mask][i])
        r = self.conn.execute("SELECT * FROM chunks WHERE id = ?", (cid,)).fetchone()
        if r is None:
            return None
        return Hit(cid, r["source"], r["kind"], r["heading"] or "", r["page"], r["text"], float(sims[i])), float(sims[i])

    def _qvec(self, query: str) -> np.ndarray:
        """The question is embedded for the relevance gate and again for the search; keep the last vector."""
        cached = self._q_cache
        if cached is not None and cached[0] == query:
            return cached[1]
        qv = np.asarray(self.embedder.embed_query(query), dtype=np.float32).reshape(-1)
        self._q_cache = (query, qv)
        return qv

    def relevance(self, query: str) -> float:
        """Cosine similarity between the query and the nearest corpus chunk; ~0.4 for small talk, >0.5 for praxis questions."""
        if self.emb is None or len(self.emb) == 0:
            return 1.0
        qv = self._qvec(query)
        qn = np.linalg.norm(qv) or 1.0
        return float(np.max((self.emb @ qv) / (self._emb_norm * qn)))

    def search(self, query: str, top_k: int = 6, own_boost: float = 1.15, pool: int = 25) -> list[Hit]:
        fused: dict[int, float] = defaultdict(float)
        fq = fts_query(query)
        if fq:
            try:
                rows = self.conn.execute(
                    "SELECT rowid, bm25(chunks_fts) AS r FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY r LIMIT ?",
                    (fq, pool),
                ).fetchall()
                for rank, row in enumerate(rows):
                    fused[int(row["rowid"])] += 1.0 / (60 + rank)
            except Exception:
                pass
        if self.emb.shape[0]:
            qv = self._qvec(query)
            sims = np.where(self._passage, self.emb @ qv, -1.0)
            top = np.argsort(-sims)[:pool]
            for rank, idx in enumerate(top):
                fused[int(self.ids[idx])] += 1.0 / (60 + rank)
        if not fused:
            return []
        cand = sorted(fused.items(), key=lambda kv: -kv[1])[: max(top_k * 3, 12)]
        marks = ",".join("?" for _ in cand)
        rows = self.conn.execute(f"SELECT * FROM chunks WHERE id IN ({marks})", [cid for cid, _ in cand]).fetchall()
        by_id = {int(r["id"]): r for r in rows}
        hits: list[Hit] = []
        for cid, score in cand:
            r = by_id.get(cid)
            if r is None or r["kind"] == "slides":
                continue
            boost = own_boost if r["kind"] == "own" else 1.0
            hits.append(Hit(cid, r["source"], r["kind"], r["heading"] or "", r["page"], r["text"], score * boost))
        hits.sort(key=lambda h: -h.score)
        return hits[:top_k]
