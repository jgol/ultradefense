from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

KINDS = ("own", "adjacent", "notes", "slides")
SUPPORTED = {".pdf", ".docx", ".md", ".markdown", ".txt"}

CHAPTER_RE = re.compile(r"^\s*(?:CHAPTER|Chapter)\s+(\d+|[IVXLC]+)\b[\s:.\-—]*(.*)$")
NUMBERED_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,3})\.?\s+([A-Z][^\n]{2,90})$")
ALLCAPS_RE = re.compile(r"^\s*([A-Z][A-Z &,:\-]{5,70})\s*$")
PAGE_NUM_RE = re.compile(r"^\s*\d{1,3}\s*$")


@dataclass
class Block:
    text: str
    heading: str
    page: Optional[int] = None


class HeadingTracker:
    def __init__(self):
        self.levels: dict[int, str] = {}

    def update(self, level: int, title: str) -> None:
        level = max(1, min(level, 4))
        self.levels[level] = title.strip()
        for lv in list(self.levels):
            if lv > level:
                del self.levels[lv]

    def path(self) -> str:
        return " > ".join(self.levels[lv] for lv in sorted(self.levels))


def heading_from_line(line: str) -> Optional[tuple[int, str]]:
    m = CHAPTER_RE.match(line)
    if m:
        return 1, f"Ch {m.group(1)} {m.group(2)}".strip()
    m = NUMBERED_RE.match(line)
    if m:
        num = m.group(1)
        return num.count(".") + 1, f"{num} {m.group(2).strip()}"
    m = ALLCAPS_RE.match(line)
    if m and len(m.group(1).split()) <= 8:
        return 1, m.group(1).title()
    return None


def _fix_hyphenation(text: str) -> str:
    return re.sub(r"(\w)- (\w)", r"\1\2", text)


def extract_pdf(path: Path) -> list[Block]:
    import pymupdf as fitz

    blocks: list[Block] = []
    tracker = HeadingTracker()
    para: list[str] = []

    def flush(page: int) -> None:
        if para:
            text = _fix_hyphenation(" ".join(para)).strip()
            if len(text) > 1:
                blocks.append(Block(text, tracker.path(), page))
            para.clear()

    with fitz.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            for raw in page.get_text("text").splitlines():
                line = raw.strip()
                if not line or PAGE_NUM_RE.match(line):
                    flush(pno)
                    continue
                head = heading_from_line(line)
                if head:
                    flush(pno)
                    tracker.update(*head)
                    continue
                para.append(line)
            flush(pno)
    return blocks


def extract_docx(path: Path) -> list[Block]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    tracker = HeadingTracker()
    blocks: list[Block] = []
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, document)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            if style.startswith(("TOC", "Table of Figures", "TableofFigures", "toc")):
                continue  # table-of-contents lines are navigation, not content
            if style.startswith("Heading"):
                level = int(re.sub(r"\D", "", style) or 1)
                tracker.update(level, text)
                continue
            if style == "Title":
                tracker.update(1, text)
                continue
            blocks.append(Block(text, tracker.path()))
        elif tag == "tbl":
            table = Table(child, document)
            rows = []
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                rows.append(" | ".join(cells))
            if rows:
                blocks.append(Block("Table:\n" + "\n".join(rows), tracker.path()))
    return blocks


def extract_text(path: Path) -> list[Block]:
    tracker = HeadingTracker()
    blocks: list[Block] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            blocks.append(Block(" ".join(para).strip(), tracker.path()))
            para.clear()

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.rstrip()
        m = re.match(r"^(#{1,6})\s+(.*)", s)
        if m:
            flush()
            tracker.update(len(m.group(1)), m.group(2).strip())
            continue
        if not s.strip():
            flush()
            continue
        para.append(s.strip())
    flush()
    return blocks


def extract(path: Path) -> list[Block]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext == ".docx":
        return extract_docx(path)
    return extract_text(path)


def full_text(path: Path) -> str:
    """Markdown-ish rendering of a source for long-context prompts."""
    out: list[str] = []
    last_heading = None
    for b in extract(path):
        if b.heading != last_heading:
            out.append(f"\n## {b.heading}\n" if b.heading else "\n")
            last_heading = b.heading
        out.append(b.text)
    return "\n\n".join(out).strip()


def _split_long(text: str, limit: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces, cur = [], ""
    for s in sentences:
        if len(cur) + len(s) + 1 > limit and cur:
            pieces.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def chunk_blocks(blocks: list[Block], chunk_chars: int = 1800, overlap: int = 250) -> list[tuple[str, Optional[int], str]]:
    chunks: list[tuple[str, Optional[int], str]] = []
    cur: list[str] = []
    cur_len = 0
    cur_head = ""
    cur_page: Optional[int] = None

    def emit() -> None:
        text = "\n\n".join(cur).strip()
        if len(text) > 40:
            chunks.append((cur_head, cur_page, text))

    for b in blocks:
        if cur and b.heading != cur_head:
            emit()
            cur, cur_len = [], 0
        if not cur:
            cur_head, cur_page = b.heading, b.page
        pieces = _split_long(b.text, chunk_chars) if len(b.text) > chunk_chars * 1.3 else [b.text]
        for piece in pieces:
            if cur and cur_len + len(piece) > chunk_chars:
                emit()
                tail = cur[-1][-overlap:] if overlap and cur else ""
                cur = [tail] if tail else []
                cur_len = len(tail)
                cur_head, cur_page = b.heading, b.page
            cur.append(piece)
            cur_len += len(piece)
    if cur:
        emit()
    return chunks


def extract_slides_pdf(path: Path) -> list[Block]:
    """One block per slide of a PDF deck. The title is the line set in the largest type on that page, which is how
    decks mark it; the text keeps every line so numbers and bullets stay searchable."""
    import pymupdf as fitz

    blocks: list[Block] = []
    with fitz.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            lines: list[tuple[float, str]] = []
            for blk in page.get_text("dict").get("blocks", []):
                for ln in blk.get("lines", []):
                    text = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                    size = max((float(sp.get("size", 0)) for sp in ln.get("spans", [])), default=0.0)
                    if text and not PAGE_NUM_RE.match(text):
                        lines.append((size, text))
            if not lines:
                continue
            title = max(lines, key=lambda t: t[0])[1]
            blocks.append(Block("\n".join(t for _, t in lines), title[:90], pno))
    return blocks


def chunk_slides(blocks: list[Block]) -> list[tuple[str, Optional[int], str]]:
    """One chunk per slide. The page number is what the candidate flips to, so pages are never merged or split;
    the title is the slide's first line (or the heading the extractor read from it)."""
    pages: dict[int, list[Block]] = {}
    for b in blocks:
        pages.setdefault(b.page or 0, []).append(b)
    out: list[tuple[str, Optional[int], str]] = []
    prev_head = None
    for page in sorted(pages):
        bl = [b for b in pages[page] if b.text.strip()]
        if not bl:
            continue
        head = bl[0].heading.split(" > ")[-1] if bl[0].heading else ""
        title = head if head and head != prev_head else " ".join(bl[0].text.split())
        prev_head = head or prev_head
        text = "\n".join(b.text for b in bl)
        if len(text) > 10:
            out.append((title[:90], page or None, text))
    return out


def discover(corpus_dir: Path) -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for kind in KINDS:
        d = corpus_dir / kind
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith((".", "_", "README")):
                    found.append((p, kind))
    for p in sorted(corpus_dir.glob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith("."):
            if re.search(r"slides|deck|presentation", p.name, re.I):
                kind = "slides"
            else:
                kind = "own" if re.search(r"praxis|dissertation|thesis|defense", p.name, re.I) else "adjacent"
            found.append((p, kind))
    return found


SCHEMA = """
CREATE TABLE IF NOT EXISTS sources(
  id INTEGER PRIMARY KEY, path TEXT UNIQUE, kind TEXT, mtime REAL, sha1 TEXT, n_chunks INTEGER);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY, source_id INTEGER, source TEXT, kind TEXT, heading TEXT, page INTEGER, text TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text, heading, content='chunks', content_rowid='id', tokenize='porter unicode61');
"""


class CorpusIndex:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.db_path = data_dir / "index.db"
        self.emb_path = data_dir / "embeddings.npy"
        self.ids_path = data_dir / "chunk_ids.npy"

    def exists(self) -> bool:
        return self.db_path.exists() and self.emb_path.exists() and self.ids_path.exists()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def build(
        self,
        files: Iterable[tuple[Path, str]],
        embedder,
        chunk_chars: int = 1800,
        overlap: int = 250,
        log: Callable[[str], None] = print,
    ) -> dict:
        files = list(files)
        for p in (self.db_path, self.emb_path, self.ids_path):
            if p.exists():
                p.unlink()
        conn = self.connect()
        conn.executescript(SCHEMA)
        texts: list[str] = []
        ids: list[int] = []
        per_source: dict[str, int] = {}
        for path, kind in files:
            try:
                blocks = extract_slides_pdf(path) if kind == "slides" and path.suffix.lower() == ".pdf" else extract(path)
            except Exception as exc:
                log(f"  ! skipped {path.name}: {exc}")
                continue
            pieces = chunk_slides(blocks) if kind == "slides" else chunk_blocks(blocks, chunk_chars, overlap)
            sha1 = hashlib.sha1(path.read_bytes()).hexdigest()
            cur = conn.execute(
                "INSERT INTO sources(path, kind, mtime, sha1, n_chunks) VALUES (?,?,?,?,?)",
                (str(path), kind, os.path.getmtime(path), sha1, len(pieces)),
            )
            source_id = cur.lastrowid
            for heading, page, text in pieces:
                cur = conn.execute(
                    "INSERT INTO chunks(source_id, source, kind, heading, page, text) VALUES (?,?,?,?,?,?)",
                    (source_id, path.name, kind, heading, page, text),
                )
                ids.append(cur.lastrowid)
                texts.append(f"{heading}\n{text}" if heading else text)
            per_source[path.name] = len(pieces)
            log(f"  {kind:<8} {path.name}: {len(blocks)} blocks → {len(pieces)} chunks")
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
        conn.commit()
        log(f"  embedding {len(texts)} chunks with {embedder.model_name} …")
        vecs = embedder.embed_docs(texts)
        np.save(self.emb_path, vecs.astype(np.float32))
        np.save(self.ids_path, np.asarray(ids, dtype=np.int64))
        conn.close()
        return {"sources": len(per_source), "chunks": len(ids), "per_source": per_source}
