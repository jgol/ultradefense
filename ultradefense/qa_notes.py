"""Import hand-written Q&A notes into the question bank.

Format (Markdown, in corpus/notes/*.md or any file passed to `bank --import`):

    ## Q: How did you choose the five percent threshold?
    - Pre-registered as the smallest practically meaningful gain [Ch 3 §3.4]
    - Five seeds resolve about a 3% spread, so 5% clears noise [Table 4.1]
    refs: Ch 3 §3.4; Table 4.1
    tags: hypotheses, thresholds

A question line starts with "## Q:", "Q:", or "**Q:**". Everything until the next question
is the answer; "refs:" and "tags:" lines are metadata. Plain answer paragraphs are kept as they are.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import yaml

Q_RE = re.compile(r"^\s*(?:#{1,6}\s*)?\**\s*Q\s*[:.]\s*\**\s*(.+?)\s*\**\s*$", re.I)
META_RE = re.compile(r"^\s*(refs?|sources?|tags?)\s*:\s*(.*)$", re.I)


def parse_qa_markdown(text: str, prefix: str = "n") -> list[dict]:
    entries: list[dict] = []
    cur: dict | None = None
    for raw in text.splitlines():
        line = raw.rstrip()
        m = Q_RE.match(line)
        if m:
            if cur:
                entries.append(cur)
            cur = {"id": f"{prefix}{len(entries) + 1}", "tags": [], "question": m.group(1).strip(), "answer": [], "refs": []}
            continue
        if cur is None:
            continue
        mm = META_RE.match(line)
        if mm:
            values = [v.strip() for v in re.split(r"[;,]", mm.group(2)) if v.strip()]
            key = "refs" if mm.group(1).lower().startswith(("ref", "source")) else "tags"
            cur[key].extend(values)
            continue
        if line.strip().startswith("## ") or line.strip().startswith("# "):
            continue  # section headings inside notes are ignored
        if line.strip():
            cur["answer"].append(line.strip())
    if cur:
        entries.append(cur)
    for e in entries:
        e["answer"] = "\n".join(e["answer"]).strip()
    return [e for e in entries if e["question"] and e["answer"]]


def import_notes(paths: Iterable[Path]) -> list[dict]:
    out: list[dict] = []
    for p in paths:
        # ids come from the file name (architecture-from-code.md -> archit_1), so two notes files never collide
        slug = re.sub(r"[^a-z0-9]+", "", p.stem.lower())[:6] or "n"
        out.extend(parse_qa_markdown(p.read_text(encoding="utf-8", errors="ignore"), prefix=f"{slug}_"))
    return out


def merge_into_bank(bank_path: Path, new_entries: list[dict]) -> tuple[int, int]:
    """Merge by normalized question text; hand-written notes win over generated drafts."""
    existing: list[dict] = []
    if bank_path.exists():
        raw = yaml.safe_load(bank_path.read_text(encoding="utf-8")) or []
        existing = raw.get("questions", []) if isinstance(raw, dict) else raw

    def norm(q: str) -> str:
        return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()

    by_q = {norm(e.get("question", "")): e for e in existing if isinstance(e, dict)}
    added = updated = 0
    for e in new_entries:
        key = norm(e["question"])
        if key in by_q:
            by_q[key].update({"answer": e["answer"], "refs": e["refs"] or by_q[key].get("refs", []), "tags": e["tags"] or by_q[key].get("tags", [])})
            updated += 1
        else:
            by_q[key] = e
            added += 1
    merged = list(by_q.values())
    used: set[str] = set()
    for i, e in enumerate(merged, start=1):
        e.setdefault("id", f"q{i}")
        while e["id"] in used:  # an imported id that an older entry already carries
            e["id"] = re.sub(r"(\d+)$", lambda m: str(int(m.group(1)) + 100), e["id"]) if re.search(r"\d+$", e["id"]) else e["id"] + "_2"
        used.add(e["id"])
    bank_path.write_text(yaml.safe_dump(merged, sort_keys=False, allow_unicode=True, width=1000), encoding="utf-8")
    return added, updated
