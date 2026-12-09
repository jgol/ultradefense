from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import yaml

from .corpus import discover, full_text


@dataclass
class BankEntry:
    id: str
    question: str
    answer: str
    refs: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


class QuestionBank:
    """Prepared answers: data/bank.yaml, matched by question-to-question embedding similarity."""

    def __init__(self, data_dir: Path, embedder):
        self.path = data_dir / "bank.yaml"
        self.emb_path = data_dir / "bank_emb.npy"
        self.sha_path = data_dir / "bank_emb.sha1"
        self.embedder = embedder
        self.entries: list[BankEntry] = []
        self.emb = np.zeros((0, 384), dtype=np.float32)
        self.load()

    def load(self) -> None:
        self.entries = []
        if not self.path.exists():
            return
        raw = yaml.safe_load(self.path.read_text(encoding="utf-8")) or []
        items = raw.get("questions", []) if isinstance(raw, dict) else raw
        for i, item in enumerate(items):
            if not isinstance(item, dict) or not item.get("question"):
                continue
            self.entries.append(
                BankEntry(
                    id=str(item.get("id") or f"q{i + 1}"),
                    question=str(item["question"]).strip(),
                    answer=str(item.get("answer") or "").strip(),
                    refs=[str(r) for r in (item.get("refs") or [])],
                    tags=[str(t) for t in (item.get("tags") or [])],
                )
            )
        texts = [e.question for e in self.entries]
        sha = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()
        if texts and self.emb_path.exists() and self.sha_path.exists() and self.sha_path.read_text().strip() == sha:
            self.emb = np.load(self.emb_path)
        else:
            self.emb = self.embedder.embed_docs(texts) if texts else np.zeros((0, 384), dtype=np.float32)
            np.save(self.emb_path, self.emb)
            self.sha_path.write_text(sha)

    def __len__(self) -> int:
        return len(self.entries)

    def match(self, text: str) -> tuple[Optional[BankEntry], float]:
        if not self.entries:
            return None, 0.0
        qv = self.embedder.embed_docs([text])[0]  # symmetric question-to-question similarity
        sims = self.emb @ qv
        i = int(np.argmax(sims))
        return self.entries[i], float(sims[i])


BANK_SYSTEM = """You help a doctoral candidate prepare for the oral defense of their praxis (an applied doctoral research project).
You will receive the candidate's own materials and, when available, a defense brief and adjacent materials (peer praxes, program rubric, key papers).

Task: write the {n} questions the committee is most likely to ask, and for each the answer the candidate should give.

Coverage: motivation and gap; research questions, hypotheses and their thresholds; data, leakage and evaluation windows; design choices and alternatives not taken; metrics and why they were chosen; statistical validity (seeds, variance, multiple comparisons, effect sizes); baselines; interpretation of each key result; threats to validity and limitations; contribution and significance to practice; deployment or operational implications; future work; where the work sits relative to the peer praxes or rubric if those were provided. Include several hostile or skeptical questions phrased the way a committee member would actually say them.

Answer format: 3 to 5 speaking cues, one per line, each starting with "- ", each at most 18 words, written exactly as the candidate would say them aloud. No bracketed pointers or citations inside the cues; list the sources under refs instead. Use only facts in the materials. Never invent a number or a citation.

Stance: the candidate defends the work. The first cue is the direct answer, stated as a claim with its substance, never a lead-in and never a remark about what the materials cover. When a question challenges the work, open with the strongest fact that answers the challenge. Never concede, caveat, hedge or mitigate: no "honest framing", "I acknowledge", "I don't claim", "partly", "I'll confirm", "not reported", "limitation". Limitations appear only in answers to questions that explicitly ask for them, and then as facts about scope, each paired with what the design does instead. When the materials do not settle a point, reason from the design and the results they do contain and give the strongest position the candidate can defend, as a claim; do not announce a gap.

Output: strictly YAML, a top-level list. Each item has exactly these keys:
  id: q1, q2, ...
  tags: a list of 1 to 3 short theme tags
  question: the question as the committee would phrase it
  answer: a block scalar (|) containing the cue lines
  refs: a list of the references used
Return only the YAML inside a ```yaml fence."""


def _extract_yaml(text: str) -> str:
    m = re.search(r"```(?:yaml|yml)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def generate_bank(cfg, model: str, n: int = 60, log: Callable[[str], None] = print, char_budget: int = 1_500_000) -> Path:
    import anthropic

    corpus = cfg.corpus_dir
    data = cfg.data_dir
    files = discover(corpus)
    own = [p for p, k in files if k == "own"]
    adjacent = [p for p, k in files if k != "own"]
    if not own:
        raise FileNotFoundError("no 'own' materials in corpus/own (or a file named like the praxis in corpus/)")
    parts = []
    brief_path = data / "brief.md"
    if brief_path.exists():
        parts.append("<defense_brief>\n" + brief_path.read_text(encoding="utf-8") + "\n</defense_brief>")
    own_text = "\n\n".join(f"# SOURCE: {p.name}\n\n{full_text(p)}" for p in own)
    if len(own_text) > char_budget:
        own_text = own_text[:char_budget] + "\n\n[truncated]"
    parts.append("<own_materials>\n" + own_text + "\n</own_materials>")
    if adjacent:
        adj = []
        per = max(4000, (char_budget // 3) // max(1, len(adjacent)))
        for p in adjacent:
            try:
                adj.append(f"# ADJACENT: {p.name}\n\n{full_text(p)[:per]}")
            except Exception as exc:
                log(f"  ! skipped {p.name}: {exc}")
        parts.append("<adjacent_materials>\n" + "\n\n".join(adj) + "\n</adjacent_materials>")
    user = "\n\n".join(parts) + f"\n\nWrite the {n} questions and answers now."
    log(f"  asking {model} for {n} questions ({len(user):,} chars of material) …")
    client = anthropic.Anthropic()
    with client.messages.stream(
        model=model,
        max_tokens=64000,
        output_config={"effort": "high"},
        system=BANK_SYSTEM.format(n=n),
        messages=[{"role": "user", "content": user}],
    ) as stream:
        chunks = []
        for text in stream.text_stream:
            chunks.append(text)
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        raise RuntimeError(f"model declined: {getattr(final, 'stop_details', None)}")
    raw = "".join(chunks)
    if final.stop_reason == "max_tokens":
        log("  ! output hit max_tokens; the last entries may be incomplete")
    out_path = data / ("bank.yaml" if not (data / "bank.yaml").exists() else "bank.draft.yaml")
    try:
        items = yaml.safe_load(_extract_yaml(raw))
        if not isinstance(items, list):
            raise ValueError("top level is not a list")
        out_path.write_text(yaml.safe_dump(items, sort_keys=False, allow_unicode=True, width=1000), encoding="utf-8")
        log(f"  wrote {len(items)} questions → {out_path}")
    except Exception as exc:
        fallback = data / "bank.raw.txt"
        fallback.write_text(raw, encoding="utf-8")
        log(f"  ! could not parse YAML ({exc}); raw output saved to {fallback}")
        out_path = fallback
    usage = final.usage
    log(f"  tokens: in={usage.input_tokens} out={usage.output_tokens}")
    return out_path
