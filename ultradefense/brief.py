from __future__ import annotations

from pathlib import Path
from typing import Callable

from .corpus import discover, full_text

BRIEF_SYSTEM = """You are preparing a compact "defense brief" that a doctoral candidate will keep in front of them during the oral defense of their praxis. You receive the full text of the praxis and possibly slides or notes.

Write the brief in Markdown, 6,000 to 9,000 words, with exactly these sections in this order:

1. Summary. One paragraph: problem, approach, result, contribution.
2. Research questions and hypotheses. Each with its exact threshold or success criterion and the verdict the praxis reaches, with the chapter/section where it is stated.
3. Data, pipeline and methods. What was done, in order, with the key parameters, splits, windows, seeds and tools.
4. Key results. Reproduce the central tables faithfully, numbers exactly as written, each with its table/figure number and chapter.
5. Baselines and comparisons. What the work is compared against and how it fares.
6. Limitations and threats to validity. Each with the mitigation or scoping the praxis itself offers.
7. Contributions and significance. For research and for practice.
8. Glossary. Terms, metrics, acronyms and names as used in this praxis, one line each.
9. Likely challenge points. 10 to 15 places a committee member could push, each with where the praxis addresses it and the one-sentence response.

Rules: cite chapter, section, table or figure for everything; do not add claims the praxis does not make; keep the candidate's terminology; prefer exact numbers over adjectives. Return only the Markdown."""


def build_brief(cfg, model: str, log: Callable[[str], None] = print, char_budget: int = 1_500_000) -> Path:
    import anthropic

    own = [p for p, k in discover(cfg.corpus_dir) if k == "own"]
    if not own:
        raise FileNotFoundError("no 'own' materials in corpus/own (or a file named like the praxis in corpus/)")
    text = "\n\n".join(f"# SOURCE: {p.name}\n\n{full_text(p)}" for p in own)
    if len(text) > char_budget:
        text = text[:char_budget] + "\n\n[truncated]"
    log(f"  asking {model} for the brief ({len(text):,} chars from {len(own)} source(s)) …")
    client = anthropic.Anthropic()
    with client.messages.stream(
        model=model,
        max_tokens=64000,
        output_config={"effort": "high"},
        system=BRIEF_SYSTEM,
        messages=[{"role": "user", "content": f"<praxis_materials>\n{text}\n</praxis_materials>\n\nWrite the defense brief now."}],
    ) as stream:
        chunks = []
        for t in stream.text_stream:
            chunks.append(t)
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        raise RuntimeError(f"model declined: {getattr(final, 'stop_details', None)}")
    out = cfg.data_dir / "brief.md"
    out.write_text("".join(chunks).strip() + "\n", encoding="utf-8")
    usage = final.usage
    log(f"  wrote {out} ({len(''.join(chunks)):,} chars); tokens in={usage.input_tokens} out={usage.output_tokens}")
    if final.stop_reason == "max_tokens":
        log("  ! output hit max_tokens; run `brief --complete` to append the missing tail")
    return out


COMPLETE_SYSTEM = """You previously wrote a defense brief for a doctoral candidate (full instructions below) but the output was cut off.
You will receive the praxis materials and the brief as written so far. Continue the brief from exactly where it stops:
finish the interrupted sentence or item, then write everything that is still missing from the required structure,
and nothing that already exists. Return only the continuation text in Markdown, starting mid-stream if needed.

Original instructions:
""" + BRIEF_SYSTEM


def complete_brief(cfg, model: str, log: Callable[[str], None] = print, char_budget: int = 1_500_000) -> Path:
    import anthropic

    out = cfg.data_dir / "brief.md"
    if not out.exists():
        raise FileNotFoundError("no data/brief.md to complete; run `brief` first")
    brief_so_far = out.read_text(encoding="utf-8")
    own = [p for p, k in discover(cfg.corpus_dir) if k == "own"]
    text = "\n\n".join(f"# SOURCE: {p.name}\n\n{full_text(p)}" for p in own)
    if len(text) > char_budget:
        text = text[:char_budget] + "\n\n[truncated]"
    log(f"  asking {model} to finish the brief ({len(brief_so_far):,} chars so far) …")
    client = anthropic.Anthropic()
    with client.messages.stream(
        model=model,
        max_tokens=64000,
        output_config={"effort": "medium"},
        system=COMPLETE_SYSTEM,
        messages=[{"role": "user", "content": f"<praxis_materials>\n{text}\n</praxis_materials>\n\n<brief_so_far>\n{brief_so_far}\n</brief_so_far>\n\nContinue the brief now."}],
    ) as stream:
        chunks = []
        for t in stream.text_stream:
            chunks.append(t)
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        raise RuntimeError(f"model declined: {getattr(final, 'stop_details', None)}")
    tail = "".join(chunks).strip("\n")
    joiner = "" if brief_so_far.endswith((" ", "\n")) or tail.startswith(("\n", " ")) else " "
    out.write_text(brief_so_far.rstrip("\n") + joiner + tail + "\n", encoding="utf-8")
    usage = final.usage
    log(f"  appended {len(tail):,} chars → {out}; tokens in={usage.input_tokens} out={usage.output_tokens}; stop={final.stop_reason}")
    return out


def load_brief(data_dir: Path) -> str:
    p = data_dir / "brief.md"
    return p.read_text(encoding="utf-8") if p.exists() else ""
