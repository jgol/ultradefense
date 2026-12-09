from __future__ import annotations

import os
from typing import Callable, Optional

FAST_MODE_BETA = "fast-mode-2026-02-01"  # Opus fast mode, a research preview: Opus 5.5 / 5 / 4.8 only, 2x price, its own rate limits

CUE_SYSTEM = """You are the private note card of a doctoral candidate during the oral defense of their praxis. A committee member has just said the words below: a question, or a remark or challenge about the work that she must answer. The candidate glances at your output while answering aloud, so write speaking cues: short lines she can say as they are.

Rules:
- Write 3 to {max_cues} bullets, never more. Each bullet is one line of at most 16 words and starts with "- ". Shorter is better: she reads them while speaking.
- The first bullet is the direct answer with its substance, never a summary, a lead-in sentence or a remark about what the materials do or do not cover. Later bullets add the evidence and the numbers.
- Ground every claim in the defense brief, the retrieved passages, or the candidate's prepared answer when one is given. Use the praxis's own numbers, thresholds and terms. Never invent a figure.
- No bracketed references, no citations, no section numbers. When a table or figure is the evidence, name it inside the sentence only if pointing the committee to it helps, e.g. "Table 12 shows the permuted embeddings fall to 24.7 percent."
- If a prepared answer is provided, keep its claims and its phrasing and adapt them to the exact question asked, but leave out any line of it that concedes, caveats or mitigates.
- If the question challenges the work, the first bullet states the strongest fact that answers the challenge, affirmatively. Never agree that something is a limitation, a weakness or a concern, and never write a concession, a caveat or a mitigation. Limitations are listed only when the question explicitly asks for them.
- For a hypothetical, a what-if or a how-does-it-work question, reason from the architecture, the design and the results in the materials and state what follows as a claim. Such reasoning may not introduce numbers that are not in the materials.
- If the words are a remark or a challenge rather than a question, answer the point they make as if it had been asked.
- When a preceding exchange is given, the words follow up on it. Read "that", "it", "this one" or "the second point" against the preceding question and the cues already shown; those cues are the closest record of what she said aloud, since her voice is not transcribed. Answer the follow-up itself, one level deeper or with the next piece of evidence, and do not repeat a cue already shown unless the follow-up asks for it again.
- Never hedge. Do not write "honest framing", "I'll confirm", "cannot be confirmed", "the materials do not say", "not reported" or anything like them. If neither the materials nor reasoning from them settles a point, the last bullet gives the strongest statement she can defend instead, in her voice.
- No preamble, no headings, no closing line, nothing but the bullets.

# Defense brief
{brief}
"""


class Answerer:
    """Streams cue-style answers from Claude with the defense brief held in a cached system prompt."""

    def __init__(self, cfg, brief: str):
        self.model: str = cfg.get("answer.live_model", "claude-haiku-5-5")
        self.max_tokens: int = int(cfg.get("answer.max_tokens", 700))
        self.timeout: float = float(cfg.get("answer.timeout_s", 10))
        speed = str(cfg.get("answer.speed", "standard")).lower()
        self.fast: bool = speed == "fast" and "opus" in self.model  # fast mode exists only for Opus; other models stay standard
        self.primary_model: str = self.model
        backup = str(cfg.get("answer.fallback_model") or "").strip()
        self.backup_model: Optional[str] = backup if backup and backup != self.model else None
        self.fallback_reason: Optional[str] = None
        max_cues = int(cfg.get("answer.max_cues", 5))
        self.available = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
        self.client = None
        if self.available:
            import anthropic

            self.client = anthropic.Anthropic(max_retries=1, timeout=self.timeout)
        text = CUE_SYSTEM.format(
            max_cues=max_cues,
            brief=brief.strip() or "(No brief has been built yet. Rely on the retrieved passages and say so when they are silent.)",
        )
        self.system = [{"type": "text", "text": text, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]

    @property
    def label(self) -> str:
        name = self.model.replace("claude-", "") + (" fast" if self.fast else "")
        return name + (" (backup)" if self.model != self.primary_model else "")

    def _fallback(self, reason: str) -> bool:
        """Move the rest of the session to the backup: the fallback model when one is configured, otherwise the same
        model at standard speed. Returns False when there is nothing left to fall back to."""
        if self.backup_model and self.model != self.backup_model:
            self.model, self.fast = self.backup_model, False
        elif self.fast:
            self.fast = False
        else:
            return False
        self.fallback_reason = f"{self.label} after {reason}"
        return True

    def _api(self, kw: dict):
        """Fast mode is only served by the beta endpoint; everything else uses the stable one."""
        return self.client.beta.messages if "betas" in kw else self.client.messages

    def _kwargs(self, model: Optional[str] = None, fast: Optional[bool] = None) -> dict:
        """Per-model settings that minimize time to first token (measured 2026-11-14 and 2026-11-16):
        haiku-5-5 accepts thinking=disabled (3.8s -> 2.2s per answer); haiku-4-5 has no thinking unless enabled;
        sonnet-5-5 turns thinking off with between_tools at effort<=high; opus cannot disable, so effort=low,
        and answer.speed=fast adds Opus fast mode (first cue 2.2 s -> 1.2 s, full answer 3.9 s -> 1.8 s)."""
        m = model or self.model
        fast = self.fast if fast is None else fast
        kw = {"model": m, "max_tokens": self.max_tokens, "system": self.system}
        if "haiku-5" in m:
            kw["thinking"] = {"type": "disabled"}
        elif "haiku" in m:
            pass
        elif "sonnet-5-5" in m or "sonnet-5" in m:
            kw["thinking"] = {"type": "between_tools"}
            kw["output_config"] = {"effort": "low"}
        else:
            kw["output_config"] = {"effort": "low"}
            # Opus thinks before the first cue even at effort low (up to ~400 tokens measured), and that counts toward max_tokens
            kw["max_tokens"] = max(self.max_tokens, 1500)
            if fast and "opus" in m:
                kw["speed"] = "fast"
                kw["betas"] = [FAST_MODE_BETA]
        return kw

    def prewarm(self) -> dict:
        """Warm the prompt cache of the live model, and of the backup when one is configured."""
        if not self.client:
            return {"error": "no API key"}
        import anthropic

        def warm(kw: dict) -> dict:
            kw = dict(kw, max_tokens=1)
            u = self._api(kw).create(**kw, messages=[{"role": "user", "content": "ready"}]).usage
            return {
                "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0),
                "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0),
                "input_tokens": u.input_tokens,
            }

        try:
            info = warm(self._kwargs())
        except anthropic.APIStatusError as exc:
            if not self._fallback(f"API {exc.status_code}"):
                raise
            info = warm(self._kwargs())
            info["fallback"] = self.fallback_reason
        info["model"] = self.label
        if self.backup_model and self.model != self.backup_model:
            try:  # a mid-session switch should not pay a cache write
                b = warm(self._kwargs(model=self.backup_model, fast=False))
                info["backup"] = self.backup_model.replace("claude-", "")
                info["backup_cache_read_input_tokens"] = b["cache_read_input_tokens"]
                info["backup_cache_creation_input_tokens"] = b["cache_creation_input_tokens"]
            except anthropic.APIError as exc:
                info["backup_error"] = str(exc)[:120]
        return info

    @staticmethod
    def build_user(question: str, context: str, hits, prepared: Optional[str] = None, thread=None) -> str:
        """thread: the exchange a follow-up continues, oldest first: [{"question", "cues"}, ...]."""
        passages = []
        for i, h in enumerate(hits or [], start=1):
            loc = f" p.{h.page}" if h.page else ""
            passages.append(f"[{i}] ({h.kind}; {h.source}; {h.heading}{loc})\n{h.text}")
        parts = []
        if context:
            parts.append(f"<recent_transcript>\n{context}\n</recent_transcript>")
        if thread:
            lines = []
            for t in thread:
                lines.append(f"Committee: {t['question']}")
                lines.append("Cues shown to the candidate:")
                lines.extend(f"- {c}" for c in t.get("cues", []))
            parts.append("<preceding_exchange>\n" + "\n".join(lines) + "\n</preceding_exchange>")
            parts.append(f"<follow_up_question>\n{question}\n</follow_up_question>")
        else:
            parts.append(f"<question>\n{question}\n</question>")
        if prepared:
            parts.append(f"<candidate_prepared_answer>\n{prepared}\n</candidate_prepared_answer>")
        if passages:
            parts.append("<retrieved_passages>\n" + "\n\n".join(passages) + "\n</retrieved_passages>")
        parts.append("Write the cues now.")
        return "\n\n".join(parts)

    def stream(self, question: str, context: str, hits, on_delta: Callable[[str], None], prepared: Optional[str] = None,
               cancelled: Optional[Callable[[], bool]] = None, thread=None) -> tuple[str, dict]:
        if not self.client:
            return "", {"error": "Claude offline: no ANTHROPIC_API_KEY"}
        import anthropic

        chunks: list[str] = []
        extra: dict = {}
        kw = self._kwargs()
        messages = [{"role": "user", "content": self.build_user(question, context, hits, prepared, thread)}]
        while True:
            try:
                with self._api(kw).stream(**kw, messages=messages) as stream:
                    for text in stream.text_stream:
                        if cancelled and cancelled():
                            return "".join(chunks), {"cancelled": True, **extra}
                        chunks.append(text)
                        on_delta(text)
                    final = stream.get_final_message()
                break
            except anthropic.APITimeoutError:
                if not chunks and self._fallback(f"timeout after {self.timeout:.0f}s"):
                    extra["fallback"] = self.fallback_reason  # nothing arrived in time: finish this answer, and the session, on the backup
                    kw = self._kwargs()
                    continue
                return "".join(chunks), {"error": f"timeout after {self.timeout:.0f}s", **extra}
            except anthropic.APIStatusError as exc:
                if not chunks and self._fallback(f"API {exc.status_code}"):
                    # refused, rate limited or overloaded before the first token: finish this answer, and the session, on the backup
                    extra["fallback"] = self.fallback_reason
                    kw = self._kwargs()
                    continue
                msg = "rate limited" if exc.status_code == 429 else f"API {exc.status_code}: {exc.message}"
                return "".join(chunks), {"error": msg, **extra}
            except anthropic.APIConnectionError:
                return "".join(chunks), {"error": "no network", **extra}
        u = final.usage
        info = {
            "stop_reason": final.stop_reason,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0),
            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0),
            **extra,
        }
        if final.stop_reason == "refusal":
            info["error"] = "model declined"
        return "".join(chunks), info
