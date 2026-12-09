"""One command that exercises the whole chain and prints PASS/FAIL with the fallback for each failure."""
from __future__ import annotations

import os
import queue
import subprocess
import time
from pathlib import Path

import numpy as np


def run_preflight(cfg, say_text: str = "Pre-flight check, one two three.") -> int:
    results: list[tuple[str, bool, str]] = []

    def rec(label: str, ok: bool, note: str = "") -> None:
        """note is the fallback/fix on FAIL; on PASS it is shown only when it carries information (heard: …)."""
        results.append((label, ok, note))
        show = note if (not ok or note.startswith("heard:")) else ""
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" — {show}" if show else ""), flush=True)

    print("== preflight ==")
    data, models = cfg.data_dir, cfg.models_dir
    rec("models present", (models / "silero_vad.onnx").exists(), "run the download step from README")
    rec("corpus index", (data / "index.db").exists(), "bin/ultradefense ingest")
    rec("defense brief", (data / "brief.md").exists(), "bin/ultradefense brief")
    rec("question bank", (data / "bank.yaml").exists(), "bin/ultradefense bank")
    rec("API key present", bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")), ".env or ~/.zshrc")

    # speech model
    from .stt import Transcriber

    t0 = time.monotonic()
    stt = Transcriber(cfg.get("stt.model"), models, cfg.get("stt.language", "en"), cfg.get("stt.vocabulary", []) or [])
    try:
        stt.warmup()
        rec(f"speech model loads ({time.monotonic() - t0:.1f}s)", True)
    except Exception as exc:
        rec("speech model loads", False, str(exc)[:100])
        stt = None

    # system-audio permission + end-to-end transcription through the system tap
    from .audio import TapSource, open_source
    from .vad import SileroVAD, UtteranceSegmenter

    heard = ""
    try:
        seg = UtteranceSegmenter(SileroVAD(models / "silero_vad.onnx"), partial_every_s=1e9)
        q: "queue.Queue[np.ndarray]" = queue.Queue()
        src = TapSource(None)
        src.start(q.put)
        time.sleep(0.6)
        proc = subprocess.Popen(["say", "-r", "180", say_text])
        peak, t_end = 0.0, time.monotonic() + 7
        while time.monotonic() < t_end:
            try:
                chunk = q.get(timeout=0.2)
            except queue.Empty:
                continue
            peak = max(peak, float(np.abs(chunk).max()))
            for ev in seg.feed(chunk):
                if ev.kind == "end" and stt:
                    heard += " " + stt.transcribe(ev.audio)
        src.stop()
        proc.wait(timeout=5)
        rec("system-audio permission (tap hears the Mac)", peak > 1e-3, "grant System Audio Recording to this terminal app, then reopen it")
        rec("transcription of spoken test phrase", "pre" in heard.lower() or "flight" in heard.lower() or "three" in heard.lower(), f"heard: {heard.strip()!r}")
    except Exception as exc:
        rec("system-audio tap", False, str(exc)[:120])

    # configured source (conferencing apps) starts
    try:
        src = open_source(cfg)
        got = {"n": 0}
        src.start(lambda c: got.__setitem__("n", got["n"] + c.size))
        time.sleep(1.5)
        src.stop()
        rec(f"conferencing tap starts ({src.name})", got["n"] > 0, "start Zoom/Teams/Webex first, or use --source system")
    except Exception as exc:
        rec("conferencing tap starts", False, f"{str(exc)[:100]} → fallback: --source system")

    # retrieval + bank + Claude
    try:
        from .answer import Answerer
        from .bank import QuestionBank
        from .brief import load_brief
        from .embed import Embedder
        from .retrieve import Retriever

        emb = Embedder(cfg.get("retrieval.embedding_model"), models / "fastembed")
        bank = QuestionBank(data, emb)
        rec(f"question bank loads ({len(bank)} questions)", len(bank) > 0, "bin/ultradefense bank")
        try:
            hits = Retriever(data, emb).search("limitations of the methodology", 3)
            rec(f"retrieval answers ({len(hits)} hits)", bool(hits))
        except Exception as exc:
            rec("retrieval answers", False, str(exc)[:100])
        a = Answerer(cfg, load_brief(data))
        if a.available:
            t1 = time.monotonic()
            info = a.prewarm()
            cached = info.get("cache_read_input_tokens", 0) + info.get("cache_creation_input_tokens", 0)
            rec(f"Claude reachable, prompt cache warm ({cached} tokens, {time.monotonic() - t1:.1f}s)", cached > 0 or info.get("input_tokens", 0) > 0, str(info)[:100])
        else:
            rec("Claude reachable", False, "no API key: live cues off, prepared answers and sources still work")
    except Exception as exc:
        rec("retrieval / Claude", False, str(exc)[:120])

    failed = [r for r in results if not r[1]]
    print("\n" + ("ALL PASS — you are good to go." if not failed else f"{len(failed)} FAIL — see fallbacks above."))
    return 0 if not failed else 1
