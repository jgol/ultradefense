from __future__ import annotations

import argparse
import atexit
import os
import subprocess
import sys
import time
from pathlib import Path

from .config import Config


def _hr(title: str) -> None:
    print(f"\n== {title} ==")


def cmd_run(args, cfg: Config) -> int:
    from .app import Copilot
    from .log import EventLog
    from .panel import Panel

    log = EventLog(cfg.data_dir)
    panel = Panel(cfg)
    copilot = Copilot(cfg, panel, log, source=args.source, app=args.app, mode=args.mode)
    panel.callbacks.update(
        {
            "force": copilot.force_answer,
            "clear": copilot.clear,
            "pause": copilot.toggle_pause,
            "submit": copilot.submit_question,
            "quit": copilot.request_quit,
            "restart": lambda: copilot.restart_audio("manual"),
        }
    )
    copilot.on_quit = panel.stop
    atexit.register(copilot.stop)  # AppKit's stop terminates the process; make capture shutdown explicit
    atexit.register(log.close)
    copilot.start()
    err = copilot.start_hotkey()
    if err:
        print(f"hotkey off: {err}")
        panel.update(error=f"hotkey off: {err}")
    print(f"log: {log.path}")
    try:
        panel.run()
    except KeyboardInterrupt:
        pass
    finally:
        copilot.stop()
        log.close()
    return 0


def cmd_ingest(args, cfg: Config) -> int:
    from .corpus import SUPPORTED, CorpusIndex, discover
    from .embed import Embedder

    files = discover(cfg.corpus_dir)
    for p in args.paths or []:
        path = Path(p).expanduser().resolve()
        if path.is_dir():
            files += [(f, args.kind) for f in sorted(path.rglob("*")) if f.is_file() and f.suffix.lower() in SUPPORTED]
        elif path.is_file():
            files.append((path, args.kind))
        else:
            print(f"! not found: {path}")
    if not files:
        print(f"no sources. Put files in {cfg.corpus_dir}/own, /adjacent, /notes (pdf, docx, md, txt) or pass paths.")
        return 1
    _hr("sources")
    for path, kind in files:
        print(f"  {kind:<8} {path}")
    _hr("indexing")
    embedder = Embedder(cfg.get("retrieval.embedding_model"), cfg.models_dir / "fastembed")
    t0 = time.monotonic()
    stats = CorpusIndex(cfg.data_dir).build(
        files, embedder, int(cfg.get("retrieval.chunk_chars", 1800)), int(cfg.get("retrieval.chunk_overlap", 250))
    )
    print(f"\n{stats['sources']} sources, {stats['chunks']} chunks in {time.monotonic() - t0:.1f}s → {cfg.data_dir / 'index.db'}")
    return 0


def cmd_brief(args, cfg: Config) -> int:
    from .brief import build_brief, complete_brief

    _hr("defense brief")
    if args.complete:
        out = complete_brief(cfg, args.model or cfg.get("answer.offline_model"))
        print(f"\nreview and edit: {out}")
        return 0
    out = build_brief(cfg, args.model or cfg.get("answer.offline_model"))
    print(f"\nreview and edit: {out}")
    return 0


def cmd_bank(args, cfg: Config) -> int:
    from .qa_notes import import_notes, merge_into_bank

    bank_path = cfg.data_dir / "bank.yaml"
    if args.import_paths or args.from_notes:
        paths = [Path(p).expanduser() for p in (args.import_paths or [])]
        if args.from_notes:
            paths += sorted(p for p in (cfg.corpus_dir / "notes").glob("*.md") if not p.name.startswith(("README", "_", ".")))
        entries = import_notes([p for p in paths if p.is_file()])
        added, updated = merge_into_bank(bank_path, entries)
        print(f"imported {len(entries)} Q&A from {len(paths)} file(s): {added} new, {updated} updated → {bank_path}")
        return 0
    from .bank import generate_bank

    _hr("question bank")
    out = generate_bank(cfg, args.model or cfg.get("answer.offline_model"), n=args.n)
    print(f"\nreview and edit: {out}")
    return 0


def cmd_ask(args, cfg: Config) -> int:
    """The three answer tiers on a typed question; each --then is a follow-up asked after the previous answer."""
    from .answer import Answerer
    from .bank import QuestionBank
    from .brief import load_brief
    from .embed import Embedder
    from .retrieve import Retriever

    questions = [" ".join(args.question)] + [q for q in (args.then or []) if q.strip()]
    embedder = Embedder(cfg.get("retrieval.embedding_model"), cfg.models_dir / "fastembed")
    bank = QuestionBank(cfg.data_dir, embedder)
    try:
        retriever = Retriever(cfg.data_dir, embedder)
    except FileNotFoundError:
        retriever = None
        print("(no corpus index yet; run ingest)")
    answerer = None
    thread: list[dict] = []
    for i, question in enumerate(questions):
        if i:
            _hr(f"follow-up {i}: {question}")
        # a follow-up is matched and searched together with the questions it continues, as in the app
        query = (" ".join(t["question"] for t in thread[-2:]) + " " + question).strip() if thread else question
        t0 = time.monotonic()
        _hr("prepared answer")
        if len(bank):
            entry, sim = bank.match(question)
            if thread:
                entry2, sim2 = bank.match(query)
                if sim2 > sim:
                    entry, sim = entry2, sim2
            print(f"best match ({sim:.2f}, threshold {cfg.get('answer.bank_threshold')}): {entry.question}\n{entry.answer}")
        else:
            print("(no bank yet; run bank)")
        print(f"[{time.monotonic() - t0:.2f}s]")
        hits = []
        if retriever:
            _hr("sources" + (" (searched with the thread)" if thread else ""))
            t1 = time.monotonic()
            hits = retriever.search(query, int(cfg.get("retrieval.top_k", 6)))
            for h in hits:
                print(f"  {h.score:.4f}  {h.label}\n          {h.text[:160].replace(chr(10), ' ')}…")
            print(f"[{time.monotonic() - t1:.2f}s]")
            found = retriever.slide_for(query)
            if found:
                hit, sim = found
                print(f"\n== slide ==\n  Slide {hit.page} · {hit.heading} ({sim:.2f}; shown when ≥ {cfg.get('slides.min_similarity', 0.5)})")
        if args.no_llm:
            thread = (thread + [{"question": question, "cues": []}])[-3:]
            continue
        _hr("live cues")
        if answerer is None:
            answerer = Answerer(cfg, load_brief(cfg.data_dir))
            if not answerer.available:
                print("ANTHROPIC_API_KEY not set")
                return 1
        t2 = time.monotonic()
        first = {}

        def on_delta(d: str) -> None:
            if not first:
                first["t"] = time.monotonic() - t2
            sys.stdout.write(d)
            sys.stdout.flush()

        text, info = answerer.stream(question, "", hits, on_delta, thread=thread)
        print(f"\n[first token {first.get('t', 0):.2f}s · done {time.monotonic() - t2:.2f}s · {info}]")
        cues = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                cues.append(line[2:].strip() if line[:2] in ("- ", "* ", "• ") else line)
        thread = (thread + [{"question": question, "cues": cues}])[-3:]
    return 0


def cmd_preflight(args, cfg: Config) -> int:
    from .preflight import run_preflight

    return run_preflight(cfg)


def cmd_export(args, cfg: Config) -> int:
    import yaml

    bank_path = cfg.data_dir / "bank.yaml"
    if not bank_path.exists():
        print("no data/bank.yaml yet")
        return 1
    items = yaml.safe_load(bank_path.read_text(encoding="utf-8")) or []
    by_tag: dict[str, list] = {}
    for it in items:
        by_tag.setdefault((it.get("tags") or ["untagged"])[0], []).append(it)
    out = cfg.data_dir / "bank.md"
    lines = ["# Defense question bank\n"]
    for tag, group in sorted(by_tag.items()):
        lines.append(f"\n## {tag}\n")
        for it in group:
            lines.append(f"\n**Q: {it['question']}**\n\n{it.get('answer', '').strip()}\n")
            if it.get("refs"):
                lines.append(f"\n_refs: {'; '.join(map(str, it['refs']))}_\n")
    out.write_text("".join(lines), encoding="utf-8")
    print(f"wrote {out} ({len(items)} questions). Open it in any Markdown viewer, or print it, as the no-laptop fallback.")
    return 0


def cmd_prewarm(args, cfg: Config) -> int:
    from .answer import Answerer
    from .brief import load_brief

    a = Answerer(cfg, load_brief(cfg.data_dir))
    if not a.available:
        print("ANTHROPIC_API_KEY not set")
        return 1
    t0 = time.monotonic()
    print(a.prewarm(), f"in {time.monotonic() - t0:.2f}s")
    return 0


def cmd_audio_test(args, cfg: Config) -> int:
    import queue

    import numpy as np

    from .audio import open_source
    from .stt import Transcriber
    from .vad import SileroVAD, UtteranceSegmenter

    vad_path = cfg.models_dir / "silero_vad.onnx"
    if not vad_path.exists():
        print("models/silero_vad.onnx missing")
        return 1
    seg = UtteranceSegmenter(
        SileroVAD(vad_path),
        threshold=float(cfg.get("vad.threshold", 0.5)),
        min_speech_ms=int(cfg.get("vad.min_speech_ms", 250)),
        min_silence_ms=int(cfg.get("vad.min_silence_ms", 700)),
        pre_roll_ms=int(cfg.get("vad.pre_roll_ms", 300)),
        max_utterance_s=float(cfg.get("vad.max_utterance_s", 45)),
        partial_every_s=1e9,
    )
    stt = None
    if not args.no_stt:
        print("loading speech model …")
        t0 = time.monotonic()
        stt = Transcriber(cfg.get("stt.model"), cfg.models_dir, cfg.get("stt.language", "en"), cfg.get("stt.vocabulary", []) or [])
        stt.warmup()
        print(f"model ready in {time.monotonic() - t0:.1f}s ({stt.model_path})")
    source = args.source or ("system" if args.say else None)
    src = open_source(cfg, source, args.app)
    q: "queue.Queue[np.ndarray]" = queue.Queue()
    print(f"capturing from {src.name} for {args.seconds}s … (approve the system-audio permission prompt if it appears)")
    src.start(q.put)
    proc = None
    if args.say:
        time.sleep(0.8)
        proc = subprocess.Popen(["say", "-r", "175", args.say])
    t_end = time.monotonic() + args.seconds
    total = 0
    peak_level = 0.0
    level_acc: list[float] = []
    last_level = time.monotonic()
    try:
        while time.monotonic() < t_end:
            try:
                chunk = q.get(timeout=0.25)
            except queue.Empty:
                if time.monotonic() - last_level > 2.0:
                    print("  (no audio arriving)")
                    last_level = time.monotonic()
                continue
            total += chunk.size
            level_acc.append(float(np.sqrt(np.mean(np.square(chunk)))))
            peak_level = max(peak_level, level_acc[-1])
            if time.monotonic() - last_level > 1.0:
                print(f"  level {max(level_acc):.4f}  vad {seg.last_prob:.2f}  {'speech' if seg.in_speech else ''}")
                level_acc.clear()
                last_level = time.monotonic()
            for ev in seg.feed(chunk):
                if ev.kind == "end":
                    dur = ev.audio.size / 16000
                    if stt:
                        t1 = time.monotonic()
                        text = stt.transcribe(ev.audio)
                        print(f"  utterance {dur:.1f}s → stt {time.monotonic() - t1:.2f}s: {text!r}")
                    else:
                        print(f"  utterance {dur:.1f}s")
    finally:
        src.stop()
        if proc:
            proc.terminate()
    print(f"received {total / 16000:.1f}s of audio")
    if total and peak_level < 1e-4:
        if args.say:
            print(
                "\n!! every buffer was digital silence although the Mac was speaking. That is what macOS returns when the\n"
                "   terminal app lacks the System Audio Recording permission: System Settings > Privacy & Security >\n"
                "   Screen & System Audio Recording, enable the terminal app you launch from, then quit and reopen it."
            )
            return 2
        print("\n(no sound was produced by the tapped app(s) during the test; add --say to check the permission itself)")
    return 0


def cmd_devices(args, cfg: Config) -> int:
    from .audio import list_apps

    _hr("apps producing audio (tap targets)")
    print(list_apps())
    try:
        import sounddevice as sd

        _hr("input devices (for source=mic)")
        print(sd.query_devices())
    except Exception as exc:
        print(f"sounddevice unavailable: {exc}")
    return 0


def cmd_doctor(args, cfg: Config) -> int:
    ok = True

    def check(label: str, good: bool, hint: str = "") -> None:
        nonlocal ok
        ok &= good
        print(f"  [{'ok' if good else '!!'}] {label}" + (f" — {hint}" if (hint and not good) else ""))

    _hr("doctor")
    check("python " + sys.version.split()[0], sys.version_info >= (3, 12))
    for mod in ("anthropic", "mlx_whisper", "catap", "onnxruntime", "fastembed", "soxr", "objc", "pynput", "pymupdf", "docx"):
        try:
            __import__(mod)
            check(f"package {mod}", True)
        except Exception as exc:
            check(f"package {mod}", False, f"uv sync ({exc})")
    check("models/silero_vad.onnx", (cfg.models_dir / "silero_vad.onnx").exists(), "see README downloads")
    whisper_local = cfg.models_dir / Path(cfg.get("stt.model")).name / "config.json"
    check(f"speech model local copy ({whisper_local.parent.name})", whisper_local.exists(), "will download from Hugging Face on first run")
    check("ANTHROPIC_API_KEY", bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")), "export it in ~/.zshrc or put it in .env")
    check("corpus index (data/index.db)", (cfg.data_dir / "index.db").exists(), "bin/ultradefense ingest")
    check("defense brief (data/brief.md)", (cfg.data_dir / "brief.md").exists(), "bin/ultradefense brief")
    check("question bank (data/bank.yaml)", (cfg.data_dir / "bank.yaml").exists(), "bin/ultradefense bank, then edit")
    own = list((cfg.corpus_dir / "own").glob("*"))
    check(f"corpus/own has files ({len(own)})", bool(own), "copy the praxis there")
    print("\nall good" if ok else "\nfix the !! items above")
    return 0 if ok else 1


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="ultradefense", description="Defense copilot")
    p.add_argument("--config", type=Path, default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("run", help="start the floating panel and listen")
    s.add_argument("--source", choices=["process", "system", "mic"])
    s.add_argument("--app", help="process name to tap (default from config)")
    s.add_argument("--mode", choices=["auto", "hotkey"])
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("ingest", help="(re)build the corpus index from corpus/ and any extra paths")
    s.add_argument("paths", nargs="*")
    s.add_argument("--kind", choices=["own", "adjacent", "notes"], default="adjacent")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("brief", help="write data/brief.md from corpus/own with the offline model")
    s.add_argument("--model")
    s.add_argument("--complete", action="store_true", help="append the missing tail of a truncated brief")
    s.set_defaults(fn=cmd_brief)

    s = sub.add_parser("bank", help="draft the question bank with the offline model, or import your own Q&A notes")
    s.add_argument("--n", type=int, default=60)
    s.add_argument("--model")
    s.add_argument("--import", dest="import_paths", nargs="*", help="markdown Q&A files to merge into data/bank.yaml")
    s.add_argument("--from-notes", action="store_true", help="merge every corpus/notes/*.md Q&A file into data/bank.yaml")
    s.set_defaults(fn=cmd_bank)

    s = sub.add_parser("ask", help="run the three answer tiers on a typed question; --then adds follow-ups asked after the answer")
    s.add_argument("question", nargs="+")
    s.add_argument("--then", action="append", metavar="FOLLOW_UP", help="a follow-up asked after the previous answer; repeatable")
    s.add_argument("--no-llm", action="store_true")
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("prewarm", help="warm the prompt cache (do this right before the defense)")
    s.set_defaults(fn=cmd_prewarm)

    s = sub.add_parser("preflight", help="exercise the whole chain: models, permission, tap, retrieval, Claude; prints PASS/FAIL")
    s.set_defaults(fn=cmd_preflight)

    s = sub.add_parser("export", help="write data/bank.md, a printable version of the question bank")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("audio-test", help="capture, segment and transcribe for N seconds")
    s.add_argument("--seconds", type=int, default=15)
    s.add_argument("--source", choices=["process", "system", "mic"])
    s.add_argument("--app")
    s.add_argument("--say", help="speak this text through the Mac so the tap has something to hear")
    s.add_argument("--no-stt", action="store_true")
    s.set_defaults(fn=cmd_audio_test)

    s = sub.add_parser("devices", help="list tappable apps and input devices")
    s.set_defaults(fn=cmd_devices)

    s = sub.add_parser("doctor", help="check packages, models, key, index, brief and bank")
    s.set_defaults(fn=cmd_doctor)

    args = p.parse_args(argv)
    cfg = Config.load(args.config)
    sys.exit(args.fn(args, cfg) or 0)
