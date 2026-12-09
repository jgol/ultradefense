from __future__ import annotations

import queue
import threading
import time
from typing import Optional

import re

import numpy as np

from .answer import Answerer
from .audio import open_source, TapSource
from .bank import QuestionBank
from .brief import load_brief
from .embed import Embedder
from .log import EventLog
from .retrieve import Retriever
from .stt import Transcriber
from .transcript import Transcript
from .trigger import followup_marker, is_question, remark_signals
from .vad import SileroVAD, UtteranceSegmenter


_REF_RE = re.compile(r"\s*\[[^\]]{1,90}\]")


def strip_refs(text: str) -> str:
    """Remove bracketed references like [Ch 3 §3.4] from prepared answers before showing them."""
    return "\n".join(_REF_RE.sub("", line).rstrip() for line in (text or "").splitlines()).strip()


def to_cues(text: str) -> list[str]:
    """Split bullet text into clean cue lines without the leading dash."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if line[:2] in ("- ", "* ", "• "):
            line = line[2:].strip()
        out.append(line)
    return out


# one-word utterances that end in "?" but are not follow-up questions: audio checks and requests to repeat
NOT_REPLIES = {"hello", "hi", "hey", "what", "sorry", "pardon", "huh", "yes", "yeah", "yep", "no", "okay", "ok", "right", "ready",
               "mmhmm", "mhm", "uhhuh", "excuseme", "sure", "alright", "fine", "good", "nice", "wow", "oh", "ah", "well", "so", "and"}

DEFAULT_FALLBACK_CUES = [
    "Restate the question in your own words and confirm the scope.",
    "Locate it: which chapter, table or experiment addresses this.",
    "Give the result first, then the evidence and the numbers behind it.",
]


class Copilot:
    """Wires capture → VAD → transcription → trigger → three answer tiers → panel."""

    def __init__(self, cfg, panel, log: EventLog, source: Optional[str] = None, app: Optional[str] = None, mode: Optional[str] = None):
        self._last_activity = time.monotonic()
        self._answering = False
        self._last_nonzero = time.monotonic()
        self._tap_restarts = 0
        self._last_restart = 0.0
        self.cfg = cfg
        self.panel = panel
        self.log = log
        self.source_override = source
        self.app_override = app
        self.mode = (mode or cfg.get("trigger.mode", "auto")).lower()
        self.transcript = Transcript()
        self.paused = False
        self._stop = threading.Event()
        self._audio_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=4000)
        self._stt_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._answer_gen = 0
        self._thread: list[dict] = []  # the exchange in progress: answered blocks of the current topic, oldest first
        self._thread_lock = threading.Lock()
        self.min_silence_s = float(cfg.get("vad.min_silence_ms", 700)) / 1000.0
        self.source = None
        self.seg = None
        self.stt = None
        self.embedder = None
        self.retriever = None
        self.bank = None
        self.answerer = None
        self.ready = False
        self.on_quit = None
        self._status_base = ""

    # ---- lifecycle ----------------------------------------------------------------
    def status(self, text: str) -> None:
        if self.panel:
            self.panel.update(status=text)
        else:
            print(f"[status] {text}")

    def start(self) -> None:
        threading.Thread(target=self._boot, name="boot", daemon=True).start()

    def _boot(self) -> None:
        try:
            self.load()
            self._start_audio()
        except Exception as exc:
            self.status(f"startup failed: {exc}")
            self.log.event("error", where="boot", error=str(exc))

    def load(self) -> None:
        cfg = self.cfg
        vad_path = cfg.models_dir / "silero_vad.onnx"
        if not vad_path.exists():
            raise FileNotFoundError("models/silero_vad.onnx missing (see README: downloads)")
        self.seg = UtteranceSegmenter(
            SileroVAD(vad_path),
            threshold=float(cfg.get("vad.threshold", 0.5)),
            min_speech_ms=int(cfg.get("vad.min_speech_ms", 250)),
            min_silence_ms=int(cfg.get("vad.min_silence_ms", 700)),
            pre_roll_ms=int(cfg.get("vad.pre_roll_ms", 300)),
            max_utterance_s=float(cfg.get("vad.max_utterance_s", 45)),
            partial_every_s=float(cfg.get("stt.partial_every_s", 4.0)),
        )
        self.status("loading speech model …")
        self.stt = Transcriber(cfg.get("stt.model"), cfg.models_dir, cfg.get("stt.language", "en"), cfg.get("stt.vocabulary", []) or [],
                               max_tokens_per_s=float(cfg.get("stt.max_tokens_per_s", 10)), without_timestamps=bool(cfg.get("stt.without_timestamps", True)))
        t0 = time.monotonic()
        self.stt.warmup()
        self.log.event("stt_ready", seconds=time.monotonic() - t0, model=self.stt.model_path)

        self.status("loading corpus …")
        self.embedder = Embedder(cfg.get("retrieval.embedding_model"), cfg.models_dir / "fastembed")
        try:
            self.retriever = Retriever(cfg.data_dir, self.embedder)
            n_chunks = int(self.retriever.emb.shape[0])
        except FileNotFoundError:
            self.retriever = None
            n_chunks = 0
        self.bank = QuestionBank(cfg.data_dir, self.embedder)

        self.answerer = Answerer(cfg, load_brief(cfg.data_dir))
        self._n_chunks = n_chunks
        self._refresh_status_base()
        if self.answerer.available:
            threading.Thread(target=self._prewarm, name="prewarm", daemon=True).start()
        self.ready = True

    def _refresh_status_base(self) -> None:
        """The status line names the live model; it changes when the session moves to the backup."""
        cfg = self.cfg
        claude = f"claude {self.answerer.label}" if self.answerer.available else "claude OFFLINE (no key)"
        hotkey = "⌘⇧Space" if "cmd" in cfg.get("trigger.hotkey", "") else cfg.get("trigger.hotkey", "")
        self._status_base = f"{claude} · {len(self.bank)} prepared · {self._n_chunks} chunks · {self.mode} · {hotkey}"
        source = getattr(self, "source", None)
        if source is not None:
            self.status(f"● {source.name} · {self._status_base}")

    def _prewarm(self) -> None:
        while True:
            try:
                info = self.answerer.prewarm()
                self.log.event("prewarm", **info)
                if info.get("fallback"):
                    self._refresh_status_base()
            except Exception as exc:
                self.log.event("error", where="prewarm", error=str(exc))
                if self.panel:
                    self.panel.update(error=f"Claude prewarm failed: {exc}")
            time.sleep(50 * 60)  # the prompt cache lives one hour: keep the live model and the backup warm while waiting

    def _start_audio(self) -> None:
        self.source = open_source(self.cfg, self.source_override, self.app_override)
        self.status(f"starting {self.source.name} …")
        self.source.start(self._on_audio)
        threading.Thread(target=self._seg_loop, name="segmenter", daemon=True).start()
        if isinstance(self.source, TapSource):
            threading.Thread(target=self._tap_health, name="tap-health", daemon=True).start()
        self.status(f"● {self.source.name} · {self._status_base}")
        self.log.event("listening", source=self.source.name)

    def _conferencing_running(self) -> bool:
        """Core Audio's view: does a configured conferencing app currently have an active audio client?"""
        try:
            import catap
            ids = tuple(self.cfg.get("audio.bundle_ids", []) or [])
            for proc in catap.list_audio_processes():
                bid = str(getattr(proc, "bundle_id", "") or "")
                if bid and any(bid == i or bid.startswith(i + ".") for i in ids) and bool(getattr(proc, "is_running", False)):
                    return True
        except Exception as exc:
            self.log.event("error", where="tap_health", error=str(exc)[:200])
        return False

    def restart_audio(self, reason: str = "manual", notify: bool = True) -> None:
        """Rebuild the audio tap; also behind the ↻ button on the panel. notify=False keeps it off the status line."""
        src = self.source
        if not isinstance(src, TapSource):
            self.panel and self.panel.update(error="audio source is not a tap")
            return
        t0 = time.monotonic()
        try:
            src.restart()
            self._tap_restarts += 1
            self._last_nonzero = time.monotonic()
            self.log.event("tap_restart", reason=reason, n=self._tap_restarts, seconds=round(time.monotonic() - t0, 2))
            if self.panel and notify:
                self.panel.update(error=f"audio tap rebuilt ({reason})")
                def _clear() -> None:
                    time.sleep(8)
                    if self.panel and str(self.panel.state.get("error", "")).startswith("audio tap rebuilt"):
                        self.panel.update(error="")
                threading.Thread(target=_clear, daemon=True).start()
        except Exception as exc:
            self.log.event("error", where="tap_restart", error=str(exc)[:200])
            self.panel and self.panel.update(error=f"audio tap restart failed: {str(exc)[:60]}")

    def _tap_health(self) -> None:
        """Rebuild the tap when the library reports a failure, or when it has delivered only zeros for
        audio.silence_restart_s while a conferencing app is playing audio (what happened on 2026-11-15)."""
        base = float(self.cfg.get("audio.silence_restart_s", 20) or 0)
        wait = base
        while not self._stop.wait(2.0):
            src = self.source
            if not isinstance(src, TapSource):
                return
            if self.paused:
                self._last_nonzero = time.monotonic()  # paused drops every chunk; do not read that as a dead tap
                continue
            if src.capture_failed():
                self.restart_audio("capture failed")
                continue
            if base <= 0:
                continue
            quiet = time.monotonic() - self._last_nonzero
            if quiet < 5.0:
                if self._last_nonzero > self._last_restart + 1.0:
                    wait = base  # real audio arrived since the last rebuild: start the backoff over
                continue
            if quiet >= wait and self._conferencing_running():
                # a muted committee also looks like zeros, so this fires during your own talk; keep it off the panel
                # and back off (20 s, 60 s, 180 s, 300 s): on 2026-11-16 a silent listener caused a rebuild every 20 s
                self.restart_audio(f"silent {int(quiet)} s while a meeting app plays", notify=False)
                self._last_restart = time.monotonic()
                wait = min(wait * 3, 300.0)

    def stop(self) -> None:
        self._stop.set()
        if self.source is not None:
            try:
                self.source.stop()
            except Exception:
                pass

    def request_quit(self) -> None:
        self.stop()
        if self.on_quit:
            self.on_quit()

    # ---- audio → utterances --------------------------------------------------------
    def _on_audio(self, chunk: np.ndarray) -> None:
        if self.paused or self._stop.is_set():
            return
        try:
            self._audio_q.put_nowait(chunk)
        except queue.Full:
            pass

    def _seg_loop(self) -> None:
        level_t = time.monotonic()
        self._last_activity = time.monotonic()
        dim_after = float(self.cfg.get("panel.dim_after_s", 90))
        while not self._stop.is_set():
            try:
                chunk = self._audio_q.get(timeout=0.25)
            except queue.Empty:
                if self.panel and dim_after and time.monotonic() - self._last_activity > dim_after and not self._answering:
                    self.panel.update(dimmed=True)
                continue
            if self.seg.in_speech:
                self._last_activity = time.monotonic()
                self.panel and self.panel.update(dimmed=False)
            elif self.panel and dim_after and time.monotonic() - self._last_activity > dim_after and not self._answering:
                self.panel.update(dimmed=True)
            if chunk.any():
                self._last_nonzero = time.monotonic()
            for ev in self.seg.feed(chunk):
                self._handle(ev)
            if time.monotonic() - level_t > 5.0:
                level_t = time.monotonic()
                self.log.event("level", rms=float(np.sqrt(np.mean(np.square(chunk)))), vad=self.seg.last_prob)

    def _handle(self, ev) -> None:
        if ev.kind == "start":
            self.panel and self.panel.update(hearing=True)
            return
        if ev.kind == "partial":
            if self._stt_lock.acquire(blocking=False):
                threading.Thread(target=self._partial, args=(ev,), daemon=True).start()
            return
        if ev.kind == "end":
            threading.Thread(target=self._final, args=(ev,), daemon=True).start()

    def _partial(self, ev) -> None:
        try:
            text = self.stt.transcribe(ev.audio)
            if text:
                self.transcript.set_partial(text)
                self.panel and self.panel.update(hearing=True)
        except Exception as exc:
            self.log.event("error", where="partial", error=str(exc))
        finally:
            self._stt_lock.release()

    def _final(self, ev) -> None:
        audio_s = ev.audio.size / 16000.0
        if audio_s < float(self.cfg.get("stt.min_clip_s", 1.5)) and not self._thread_tail():
            # "Mm-hmm", "Okay": under four words is never answered outside a follow-up, and every whisper pass costs
            # about a second of GPU even when idle (52 of 147 passes on 2026-11-16 went to such clips)
            self.log.event("short_clip", audio_s=round(audio_s, 2))
            self.transcript.set_partial("")
            self.panel and self.panel.update(hearing=False)
            return
        with self._stt_lock:
            t0 = time.monotonic()
            try:
                text = self.stt.transcribe(ev.audio)
            except Exception as exc:
                self.log.event("error", where="stt", error=str(exc))
                return
            stt_s = time.monotonic() - t0
        self._note_stt_speed(stt_s, audio_s)
        if not text:
            self.transcript.set_partial("")
            self.panel and self.panel.update(hearing=False)
            return
        self.transcript.add(text, ev.t_start, ev.t_end)
        still_talking = bool(self.seg is not None and self.seg.in_speech)
        self.panel and self.panel.update(hearing=still_talking)
        if still_talking and bool(self.cfg.get("trigger.defer_while_talking", True)):
            # the speaker went on while this piece was transcribed: the next piece carries the merged words, and an
            # answer started now would only be cancelled by it (7 of 70 answers on 2026-11-16, panel restarting)
            self.log.event("utterance", text=text, audio_s=round(audio_s, 2), stt_s=round(stt_s, 2), deferred=True)
            return
        merged = self.transcript.merged_tail(float(self.cfg.get("trigger.merge_gap_s", 2.5)))
        origin, info = self._decide(merged)
        self.log.event("utterance", text=text, merged=merged if merged != text else None, audio_s=round(audio_s, 2), stt_s=round(stt_s, 2), **info)
        if info.get("skipped"):
            self.log.event("skipped", reason=info["skipped"], relevance=info.get("relevance"), text=merged[:200])
        if origin:
            spoken_end = ev.detected_at - self.min_silence_s
            self.answer(merged, origin=origin, spoken_end=spoken_end, followup=bool(info.get("followup")))

    def _note_stt_speed(self, stt_s: float, audio_s: float) -> None:
        """Tell the panel when transcription falls behind: an overloaded Mac took 6-18 s per clip on 2026-11-16."""
        if not self.panel:
            return
        if stt_s >= float(self.cfg.get("stt.slow_s", 3.0)):
            self.panel.update(error=f"transcription slow: {stt_s:.0f} s for {audio_s:.0f} s of speech. Close other apps and video effects")
        elif str(self.panel.state.get("error", "")).startswith("transcription slow"):
            self.panel.update(error="")

    def _decide(self, merged: str) -> tuple[Optional[str], dict]:
        """Should this utterance be answered? Returns the origin ("auto" for a question, "remark" for a statement about
        the work) or None, plus what was measured. A question needs the question score; a remark needs trigger.remarks
        and a relevance above trigger.min_relevance. For trigger.followup_s after an answer, a short reply or wording
        that points back at it is a follow-up and is answered with that exchange (info["followup"]). The tap carries
        only the committee's audio, never the candidate's."""
        cfg = self.cfg
        min_words = int(cfg.get("trigger.min_words", 4))
        threshold = float(cfg.get("trigger.threshold", 0.35))
        asked, score, why = is_question(merged, min_words, threshold)
        info: dict = {"question": asked, "score": score, "why": why, "relevance": None}
        if self.mode != "auto":
            return None, info
        min_rel = float(cfg.get("trigger.min_relevance", 0.0) or 0.0)
        n_words = len(merged.split())
        challenge, procedure = remark_signals(merged)
        thread = self._thread_tail()
        if thread:
            info["thread"] = len(thread)
            if n_words < min_words:
                # a short reply to the answer just given: "Why?", "How so?", "Really?", "Too small."
                if procedure or re.sub(r"[^a-z]", "", merged.lower()) in NOT_REPLIES:
                    return None, info  # "Hello?", "What?", "Sorry?" ask for a repeat, not for more
                asked, score, why = is_question(merged, 1, threshold)
                info.update(question=asked, score=score, why=why)
                if asked or challenge:
                    info.update(followup=True, challenge=challenge)
                    return ("auto" if asked else "remark"), info
                return None, info
        remarks = bool(cfg.get("trigger.remarks", True)) and min_rel > 0 and n_words >= min_words
        if not asked and not remarks:
            return None, info
        if min_rel > 0 and self.retriever is not None:
            try:
                info["relevance"] = round(self.retriever.relevance(merged), 3)
            except Exception as exc:
                self.log.event("error", where="relevance", error=str(exc))
        rel = info["relevance"]
        if thread and not procedure and (asked or challenge):
            # pronouns and continuation words bind the words to the exchange in progress ("and why would that be?",
            # "that still seems too small"); so does a short question that would be off-topic on its own ("how did you pick five?")
            if followup_marker(merged):
                info.update(followup=True, marker=True, challenge=challenge)
                return ("auto" if asked else "remark"), info
            if asked and rel is not None and rel < min_rel and n_words <= int(cfg.get("trigger.followup_max_words", 8)):
                info["followup"] = True
                return "auto", info
        if rel is not None and rel < min_rel:
            info["skipped"] = "off-topic"  # small talk and procedure ("next slide please"): left to the Answer now button
            return None, info
        if asked:
            if procedure and rel is not None and rel < float(cfg.get("trigger.remark_relevance", 0.58)):
                info["skipped"] = "procedure"  # "Dr. Fong, do you want to go next?" is question-shaped but not for her
                return None, info
            return "auto", info
        if rel is None:  # a remark is answered only when its relevance could be measured
            return None, info
        # a statement about the work: answer it when it reads like a challenge, resembles a bank question, or is
        # strongly about the praxis; meeting procedure ("next slide", "ten minutes left") is never answered
        bank_sim = 0.0
        if getattr(self, "bank", None) and len(self.bank):
            try:
                bank_sim = round(float(self.bank.match(merged)[1]), 3)
            except Exception as exc:
                self.log.event("error", where="bank", error=str(exc))
        info.update(challenge=challenge, bank_sim=bank_sim)
        if procedure:
            info["skipped"] = "procedure"
            return None, info
        if challenge or rel >= float(cfg.get("trigger.remark_relevance", 0.58)) or bank_sim >= float(cfg.get("trigger.remark_bank_sim", 0.65)):
            info["remark"] = True
            return "remark", info
        info["skipped"] = "statement"
        return None, info

    # ---- follow-ups ------------------------------------------------------------------
    def _thread_tail(self) -> list[dict]:
        """The exchange a follow-up would continue: the answered blocks of the current topic, oldest first, while the
        last of them is younger than trigger.followup_s. Empty when follow-ups are off."""
        if not self.cfg.get("trigger.followups", True):
            return []
        with self._thread_lock:
            items = list(self._thread)
        if not items or time.monotonic() - items[-1]["t"] > float(self.cfg.get("trigger.followup_s", 300)):
            return []
        return items

    def _remember(self, question: str, cues: list[str], followup: bool) -> None:
        """Record an answered block: a follow-up extends the thread (last three kept), anything else starts a new one."""
        item = {"question": question, "cues": list(cues), "t": time.monotonic()}
        with self._thread_lock:
            self._thread = (self._thread + [item])[-3:] if followup else [item]

    def _looks_like_followup(self, text: str) -> bool:
        """Typed or forced text continues the exchange in progress when it is short or points back at it."""
        if not self._thread_tail():
            return False
        return len(text.split()) <= int(self.cfg.get("trigger.followup_max_words", 8)) or followup_marker(text)

    def _slide_pointer(self, question: str, prepared) -> Optional[dict]:
        """Which slide to flip to. A "Slide N" among the matched bank entry's refs wins; otherwise the deck page that
        best matches the question, when it matches at least slides.min_similarity."""
        for ref in (getattr(prepared, "refs", None) or []):
            m = re.search(r"\bslides?\s*#?\s*(\d{1,3})\b", str(ref), re.I)
            if m:
                return {"page": int(m.group(1)), "title": "", "sim": None, "from": "bank", "label": f"Slide {m.group(1)}"}
        if not self.retriever:
            return None
        try:
            found = self.retriever.slide_for(question)
        except Exception as exc:
            self.log.event("error", where="slides", error=str(exc))
            return None
        if not found:
            return None
        hit, sim = found
        if not hit.page or sim < float(self.cfg.get("slides.min_similarity", 0.5)):
            return None
        title = " ".join(hit.heading.split())[:48]
        return {"page": hit.page, "title": title, "sim": round(sim, 3), "from": "deck", "label": f"Slide {hit.page}" + (f" · {title}" if title else "")}

    # ---- answering -------------------------------------------------------------------
    def answer(self, question: str, origin: str = "manual", spoken_end: Optional[float] = None, followup: bool = False) -> None:
        with self._gen_lock:
            self._answer_gen += 1
            gen = self._answer_gen
        threading.Thread(target=self._answer_worker, args=(question, origin, spoken_end, gen, followup), daemon=True).start()

    def _current(self, gen: int) -> bool:
        with self._gen_lock:
            return gen == self._answer_gen

    def _answer_worker(self, question: str, origin: str, spoken_end: Optional[float], gen: int, followup: bool = False) -> None:
        t0 = time.monotonic()
        base = spoken_end if spoken_end is not None else t0
        marks: dict[str, float] = {}
        cfg = self.cfg
        max_cues = int(cfg.get("answer.max_cues", 5))
        context = self.transcript.window(float(cfg.get("trigger.context_seconds", 90)))
        thread = self._thread_tail() if followup else []
        # a follow-up is matched and searched together with the questions it continues: "Why?" alone matches nothing
        query = (" ".join(t["question"] for t in thread[-2:]) + " " + question).strip() if thread else question
        shown: list[str] = []
        if self.panel:
            # new question line at once; old cues stay dimmed until the first new cue lands
            self.panel.update(question=("↳ " + question) if thread else question, archive=True, stale=True, pending=True, error="", answering=True, dimmed=False, slide="")
        self._answering = True
        self._last_activity = time.monotonic()

        # tier 1: prepared answer, used as guidance (and as the block only if live cues fail)
        prepared = None
        prepared_text = None
        if self.bank and len(self.bank):
            entry, sim = self.bank.match(question)
            if thread:
                entry2, sim2 = self.bank.match(query)
                if sim2 > sim:
                    entry, sim = entry2, sim2
            thr = float(cfg.get("answer.bank_threshold", 0.80))
            if entry and sim >= thr - 0.08:
                prepared, prepared_text = entry, entry.answer
                marks["prepared"] = time.monotonic() - base
                if self.panel and self._current(gen) and cfg.get("panel.instant_prepared", False) and sim >= thr:
                    self.panel.update(cues=to_cues(strip_refs(entry.answer))[:max_cues], stale=False, pending=True)

        # tier 2: retrieval
        hits = []
        if self.retriever:
            try:
                hits = self.retriever.search(query, int(cfg.get("retrieval.top_k", 6)))
            except Exception as exc:
                self.log.event("error", where="retrieval", error=str(exc))
            marks["retrieval"] = time.monotonic() - base

        # which slide to flip to, shown above the cues as soon as it is known
        slide = self._slide_pointer(query, prepared)
        if slide:
            marks["slide"] = time.monotonic() - base
            if self.panel and self._current(gen):
                self.panel.update(slide=slide["label"])

        # tier 3: live cues, rendered one complete bullet at a time into fixed slots
        info: dict = {}
        text = ""
        if self.answerer and self.answerer.available:
            first: dict = {}
            buf = {"text": "", "lines": []}

            def push_complete_lines(final: bool = False) -> None:
                lines = to_cues(buf["text"] if final else buf["text"][: buf["text"].rfind("\n") + 1])
                if len(lines) > len(buf["lines"]) and self._current(gen) and self.panel:
                    if not first:
                        first["t"] = time.monotonic() - base
                    buf["lines"] = lines[:max_cues]
                    self.panel.update(cues=list(buf["lines"]), stale=False, pending=(len(buf["lines"]) < max_cues and not final))

            def on_delta(delta: str) -> None:
                buf["text"] += delta
                if "\n" in delta:
                    push_complete_lines()

            text, info = self.answerer.stream(question, context, hits, on_delta, prepared=prepared_text, cancelled=lambda: not self._current(gen), thread=thread)
            if info.get("fallback"):  # the live model refused or timed out: this answer and the rest of the session use the backup
                self._refresh_status_base()
                self.log.event("fallback", to=self.answerer.label, reason=info["fallback"])
            if not info.get("cancelled"):
                push_complete_lines(final=True)
                if not info.get("error"):
                    shown = to_cues(text)[:max_cues]
            if first:
                marks["first_cue"] = first["t"]
            marks["done"] = time.monotonic() - base
            if info.get("error") and self._current(gen) and self.panel:
                fallback = to_cues(strip_refs(prepared_text)) if prepared_text else list(cfg.get("answer.fallback_cues", DEFAULT_FALLBACK_CUES) or DEFAULT_FALLBACK_CUES)
                shown = fallback[:max_cues]
                self.panel.update(cues=shown, stale=False, pending=False, error=f"live cues unavailable: {info['error']}")
        elif self.panel and self._current(gen):
            fallback = to_cues(strip_refs(prepared_text)) if prepared_text else list(cfg.get("answer.fallback_cues", DEFAULT_FALLBACK_CUES) or DEFAULT_FALLBACK_CUES)
            shown = fallback[:max_cues]
            self.panel.update(cues=shown, stale=False, pending=False, error="live cues off: no API key")

        if shown and self._current(gen):
            self._remember(question, shown, bool(thread))  # the next short or pointing-back utterance continues this exchange
        if self._current(gen) and self.panel:
            self._answering = False
            self._last_activity = time.monotonic()  # a fresh answer stays bright for dim_after_s
            self.panel.update(answering=False, pending=False)
        self.log.event(
            "answer", origin=origin, question=question, prepared=(prepared.id if prepared else None),
            hits=[h.label for h in hits], cues=text, marks=marks, slide=slide, followup=bool(thread),
            thread=[t["question"] for t in thread] or None, **{k: v for k, v in info.items()},
        )

    # ---- UI callbacks ----------------------------------------------------------------
    def force_answer(self) -> None:
        text = self.transcript.merged_tail(4.0) or self.transcript.window(60)
        if not text:
            self.panel and self.panel.update(error="nothing heard yet")
            return
        self.answer(text, origin="hotkey", followup=self._looks_like_followup(text))

    def submit_question(self, text: str) -> None:
        self.answer(text, origin="typed", followup=self._looks_like_followup(text))

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.panel and self.panel.update(paused=self.paused)
        self.log.event("pause", paused=self.paused)

    def clear(self) -> None:
        with self._gen_lock:
            self._answer_gen += 1
        self.transcript.clear()
        with self._thread_lock:
            self._thread = []
        self._answering = False
        self._last_activity = time.monotonic()
        self.panel and self.panel.update(question="", cues=[], history=[], stale=False, pending=False, error="", answering=False)

    @staticmethod
    def accessibility_trusted() -> bool:
        """True when this process may monitor global key events (System Settings > Privacy & Security > Accessibility)."""
        try:
            import ctypes

            lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
            lib.AXIsProcessTrusted.restype = ctypes.c_bool
            return bool(lib.AXIsProcessTrusted())
        except Exception:
            return True  # unknown: let pynput try

    def start_hotkey(self) -> Optional[str]:
        combo = self.cfg.get("trigger.hotkey", "<cmd>+<shift>+<space>")
        if not self.accessibility_trusted():
            return "Accessibility permission not granted to this terminal app; use the Answer now button, or add the app under Privacy & Security > Accessibility"
        try:
            from pynput import keyboard

            listener = keyboard.GlobalHotKeys({combo: self.force_answer})
            listener.daemon = True
            listener.start()
            return None
        except Exception as exc:
            return str(exc)
