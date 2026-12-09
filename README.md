# Ultradefense

A defense copilot that runs on this Mac. It taps the audio of the conferencing app, transcribes on device, notices when a committee member asks a question, and shows speaking cues grounded in your own praxis and the materials around it. Nothing about the praxis leaves the machine except the question and the retrieved passages sent to Claude for the live cues.

What you see is one block of three to seven speaking cues, written to be said aloud, with the previous answers kept below in smaller type. Behind it, three tiers run fastest first:

1. **Prepared answer.** A matched question from `data/bank.yaml` is handed to Claude as guidance, so the live cues keep your wording. `panel.instant_prepared: true` shows the match itself at once and swaps it for the live cues.
2. **Sources.** The most relevant passages of your corpus feed the live cues; they are logged, not shown.
3. **Live cues.** Streamed from Claude with the defense brief held in a cached system prompt; they replace the prepared block as they arrive.

Panel options live under `panel:` in `config.yaml` (corner, size, font size, opacity, how many previous answers stay visible, the question line, dimming).

## Setup

```sh
cd Ultradefense                       # the folder you cloned
uv sync                              # installs into .venv
bin/ultradefense doctor              # tells you what is missing
```

Models are kept under `models/`. The Silero VAD and Whisper turbo weights are downloaded by the setup step; the embedding model downloads on first use.

API key: add `export ANTHROPIC_API_KEY=sk-ant-...` to `~/.zshrc`, or put `ANTHROPIC_API_KEY=sk-ant-...` in a `.env` file in this folder (gitignored).

## Put the materials in place

```
corpus/own/        the praxis, slides, proposal, your own notes you want treated as your position
corpus/adjacent/   peer praxes, rubric, key papers
corpus/notes/      prep notes, committee feedback, drafts of answers
```

PDF, DOCX, Markdown and plain text are supported. Then:

```sh
bin/ultradefense ingest              # chunks + hybrid index → data/
bin/ultradefense brief               # data/brief.md, 6-9k words, with Claude Opus; edit it
bin/ultradefense bank --n 60         # data/bank.yaml draft; edit answers into your words
bin/ultradefense ask "how did you control for leakage in the test window"
```

`ask` prints all three tiers with timings, so you can tune without audio.

## Run

```sh
bin/ultradefense run                 # or bin/ultradefense-keepalive, which restarts it within 2 s after a crash
```

`Ultradefense.command` (double-click) uses the keep-alive launcher; it opens in Terminal.app, which needs its own System Audio Recording permission.

- The tap needs the **System Audio Recording** permission for the app you launch from (Ghostty when run from Claude Code, Terminal when you double-click `Ultradefense.command`). macOS words the prompt as "screen and audio"; System Audio Recording Only is enough. Approve it, then quit and reopen that terminal app, or the tap keeps returning silence. `bin/ultradefense audio-test --say "hello"` tells you when that is the case.
- The global hotkey ⌘⇧Space needs the **Accessibility** permission for the same app; without it the "Answer now" button does the same thing.
- The panel is a borderless dark glass window that floats above everything, including full-screen apps, and never takes focus unless you open Rehearse. Drag it from anywhere, and drag the handle in the bottom-right corner to resize it; it remembers position and size. The status dot is green while listening, white while someone speaks, blue while cues are being written, amber when the network is down. Close it with the × in the corner or Ctrl-C in the terminal.
- Type a question in the bottom field to rehearse without audio; ⌘V pastes into it, Return sends it, Esc clears the panel.
- Copy (or a right-click on the answers) puts everything shown on the clipboard as `## Q: …` lines with `- ` cues. Paste a block into a file under `corpus/notes/` and run `bin/ultradefense bank --from-notes` to keep the answers you liked as prepared answers.
- ↻ in the top corner rebuilds the audio tap and says so on the status line. The app also rebuilds it on its own when the capture library reports a failure, or after `audio.silence_restart_s` seconds of digital silence while Zoom, Teams or Webex is playing audio. A muted committee looks the same as a dead tap, so the silence-triggered rebuilds are only logged (`tap_restart`), never shown.

## Day-of checklist

0. `bin/ultradefense preflight` – exercises models, permission, the tap, retrieval and Claude; every line must say PASS. `bin/ultradefense export` writes `data/bank.md`, a printable copy of your prepared answers to keep open as the no-laptop fallback.
1. `bin/ultradefense doctor` – all ok.
2. Keep the Mac light: plug in power, quit browsers, mail and chat apps, turn off the meeting app's video effects (virtual background, touch-up, studio effects) and HD video. Transcription runs on the GPU and takes about a second per clip on an idle M2; in the 2026-11-16 rehearsal, with Zoom effects, screen sharing and PowerPoint running, it took 6-18 s per clip and answers arrived a minute late. The panel now shows "transcription slow" when this happens: that is the moment to close things, not to wait.
3. Start the conferencing app and join the meeting. The default source is the Mac's audio output as a whole (`audio.source: system`), which in tests kept working across output-device changes and app restarts; per-app tapping (`--source process`) stopped delivering audio mid-meeting on 2026-11-15 and is no longer the default.
4. `bin/ultradefense prewarm` – puts the brief in Claude's cache (1 hour TTL; the app also does this at startup).
5. `bin/ultradefense run`. Say a test sentence through the call or type one in the field.
6. If the network drops, tiers 1 and 2 keep working; tier 3 reports the error in amber.

## Tuning

- Latency: `vad.min_silence_ms` (lower ends utterances sooner), `stt.model` (`mlx-community/whisper-small.en-mlx` is ~4x faster, less accurate), `answer.live_model`. Keep `stt.partial_every_s` at 0: interim transcriptions are never displayed and only delay the final one.
- Load (from the 2026-11-16 rehearsal log): every whisper pass costs about a second of GPU whatever the clip length, so clips under `stt.min_clip_s` (1.5 s: "Mm-hmm", "Okay") are not transcribed unless a follow-up could continue an exchange; the decoder is capped at `stt.max_tokens_per_s` tokens per second of audio so a repetition loop ("So close. So close. …", 18 s that evening) cannot run away, and repeated phrases are collapsed; a transcribed piece is not answered while the speaker is still talking (`trigger.defer_while_talking`), so one question in three pieces yields one answer instead of three cancelled ones; `stt.slow_s` sets when the panel warns. The log records `short_clip` events and `deferred` utterances.
- Model: `answer.live_model: claude-sonnet-5-5` gives firmer, denser cues than Haiku (it leads with the strongest fact and drops the bank's concession lines) for 0.3-0.5 s more on the first cue. `claude-opus-5-5` with `answer.speed: fast` uses Opus fast mode, a research preview at twice the Opus price: 1.2 s to the first cue and 1.8 s to the full answer, against 2.2 and 3.9 s at standard speed. `answer.fallback_model` names the backup (Sonnet 5.5 by default here): if the live model refuses, is rate limited or times out before its first token, that answer and the rest of the session run on the backup, the status line shows it with `(backup)`, and the log records a `fallback` event. Both prompt caches are warmed at startup and every 50 minutes. Measured 2026-11-16 on four real committee questions.
- Trigger: `trigger.mode: hotkey` if auto-detection fires too often; `trigger.min_words`. `trigger.remarks` (on) also answers committee statements about the work when they read like a challenge ("five seeds is too small", "I would have expected walk-forward"), resemble a bank question (`remark_bank_sim`) or are strongly about the praxis (`remark_relevance`); meeting procedure ("next slide", "ten minutes left", "thank you") is skipped. The log marks answered statements `remark` and skipped ones `skipped` with the reason. Set `remarks: false` to answer question-shaped utterances only.
- Slides: export the deck to PDF with one slide per page, including hidden slides so the numbers match presenter view, save it under `corpus/slides/` and run `bin/ultradefense ingest`. When a question matches a slide well, the panel shows `▶ Slide N · title` above the cues and the answer log records `slide`. A `refs: Slide 12` line in a notes Q&A pins that slide to the answer. `slides.min_similarity` sets how close the match must be.
- Follow-ups: `trigger.followups` (on). For `trigger.followup_s` seconds (300) after an answer, a short reply ("Why?", "How so?", "Too small."), a question that points back ("and why would that be?", "what about the linear one?", "can you elaborate on that?") or a short question that would be off-topic on its own ("how did you pick five?") is answered as a follow-up to that exchange: the panel marks it `↳`, the bank and the corpus are searched together with the preceding questions, and the model sees those questions and the cues it showed, so it resolves "that" and goes one level deeper instead of repeating. The candidate's own spoken answer is never heard (the tap carries the committee only); the cues shown stand in for it. A question that stands on its own starts a new thread. `bin/ultradefense ask "Q" --then "Why?"` rehearses a follow-up. The log marks answers `followup` with the `thread` they continue.
- Architecture questions: `corpus/notes/architecture-from-code.md` holds the encoder facts read from the released code (tensor shapes per tokenizer stage, where the activations are, which matrix effective rank and participation ratio use, what the variate embedding does). It is both retrieved as passages and imported into the bank by `bank --from-notes`; edit it if your training configuration differs. Files in `corpus/notes/` whose name starts with `README` are not imported.
- Vocabulary: add names, metrics and acronyms under `stt.vocabulary` to bias transcription.
- Logs: `data/logs/*.jsonl` has every utterance, retrieval, answer and latency mark for review.
- `trigger.min_relevance` (0.47): question-shaped small talk from the meeting ("you know?") is ignored unless it resembles the praxis; lower it if a real question is skipped (the log shows `skipped` with its relevance), set 0 to answer everything. The Answer now button and the hotkey always answer.

## Audio test

```sh
bin/ultradefense audio-test --seconds 12 --say "How did you choose the five percent threshold for RankMe?"
```

Plays the sentence through the Mac, taps system output, segments it, transcribes it, and prints the timings.

## Privacy

`corpus/`, `data/`, `models/`, audio files and `.env` are gitignored. This repository is private and should stay local.
