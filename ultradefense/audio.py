from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np

TARGET_SR = 16000
FrameCallback = Callable[[np.ndarray], None]


def _attr(obj, names, default=None):
    for name in names:
        value = getattr(obj, name, None)
        if value is not None and not callable(value):
            return value
    return default


def _buffer_bytes(buffer) -> bytes:
    for name in ("data", "bytes", "payload", "pcm", "raw", "samples"):
        value = getattr(buffer, name, None)
        if value is None:
            continue
        if callable(value):
            value = value()
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value)
        if isinstance(value, np.ndarray):
            return value.tobytes()
    try:
        return bytes(buffer)
    except Exception as exc:  # pragma: no cover - depends on catap internals
        raise RuntimeError(f"Cannot read PCM bytes from {type(buffer).__name__}: {dir(buffer)}") from exc


def decode_pcm(data: bytes, fmt, frame_count: int) -> np.ndarray:
    """Decode interleaved PCM into float32 [frames, channels]."""
    bits = int(_attr(fmt, ("bits_per_channel", "bits_per_sample", "bit_depth"), 32) or 32)
    is_float = _attr(fmt, ("is_float", "is_floating_point", "float"), None)
    flags = _attr(fmt, ("format_flags", "flags"), None)
    if is_float is None and flags is not None:
        is_float = bool(int(flags) & 1)  # kAudioFormatFlagIsFloat
    if is_float is None:
        is_float = bits == 32
    if is_float and bits == 32:
        arr = np.frombuffer(data, dtype=np.float32)
    elif is_float and bits == 64:
        arr = np.frombuffer(data, dtype=np.float64).astype(np.float32)
    elif bits == 16:
        arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    elif bits == 32:
        arr = np.frombuffer(data, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif bits == 24:
        raw = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        val = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
        val = np.where(val & 0x800000, val - 0x1000000, val)
        arr = val.astype(np.float32) / 8388608.0
    else:
        raise RuntimeError(f"Unsupported PCM format: bits={bits} float={is_float}")
    channels = _attr(fmt, ("channels_per_frame", "channel_count", "channels", "num_channels"), None)
    channels = int(channels) if channels else max(1, arr.size // max(1, frame_count))
    usable = (arr.size // channels) * channels
    return arr[:usable].reshape(-1, channels)


class AudioSource:
    name = "none"

    def start(self, callback: FrameCallback) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError


class TapSource(AudioSource):
    """System or per-app output capture through Core Audio process taps (macOS 14.2+)."""

    def __init__(self, process_name: Optional[str] = None, exclude: tuple[str, ...] = (), bundle_ids: tuple[str, ...] = ()):
        self.process_name = process_name
        self.bundle_ids = tuple(bundle_ids)
        self.exclude = tuple(exclude)
        if process_name:
            self.name = f"tap:{process_name}"
        elif self.bundle_ids:
            short = ",".join(b.split(".")[-1] for b in self.bundle_ids)
            self.name = f"tap:{short}"
        else:
            self.name = "tap:system"
        self._session = None
        self._resampler = None
        self._in_rate = None
        self._lock = threading.Lock()
        self._callback: Optional[FrameCallback] = None

    def capture_failed(self) -> bool:
        """True when the library itself reports the capture as failed (device gone, IOProc stopped)."""
        try:
            return bool(self._session is not None and self._session.capture_failed)
        except Exception:
            return False

    def restart(self) -> None:
        """Stop and rebuild the tap with the same callback."""
        cb = self._callback
        self.stop()
        with self._lock:
            self._resampler = None
            self._in_rate = None
        if cb is not None:
            self.start(cb)

    def start(self, callback: FrameCallback) -> None:
        import catap
        import soxr
        self._callback = callback

        def on_buffer(buffer) -> None:
            fmt = getattr(buffer, "format", None)
            frames = int(getattr(buffer, "frame_count", 0) or 0)
            pcm = decode_pcm(_buffer_bytes(buffer), fmt, frames)
            mono = pcm.mean(axis=1) if pcm.shape[1] > 1 else pcm[:, 0]
            rate = int(_attr(fmt, ("sample_rate", "rate"), 0) or 48000)
            if rate != TARGET_SR:
                with self._lock:
                    if self._resampler is None or self._in_rate != rate:
                        self._resampler = soxr.ResampleStream(rate, TARGET_SR, 1, dtype="float32")
                        self._in_rate = rate
                    mono = self._resampler.resample_chunk(np.ascontiguousarray(mono, dtype=np.float32))
            if mono.size:
                callback(np.ascontiguousarray(mono, dtype=np.float32))

        if self.process_name:
            self._session = catap.record_process(self.process_name, on_buffer=on_buffer, mono=True)
        elif self.bundle_ids:
            # bundle ids survive app restarts (restore=True) and may name apps that are not running yet
            self._session = catap.record_bundle_ids(list(self.bundle_ids), on_buffer=on_buffer, mono=True, restore=True)
        else:
            self._session = catap.record_system_audio(on_buffer=on_buffer, exclude=list(self.exclude), mono=True)
        self._session.start()

    def stop(self) -> None:
        if self._session is not None:
            try:
                self._session.stop()
            finally:
                self._session = None


class MicSource(AudioSource):
    name = "mic"

    def __init__(self):
        self._stream = None

    def start(self, callback: FrameCallback) -> None:
        import sounddevice as sd

        def cb(indata, frames, time_info, status) -> None:
            callback(np.ascontiguousarray(indata[:, 0], dtype=np.float32))

        self._stream = sd.InputStream(samplerate=TARGET_SR, channels=1, dtype="float32", blocksize=512, callback=cb)
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


def open_source(cfg, source: Optional[str] = None, process_name: Optional[str] = None) -> AudioSource:
    source = (source or cfg.get("audio.source", "system")).lower()
    if source == "mic":
        return MicSource()
    if source == "system":
        return TapSource(None, tuple(cfg.get("audio.exclude", []) or []))
    if process_name or cfg.get("audio.process_name"):
        return TapSource(process_name or cfg.get("audio.process_name"))
    return TapSource(None, bundle_ids=tuple(cfg.get("audio.bundle_ids", []) or []))


def list_apps() -> str:
    exe = Path(sys.executable).parent / "catap"
    cmd = [str(exe), "list-apps"] if exe.exists() else [sys.executable, "-m", "catap", "list-apps"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return (out.stdout or "") + (out.stderr or "")
    except Exception as exc:
        return f"could not list apps: {exc}"
