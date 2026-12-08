"""Decode a Telegram voice note or audio file and transcribe it on this machine."""

from __future__ import annotations

import threading
from typing import Any

_WHISPER: Any = None
_WHISPER_LOCK = threading.Lock()
_MODEL_NAME = "base"


def configure_voice(model_name: str) -> None:
    """Remember which faster-whisper model to load on the first transcript."""
    global _MODEL_NAME
    _MODEL_NAME = model_name.strip() or "base"


def _whisper_model() -> Any:
    global _WHISPER
    with _WHISPER_LOCK:
        if _WHISPER is None:
            from faster_whisper import WhisperModel

            _WHISPER = WhisperModel(
                _MODEL_NAME,
                device="cpu",
                compute_type="int8",
            )
        return _WHISPER


def decode_voice(data: bytes) -> Any:
    """Decode a Telegram voice note to 16 kHz mono float32.

    faster-whisper's own decoder passes an argument this PyAV build rejects.
    """
    import io
    import itertools

    import av
    import numpy as np

    resampler = av.audio.resampler.AudioResampler(
        format="s16", layout="mono", rate=16000
    )
    raw = io.BytesIO()
    dtype = None
    with av.open(io.BytesIO(data), mode="r") as container:
        decoded = container.decode(audio=0)

        def valid_frames() -> Any:
            iterator = iter(decoded)
            while True:
                try:
                    yield next(iterator)
                except StopIteration:
                    break
                except av.error.InvalidDataError:
                    continue

        fifo = av.audio.fifo.AudioFifo()
        grouped: list[Any] = []
        for frame in valid_frames():
            frame.pts = None
            fifo.write(frame)
            if fifo.samples >= 500_000:
                grouped.append(fifo.read())
        if fifo.samples > 0:
            grouped.append(fifo.read())
        for frame in itertools.chain(grouped, [None]):
            for resampled in resampler.resample(frame):
                array = resampled.to_ndarray()
                dtype = array.dtype
                raw.write(array)
    if dtype is None:
        return np.zeros(0, dtype=np.float32)
    audio = np.frombuffer(raw.getbuffer(), dtype=dtype)
    return np.ascontiguousarray(audio.astype(np.float32) / 32768.0)


def transcribe_voice(data: bytes) -> str:
    """Turn a Telegram voice note (OGG/Opus) into text."""
    model = _whisper_model()
    audio = decode_voice(data)
    if getattr(audio, "size", 0) == 0:
        return ""
    segments, _info = model.transcribe(audio, vad_filter=True)
    return " ".join(part.text.strip() for part in segments if part.text.strip()).strip()
