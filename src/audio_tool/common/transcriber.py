"""Whisper transcriber: language detection, transcription and lyrics alignment.

One faster-whisper model (wrapped by stable-ts) does all three. stable_whisper,
faster_whisper and torch are imported lazily, inside Transcriber, so importing
this module stays cheap and the pure helpers below are testable without a GPU.
"""

import contextlib
import gc
import io
import os
import sys
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audio_tool.common.text import normalize_for_match
from audio_tool.common import gpu, model_store
from audio_tool.common.config import LOW_ALIGN_CONF, LOW_CONF_LOGPROB, MAX_CAPTION_MUSIC_S
from audio_tool.common.models import LANGS, Lang, Word

WHISPER_LARGE = "whisper-large-v3"
WHISPER_TURBO = "whisper-large-v3-turbo"  # close to large-v3, and fast enough for a processor
_SAMPLE_RATE = 16000
_DETECT_SECONDS = 30
_DETECT_WINDOWS = 5


@dataclass
class Transcript:
    lang: Lang
    words: list[Word]
    low_conf: list[tuple[float, float, str]]


@dataclass
class AlignedLine:
    start: float
    end: float
    confidence: float


# ---------------------------------------------------------------- pure helpers


def pick_language(probs: dict[str, float]) -> Lang:
    """The most probable language among LANGS only; ValueError if none is present."""
    candidates = [(probs[lang], lang) for lang in LANGS if lang in probs]
    if not candidates:
        raise ValueError("no supported language among the detection results")
    return max(candidates, key=lambda c: c[0])[1]


def _spread(lo: float, hi: float, count: int) -> list[tuple[float, float]]:
    hi = max(lo, hi)
    step = (hi - lo) / count
    return [(lo + i * step, lo + (i + 1) * step) for i in range(count)]


def fill_unplaced(
    aligned: list[AlignedLine | None], duration: float
) -> tuple[list[AlignedLine], list[int]]:
    """Give every None line a best-guess time from its neighbours.

    A run of None lines is spread evenly between the previous line's end and the
    next line's start. A leading run starts at 0.0. A trailing run gets up to
    MAX_CAPTION_MUSIC_S per line after the previous end, but never past `duration`.
    Guessed lines have confidence 0.0. Returns the lines and the guessed indices.
    """
    out: list[AlignedLine | None] = list(aligned)
    guessed: list[int] = []
    i = 0
    while i < len(out):
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < len(out) and out[j] is None:
            j += 1
        count = j - i
        prev = out[i - 1] if i > 0 else None
        lo = prev.end if prev is not None else 0.0
        if j < len(out):
            hi = out[j].start
        else:
            hi = min(lo + MAX_CAPTION_MUSIC_S * count, duration)
        for k, (start, end) in enumerate(_spread(lo, hi, count)):
            out[i + k] = AlignedLine(start, end, 0.0)
            guessed.append(i + k)
        i = j
    return out, guessed  # type: ignore[return-value]


def _mean_prob(words: Sequence[Any]) -> float:
    probs = [w.probability if w.probability is not None else 0.0 for w in words]
    return sum(probs) / len(probs)


def _match_in_order(seg_keys: list[str], line_keys: list[str]) -> dict[int, int]:
    """Largest monotonic pairing of equal, non-empty keys (LCS). Returns line -> segment."""
    n, m = len(seg_keys), len(line_keys)
    best = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if seg_keys[i] and seg_keys[i] == line_keys[j]:
                best[i][j] = best[i + 1][j + 1] + 1
            else:
                best[i][j] = max(best[i + 1][j], best[i][j + 1])
    pairs: dict[int, int] = {}
    i = j = 0
    while i < n and j < m:
        if seg_keys[i] and seg_keys[i] == line_keys[j] and best[i][j] == best[i + 1][j + 1] + 1:
            pairs[j] = i
            i, j = i + 1, j + 1
        elif best[i + 1][j] >= best[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def lines_from_segments(segments: Sequence[Any], lines: Sequence[str]) -> list[AlignedLine | None]:
    """Map aligned segments to lyric lines by text, in order.

    stable-ts does not guarantee one segment per line (it drops empty slices and
    merges punctuation), so a segment is given to a line only when their
    normalized texts match, pairing as many as possible without reordering. A
    dropped or merged segment therefore leaves only its own lines None, instead of
    shifting every later line. A matched line still becomes None if its segment
    has no duration (stable-ts's failed words) or its mean word probability is
    below LOW_ALIGN_CONF.
    """
    seg_words = [list(getattr(seg, "words", None) or []) for seg in segments]
    seg_keys = [normalize_for_match("".join(w.word for w in words)) for words in seg_words]
    line_keys = [normalize_for_match(line) for line in lines]
    pairs = _match_in_order(seg_keys, line_keys)
    out: list[AlignedLine | None] = []
    for j in range(len(lines)):
        i = pairs.get(j)
        if i is None:
            out.append(None)
            continue
        seg, words = segments[i], seg_words[i]
        conf = _mean_prob(words)
        if seg.end <= seg.start or conf < LOW_ALIGN_CONF:
            out.append(None)
        else:
            out.append(AlignedLine(seg.start, seg.end, conf))
    return out


def window_starts(voiced: int, window: int, max_windows: int) -> list[int]:
    """Start offsets of up to `max_windows` non-overlapping windows spread evenly
    over `voiced` units (samples or seconds). The first starts at 0, the last ends
    at `voiced`. Shorter-than-a-window input gives one window at 0."""
    count = max(1, min(max_windows, voiced // window))
    if count == 1:
        return [0]
    span = voiced - window
    return [i * span // (count - 1) for i in range(count)]


def detection_windows(
    total: int, speech: Sequence[tuple[int, int]], window: int, max_windows: int
) -> list[int]:
    """Where to listen for language detection (all values in the same unit).

    Windows of raw audio (musical context helps Whisper) start at the first voice
    and are spread to the end, so a long instrumental intro is skipped. A window
    starting less than `window` before the end is moved back to a full window.
    Windows with no voice in them are dropped; with no voice at all, the windows
    are spread over the whole file.
    """
    onset = speech[0][0] if speech else 0
    base = max(0, min(onset, total - window))
    starts = [base + s for s in window_starts(total - base, window, max_windows)]
    voiced = [s for s in starts if any(a < s + window and b > s for a, b in speech)]
    return voiced or starts


def vote_languages(per_window: Sequence[dict[str, float]]) -> Lang:
    """Sum each window's language probabilities and pick the best among LANGS."""
    if not per_window:
        raise ValueError("no detection windows")
    totals: dict[str, float] = {}
    for probs in per_window:
        for lang, p in probs.items():
            totals[lang] = totals.get(lang, 0.0) + p
    return pick_language(totals)


def words_from_segments(segments: Sequence[Any]) -> list[Word]:
    """Flatten segment words into Word objects, dropping blank words. The text is stripped;
    `space_before` records whether the raw text started a new word."""
    out = []
    for seg in segments:
        for w in getattr(seg, "words", None) or []:
            text = w.word.strip()
            if text:
                prob = w.probability if w.probability is not None else 0.0
                # For ja/zh/yue Whisper gives one "word" per token, so a multi-token English
                # word or number arrives in pieces; only the first piece has a leading space.
                out.append(Word(w.start, w.end, text, prob, space_before=w.word[:1].isspace()))
    return out


def low_conf_spans(
    segments: Sequence[Any], threshold: float = LOW_CONF_LOGPROB
) -> list[tuple[float, float, str]]:
    """(start, end, text) of each segment whose avg_logprob is below `threshold`."""
    return [
        (s.start, s.end, s.text.strip())
        for s in segments
        if s.avg_logprob is not None and s.avg_logprob < threshold
    ]


class MonotonicProgress:
    """Forward seconds processed to `callback` as floats that never decrease and
    never exceed `duration`; repeated values are not re-sent."""

    def __init__(self, callback: Callable[[float], None], duration: float):
        self._callback = callback
        self._duration = float(duration)
        self._last: float | None = None

    def __call__(self, seconds: float) -> None:
        value = min(float(seconds), self._duration)
        if self._last is not None and value <= self._last:
            return
        self._last = value
        self._callback(value)

    def finish(self) -> None:
        self(self._duration)


def _read_wav(wav16: Path, seconds: int | None = None) -> Any:
    """A 16 kHz 16-bit PCM WAV (or its first `seconds`) as a mono float32 array.

    Audio is handed to faster-whisper / stable-ts as an array, never a path, so
    their PyAV decoding (incompatible with the locked av) is never used.
    """
    import numpy as np

    with wave.open(str(wav16), "rb") as w:
        if w.getframerate() != _SAMPLE_RATE or w.getsampwidth() != 2:
            raise ValueError(f"{wav16.name}: expected 16 kHz 16-bit PCM WAV")
        channels = w.getnchannels()
        raw = w.readframes(w.getnframes() if seconds is None else seconds * _SAMPLE_RATE)
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm


# ------------------------------------------------------------------ the model


def _import_stable_whisper():
    """Import stable_whisper offline, with the CUDA DLL folders registered first."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    gpu.ensure_cuda_dlls()
    import stable_whisper

    return stable_whisper


def default_whisper(device: gpu.Device) -> str:
    """The speech recognition model to use when the user names none."""
    return WHISPER_LARGE if device == "cuda" else WHISPER_TURBO


def _compute_options(device: gpu.Device) -> dict[str, Any]:
    if device == "cuda":
        return {"compute_type": "float16"}
    import torch

    # faster-whisper would use 4 threads, however many the processor has.
    return {"compute_type": "int8", "cpu_threads": torch.get_num_threads()}


class Transcriber:
    """A faster-whisper model (via stable-ts) loaded from the local model store."""

    def __init__(self, model: str = WHISPER_LARGE, device: gpu.Device = "cuda"):
        model_dir = model_store.ensure_present(model)
        stable_whisper = _import_stable_whisper()
        self._model = stable_whisper.load_faster_whisper(str(model_dir), device=device, **_compute_options(device))

    def _loaded(self):
        if self._model is None:
            raise RuntimeError("Transcriber is closed")
        return self._model

    def detect_language(self, wav16: Path) -> Lang:
        """Sum language probabilities over up to _DETECT_WINDOWS 30 s windows.

        Voice is found with faster-whisper's bundled Silero VAD (ONNX, offline,
        default settings), and the windows are chosen by detection_windows. The
        winner is the most probable language among LANGS.
        """
        from faster_whisper.vad import get_speech_timestamps

        model = self._loaded()
        audio = _read_wav(wav16)
        speech = [(c["start"], c["end"]) for c in get_speech_timestamps(audio)]
        window = _DETECT_SECONDS * _SAMPLE_RATE
        per_window = []
        for start in detection_windows(len(audio), speech, window, _DETECT_WINDOWS):
            _, _, all_probs = model.detect_language(audio=audio[start : start + window])
            per_window.append(dict(all_probs))
        return vote_languages(per_window)

    def transcribe(
        self,
        wav16: Path,
        lang: Lang,
        vad: bool,
        on_progress: Callable[[float], None],
        condition_on_previous_text: bool = True,
        low_conf_logprob: float = LOW_CONF_LOGPROB,
    ) -> Transcript:
        model = self._loaded()
        audio = _read_wav(wav16)
        progress = MonotonicProgress(on_progress, len(audio) / _SAMPLE_RATE)
        result = model.transcribe(
            audio,
            language=lang,
            vad=False,  # stable-ts's own VAD fetches Silero over the network; never use it
            vad_filter=vad,  # faster-whisper's bundled Silero VAD (offline)
            condition_on_previous_text=condition_on_previous_text,
            regroup=False,  # keep Whisper's segments so avg_logprob stays per segment
            verbose=None,
            progress_callback=lambda seek, _total: progress(seek),
        )
        progress.finish()
        segments = result.segments
        return Transcript(lang, words_from_segments(segments), low_conf_spans(segments, low_conf_logprob))

    def align(self, wav16: Path, lines: list[str], lang: Lang) -> list[AlignedLine | None]:
        model = self._loaded()
        # Blank lines would vanish from the result and shift the in-order mapping.
        keep = [i for i, line in enumerate(lines) if line.strip()]
        out: list[AlignedLine | None] = [None] * len(lines)
        if not keep:
            return out
        text = "\n".join(" ".join(lines[i].split()) for i in keep)
        audio = _read_wav(wav16)
        # stable-ts draws an "Adjustment" tqdm bar here even with verbose=None
        # (it passes verbose=True to suppress_silence); keep it off the terminal.
        with contextlib.redirect_stderr(io.StringIO()):
            result = model.align(audio, text, language=lang, original_split=True, verbose=None)
        if result is None:
            return out
        placed = lines_from_segments(result.segments, [lines[i] for i in keep])
        for i, line in zip(keep, placed):
            out[i] = line
        return out

    def close(self) -> None:
        """Release the model and its VRAM. Safe to call more than once."""
        model, self._model = getattr(self, "_model", None), None
        if model is not None:
            model.model.unload_model()
            del model
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "Transcriber":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
