"""The transcribe pipeline: media files in, native and romanized SRTs out.

Stage order for one file: prepare, audio, separate, native, roman, write. The native
SRT is written at the end of `native` and the romanized one as soon as it exists, so a
later failure still leaves them. An exception in any stage marks that file failed
("<stage>: <error>") and the run continues with the next file.

The engines (Whisper, Demucs, ffmpeg) are injected through `Engines`, so
tests use fakes. Model files are verified by the engine constructors
(`model_store.ensure_present` inside Transcriber and VocalSeparator); the runtime
creates each engine at most once per run, so each model is hashed at most once.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from audio_tool.common.config import (
    LOW_CONF_LOGPROB,
    MAX_CAPTION_MUSIC_S,
    MAX_CHARS_LATIN,
    MAX_LINES_DERIVED,
    MIN_CAPTION_S,
)
from audio_tool.transcribe.config import (
    LOW_CONF_LOGPROB_MUSIC,
    SPLIT_ONSET_DB,
    SPLIT_QUIET_S,
    SPLIT_WINDOW_S,
)
from audio_tool.transcribe.guard import apply_guard, lrc_silence_flags
from audio_tool.common.lrc import LrcLine, parse_lrc
from audio_tool.common.pairing import pair_by_native
from audio_tool.common.models import LANGS, Caption, Flag, FlagReason, Lang, TrackKind, track_suffixes
from audio_tool.common.text import normalize_native, reads_as_english
from audio_tool.transcribe.romanize import romanize
from audio_tool.common.scripts import detect_text_language
from audio_tool.common.text import wrap_text
from audio_tool.common.segment import build_captions, group_words, native_limits, split_at_onsets
from audio_tool.common.sources import (
    find_sibling_text,
    find_sidecars,
    read_lines,
    split_bilingual_txt,
    split_trilingual_txt,
)
from audio_tool.common.sources import pair_published
from audio_tool.common.timing import apply_timing_rules
from audio_tool.common.srt import format_timestamp, write_srt
from audio_tool.common.progress import FileResult, Status, UiLike
from audio_tool.common.report import write_report
from audio_tool.common.transcriber import AlignedLine, fill_unplaced, Transcript

Energy = Callable[[float, float], float]


# ------------------------------------------------------------------ interfaces


class TranscriberLike(Protocol):
    def detect_language(self, wav16: Path) -> Lang: ...
    def transcribe(
        self,
        wav16: Path,
        lang: Lang,
        vad: bool,
        on_progress: Callable[[float], None],
        condition_on_previous_text: bool = True,
        low_conf_logprob: float = LOW_CONF_LOGPROB,
    ) -> Transcript: ...
    def align(self, wav16: Path, lines: list[str], lang: Lang) -> list[AlignedLine | None]: ...
    def close(self) -> None: ...


class SeparatorLike(Protocol):
    def separate(
        self, wav44: Path, out_dir: Path, on_progress: Callable[[float], None] | None = None
    ) -> Path: ...
    def close(self) -> None: ...


class AudioLike(Protocol):
    def probe_duration(self, src: Path) -> float: ...
    def extract_audio(
        self,
        src: Path,
        dst: Path,
        rate: int | None,
        channels: int | None,
        on_progress: Callable[[float], None] | None = None,
    ) -> Path: ...


@runtime_checkable
class OnsetSource(Protocol):
    """Where the voice comes back in after a quiet stretch (energy.VocalEnergy)."""

    def onsets(self, threshold_db: float, quiet_s: float, window_s: float) -> list[float]: ...


@dataclass
class Engines:
    transcriber_factory: Callable[[], TranscriberLike]
    separator_factory: Callable[[], SeparatorLike]
    energy_factory: Callable[[Path], Energy]
    audio: AudioLike


@dataclass
class RunOptions:
    music: bool = False
    lyrics: Path | None = None
    roman: Path | None = None
    realign: bool = False
    lang: Lang | None = None
    cantonese_style: Literal["yale", "jyutping"] = "yale"
    out: Path | None = None
    no_romaji: bool = False
    whisper_model: str = "large-v3"
    overwrite: bool = False
    quiet: bool = False
    timeline_start_s: float = 3600.0  # added to SRT times at write time only


# ------------------------------------------------------------------ small helpers


def existing_outputs(media: Path, out_dir: Path) -> list[Path]:
    """The tracks this tool writes for `media` that are already in `out_dir`. English ones do not count."""
    if not out_dir.is_dir():
        return []
    suffixes = {
        s for lang in LANGS for style in ("yale", "jyutping")
        for kind, s in track_suffixes(lang, style).items() if kind != TrackKind.EN
    }  # fmt: skip
    names = {f"{media.stem}.{suffix}.srt".casefold() for suffix in suffixes}
    return [p for p in sorted(out_dir.iterdir()) if p.name.casefold() in names and p.is_file()]


def _place(lines: list[AlignedLine], duration: float) -> list[tuple[float, float]]:
    """Start/end per aligned line: at most MAX_CAPTION_MUSIC_S long (guessed lines can
    span tens of seconds), at least MIN_CAPTION_S where the next line allows, never
    past the end of the audio."""
    out = []
    for i, line in enumerate(lines):
        start = line.start
        end = min(line.end, start + MAX_CAPTION_MUSIC_S)
        target = start + MIN_CAPTION_S
        if i + 1 < len(lines):
            target = min(target, lines[i + 1].start)
        end = min(max(end, target), start + MAX_CAPTION_MUSIC_S, max(duration, start))
        out.append((start, end))
    return out


# ------------------------------------------------------------------ per-file state


@dataclass
class _Published:
    """Published romanization. `exact` lines come from their own file and must match the lyric
    count; embedded ones are already one entry (or None) per caption."""

    lines: list[str | None]
    source: str
    name: str
    exact: bool


@dataclass
class FileJob:
    media: Path
    out_dir: Path
    index: int
    total: int
    status: Status = "ok"
    message: str = ""
    lang: Lang | None = None
    music: bool = False
    duration: float = 0.0
    tmp: tempfile.TemporaryDirectory | None = None
    wav16: Path | None = None
    wav44: Path | None = None
    vocals16: Path | None = None
    energy: Energy | None = None
    lyrics: list[str] | None = None
    lrc: list[LrcLine] | None = None
    lyric_total: int = 0
    pub_roman: _Published | None = None
    english_in: str | None = None  # a file that has published English, which translate can use
    sources: dict[TrackKind, str] = field(default_factory=dict)
    flags: list[Flag] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    native: list[Caption] = field(default_factory=list)
    plain: list[str] = field(default_factory=list)
    roman: list[Caption] = field(default_factory=list)

    @property
    def alive(self) -> bool:
        return self.status == "ok"

    @property
    def mode(self) -> Literal["speech", "music"]:
        return "music" if self.music else "speech"

    @property
    def asr_audio(self) -> Path:
        assert self.wav16 is not None
        return self.vocals16 or self.wav16

    def srt_path(self, kind: TrackKind, opts: RunOptions) -> Path:
        assert self.lang is not None
        suffix = track_suffixes(self.lang, opts.cantonese_style)[kind]
        return self.out_dir / f"{self.media.stem}.{suffix}.srt"


class _Runtime:
    """Engines created lazily, once per run, plus the options and the UI."""

    def __init__(self, opts: RunOptions, engines: Engines, ui: UiLike):
        self.opts = opts
        self.engines = engines
        self.ui = ui
        self._transcriber: TranscriberLike | None = None
        self._separator: SeparatorLike | None = None

    def transcriber(self) -> TranscriberLike:
        if self._transcriber is None:
            self._transcriber = self.engines.transcriber_factory()
        return self._transcriber

    def separator(self) -> SeparatorLike:
        if self._separator is None:
            self._separator = self.engines.separator_factory()
        return self._separator

    def close_engines(self) -> None:
        transcriber, separator = self._transcriber, self._separator
        self._transcriber = self._separator = None
        for engine in (transcriber, separator):
            if engine is not None:
                try:
                    engine.close()
                except Exception as e:  # a failed unload must not hide results
                    self.ui.warn(f"could not release a model: {e}")


def _warn(job: FileJob, rt: _Runtime, message: str) -> None:
    job.warnings.append(message)
    rt.ui.warn(f"{job.media.name}: {message}")


# ------------------------------------------------------------------ stages


def _read_sibling_text(job: FileJob, rt: _Runtime) -> None:
    """Published lines from a song.txt beside an .lrc lyrics file: its romanization, and a note of its English.

    A sibling that is neither native/Latin pairs nor native/romanization/English
    triples is just lyrics (the .lrc already won) and contributes nothing, silently.
    """
    sibling = find_sibling_text(job.media)
    if sibling is None or job.lyrics is None:
        return
    if split_bilingual_txt(sibling) is not None:
        job.english_in = sibling.name
        return
    triples = split_trilingual_txt(sibling)
    if triples is None:
        return
    job.english_in = sibling.name
    name = f"{sibling.name} (native + romanization + English triples)"
    pairing = pair_by_native(job.lyrics, triples.lyrics)
    _warn(
        job, rt,
        f"{name}: {pairing.matched} of {len(job.lyrics)} lines matched "
        f"({pairing.exact} exact, {pairing.fragments} fragments, {pairing.joined} joined)",
    )  # fmt: skip
    if pairing.matched:
        job.pub_roman = _Published(pairing.values(triples.roman), "published", name, exact=False)


def _read_lyrics(job: FileJob, rt: _Runtime, path: Path) -> None:
    """Fill the job's lyrics and any romanization embedded in the lyrics file."""
    roman: list[str | None] | None = None
    has_english = False
    source, name = "published", path.name
    if path.suffix.lower() == ".lrc":
        result = parse_lrc("\n".join(read_lines(path)), job.duration)
        job.lrc = result.lines
        job.lyrics = [line.text for line in result.lines]
        job.lyric_total = len(result.lines) + len(result.flags)
        job.flags += result.flags
        for w in result.warnings:
            _warn(job, rt, f"{path.name}: {w}")
        roman = [line.roman for line in result.lines]
        has_english = any(line.translation and reads_as_english(line.translation) for line in result.lines)
        source = "lrc-embedded"
    else:
        if (pairs := split_bilingual_txt(path)) is not None:
            job.lyrics, has_english = pairs.lyrics, True
            _warn(job, rt, f"{path.name} read as native + Latin line pairs; the Latin lines are the published translation")
        elif (triples := split_trilingual_txt(path)) is not None:
            job.lyrics, roman, has_english = triples.lyrics, list(triples.roman), True
            name = f"{path.name} (native + romanization + English triples)"
            _warn(job, rt, f"{path.name} read as native + romanization + English triples; the Latin lines are published")
        else:
            job.lyrics = read_lines(path)
        job.lyric_total = len(job.lyrics)
    if not job.lyrics:
        _warn(job, rt, f"{path.name}: no lyric lines; transcribing instead")
        job.lyrics = None
        job.lrc = None
        return
    if has_english:
        job.english_in = path.name
    if roman is not None and any(roman):
        job.pub_roman = _Published(roman, source, name, exact=False)
    if path.suffix.lower() == ".lrc":  # the user's published lines beat those embedded in the .lrc
        _read_sibling_text(job, rt)


def _stage_prepare(job: FileJob, rt: _Runtime) -> None:
    opts = rt.opts
    if not opts.overwrite:
        existing = existing_outputs(job.media, job.out_dir)
        if existing:
            job.status = "skipped"
            job.message = f"outputs exist ({existing[0].name}); use --overwrite"
            return
    sidecars = find_sidecars(job.media)
    lyrics_path = opts.lyrics or sidecars.lyrics
    roman_path = opts.roman or sidecars.roman
    job.duration = rt.engines.audio.probe_duration(job.media)
    if lyrics_path is not None:
        _read_lyrics(job, rt, lyrics_path)
    if sidecars.translation is not None:
        job.english_in = sidecars.translation.name
    job.music = opts.music or job.lyrics is not None
    job.lang = opts.lang
    if job.lang is None and job.lyrics is not None:
        job.lang = detect_text_language("\n".join(job.lyrics))
    if roman_path is None:
        return
    if job.lyrics is None:
        _warn(job, rt, f"published file ignored: no lyrics to pair with ({roman_path.name})")
    elif job.lang != "en" and not opts.no_romaji:
        # A file given by the user or found beside the media wins over embedded lines.
        if job.pub_roman is not None:
            _warn(job, rt, f"{roman_path.name} used instead of the lines embedded in the lyrics file")
        job.pub_roman = _Published(list(read_lines(roman_path)), "published", roman_path.name, exact=True)


def _progress(job: FileJob, rt: _Runtime, part: int = 0, parts: int = 1) -> Callable[[float], None]:
    """Reports seconds of the media done, for one of `parts` equal passes over it."""

    def report(seconds: float) -> None:
        rt.ui.progress(job.media, (part * job.duration + min(seconds, job.duration)) / parts, job.duration)

    return report


def _stage_audio(job: FileJob, rt: _Runtime) -> None:
    job.tmp = tempfile.TemporaryDirectory(prefix="audio-tool-")
    root = Path(job.tmp.name)
    audio = rt.engines.audio
    passes = 2 if job.music else 1
    job.wav16 = audio.extract_audio(job.media, root / "audio16.wav", 16000, 1, _progress(job, rt, 0, passes))
    if job.music:
        job.wav44 = audio.extract_audio(job.media, root / "audio44.wav", 44100, 2, _progress(job, rt, 1, passes))


def _stage_separate(job: FileJob, rt: _Runtime) -> None:
    if not job.music:
        return
    assert job.tmp is not None and job.wav44 is not None
    root = Path(job.tmp.name)
    vocals = rt.separator().separate(job.wav44, root / "separated", _progress(job, rt))
    job.vocals16 = rt.engines.audio.extract_audio(vocals, root / "vocals16.wav", 16000, 1)
    job.energy = rt.engines.energy_factory(job.vocals16)
    for big in (job.wav44, vocals):  # free disk early; the 16 kHz vocals are all that is left to read
        big.unlink(missing_ok=True)


def _lyric_captions(job: FileJob, rt: _Runtime, lang: Lang) -> None:
    """Native captions from lyrics, one per line, with LRC times or aligned times."""
    assert job.lyrics is not None
    max_chars, max_lines = native_limits(lang)
    raw = [normalize_native(t, lang) for t in job.lyrics]
    if job.lrc is not None and not rt.opts.realign:
        spans = [(line.start, line.end) for line in job.lrc]
        job.sources[TrackKind.NATIVE] = "lrc"
    else:
        aligned = rt.transcriber().align(job.asr_audio, raw, lang)
        filled, guessed = fill_unplaced(aligned, job.duration)
        spans = _place(filled, job.duration)
        for i in guessed:
            job.flags.append(
                Flag(spans[i][0], TrackKind.NATIVE, FlagReason.LOW_CONFIDENCE_ALIGNMENT, raw[i],
                     "time estimated from neighbouring lines", caption=i)
            )  # fmt: skip
        job.sources[TrackKind.NATIVE] = "lyrics"
    job.plain = raw
    job.native = [Caption(s, e, wrap_text(t, max_chars, max_lines)) for (s, e), t in zip(spans, raw)]
    if job.lrc is not None and not rt.opts.realign and job.energy is not None:
        job.flags += lrc_silence_flags(job.native, job.energy)


def _transcribed_captions(job: FileJob, rt: _Runtime) -> Lang:
    transcriber = rt.transcriber()
    lang = job.lang or transcriber.detect_language(job.asr_audio)
    media, duration = job.media, job.duration
    transcript = transcriber.transcribe(
        job.asr_audio,
        lang,
        not job.music,
        lambda s: rt.ui.progress(media, s, duration),
        condition_on_previous_text=not job.music,
        low_conf_logprob=LOW_CONF_LOGPROB_MUSIC if job.music else LOW_CONF_LOGPROB,
    )
    lang = transcript.lang
    if job.music and isinstance(job.energy, OnsetSource):
        onsets = job.energy.onsets(SPLIT_ONSET_DB, SPLIT_QUIET_S, SPLIT_WINDOW_S)
        captions = split_at_onsets(
            group_words(transcript.words, lang, job.mode), onsets, lang, job.mode, wrap=False
        )
    else:
        captions = build_captions(transcript.words, lang, job.mode, wrap=False)
    if job.music and job.energy is not None:
        captions, guard_flags = apply_guard(captions, job.energy)
        job.flags += guard_flags
    for start, _end, text in transcript.low_conf:
        job.flags.append(Flag(start, TrackKind.NATIVE, FlagReason.LOW_CONFIDENCE_TRANSCRIPTION, text))
    # Captions arrive unwrapped, so romanization and translation get the line exactly as joined.
    job.plain = [normalize_native(c.text, lang) for c in captions]
    max_chars, max_lines = native_limits(lang)
    job.native = [Caption(c.start, c.end, wrap_text(t, max_chars, max_lines)) for c, t in zip(captions, job.plain)]
    job.sources[TrackKind.NATIVE] = "transcribed"
    return lang


def _stage_native(job: FileJob, rt: _Runtime) -> None:
    if job.lyrics is not None:
        assert job.lang is not None
        _lyric_captions(job, rt, job.lang)
    else:
        job.lang = _transcribed_captions(job, rt)
    job.out_dir.mkdir(parents=True, exist_ok=True)
    write_srt(job.srt_path(TrackKind.NATIVE, rt.opts), apply_timing_rules(job.native), rt.opts.timeline_start_s)


def _published_roman(job: FileJob, rt: _Runtime) -> list[str | None] | None:
    """Published romanization per caption, or None when there is none or it does not pair up."""
    pub = job.pub_roman
    if pub is None:
        return None
    if not pub.exact:
        return pub.lines
    lines, flag = pair_published(pub.lines, job.lyric_total, TrackKind.ROMAN, pub.name)  # type: ignore[arg-type]
    if flag is not None:
        job.flags.append(flag)
        _warn(job, rt, f"{FlagReason.PUBLISHED_IGNORED.value}: {flag.detail}")
        return None
    assert lines is not None
    return list(lines[: len(job.native)])  # LRC lines past the audio end were dropped


def _derived(job: FileJob, texts: list[str]) -> list[Caption]:
    return [
        Caption(c.start, c.end, wrap_text(t, MAX_CHARS_LATIN, MAX_LINES_DERIVED))
        for c, t in zip(job.native, texts)
    ]


def _stage_roman(job: FileJob, rt: _Runtime) -> None:
    assert job.lang is not None
    if job.lang == "en" or rt.opts.no_romaji:
        return
    pub = _published_roman(job, rt)
    texts: list[str] = []
    for i, plain in enumerate(job.plain):
        if pub is not None and pub[i]:
            texts.append(pub[i])  # type: ignore[arg-type]
            continue
        out, unknown = romanize(plain, job.lang, rt.opts.cantonese_style)
        texts.append(out)
        if unknown:
            job.flags.append(
                Flag(job.native[i].start, TrackKind.ROMAN, FlagReason.UNKNOWN_CHARACTERS, plain, "".join(unknown), caption=i)
            )
    job.roman = _derived(job, texts)
    used = pub is not None and job.pub_roman is not None and any(pub)
    job.sources[TrackKind.ROMAN] = job.pub_roman.source if used else "generated"  # type: ignore[union-attr]
    write_srt(job.srt_path(TrackKind.ROMAN, rt.opts), apply_timing_rules(job.roman), rt.opts.timeline_start_s)


def _write_report(job: FileJob, opts: RunOptions) -> None:
    assert job.lang is not None
    models = {"whisper": opts.whisper_model}
    if job.music:
        models["demucs"] = "htdemucs"
    by_track = {TrackKind.NATIVE: job.native}
    if job.roman:
        by_track[TrackKind.ROMAN] = job.roman
    path = job.out_dir / f"{job.media.stem}.transcribe-report.txt"
    offset = format_timestamp(opts.timeline_start_s)[:8] if opts.timeline_start_s else None
    note = f"Times below are relative to the audio; the SRTs are offset by {offset} for the Resolve timeline."
    write_report(
        path, tool="transcribe", media_name=job.media.name, lang=job.lang, sources=job.sources, models=models,
        flags=job.flags, captions_by_track=by_track, warnings=job.warnings,
        time_note=note if offset else None,
    )  # fmt: skip


def _stage_write(job: FileJob, rt: _Runtime) -> None:
    if job.lang != "en":
        native = job.srt_path(TrackKind.NATIVE, rt.opts).name
        if job.english_in:
            _warn(job, rt, f"{job.english_in} has published English; run 'audio-tool translate' on {native} to use it")
        english = job.srt_path(TrackKind.EN, rt.opts)
        if english.exists():
            _warn(job, rt, f"{english.name} may be out of date; refresh it with 'audio-tool translate --overwrite' on {native}")
    _write_report(job, rt.opts)  # the SRTs were written as each track appeared


# ------------------------------------------------------------------ runners

_Stage = tuple[str, Callable[[FileJob, _Runtime], None]]
_STAGES: list[_Stage] = [
    ("prepare", _stage_prepare),
    ("audio", _stage_audio),
    ("separate", _stage_separate),
    ("native", _stage_native),
    ("roman", _stage_roman),
    ("write", _stage_write),
]


def _cleanup(job: FileJob, rt: _Runtime) -> None:
    tmp, job.tmp = job.tmp, None
    job.energy = None
    if tmp is not None:
        try:
            tmp.cleanup()
        except OSError as e:
            rt.ui.warn(f"{job.media.name}: could not remove temporary files ({e})")


def _fail(job: FileJob, rt: _Runtime, message: str) -> None:
    job.status = "failed"
    job.message = message
    _cleanup(job, rt)
    if job.lang is not None and job.native:  # keep a record of what was produced
        job.warnings.append(f"stopped: {message}")
        try:
            _write_report(job, rt.opts)
        except OSError:
            pass


def _run_stages(job: FileJob, rt: _Runtime) -> None:
    for name, fn in _STAGES:
        if not job.alive:
            return
        rt.ui.stage(job.media, name)
        try:
            fn(job, rt)
        except Exception as e:
            _fail(job, rt, f"{name}: {e}")


def _result(job: FileJob) -> FileResult:
    return FileResult(job.media, job.status, job.lang, dict(job.sources), len(job.native), len(job.flags), job.message)


def _finish(job: FileJob, rt: _Runtime) -> FileResult:
    _cleanup(job, rt)
    result = _result(job)
    rt.ui.file_finish(result)
    return result


def run(inputs: list[Path], opts: RunOptions, engines: Engines, ui: UiLike) -> list[FileResult]:
    rt = _Runtime(opts, engines, ui)
    jobs = [FileJob(m, opts.out or m.parent, i, len(inputs)) for i, m in enumerate(inputs, start=1)]
    results: list[FileResult] = []
    try:
        for job in jobs:
            ui.file_start(job.media, job.index, job.total)
            _run_stages(job, rt)
            results.append(_finish(job, rt))
    finally:
        rt.close_engines()
        for job in jobs:
            _cleanup(job, rt)
    return results
