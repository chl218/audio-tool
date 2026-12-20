"""Splits conversations into one `.wav` and one `.srt` per speaker, and the background.

Stages for one recording: audio (decode it into a temporary folder), speakers (who speaks when, in
the recording as it is), separate (voices from everything else), save (cut the voices into a file per
speaker), speech (transcribe each of those files, part by part). Speakers come before separating, so a recording
without speech fails in seconds. The models come in through `Engines`, so tests use stand-ins.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from audio_tool.common import audio
from audio_tool.common.batch import run_group_batch
from audio_tool.common.models import LANGS, Caption, Lang, TrackKind, Word, track_suffixes
from audio_tool.common.progress import SavedResult, UiLike
from audio_tool.common.segment import build_captions, native_limits
from audio_tool.common.separate import Separator
from audio_tool.common.srt import write_srt
from audio_tool.common.text import normalize_native, wrap_text
from audio_tool.common.timing import apply_timing_rules
from audio_tool.common.transcriber import Transcript
from audio_tool.decompose_speakers.cuts import MIN_TALK_S, Cuts, Span, join_voices, nearby, plan_cuts
from audio_tool.decompose_speakers.diarize import MAX_SPEAKERS, Turn
from audio_tool.decompose_speakers.stems import save_speakers

_RATE = 44100  # what the separator works at
_SPEECH_RATE = 16000  # what the other two models work at
# Talk after a pause this long is transcribed on its own. Over a longer silence Whisper often puts the first
# word of the new sentence at the end of the one before.
_PAUSE_S = 1.5


class FinderLike(Protocol):
    def find(self, wav16: Path) -> list[Turn]: ...
    def close(self) -> None: ...


class TranscriberLike(Protocol):
    def detect_language(self, wav16: Path) -> Lang: ...
    def transcribe(self, wav16: Path, lang: Lang, vad: bool, on_progress: Callable[[float], None]) -> Transcript: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Engines:
    """How to make each model. Each is made when the first recording needs it, then kept."""

    separator: Callable[[], Separator]
    finder: Callable[[], FinderLike]
    transcriber: Callable[[], TranscriberLike]


@dataclass(frozen=True)
class Options:
    lang: Lang | None  # None: detect it
    timeline_start_s: float  # added to the subtitle times
    out: Path | None
    overwrite: bool
    join: tuple[Collection[int], ...] = ()  # speaker numbers that are one person, as found without joining


# ------------------------------------------------------------------ names and messages


def _speaker_wav(media: Path, number: int) -> str:
    return f"{media.stem}.speaker{number}.wav"


def _speaker_srt(media: Path, number: int, lang: Lang) -> str:
    return f"{media.stem}.speaker{number}.{track_suffixes(lang, 'yale')[TrackKind.NATIVE]}.srt"


def _background(media: Path) -> str:
    return f"{media.stem}.background.wav"


def output_names(media: Path) -> set[str]:
    """Every name this tool could write for a recording."""
    numbers = range(1, MAX_SPEAKERS + 1)
    subtitles = {_speaker_srt(media, n, lang) for n in numbers for lang in LANGS}
    return {_speaker_wav(media, n) for n in numbers} | subtitles | {_background(media)}


def _clock(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _speakers_note(cuts: Cuts) -> str:
    count = len(cuts.speakers)
    times = "  ".join(f"{n} ({_clock(s.talk_s)})" for n, s in enumerate(cuts.speakers, start=1))
    return f"{count} speaker{'s' if count > 1 else ''}: {times}"


def _joined_note(groups: tuple[Collection[int], ...], found: int) -> str:
    return f"joined {' and '.join('+'.join(map(str, sorted(g))) for g in groups)} of {found}" if groups else ""


def _no_words_note(numbers: list[int]) -> str:
    if not numbers:
        return ""
    return f"no words recognised for speaker{'s' if len(numbers) > 1 else ''} {', '.join(map(str, numbers))}"


# ------------------------------------------------------------------ the work


def _words(
    transcriber: TranscriberLike, voice16: Path, spans: list[Span], lang: Lang, on_progress: Callable[[float], None]
) -> list[Word]:
    """What one speaker says, with times in the whole recording. `on_progress` gets the seconds of it done."""
    import soundfile as sf

    words: list[Word] = []
    part = voice16.with_name("part16.wav")
    for start, end in nearby(spans, _PAUSE_S):
        first = round(start * _SPEECH_RATE)
        pcm, _ = sf.read(str(voice16), start=first, stop=round(end * _SPEECH_RATE), dtype="int16")
        sf.write(str(part), pcm, _SPEECH_RATE, subtype="PCM_16")
        at = first / _SPEECH_RATE
        found = transcriber.transcribe(part, lang, True, lambda done, at=at: on_progress(at + done)).words
        words += [replace(w, start=w.start + at, end=w.end + at) for w in found]
    return words


def _captions(words: list[Word], lang: Lang) -> list[Caption]:
    """Subtitles as `transcribe` makes them for speech."""
    limits = native_limits(lang)
    captions = build_captions(words, lang, "speech", wrap=False)
    texts = [wrap_text(normalize_native(c.text, lang), *limits) for c in captions]
    return apply_timing_rules([Caption(c.start, c.end, t) for c, t in zip(captions, texts)])


def run(inputs: list[Path], opts: Options, engines: Engines, ui: UiLike) -> list[SavedResult]:
    made: dict[str, Any] = {}

    def engine(name: str, make: Callable[[], Any]) -> Any:
        if name not in made:
            made[name] = make()
        return made[name]

    def split(media: Path, folder: Path) -> str:
        audio.refuse_if_too_long(media, audio.duration_if_known(media))
        with tempfile.TemporaryDirectory(prefix="audio-tool-", ignore_cleanup_errors=True) as tmp:
            mix, mix16 = Path(tmp) / "mix.wav", Path(tmp) / "mix16.wav"
            ui.stage(media, "audio")
            # Float, because loud recordings decode above full volume and 16-bit would cut that off.
            length, damage = audio.extract_checked(
                media, mix, _RATE, 2, lambda done, total: ui.progress(media, done / 2, total), floating=True
            )
            audio.refuse_if_too_long(media, length)  # not every file records its length

            def report(part: int = 0, parts: int = 1) -> Callable[[float], None]:
                """Reports seconds done, for one of `parts` equal passes over the recording."""
                return lambda s: ui.progress(media, (part * length + min(s, length)) / parts, length)

            audio.extract_audio(mix, mix16, _SPEECH_RATE, 1, report(1, 2))
            report()(length)

            ui.stage(media, "speakers")
            turns = engine("finder", engines.finder).find(mix16)
            if not turns:
                raise audio.MediaError(f"{media.name}: no speech found")
            found = plan_cuts(turns, length)
            try:
                cuts = plan_cuts(join_voices(turns, length, opts.join), length) if opts.join else found
            except ValueError as e:
                raise audio.MediaError(f"{media.name}: {e}") from e
            if not cuts.speakers:
                raise audio.MediaError(f"{media.name}: nobody speaks alone for {MIN_TALK_S:.0f} seconds")

            ui.stage(media, "separate")
            vocals = engine("separator", engines.separator).separate(mix, Path(tmp) / "separated", report())

            ui.stage(media, "save")
            files = [folder / _speaker_wav(media, n) for n in range(1, len(cuts.speakers) + 1)]
            parts = [(speaker.spans, file) for speaker, file in zip(cuts.speakers, files)]
            saved = save_speakers(mix, vocals, parts, folder / _background(media), report())

            ui.stage(media, "speech")
            transcriber = engine("transcriber", engines.transcriber)
            # One speaker may say too little to tell the language by, so the whole recording decides.
            lang = opts.lang or transcriber.detect_language(mix16)
            wordless = []
            for number, (speaker, file) in enumerate(zip(cuts.speakers, files), start=1):
                on_progress = report(number - 1, len(files))
                voice16 = audio.extract_audio(file, Path(tmp) / "voice16.wav", _SPEECH_RATE, 1)
                captions = _captions(_words(transcriber, voice16, speaker.spans, lang, on_progress), lang)
                on_progress(length)
                if captions:
                    write_srt(folder / _speaker_srt(media, number, lang), captions, opts.timeline_start_s)
                else:
                    wordless.append(number)

        notes = [
            _speakers_note(cuts),
            _joined_note(opts.join, len(found.speakers)),
            f"{cuts.left_out_s:.0f} s left out" if cuts.left_out_s >= 0.5 else "",
            f"all {MAX_SPEAKERS} voices used; more people may share a file" if found.voices >= MAX_SPEAKERS else "",
            _no_words_note(wordless),
            damage,
            audio.turned_down(saved.gain),
        ]
        return "; ".join(note for note in notes if note)

    try:
        return run_group_batch(
            inputs, out=opts.out, overwrite=opts.overwrite, names=output_names, work=split, ui=ui
        )
    finally:
        for e in made.values():
            try:
                e.close()
            except Exception as problem:  # a failed unload must not hide results
                ui.warn(f"could not release a model: {problem}")
