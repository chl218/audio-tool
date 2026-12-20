"""Writes one file per speaker, cut from the separated voices, and the background, as 16-bit WAV files.

Every file is as long as the recording. numpy and soundfile are imported only when used.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audio_tool.common.pcm import gain_for, to_pcm16
from audio_tool.decompose_speakers.cuts import Span

FADE_S = 0.01  # at both ends of a cut, so that it does not click
BACKGROUND_DB = -50.0  # a background whose loudest second is below this is not worth a file
_BLOCK_S = 60  # read at a time; whole seconds, because the background is measured per second


@dataclass(frozen=True)
class Saved:
    gain: float  # 1.0, or less if the files had to be turned down to fit
    background: bool  # whether there was one loud enough to write


def _corners(spans: list[Span], rate: int) -> tuple[list[float], list[float]]:
    """The points of the volume curve that is 1 inside the spans and 0 outside: (sample numbers, levels)."""
    at: list[float] = [0.0]
    level: list[float] = [0.0]
    for start, end in spans:
        a, b = round(start * rate), round(end * rate)
        fade = min(FADE_S * rate, (b - a) / 2)
        at += [a, a + fade, b - fade, b]
        level += [0.0, 1.0, 1.0, 0.0]
    return at, level


def save_speakers(
    mix: Path,
    vocals: Path,
    speakers: list[tuple[list[Span], Path]],
    background_to: Path,
    on_progress: Callable[[float], None] | None = None,
) -> Saved:
    """Write the voices during each speaker's spans to that speaker's file, and `mix` minus the voices to `background_to`.

    If any file would exceed full volume, all get the same gain. `on_progress` gets the seconds done
    so far; the last call is the recording's length.
    """
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(str(mix)) as m, sf.SoundFile(str(vocals)) as v, ExitStack() as files:
        if m.frames != v.frames:
            raise ValueError(f"the voices and the recording differ in length ({v.frames} and {m.frames} samples)")
        rate = m.samplerate
        curves = [_corners(spans, rate) for spans, _ in speakers]

        def read(number: int) -> Iterator[tuple[list[Any], Any]]:
            """(each speaker's samples, the background) block by block; pass `number` 0 or 1 of two."""
            m.seek(0)
            v.seek(0)
            done = 0
            while len(sound := m.read(_BLOCK_S * rate, dtype="float64", always_2d=True)):
                voice = v.read(len(sound), dtype="float64", always_2d=True)
                now = np.arange(done, done + len(sound))
                yield [voice * np.interp(now, *curve)[:, None] for curve in curves], sound - voice
                done += len(sound)
                if on_progress is not None:
                    on_progress((number * m.frames + done) / 2 / rate)

        peak = background_peak = loudest = 0.0  # loudest: the mean square of the background's loudest second
        for voices, background in read(0):
            peak = max([peak, *(float(np.abs(one).max()) for one in voices)])
            background_peak = max(background_peak, float(np.abs(background).max()))
            square = np.square(background).mean(axis=1)
            loudest = max(loudest, float(np.add.reduceat(square, np.arange(0, len(square), rate)).max()) / rate)
        has_background = loudest >= 10 ** (BACKGROUND_DB / 10)
        gain = gain_for(max(peak, background_peak) if has_background else peak)

        targets = [to for _, to in speakers] + ([background_to] if has_background else [])
        outs = [
            files.enter_context(sf.SoundFile(str(to), "w", rate, m.channels, subtype="PCM_16", format="WAV"))
            for to in targets
        ]
        for voices, background in read(1):
            for out, samples in zip(outs, [*voices, background]):
                out.write(to_pcm16(samples, gain))
    return Saved(gain, has_background)
