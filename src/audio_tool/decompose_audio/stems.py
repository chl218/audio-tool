"""Writes a song's vocals and its music, which is the song minus the vocals, as 16-bit WAV files.

numpy and soundfile are imported only when used.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

_BLOCK = 44100 * 60  # samples read at a time
_STEPS = 32768  # 16-bit steps in full volume
_LOUDEST = (_STEPS - 1) / _STEPS


def save_stems(
    mix: Path,
    vocals: Path,
    *,
    vocals_to: Path | None,
    music_to: Path | None,
    on_progress: Callable[[float], None] | None = None,
) -> float:
    """Write the vocals, the music, or both; return the gain used on them.

    The gain is 1.0 unless one of the two would exceed full volume. Both then get the same gain, so
    they still add up to the song. It is worked out from both even if only one is written, so a
    file made later matches the other one.
    """
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(str(mix)) as m, sf.SoundFile(str(vocals)) as v, ExitStack() as files:
        if m.frames != v.frames:
            raise ValueError(f"the vocals and the song differ in length ({v.frames} and {m.frames} samples)")

        def read(number: int) -> Iterator[tuple[Any, Any]]:
            """(vocals, music) block by block; pass `number` 0 or 1 of two."""
            m.seek(0)
            v.seek(0)
            done = 0
            while len(song := m.read(_BLOCK, dtype="float64", always_2d=True)):
                voice = v.read(len(song), dtype="float64", always_2d=True)
                yield voice, song - voice
                done += len(song)
                if on_progress is not None:
                    on_progress((number * m.frames + done) / 2 / m.samplerate)

        peak = max((float(np.abs(stem).max()) for pair in read(0) for stem in pair), default=0.0)
        gain = _LOUDEST / peak if peak > _LOUDEST else 1.0
        outs = [
            to and files.enter_context(
                # The format is named because the path may end in .part.
                sf.SoundFile(str(to), "w", m.samplerate, m.channels, subtype="PCM_16", format="WAV")
            )
            for to in (vocals_to, music_to)
        ]
        for pair in read(1):
            for stem, out in zip(pair, outs):
                if out is not None:
                    out.write(np.clip(np.rint(stem * gain * _STEPS), -_STEPS, _STEPS - 1).astype("int16"))
    return gain
