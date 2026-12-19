"""Splits songs into `<stem>.vocals.wav` and `<stem>.music.wav`.

Stages for one song: audio (44.1 kHz stereo into a temporary folder), separate, save. The model
comes in through `separator`, so tests use a stand-in and another model can take its place.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Protocol

from audio_tool.common import audio
from audio_tool.common.batch import finished_file, run_batch
from audio_tool.common.progress import SavedResult, UiLike
from audio_tool.decompose_audio.stems import save_stems

_RATE = 44100  # what the model works at
# The separated vocals are a 32-bit stereo WAV, which holds 4 GB: 3 h 22 min 54 s.
_LONGEST_S = (3 * 60 + 22) * 60.0
_VOCALS, _MUSIC = ".vocals.wav", ".music.wav"


class Separator(Protocol):
    def separate(
        self, wav44: Path, out_dir: Path, on_progress: Callable[[float], None] | None = None
    ) -> Path: ...
    def close(self) -> None: ...


def _hours(minutes: int) -> str:
    return f"{minutes // 60} h {minutes % 60} min"


def _refuse_if_too_long(media: Path, seconds: float | None) -> None:
    if seconds is not None and seconds > _LONGEST_S:
        raise audio.MediaError(
            f"{media.name}: {_hours(math.ceil(seconds / 60))} is too long; "
            f"cut it into parts of at most {_hours(int(_LONGEST_S // 60))}"
        )


def _turned_down(gain: float) -> str:
    if gain >= 1.0:
        return ""
    db = -20 * math.log10(gain)
    amount = f"{db:.1f} dB" if db >= 0.05 else "less than 0.1 dB"
    return f"turned down {amount} to avoid clipping"


def run(
    inputs: list[Path], *, out: Path | None, overwrite: bool, separator: Callable[[], Separator], ui: UiLike
) -> list[SavedResult]:
    engine: list[Separator] = []  # made when the first song needs it, then kept

    def split(media: Path, targets: list[Path]) -> str:
        _refuse_if_too_long(media, audio.duration_if_known(media))
        with tempfile.TemporaryDirectory(prefix="audio-tool-", ignore_cleanup_errors=True) as tmp:
            mix = Path(tmp) / "mix.wav"
            ui.stage(media, "audio")
            # Float, because loud songs decode above full volume and 16-bit would cut that off.
            length, warning = audio.extract_checked(
                media, mix, _RATE, 2, lambda done, total: ui.progress(media, done, total), floating=True
            )
            _refuse_if_too_long(media, length)  # not every file records its length

            def report(seconds: float) -> None:
                ui.progress(media, min(seconds, length), length)

            ui.stage(media, "separate")
            if not engine:
                engine.append(separator())
            vocals = engine[0].separate(mix, Path(tmp) / "separated", report)

            ui.stage(media, "save")
            with ExitStack() as files:
                parts = {t.name.removeprefix(media.stem): files.enter_context(finished_file(t)) for t in targets}
                gain = save_stems(
                    mix, vocals, vocals_to=parts.get(_VOCALS), music_to=parts.get(_MUSIC), on_progress=report
                )
        return "; ".join(note for note in (warning, _turned_down(gain)) if note)

    try:
        return run_batch(
            inputs,
            out=out,
            overwrite=overwrite,
            names=lambda m: [m.stem + _VOCALS, m.stem + _MUSIC],
            work=split,
            ui=ui,
        )
    finally:
        for e in engine:
            e.close()
