"""`audio-tool decompose-audio`: songs to their vocals and their music."""

from __future__ import annotations

import os
import time
from pathlib import Path

from audio_tool.common import gpu
from audio_tool.common.cli_support import (
    EXIT_FAILED,
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_USAGE,
    INPUT,
    OUTPUT,
    ToolParser,
    UsageError,
    eprint,
)
from audio_tool.common.preflight import SETUP_HINT, ffmpeg_problem, hinted, model_present
from audio_tool.common.progress import Ui
from audio_tool.common.separate import HTDEMUCS_FT_VOCALS
from audio_tool.common.sources import SONG_INPUTS, InputError, expand_inputs


def build_parser() -> ToolParser:
    p = ToolParser(
        prog="audio-tool decompose-audio",
        description="Splits each song into its vocals and its music as 16-bit 44.1 kHz stereo .wav files: "
        "song.mp3 gives song.vocals.wav and song.music.wav. The vocals include every voice in the song and its reverb.",
        examples=[
            "audio-tool decompose-audio song.mp3",
            "audio-tool decompose-audio album/ --out stems",
        ],
    )
    g = p.add_argument_group(INPUT)
    g.add_argument("files", nargs="*", help="Songs, patterns such as *.mp3, or folders (their audio files; name a music video directly)")
    g = p.add_argument_group(OUTPUT)
    g.add_argument("--out", metavar="DIR", help="Where to write  [default: next to each input]")
    g.add_argument("--overwrite", action="store_true", help="Replace existing files instead of making only the missing ones")
    g.add_argument("--quiet", action="store_true", help="Hide progress bars; keep warnings and errors")
    p.add_help_flag(g)
    return p


def _inputs(files: list[str]) -> list[Path]:
    if not files:
        raise UsageError("no files given (try 'audio-tool decompose-audio --help')")
    try:
        inputs = expand_inputs(files, SONG_INPUTS)
    except InputError as e:
        raise UsageError(str(e)) from e
    if not inputs:
        raise UsageError("no audio files found in the inputs (name a video directly)")
    return inputs


def _separator():
    from audio_tool.common.separate import VocalSeparator

    return VocalSeparator(HTDEMUCS_FT_VOCALS, device=gpu.pick_device())


def run(argv: list[str]) -> int:
    args = build_parser().parse_intermixed_args(argv)
    inputs = _inputs(args.files)
    os.environ["HF_HUB_OFFLINE"] = "1"  # only setup may use the network
    problem = ffmpeg_problem()
    if problem:
        eprint(f"error: {problem}")
        return EXIT_USAGE
    if not model_present(HTDEMUCS_FT_VOCALS):
        eprint(f"error: model '{HTDEMUCS_FT_VOCALS}' is missing; {SETUP_HINT}")
        return EXIT_USAGE

    from audio_tool.decompose_audio import pipeline

    ui = Ui(quiet=args.quiet)
    started = time.monotonic()
    model_failures: list[Exception] = []
    try:
        results = pipeline.run(
            inputs,
            out=Path(args.out) if args.out else None,
            overwrite=args.overwrite,
            separator=hinted(_separator, model_failures),
            ui=ui,
        )
    except KeyboardInterrupt:
        ui.close()
        eprint("interrupted")
        return EXIT_INTERRUPTED
    finally:
        ui.close()
    ui.saved_summary(results, time.monotonic() - started)
    if model_failures:  # a missing or corrupt model is a setup problem, not a bad input
        eprint(f"error: {model_failures[0]}")
        return EXIT_USAGE
    return EXIT_FAILED if any(r.status == "failed" for r in results) else EXIT_OK
