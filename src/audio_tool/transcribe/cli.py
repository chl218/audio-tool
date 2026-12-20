"""`audio-tool transcribe`: media files to native and romanized SRTs.

Heavy imports (torch, faster-whisper, huggingface_hub) stay inside functions, so help is
fast. A run forces Hugging Face offline mode before any of them is imported.
"""

from __future__ import annotations

import argparse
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
    OPTIONAL_INPUT,
    OUTPUT,
    PROCESSING,
    ToolParser,
    UsageError,
    eprint,
)
from audio_tool.common.config import DEFAULT_TIMELINE_START
from audio_tool.common.preflight import (
    WHISPER_PREFIX,
    ffmpeg_problem,
    hinted,
    model_present,
    named_whisper,
    setup_hint,
)
from audio_tool.common.progress import Ui
from audio_tool.common.separate import HTDEMUCS
from audio_tool.common.sources import InputError, expand_inputs, find_sidecars
from audio_tool.common.srt import parse_timeline_start
from audio_tool.common.transcriber import WHISPER_LARGE, default_whisper


def build_parser() -> ToolParser:
    p = ToolParser(
        prog="audio-tool transcribe",
        description="Turns songs and speech (Japanese, Korean, Chinese, English) into subtitles: "
        "one SRT in the original script and one romanized. English comes from 'audio-tool translate'.",
        examples=[
            "audio-tool transcribe song.mp3 --music",
            "audio-tool transcribe song.mp3 --lyrics song.lrc --realign",
            "audio-tool transcribe talks/ --lang ja --out subs",
        ],
    )
    g = p.add_argument_group(INPUT)
    g.add_argument("files", nargs="*", help="Audio or video files, patterns such as *.mp3, or folders")
    g = p.add_argument_group(OPTIONAL_INPUT)
    g.add_argument("--lyrics", metavar="FILE", help="Lyrics (.txt or .lrc) for a single input; implies --music  [default: song.lrc or song.txt beside it]")
    g.add_argument("--roman", metavar="FILE", help="Published romanization for a single input with lyrics  [default: song.roman.txt beside it]")
    g = p.add_argument_group(PROCESSING)
    g.add_argument("--music", action="store_true", help="Song mode: isolates the vocals first, captions follow sung lines")
    g.add_argument("--lang", metavar="LANG", choices=["auto", "ja", "ko", "zh", "yue", "en"], default="auto", help="Language of every input (yue is Cantonese)")
    g.add_argument("--realign", action="store_true", help="Re-time .lrc lyrics against the audio instead of using their times")
    g.add_argument("--no-romaji", action="store_true", help="Skip the romanized track")
    g.add_argument("--cantonese-style", metavar="STYLE", choices=["yale", "jyutping"], default="yale", help="Cantonese romanization")
    g.add_argument("--whisper-model", metavar="NAME", help="Speech recognition model  [default: large-v3, or large-v3-turbo without an NVIDIA card]")
    g = p.add_argument_group(OUTPUT)
    g.add_argument("--out", metavar="DIR", help="Where to write  [default: next to each input]")
    g.add_argument("--overwrite", action="store_true", help="Replace existing tracks instead of skipping that input")
    g.add_argument("--timeline-start", metavar="TIME", default=DEFAULT_TIMELINE_START, help="Added to every SRT time to match a Resolve timeline: HH:MM:SS[.mmm] or 0")
    g.add_argument("--quiet", action="store_true", help="Hide progress bars; keep warnings and errors")
    p.add_help_flag(g)
    return p


# ------------------------------------------------------------------ checks


def _music_possible(args: argparse.Namespace, inputs: list[Path]) -> bool:
    return bool(args.music or args.lyrics or any(find_sidecars(m).lyrics for m in inputs))


# ------------------------------------------------------------------ engines


def _build_engines(
    failures: list[Exception] | None = None, whisper: str = WHISPER_LARGE, device: gpu.Device = "cuda"
):
    failures = [] if failures is None else failures
    from audio_tool.common import audio
    from audio_tool.transcribe.pipeline import Engines

    def transcriber():
        from audio_tool.common.transcriber import Transcriber

        return Transcriber(whisper, device)

    def separator():
        from audio_tool.common.separate import VocalSeparator

        return VocalSeparator(device=device)

    def energy(path: Path):
        from audio_tool.transcribe.energy import VocalEnergy

        return VocalEnergy(path)  # callable as (start, end) -> dBFS, and has onsets()

    return Engines(
        transcriber_factory=hinted(transcriber, failures, setup_hint(whisper, device)),
        separator_factory=hinted(separator, failures),
        energy_factory=energy,
        audio=audio,
    )


# ------------------------------------------------------------------ run


def _inputs(args: argparse.Namespace) -> list[Path]:
    """The media files to run, with every single-input flag checked."""
    if not args.files:
        raise UsageError("no files given (try 'audio-tool transcribe --help')")
    single = [(flag, Path(v)) for flag, v in (("--lyrics", args.lyrics), ("--roman", args.roman)) if v]
    for flag, path in single:
        if not path.is_file():
            raise UsageError(f"{flag} file not found: {path}")
    try:
        inputs = expand_inputs(args.files)
    except InputError as e:
        raise UsageError(str(e)) from e
    if single and len(inputs) != 1:
        raise UsageError(f"{single[0][0]} works with exactly one input file")
    if not inputs:
        raise UsageError("no media files found in the inputs")
    return inputs


def run(argv: list[str]) -> int:
    args = build_parser().parse_intermixed_args(argv)
    named = named_whisper(args.whisper_model) if args.whisper_model is not None else None
    try:
        timeline_start = parse_timeline_start(args.timeline_start)
    except ValueError as e:
        raise UsageError(f"--timeline-start: {e}") from e
    inputs = _inputs(args)

    os.environ["HF_HUB_OFFLINE"] = "1"  # before anything imports faster-whisper or huggingface_hub
    problem = ffmpeg_problem()
    if problem:
        eprint(f"error: {problem}")
        return EXIT_USAGE
    device = gpu.pick_device()
    whisper = named or default_whisper(device)
    for name in [whisper] + ([HTDEMUCS] if _music_possible(args, inputs) else []):
        if not model_present(name):
            eprint(f"error: model '{name}' is missing; {setup_hint(name, device)}")
            return EXIT_USAGE

    from audio_tool.transcribe import pipeline

    opts = pipeline.RunOptions(
        music=args.music,
        lyrics=Path(args.lyrics) if args.lyrics else None,
        roman=Path(args.roman) if args.roman else None,
        realign=args.realign,
        lang=None if args.lang == "auto" else args.lang,
        cantonese_style=args.cantonese_style,
        out=Path(args.out) if args.out else None,
        no_romaji=args.no_romaji,
        whisper_model=whisper.removeprefix(WHISPER_PREFIX),
        overwrite=args.overwrite,
        quiet=args.quiet,
        timeline_start_s=timeline_start,
    )
    ui = Ui(quiet=args.quiet)
    started = time.monotonic()
    model_failures: list[Exception] = []
    try:
        results = pipeline.run(inputs, opts, _build_engines(model_failures, whisper, device), ui)
    except KeyboardInterrupt:
        ui.close()
        eprint("interrupted")
        return EXIT_INTERRUPTED
    finally:
        ui.close()
    ui.summary(results, time.monotonic() - started)
    if model_failures:  # a missing or corrupt model is a setup problem, not a bad input
        eprint(f"error: {model_failures[0]}")
        return EXIT_USAGE
    return EXIT_FAILED if any(r.status == "failed" for r in results) else EXIT_OK
