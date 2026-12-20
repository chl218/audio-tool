"""`audio-tool decompose-speakers`: conversations to one .wav and one .srt per speaker."""

from __future__ import annotations

import os
import re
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
    PROCESSING,
    ToolParser,
    UsageError,
    eprint,
)
from audio_tool.common.config import DEFAULT_TIMELINE_START
from audio_tool.common.preflight import ffmpeg_problem, hinted, model_present, setup_hint
from audio_tool.common.progress import Ui
from audio_tool.common.separate import HTDEMUCS_FT_VOCALS
from audio_tool.common.sources import SONG_INPUTS, InputError, expand_inputs
from audio_tool.common.srt import parse_timeline_start
from audio_tool.common.transcriber import default_whisper
from audio_tool.decompose_speakers.diarize import MAX_SPEAKERS, NEMOTRON

_RAN_ON = {"cuda": "Ran on the NVIDIA card.", "cpu": "Ran on the processor (no NVIDIA card found)."}


def build_parser() -> ToolParser:
    p = ToolParser(
        prog="audio-tool decompose-speakers",
        description="Splits each conversation into one .wav and one .srt per speaker, and the background: "
        "talk.mp3 gives talk.speaker1.wav, talk.speaker1.en.srt and so on, and talk.background.wav. "
        "Every .wav is as long as the recording. It tells up to 8 voices apart; where people talk at once, "
        "all speaker files are silent.",
        examples=[
            "audio-tool decompose-speakers talk.mp3",
            "audio-tool decompose-speakers talks/ --lang ja --out speakers",
            "audio-tool decompose-speakers talk.mp3 --timeline-start 0",
            "audio-tool decompose-speakers talk.mp3 --overwrite --join 2+5 --join 3+4",
        ],
    )
    g = p.add_argument_group(INPUT)
    g.add_argument("files", nargs="*", help="Recordings, patterns such as *.mp3, or folders (their audio files; name a video directly)")
    g = p.add_argument_group(PROCESSING)
    g.add_argument("--lang", metavar="LANG", choices=["auto", "ja", "ko", "zh", "yue", "en"], default="auto", help="Language of every input (yue is Cantonese)")
    g.add_argument("--join", metavar="N+N", action="append", help="Speakers that are the same person, by their numbers from a run without --join. Repeat for more people")
    g = p.add_argument_group(OUTPUT)
    g.add_argument("--out", metavar="DIR", help="Where to write  [default: next to each input]")
    g.add_argument("--overwrite", action="store_true", help="Make everything again and replace the files of an earlier run, instead of skipping that input")
    g.add_argument("--timeline-start", metavar="TIME", default=DEFAULT_TIMELINE_START, help="Added to every SRT time to match a Resolve timeline: HH:MM:SS[.mmm], or 0 to match the .wav files")
    g.add_argument("--quiet", action="store_true", help="Hide progress bars; keep warnings and errors")
    p.add_help_flag(g)
    return p


def _join(values: list[str]) -> tuple[frozenset[int], ...]:
    groups = []
    for value in values:
        if not re.fullmatch(rf"[1-{MAX_SPEAKERS}](\+[1-{MAX_SPEAKERS}])+", value):
            raise UsageError(f"--join: '{value}' is not a list of speaker numbers such as 2+5 (1 to {MAX_SPEAKERS})")
        groups.append([int(n) for n in value.split("+")])
    named = [n for group in groups for n in group]
    for n in named:
        if named.count(n) > 1:
            raise UsageError(f"--join: speaker {n} is named twice; put everyone who is the same person in one --join")
    return tuple(frozenset(g) for g in groups)


def _inputs(files: list[str]) -> list[Path]:
    if not files:
        raise UsageError("no files given (try 'audio-tool decompose-speakers --help')")
    try:
        inputs = expand_inputs(files, SONG_INPUTS)
    except InputError as e:
        raise UsageError(str(e)) from e
    if not inputs:
        raise UsageError("no audio files found in the inputs (name a video directly)")
    return inputs


def _engines(device: gpu.Device, whisper: str, failures: list[Exception]):
    from audio_tool.decompose_speakers.pipeline import Engines

    def separator():
        from audio_tool.common.separate import VocalSeparator

        return VocalSeparator(HTDEMUCS_FT_VOCALS, device)

    def finder():
        from audio_tool.decompose_speakers.diarize import SpeakerFinder

        return SpeakerFinder(device)

    def transcriber():
        from audio_tool.common.transcriber import Transcriber

        return Transcriber(whisper, device)

    return Engines(hinted(separator, failures), hinted(finder, failures), hinted(transcriber, failures))


def run(argv: list[str]) -> int:
    args = build_parser().parse_intermixed_args(argv)
    try:
        timeline_start = parse_timeline_start(args.timeline_start)
    except ValueError as e:
        raise UsageError(f"--timeline-start: {e}") from e
    join = _join(args.join or [])
    inputs = _inputs(args.files)
    if join and len(inputs) > 1:
        raise UsageError("--join takes one recording at a time, as each numbers its own speakers")

    os.environ["HF_HUB_OFFLINE"] = "1"  # only setup may use the network
    problem = ffmpeg_problem()
    if problem:
        eprint(f"error: {problem}")
        return EXIT_USAGE
    device = gpu.pick_device()
    whisper = default_whisper(device)
    for name in (HTDEMUCS_FT_VOCALS, NEMOTRON, whisper):
        if not model_present(name):
            eprint(f"error: model '{name}' is missing; {setup_hint(name, device)}")
            return EXIT_USAGE

    from audio_tool.decompose_speakers import pipeline

    opts = pipeline.Options(
        lang=None if args.lang == "auto" else args.lang,
        timeline_start_s=timeline_start,
        out=Path(args.out) if args.out else None,
        overwrite=args.overwrite,
        join=join,
    )
    ui = Ui(quiet=args.quiet)
    started = time.monotonic()
    model_failures: list[Exception] = []
    try:
        results = pipeline.run(inputs, opts, _engines(device, whisper, model_failures), ui)
    except KeyboardInterrupt:
        ui.close()
        eprint("interrupted")
        return EXIT_INTERRUPTED
    finally:
        ui.close()
    worked = any(r.status != "skipped" for r in results)
    ui.saved_summary(results, time.monotonic() - started, _RAN_ON[device] if worked else "")
    if model_failures:  # a missing or corrupt model is a setup problem, not a bad input
        eprint(f"error: {model_failures[0]}")
        return EXIT_USAGE
    return EXIT_FAILED if any(r.status == "failed" for r in results) else EXIT_OK
