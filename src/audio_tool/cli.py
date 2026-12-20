"""Command line entry point: `audio-tool <tool> <files...>` and `audio-tool setup`.

A new tool is a folder with a `cli` module (`build_parser()` and `run(argv)`) and one entry
in TOOLS. Only `audio-tool setup` (without --verify) may use the network.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from dataclasses import dataclass

from audio_tool import __version__
from audio_tool.common.cli_support import (
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_USAGE,
    ToolParser,
    UsageError,
    eprint,
)
from audio_tool.common.gpu import Device


@dataclass(frozen=True)
class Tool:
    name: str
    summary: str
    module: str


TOOLS = (
    Tool("transcribe", "Audio or video to native and romanized subtitles", "audio_tool.transcribe.cli"),
    Tool("translate", "Subtitles or lyrics (.srt .lrc .txt) to English", "audio_tool.translate.cli"),
    Tool("decompose-audio", "Song to its vocals and its music as .wav", "audio_tool.decompose_audio.cli"),
    Tool("decompose-speakers", "Conversation to one .wav and .srt per speaker", "audio_tool.decompose_speakers.cli"),
    Tool("decompose-video", "Video to its audio as a .wav", "audio_tool.decompose_video.cli"),
)
_SETUP = ("setup", "Download the models and check ffmpeg and Ollama")


def _make_streams_safe() -> None:
    """Never crash on file names the console encoding cannot show (cp1252 vs 宇多田)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


# ------------------------------------------------------------------ tools


def _options(tool: Tool) -> set[str]:
    parser = importlib.import_module(tool.module).build_parser()
    return {option for action in parser._actions for option in action.option_strings}


def _refuse_other_tools_flags(tool: Tool, argv: list[str]) -> None:
    """Say which tool a flag belongs to, instead of argparse's "unrecognized arguments"."""
    own = _options(tool)
    for arg in argv:
        if arg == "--":
            return
        flag = arg.split("=")[0]
        if not flag.startswith("--") or flag in own:
            continue
        for other in TOOLS:
            if other != tool and flag in _options(other):
                raise UsageError(f"{flag} is a {other.name} flag; use it with 'audio-tool {other.name}'")


def _run_tool(tool: Tool, argv: list[str]) -> int:
    _refuse_other_tools_flags(tool, argv)
    return importlib.import_module(tool.module).run(argv)


# ------------------------------------------------------------------ setup


def _setup_parser() -> ToolParser:
    p = ToolParser(prog="audio-tool setup", description=f"{_SETUP[1]}.")
    g = p.add_argument_group("Options")
    g.add_argument("--verify", action="store_true", help="Re-check the downloaded files; download nothing")
    g.add_argument("--whisper-model", metavar="NAME", help="Also get this speech recognition model")
    p.add_help_flag(g)
    return p


def _download_progress(name: str):
    last = [-1]

    def report(done: int, total: int) -> None:
        if total:
            pct = done * 100 // total // 10 * 10
            if pct != last[0]:
                last[0] = pct
                print(f"  {name}: {pct}%", flush=True)

    return report


def _models(device: Device, also: str | None) -> list[str]:
    """What setup gets: every model, but of the Whisper ones only this PC's and the one the user named."""
    from audio_tool.common.model_store import MANIFESTS
    from audio_tool.common.preflight import WHISPER_PREFIX
    from audio_tool.common.transcriber import default_whisper

    wanted = {default_whisper(device), also}
    return [name for name in MANIFESTS if not name.startswith(WHISPER_PREFIX) or name in wanted]


def _setup(args: argparse.Namespace) -> int:
    import httpx

    from audio_tool.common import gpu, model_store
    from audio_tool.common.preflight import ffmpeg_problem, named_whisper, setup_hint
    from audio_tool.translate.cli import has_model, ollama_client
    from audio_tool.translate.config import DEFAULT_LLM, DEFAULT_OLLAMA_URL
    from audio_tool.translate.ollama_client import OllamaUnavailable

    also = named_whisper(args.whisper_model) if args.whisper_model is not None else None
    expected = (model_store.ModelCorrupt, model_store.ModelMissing, ValueError, httpx.HTTPError, OSError)
    problems = 0
    problem = ffmpeg_problem()
    if problem:
        eprint(f"error: {problem}")
        problems += 1
    else:
        print("ffmpeg: ok")

    if args.verify:
        os.environ["HF_HUB_OFFLINE"] = "1"
    device = gpu.pick_device()
    for name in _models(device, also):
        try:
            bad = model_store.verify(name)  # hashes the model once
            if bad and args.verify:
                eprint(f"error: {name}: missing or failed SHA-256: {', '.join(bad)}; {setup_hint(name, device)}")
                problems += 1
            elif bad:
                print(f"{name}: downloading (pinned revision, SHA-256 checked)...", flush=True)
                model_store.download(name, _download_progress(name))
                print(f"{name}: ok")
            else:
                print(f"{name}: ok")
        except expected as e:
            eprint(f"error: {name}: {e}")
            problems += 1

    try:
        installed = ollama_client(DEFAULT_OLLAMA_URL).list_models()
    except OllamaUnavailable:
        eprint(f"error: Ollama is not running at {DEFAULT_OLLAMA_URL}. Install and start it from https://ollama.com")
        problems += 1
    else:
        if has_model(installed, DEFAULT_LLM):
            print(f"ollama {DEFAULT_LLM}: ok")
        else:
            eprint(f"error: Ollama does not have {DEFAULT_LLM}. Install it with: ollama pull {DEFAULT_LLM}")
            problems += 1
    return EXIT_USAGE if problems else EXIT_OK


# ------------------------------------------------------------------ entry


def _print_help() -> None:
    from rich.console import Console

    from audio_tool.common.help import render_main_help

    render_main_help([(t.name, t.summary) for t in TOOLS] + [_SETUP], __version__, Console())


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    _make_streams_safe()
    try:
        if not argv or argv[0] in ("-h", "--help"):
            _print_help()
            return EXIT_OK
        first, rest = argv[0], argv[1:]
        if first == "--version":
            print(f"audio-tool {__version__}")
            return EXIT_OK
        if first == "setup":
            return _setup(_setup_parser().parse_args(rest))
        for tool in TOOLS:
            if first == tool.name:
                return _run_tool(tool, rest)
        names = ", ".join([t.name for t in TOOLS] + [_SETUP[0]])
        raise UsageError(f"'{first}' is not a tool. Tools: {names} (try 'audio-tool --help')")
    except UsageError as e:
        eprint(f"audio-tool: error: {e}")
        return EXIT_USAGE
    except KeyboardInterrupt:
        eprint("interrupted")
        return EXIT_INTERRUPTED
    except SystemExit as e:  # argparse leaves this way after --help
        return e.code if isinstance(e.code, int) else EXIT_OK
