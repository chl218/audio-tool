"""`audio-tool translate`: .srt, .lrc and .txt files to English, through a local Ollama."""

from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import urlparse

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
from audio_tool.common.naming import is_generated
from audio_tool.common.progress import Ui
from audio_tool.common.sources import InputError, InputRules, expand_inputs, is_media
from audio_tool.translate.config import DEFAULT_LLM, DEFAULT_OLLAMA_URL
from audio_tool.translate.ollama_client import OllamaClient, OllamaUnavailable

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_TEXT_EXTS = {".srt", ".lrc", ".txt"}


def build_parser() -> ToolParser:
    p = ToolParser(
        prog="audio-tool translate",
        description="Translates Japanese, Korean or Chinese subtitles and lyrics into English with a local "
        "Ollama model. The result has the same format, lines and times as the input.",
        examples=[
            "audio-tool translate song.ja.srt",
            "audio-tool translate *.lrc --check",
            "audio-tool translate song.ja.srt --translation english.txt --overwrite",
        ],
    )
    g = p.add_argument_group(INPUT)
    g.add_argument("files", nargs="*", help=".srt, .lrc or .txt files, patterns such as *.lrc, or folders (their native .srt files)")
    g = p.add_argument_group(OPTIONAL_INPUT)
    g.add_argument("--translation", metavar="FILE", help="Published English for a single input, used where it matches  [default: song.en.txt or a bilingual song.txt beside it]")
    g = p.add_argument_group(PROCESSING)
    g.add_argument("--music", action="store_true", help="Treat an .srt as a song; .lrc and .txt always are, and so is an .srt with its lyrics beside it")
    g.add_argument("--lang", metavar="LANG", choices=["auto", "ja", "ko", "zh", "yue"], default="auto", help="Language of every input (yue is Cantonese)")
    g.add_argument("--llm", metavar="MODEL", default=DEFAULT_LLM, help="Ollama model that translates")
    g.add_argument("--check", action="store_true", help="Flag doubtful lines in the report")
    g.add_argument("--check-llm", metavar="MODEL", help="Ollama model for --check  [default: same as --llm]")
    g.add_argument("--ollama-url", metavar="URL", default=DEFAULT_OLLAMA_URL, help="Where Ollama runs")
    g = p.add_argument_group(OUTPUT)
    g.add_argument("--out", metavar="DIR", help="Where to write  [default: next to each input]")
    g.add_argument("--overwrite", action="store_true", help="Replace existing English instead of skipping that input")
    g.add_argument("--lyric-marks", metavar="MARKS", choices=["none", "notes", "italic"], default="none", help="Mark sung lines in the .srt of a song with music notes or <i> tags")
    g.add_argument("--quiet", action="store_true", help="Hide progress bars; keep warnings and errors")
    p.add_help_flag(g)
    return p


# ------------------------------------------------------------------ inputs


def _problem(path: Path) -> str | None:
    if is_media(path):
        return "is audio or video; run 'audio-tool transcribe' on it first, then translate the .srt"
    if path.suffix.lower() not in _TEXT_EXTS:
        return "is not a .srt, .lrc or .txt file"
    if is_generated(path):
        return "is a romanized or English track, a published file or a report; give the native subtitles or lyrics instead"
    return None


INPUTS = InputRules(
    what="subtitle or lyrics files",
    problem=_problem,
    in_pattern=lambda p: _problem(p) is None,
    in_folder=lambda p: p.suffix.lower() == ".srt" and not is_generated(p),
)


# ------------------------------------------------------------------ Ollama


def _is_local_url(url: str) -> bool:
    try:
        host = urlparse(url).hostname
    except ValueError:
        return False
    return host is not None and host.lower() in _LOCAL_HOSTS


def ollama_client(url: str) -> OllamaClient:
    return OllamaClient(base_url=url)


def has_model(installed: dict[str, int], name: str) -> bool:
    return name in installed or (":" not in name and f"{name}:latest" in installed)


def _ollama_problem(client: OllamaClient, url: str, models: list[str]) -> str | None:
    try:
        installed = client.list_models()
    except OllamaUnavailable:
        return f"Ollama is not running at {url}. Start it and try again."
    for model in models:
        if not has_model(installed, model):
            return f"Ollama does not have the model {model}. Install it with: ollama pull {model}"
    return None


# ------------------------------------------------------------------ run


def run(argv: list[str]) -> int:
    args = build_parser().parse_intermixed_args(argv)
    if not args.files:
        raise UsageError("no files given (try 'audio-tool translate --help')")
    if args.translation and not Path(args.translation).is_file():
        raise UsageError(f"--translation file not found: {args.translation}")
    try:
        inputs = expand_inputs(args.files, INPUTS)
    except InputError as e:
        raise UsageError(str(e)) from e
    if not inputs:
        raise UsageError("no native .srt files found in the folder (name .lrc and .txt files directly)")
    if args.translation and len(inputs) != 1:
        raise UsageError("--translation works with exactly one input file")

    if not _is_local_url(args.ollama_url):
        eprint(f"warning: --ollama-url {args.ollama_url} is not local; your transcripts and lyrics will leave the machine.")
    client = ollama_client(args.ollama_url)
    problem = _ollama_problem(client, args.ollama_url, [args.llm] + ([args.check_llm] if args.check and args.check_llm else []))
    if problem:
        eprint(f"error: {problem}")
        return EXIT_USAGE

    from audio_tool.translate import pipeline

    opts = pipeline.TranslateOptions(
        music=args.music,
        lang=None if args.lang == "auto" else args.lang,
        translation=Path(args.translation) if args.translation else None,
        out=Path(args.out) if args.out else None,
        overwrite=args.overwrite,
        llm=args.llm,
        check=args.check,
        check_llm=args.check_llm,
        lyric_marks=args.lyric_marks,
    )
    ui = Ui(quiet=args.quiet)
    started = time.monotonic()
    try:
        results = pipeline.run(inputs, opts, client, ui)
    except KeyboardInterrupt:
        ui.close()
        eprint("interrupted")
        return EXIT_INTERRUPTED
    finally:
        ui.close()
    ui.summary(results, time.monotonic() - started)
    return EXIT_FAILED if any(r.status == "failed" for r in results) else EXIT_OK
