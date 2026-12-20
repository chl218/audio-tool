import argparse
import importlib
import io
import re
import subprocess
import sys

import pytest
from rich.console import Console

from audio_tool.cli import TOOLS, main
from audio_tool.common.help import render_main_help, render_tool_help

TOOL_NAMES = ["transcribe", "translate", "decompose-audio", "decompose-speakers", "decompose-video"]
FULL = ["Input (required)", "Optional input", "Processing", "Output", "Examples"]
SHORT = ["Input (required)", "Output", "Examples"]
SPEAKERS = ["Input (required)", "Processing", "Output", "Examples"]
BOXES = {
    "transcribe": FULL,
    "translate": FULL,
    "decompose-audio": SHORT,
    "decompose-speakers": SPEAKERS,
    "decompose-video": SHORT,
}
COLOUR = re.compile(r"\x1b\[[\d;]*3[0-7]")


def parser_of(tool):
    return importlib.import_module(f"audio_tool.{tool.replace('-', '_')}.cli").build_parser()


def flags(tool):
    return [a for a in parser_of(tool)._actions if a.option_strings]


def help_text(tool, width, encoding="utf-8", **console):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, errors="strict", newline="")
    parser = parser_of(tool)
    render_tool_help(parser, parser.examples, Console(file=stream, width=width, **console))
    stream.flush()
    return raw.getvalue().decode(encoding)


@pytest.mark.parametrize("tool", TOOL_NAMES)
def test_help_shows_every_flag_with_a_comment_and_default(tool):
    text = help_text(tool, width=100)
    for action in flags(tool):
        assert action.help and action.option_strings[-1] in text
        if action.default not in (None, False, argparse.SUPPRESS):
            assert f"[default: {action.default}]" in text
        for choice in action.choices or ():
            assert choice in text


@pytest.mark.parametrize("tool", TOOL_NAMES)
def test_boxes_come_in_order_and_examples_last(tool):
    text = help_text(tool, width=100, legacy_windows=False)
    titles = BOXES[tool]
    tops = [line for line in text.splitlines() if line.startswith("╭")]
    assert len(tops) == len(titles)
    assert all(title in top for title, top in zip(titles, tops))
    assert f"Usage: audio-tool {tool} <files...> [flags]" in text


@pytest.mark.parametrize("tool", TOOL_NAMES)
def test_examples_are_commands_the_parser_accepts(tool):
    import shlex

    parser = parser_of(tool)
    assert parser.examples
    for example in parser.examples:
        words = shlex.split(example)
        assert words[:2] == ["audio-tool", tool]
        assert parser.parse_intermixed_args(words[2:]).files


@pytest.mark.parametrize("argv", [[], ["--help"], ["-h"]])
def test_main_help_lists_the_tools_with_their_comments(argv, capsys):
    assert main(argv) == 0
    out = capsys.readouterr().out
    for name, comment in [(t.name, t.summary) for t in TOOLS] + [
        ("setup", "Download the models and check ffmpeg and Ollama")
    ]:
        assert re.search(rf"{name} +{re.escape(comment)}", out)
    assert "\x1b" not in out


@pytest.mark.parametrize("tool", [*TOOL_NAMES, "setup"])
def test_tool_help_exits_0_without_colour_when_captured(tool, capsys):
    assert main([tool, "--help"]) == 0
    out = capsys.readouterr().out
    assert f"audio-tool {tool}" in out and "--help" in out
    assert "\x1b" not in out


def test_setup_help_has_one_box(capsys):
    main(["setup", "--help"])
    out = capsys.readouterr().out
    assert len([line for line in out.splitlines() if line.startswith(("╭", "┌"))]) == 1
    assert "--verify" in out and "Examples" not in out


def test_colour_on_a_terminal_unless_no_color(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    terminal = {"force_terminal": True, "color_system": "standard", "legacy_windows": False}
    assert COLOUR.search(help_text("transcribe", 100, **terminal))
    monkeypatch.setenv("NO_COLOR", "1")
    assert not COLOUR.search(help_text("transcribe", 100, **terminal))


@pytest.mark.parametrize("tool", TOOL_NAMES)
def test_a_cp1252_stream_gets_ascii_borders(tool):
    text = help_text(tool, 80, encoding="cp1252")  # a strict stream: anything it cannot encode would raise
    lines = text.splitlines()
    assert any(line.startswith("+-") for line in lines) and any(line.startswith("| ") for line in lines)
    assert text.isascii()


@pytest.mark.parametrize("tool", TOOL_NAMES)
def test_narrow_windows_wrap_inside_the_box(tool):
    lines = help_text(tool, width=60).splitlines()
    assert max(map(len, lines)) <= 60
    assert not any("…" in line for line in lines)  # wrapped, not cut


def test_main_help_fits_a_narrow_window():
    out = io.StringIO()
    render_main_help([("transcribe", "Audio or video to native and romanized subtitles")], "1.0", Console(file=out, width=60))
    assert max(map(len, out.getvalue().splitlines())) <= 60
    assert "audio-tool 1.0" in out.getvalue()


def test_help_does_not_load_the_engines():
    code = (
        "import sys; from audio_tool.cli import main; main([]); main(['transcribe', '--help']); main(['translate', '-h']); main(['decompose-video', '-h']); "
        "main(['decompose-audio', '-h']); main(['decompose-speakers', '-h']); "
        "sys.exit(1 if {'torch', 'faster_whisper', 'demucs', 'stable_whisper', 'transformers'} & set(sys.modules) else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert done.returncode == 0, done.stderr
