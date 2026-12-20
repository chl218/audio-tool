import os
import shutil
from pathlib import Path

import pytest

from audio_tool.cli import main
from audio_tool.common import gpu, model_store
from audio_tool.common.progress import SavedResult
from audio_tool.decompose_speakers import cli, pipeline

VOCALS, SPEAKERS, LARGE, TURBO = "htdemucs_ft-vocals", "nemotron-3-diarization", "whisper-large-v3", "whisper-large-v3-turbo"


@pytest.fixture
def env(monkeypatch, tmp_path):
    """ffmpeg and the three models a PC with a card needs; the pipeline is a stand-in that records its calls."""
    state = {"calls": [], "status": "ok", "raise": None, "home": tmp_path / "home"}
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setenv("AUDIO_TOOL_HOME", str(state["home"]))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    for model in (VOCALS, SPEAKERS, LARGE):
        _install(model)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "talks").mkdir()
    for name in ("talk.mp3", "talks/a.mp3", "talks/a.speaker1.wav", "talks/a.background.wav", "talks/mv.mp4"):
        (tmp_path / name).write_bytes(b"x")

    def run(inputs, opts, engines, ui):
        state["calls"].append(([p.name for p in inputs], opts))
        state["engines"] = engines
        if state["raise"]:
            raise state["raise"]
        for p in inputs:
            ui.file_start(p, 1, 1)
            ui.stage(p, "speakers")
        return [SavedResult(p, state["status"], []) for p in inputs]

    monkeypatch.setattr(pipeline, "run", run)
    return state


def _install(model):
    folder = model_store.model_path(model)
    folder.mkdir(parents=True)
    for name in model_store.MANIFESTS[model].files:
        (folder / name).write_bytes(b"x")


def run(*args):
    return main(["decompose-speakers", *args])


# ------------------------------------------------------------------ flags


def test_the_flags():
    flags = {f for a in cli.build_parser()._actions for f in a.option_strings if f.startswith("--")}
    assert flags == {"--lang", "--join", "--timeline-start", "--out", "--overwrite", "--quiet", "--help"}


def test_defaults(env):
    assert run("talk.mp3") == 0
    [(inputs, opts)] = env["calls"]
    assert inputs == ["talk.mp3"]
    assert opts == pipeline.Options(lang=None, timeline_start_s=3600.0, out=None, overwrite=False, join=())


def test_flags_reach_the_run(env):
    assert run("--lang", "ja", "talk.mp3", "--timeline-start", "0", "--out", "parts", "--overwrite") == 0
    assert env["calls"][0][1] == pipeline.Options(lang="ja", timeline_start_s=0.0, out=Path("parts"), overwrite=True)
    assert run("talk.mp3", "--lang", "auto") == 0
    assert env["calls"][1][1].lang is None


@pytest.mark.parametrize(
    "args, message",
    [
        (["talk.mp3", "--timeline-start", "soon"], "--timeline-start"),
        ([], "audio-tool decompose-speakers --help"),
        (["nope.mp3"], "nope.mp3"),
        (["empty"], "no audio files"),
        (["talk.mp3", "--lang", "fr"], "--lang"),
        (["talk.mp3", "--join", "2"], "--join: '2'"),
        (["talk.mp3", "--join", "2+x"], "--join: '2+x'"),
        (["talk.mp3", "--join", "0+2"], "--join: '0+2'"),
        (["talk.mp3", "--join", "2+9"], "--join: '2+9'"),
        (["talk.mp3", "--join", "2+2"], "speaker 2 is named twice"),
        (["talk.mp3", "--join", "2+5", "--join", "5+6"], "speaker 5 is named twice"),
        (["talk.mp3", "talks", "--join", "2+5"], "one recording at a time"),
        (["talk.mp3", "--music"], "--music is a transcribe flag"),
    ],
)
def test_a_wrong_command_line_exits_2(env, monkeypatch, tmp_path, capsys, args, message):
    monkeypatch.setattr(gpu, "pick_device", lambda: pytest.fail("looked for a card"))
    (tmp_path / "empty").mkdir()
    assert run(*args) == 2
    assert message in capsys.readouterr().err and env["calls"] == []


def test_join_reaches_the_run(env):
    assert run("talk.mp3", "--join", "2+5", "--join", "3+4+6") == 0
    assert env["calls"][0][1].join == (frozenset({2, 5}), frozenset({3, 4, 6}))


def test_help_shows_no_empty_default(capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--help"])
    assert "[]" not in capsys.readouterr().out


def test_a_folder_takes_recordings_only(env):
    assert run("talks") == 0
    assert env["calls"][0][0] == ["a.mp3"]
    assert run("talks/mv.mp4") == 0  # a video can be named


def test_quiet_hides_the_bar_but_not_the_summary(env, capsys):
    run("talk.mp3")
    assert "find speakers" in capsys.readouterr().err
    run("talk.mp3", "--quiet")
    captured = capsys.readouterr()
    assert captured.err == "" and "talk.mp3" in captured.out


# ------------------------------------------------------------------ models and device


@pytest.mark.parametrize("missing", [VOCALS, SPEAKERS, LARGE])
def test_a_missing_model_exits_2_before_any_work(env, capsys, missing):
    shutil.rmtree(model_store.model_path(missing))
    assert run("talk.mp3") == 2
    err = capsys.readouterr().err
    assert f"'{missing}' is missing" in err and "audio-tool setup" in err and env["calls"] == []


def test_without_a_card_turbo_is_needed_instead(env, monkeypatch, capsys):
    monkeypatch.setattr(gpu, "pick_device", lambda: "cpu")
    assert run("talk.mp3") == 2
    assert f"'{TURBO}' is missing; run 'audio-tool setup'\n" in capsys.readouterr().err
    _install(TURBO)
    shutil.rmtree(model_store.model_path(LARGE))
    assert run("talk.mp3") == 0


@pytest.mark.parametrize("device, whisper", [("cuda", LARGE), ("cpu", TURBO)])
def test_the_engines_get_their_model_and_the_device(env, monkeypatch, device, whisper):
    made = []
    for path in (
        "audio_tool.common.separate.VocalSeparator",
        "audio_tool.decompose_speakers.diarize.SpeakerFinder",
        "audio_tool.common.transcriber.Transcriber",
    ):
        monkeypatch.setattr(path, lambda *a, name=path.rpartition(".")[2]: made.append((name, *a)))
    monkeypatch.setattr(gpu, "pick_device", lambda: device)
    if whisper == TURBO:
        _install(TURBO)
    run("talk.mp3")
    for make in (env["engines"].separator, env["engines"].finder, env["engines"].transcriber):
        make()
    assert made == [("VocalSeparator", VOCALS, device), ("SpeakerFinder", device), ("Transcriber", whisper, device)]


def test_a_damaged_model_exits_2(env, monkeypatch, capsys):
    """The stand-in model files fail their SHA-256 when the pipeline asks for the engine."""

    def failing(inputs, opts, engines, ui):
        with pytest.raises(model_store.ModelMissing):
            engines.finder()
        return [SavedResult(p, "failed", [], "no model") for p in inputs]

    monkeypatch.setattr(pipeline, "run", failing)
    assert run("talk.mp3") == 2
    assert "audio-tool setup" in capsys.readouterr().err


def test_missing_ffmpeg_exits_2(env, monkeypatch, capsys):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert run("talk.mp3") == 2
    assert "ffmpeg" in capsys.readouterr().err and env["calls"] == []


# ------------------------------------------------------------------ results


@pytest.mark.parametrize(
    "device, note", [("cuda", "Ran on the NVIDIA card."), ("cpu", "Ran on the processor (no NVIDIA card found).")]
)
def test_the_summary_says_what_it_ran_on(env, monkeypatch, capsys, device, note):
    monkeypatch.setattr(gpu, "pick_device", lambda: device)
    if device == "cpu":
        _install(TURBO)
    run("talk.mp3")
    last = " ".join(capsys.readouterr().out.split("1 file(s)")[1].split())
    assert last.endswith(note)
    env["status"] = "skipped"
    run("talk.mp3")
    assert "Ran on" not in capsys.readouterr().out  # nothing ran


@pytest.mark.parametrize("status, code", [("failed", 1), ("skipped", 0)])
def test_exit_code_follows_the_results(env, status, code):
    env["status"] = status
    assert run("talk.mp3") == code


def test_ctrl_c_exits_130(env, capsys):
    env["raise"] = KeyboardInterrupt()
    assert run("talk.mp3") == 130
    assert "interrupted" in capsys.readouterr().err


def test_nothing_is_fetched_from_the_network(env):
    run("talk.mp3")
    assert os.environ["HF_HUB_OFFLINE"] == "1"
