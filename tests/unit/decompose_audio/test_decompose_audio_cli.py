import shutil
from pathlib import Path

import pytest

from audio_tool.cli import main
from audio_tool.common import gpu, model_store
from audio_tool.common.progress import SavedResult
from audio_tool.decompose_audio import pipeline

VOCALS_MODEL = "htdemucs_ft-vocals"


@pytest.fixture
def env(monkeypatch, tmp_path):
    """ffmpeg and the vocals model are there; the pipeline is a stand-in that records how it was called."""
    state = {"calls": [], "status": "ok", "raise": None}
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setenv("AUDIO_TOOL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    folder = model_store.model_path(VOCALS_MODEL)  # and no other model
    folder.mkdir(parents=True)
    for name in model_store.MANIFESTS[VOCALS_MODEL].files:
        (folder / name).write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "songs").mkdir()
    for name in ("song.mp3", "songs/a.mp3", "songs/a.vocals.wav", "songs/mv.mp4"):
        (tmp_path / name).write_bytes(b"x")

    def run(inputs, *, out, overwrite, separator, ui):
        state["calls"].append({"inputs": [p.name for p in inputs], "out": out, "overwrite": overwrite})
        state["separator"] = separator
        if state["raise"]:
            raise state["raise"]
        for p in inputs:
            ui.file_start(p, 1, 1)
            ui.stage(p, "separate")
        return [SavedResult(p, state["status"], []) for p in inputs]

    monkeypatch.setattr(pipeline, "run", run)
    state["model"] = folder
    return state


def run(*args):
    return main(["decompose-audio", *args])


def test_flags_reach_the_run_and_no_other_model_is_needed(env):
    assert run("song.mp3") == 0
    assert run("--out", "stems", "song.mp3", "--overwrite") == 0
    assert env["calls"] == [
        {"inputs": ["song.mp3"], "out": None, "overwrite": False},
        {"inputs": ["song.mp3"], "out": Path("stems"), "overwrite": True},
    ]


def test_quiet_hides_the_bar_but_not_the_summary(env, capsys):
    run("song.mp3")
    assert "separate vocals" in capsys.readouterr().err
    run("song.mp3", "--quiet")
    captured = capsys.readouterr()
    assert captured.err == "" and "song.mp3" in captured.out


def test_a_folder_takes_songs_only(env, tmp_path, capsys):
    assert run("songs") == 0
    assert env["calls"][0]["inputs"] == ["a.mp3"]
    (tmp_path / "empty").mkdir()
    assert run("empty") == 2
    assert "no audio files" in capsys.readouterr().err


def test_a_video_can_be_named(env):
    assert run("songs/mv.mp4") == 0


def test_missing_vocals_model_exits_2_before_any_work(env, capsys):
    shutil.rmtree(env["model"])
    assert run("song.mp3") == 2
    err = capsys.readouterr().err
    assert VOCALS_MODEL in err and "audio-tool setup" in err
    assert env["calls"] == []


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_the_separator_gets_the_vocals_model_and_the_device(env, monkeypatch, device):
    from audio_tool.common import separate

    made = []
    monkeypatch.setattr(gpu, "pick_device", lambda: device)
    monkeypatch.setattr(separate, "VocalSeparator", lambda model, device: made.append((model, device)))
    run("song.mp3")
    env["separator"]()
    assert made == [(VOCALS_MODEL, device)]


def test_a_corrupt_model_exits_2(env, monkeypatch, capsys):
    """The stand-in model file fails its SHA-256 when the pipeline asks for the engine."""

    def failing(inputs, *, separator, **kw):
        with pytest.raises(model_store.ModelMissing):
            separator()
        return [SavedResult(p, "failed", [], "no model") for p in inputs]

    monkeypatch.setattr(pipeline, "run", failing)
    assert run("song.mp3") == 2
    assert "audio-tool setup" in capsys.readouterr().err


def test_missing_ffmpeg_exits_2(env, monkeypatch, capsys):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert run("song.mp3") == 2
    assert "ffmpeg" in capsys.readouterr().err and env["calls"] == []


def test_no_files_exits_2_and_mentions_help(env, capsys):
    assert run() == 2
    assert "audio-tool decompose-audio --help" in capsys.readouterr().err


def test_a_missing_file_exits_2(env, capsys):
    assert run("nope.mp3") == 2
    assert "nope.mp3" in capsys.readouterr().err


def test_music_is_a_transcribe_flag(env, capsys):
    assert run("song.mp3", "--music") == 2
    assert "--music is a transcribe flag" in capsys.readouterr().err


@pytest.mark.parametrize("status, code", [("failed", 1), ("skipped", 0)])
def test_exit_code_follows_the_results(env, status, code):
    env["status"] = status
    assert run("song.mp3") == code


def test_ctrl_c_exits_130(env, capsys):
    env["raise"] = KeyboardInterrupt()
    assert run("song.mp3") == 130
    assert "interrupted" in capsys.readouterr().err


def test_nothing_is_fetched_from_the_network(env):
    import os

    run("song.mp3")
    assert os.environ["HF_HUB_OFFLINE"] == "1"
