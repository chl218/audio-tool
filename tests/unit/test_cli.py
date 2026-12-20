import os
import shutil
import subprocess
import sys

import pytest
from fakes import InstalledModels

from audio_tool import cli
from audio_tool.cli import main
from audio_tool.common import gpu, model_store


FOR_A_CARD = set(model_store.MANIFESTS) - {"whisper-large-v3-turbo"}
FOR_NO_CARD = set(model_store.MANIFESTS) - {"whisper-large-v3"}


@pytest.fixture
def env(monkeypatch):
    """ffmpeg and both Ollama models are there."""
    state = {"ollama": InstalledModels()}
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr("audio_tool.translate.cli.ollama_client", lambda url: state["ollama"])
    return state


@pytest.mark.parametrize(
    "tool, flag, owner",
    [
        ("transcribe", "--llm", "translate"),
        ("transcribe", "--check", "translate"),
        ("transcribe", "--ollama-url=http://localhost:1", "translate"),
        ("translate", "--realign", "transcribe"),
        ("translate", "--timeline-start", "transcribe"),
        ("decompose-video", "--lyrics", "transcribe"),
    ],
)
def test_flag_of_the_other_tool(tool, flag, owner, capsys):
    assert main([tool, "x", flag]) == 2
    assert f"{flag.split('=')[0]} is a {owner} flag" in capsys.readouterr().err


def test_words_after_two_dashes_are_files_not_flags(capsys):
    assert main(["transcribe", "--", "--llm"]) == 2
    err = capsys.readouterr().err
    assert "translate flag" not in err and "--llm" in err


@pytest.mark.parametrize("tool", ["transcribe", "translate", "decompose-audio", "decompose-speakers", "decompose-video"])
def test_unknown_flag_exits_2(tool, capsys):
    assert main([tool, "x", "--nope"]) == 2
    assert "--nope" in capsys.readouterr().err


@pytest.mark.parametrize("first", ["song.mp3", "--transcribe", "Translate", "--music"])
def test_unknown_first_word_lists_the_tools(first, capsys):
    assert main([first, "x"]) == 2
    err = capsys.readouterr().err
    assert f"'{first}' is not a tool" in err
    assert all(word in err for word in ("transcribe", "translate", "decompose-audio", "decompose-speakers", "decompose-video", "setup", "audio-tool --help"))


@pytest.mark.parametrize("argv", [[], ["--help"], ["-h"]])
def test_top_help_lists_the_tools(argv, capsys):
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert all(word in out for word in ("transcribe", "translate", "decompose-audio", "decompose-speakers", "decompose-video", "setup"))


@pytest.mark.parametrize(
    "tool, flags",
    [
        ("transcribe", "--lyrics --roman --music --lang --realign --no-romaji --cantonese-style --whisper-model "
                       "--out --overwrite --timeline-start --quiet"),
        ("translate", "--translation --music --lang --llm --check --check-llm --ollama-url --out --overwrite "
                      "--lyric-marks --quiet"),
        ("decompose-audio", "--out --overwrite --quiet"),
        ("decompose-speakers", "--lang --timeline-start --out --overwrite --quiet"),
        ("decompose-video", "--out --overwrite --quiet"),
        ("setup", "--verify --whisper-model"),
    ],
)  # fmt: skip
def test_tool_help_lists_its_flags(tool, flags, capsys):
    assert main([tool, "--help"]) == 0
    out = capsys.readouterr().out
    assert [f for f in flags.split() if f not in out] == []


@pytest.mark.parametrize("module", ["cli", "transcribe.cli", "translate.cli", "translate.pipeline", "decompose_video.cli", "decompose_video.pipeline", "decompose_audio.cli", "decompose_audio.pipeline", "decompose_speakers.cli", "decompose_speakers.pipeline", "decompose_speakers.diarize"])
def test_importing_does_not_load_the_engines(module):
    code = (
        f"import sys, audio_tool.{module}; "
        "heavy = [m for m in ('torch', 'faster_whisper', 'huggingface_hub', 'stable_whisper', 'demucs', 'transformers') if m in sys.modules]; "
        "print(heavy); sys.exit(1 if heavy else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_setup_is_a_command_even_with_a_setup_folder_here(monkeypatch, tmp_path):
    (tmp_path / "setup").mkdir()
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(cli, "_setup", lambda args: calls.append(args.verify) or 0)
    assert main(["setup", "--verify"]) == 0
    assert calls == [True]


def test_setup_downloads_only_models_that_fail_verify(monkeypatch, env, capsys):
    downloaded, verified = [], []
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: downloaded.append(name))
    monkeypatch.setattr(model_store, "verify", lambda name: verified.append(name) or (["x"] if name == "htdemucs" else []))
    assert cli.main(["setup"]) == 0
    assert downloaded == ["htdemucs"]
    assert sorted(verified) == sorted(FOR_A_CARD)  # each model hashed once


def test_setup_on_a_good_store_downloads_nothing(monkeypatch, env):
    verified = []
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: pytest.fail("no download"))
    monkeypatch.setattr(model_store, "verify", lambda name: verified.append(name) or [])
    assert cli.main(["setup"]) == 0
    assert sorted(verified) == sorted(FOR_A_CARD)


def test_setup_verify_never_downloads(monkeypatch, env):
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: pytest.fail("no download"))
    monkeypatch.setattr(model_store, "verify", lambda name: ["x"])
    assert cli.main(["setup", "--verify"]) == 2


def test_setup_unexpected_errors_surface(monkeypatch, env):
    monkeypatch.setattr(model_store, "verify", lambda name: ["x"])

    def bug(name, progress=None):
        raise RuntimeError("bug")

    monkeypatch.setattr(model_store, "download", bug)
    with pytest.raises(RuntimeError):
        cli.main(["setup"])


def test_setup_network_errors_are_reported(monkeypatch, env, capsys):
    import httpx

    monkeypatch.setattr(model_store, "verify", lambda name: ["x"])

    def offline(name, progress=None):
        raise httpx.ConnectError("no network")

    monkeypatch.setattr(model_store, "download", offline)
    assert cli.main(["setup"]) == 2
    assert "no network" in capsys.readouterr().err


def test_setup_verify_reports_bad_files(monkeypatch, env, capsys):
    monkeypatch.setattr(model_store, "verify", lambda name: ["model.bin"] if name == "htdemucs" else [])
    assert cli.main(["setup", "--verify"]) == 2
    out = capsys.readouterr()
    assert "model.bin" in out.out + out.err


def test_setup_download_failure_exit_2(monkeypatch, env, capsys):
    monkeypatch.setattr(model_store, "verify", lambda name: ["x"])

    def boom(name, progress=None):
        raise model_store.ModelCorrupt(f"{name}: failed SHA-256 check")

    monkeypatch.setattr(model_store, "download", boom)
    assert cli.main(["setup"]) == 2
    assert "SHA-256" in capsys.readouterr().err


def test_setup_reports_missing_ollama_model(monkeypatch, env, capsys):
    monkeypatch.setattr(model_store, "verify", lambda name: [])
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: None)
    env["ollama"] = InstalledModels("other:1b")
    assert cli.main(["setup"]) == 2
    assert "ollama pull qwen3.5:9b" in capsys.readouterr().err


def test_setup_asks_for_one_ollama_model_only(monkeypatch, env, capsys):
    monkeypatch.setattr(model_store, "verify", lambda name: [])
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: None)
    env["ollama"] = InstalledModels("qwen3.5:9b")
    assert cli.main(["setup"]) == 0
    assert "ollama pull" not in capsys.readouterr().out


def test_setup_ffmpeg_missing_exit_2(monkeypatch, env, capsys):
    monkeypatch.setattr(model_store, "verify", lambda name: [])
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: None)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert cli.main(["setup"]) == 2
    assert "ffmpeg" in capsys.readouterr().err


def test_hf_offline_set_for_setup_verify(env, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setattr(model_store, "verify", lambda name: [])
    cli.main(["setup", "--verify"])
    assert os.environ["HF_HUB_OFFLINE"] == "1"


# ------------------------------------------------------------------ which models setup gets


@pytest.fixture
def store(monkeypatch, env):
    """An empty model store that remembers what was downloaded."""
    downloaded = []
    monkeypatch.setattr(model_store, "verify", lambda name: [] if name in downloaded else ["x"])
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: downloaded.append(name))
    return downloaded


@pytest.mark.parametrize("device, models", [("cuda", FOR_A_CARD), ("cpu", FOR_NO_CARD)])
def test_setup_fetches_the_whisper_model_for_this_pc(monkeypatch, store, device, models):
    monkeypatch.setattr(gpu, "pick_device", lambda: device)
    assert main(["setup"]) == 0
    assert sorted(store) == sorted(models)


def test_setup_can_fetch_a_named_whisper_model(monkeypatch, store):
    monkeypatch.setattr(gpu, "pick_device", lambda: "cpu")
    assert main(["setup", "--whisper-model", "large-v3"]) == 0
    assert sorted(store) == sorted(model_store.MANIFESTS)


def test_setup_refuses_an_unknown_whisper_model(store, capsys):
    assert main(["setup", "--whisper-model", "tiny"]) == 2
    err = capsys.readouterr().err
    assert "tiny" in err and "large-v3-turbo" in err and store == []


def test_setup_verify_checks_the_same_models(monkeypatch, env, capsys):
    monkeypatch.setattr(gpu, "pick_device", lambda: "cpu")
    monkeypatch.setattr(model_store, "verify", lambda name: ["model.bin"] if name == "whisper-large-v3" else [])
    assert main(["setup", "--verify"]) == 0
    assert "large-v3:" not in capsys.readouterr().err
    assert main(["setup", "--verify", "--whisper-model", "large-v3"]) == 2
    assert "audio-tool setup --whisper-model large-v3" in capsys.readouterr().err
