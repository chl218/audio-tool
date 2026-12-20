import os
import shutil
from pathlib import Path

import pytest

from audio_tool.cli import main
from audio_tool.common import gpu, model_store
from audio_tool.common.models import TrackKind
from audio_tool.common.progress import FileResult
from audio_tool.transcribe import cli


def _result(media, status="ok"):
    return FileResult(Path(media), status, "ja", {TrackKind.NATIVE: "lrc"}, 4, 0, "" if status != "failed" else "boom")


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Everything present and healthy; pipeline.run replaced by a recorder."""
    state = {"missing_models": set(), "runs": [], "status": "ok"}
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(cli, "model_present", lambda name: name not in state["missing_models"])

    def fake_run(inputs, opts, engines, ui):
        state["runs"].append((inputs, opts, engines))
        return [_result(m, state["status"]) for m in inputs]

    monkeypatch.setattr("audio_tool.transcribe.pipeline.run", fake_run)
    media = tmp_path / "song.mp3"
    media.write_bytes(b"x")
    state["media"] = media
    return state


def run(*args):
    return main(["transcribe", *map(str, args)])


def test_lyrics_flag_with_multiple_inputs_is_usage_error(env, tmp_path, capsys):
    b = tmp_path / "b.mp3"
    b.write_bytes(b"x")
    lyr = tmp_path / "l.txt"
    lyr.write_text("hi", encoding="utf-8")
    assert run(env["media"], b, "--lyrics", lyr) == 2
    assert "--lyrics" in capsys.readouterr().err
    assert env["runs"] == []


def test_missing_lyrics_file_is_usage_error(env, tmp_path, capsys):
    assert run(env["media"], "--lyrics", tmp_path / "nope.txt") == 2
    assert "nope.txt" in capsys.readouterr().err
    assert env["runs"] == []


def test_missing_model_exit_2_says_run_setup(env, capsys):
    env["missing_models"].add("whisper-large-v3")
    assert run(env["media"]) == 2
    assert "audio-tool setup" in capsys.readouterr().err
    assert env["runs"] == []


def test_demucs_needed_only_when_music_possible(env, tmp_path, capsys):
    env["missing_models"].add("htdemucs")
    assert run(env["media"]) == 0
    assert run(env["media"], "--music") == 2
    assert "audio-tool setup" in capsys.readouterr().err
    (tmp_path / "song.lrc").write_text("[00:01.00]hi", encoding="utf-8")
    assert run(env["media"]) == 2  # a matching lyrics file implies music


def test_missing_ffmpeg_exit_2(env, monkeypatch, capsys):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert run(env["media"]) == 2
    assert "ffmpeg" in capsys.readouterr().err


def test_ollama_is_never_contacted(env, monkeypatch):
    import httpx

    monkeypatch.setattr(httpx.Client, "send", lambda *a, **k: pytest.fail("transcribe used the network"))
    monkeypatch.setattr("audio_tool.translate.cli.ollama_client", lambda url: pytest.fail("no Ollama"))
    assert run(env["media"]) == 0


def test_unknown_whisper_model_is_usage_error(env, capsys):
    assert run(env["media"], "--whisper-model", "tiny") == 2
    assert "tiny" in capsys.readouterr().err


def test_no_files_exits_2_and_mentions_help(env, capsys):
    assert run() == 2
    assert "audio-tool transcribe --help" in capsys.readouterr().err


def test_missing_input_exit_2(env, tmp_path, capsys):
    assert run(tmp_path / "nope.mp3") == 2
    assert "nope.mp3" in capsys.readouterr().err


def test_exit_1_when_any_file_failed(env):
    env["status"] = "failed"
    assert run(env["media"]) == 1


def test_skipped_files_exit_0(env):
    env["status"] = "skipped"
    assert run(env["media"]) == 0


def test_every_flag_reaches_run_options(env, tmp_path):
    lyrics, roman = tmp_path / "l.txt", tmp_path / "r.txt"
    lyrics.write_text("hi", encoding="utf-8")
    roman.write_text("hi", encoding="utf-8")
    assert run(
        "--lyrics", lyrics, "--roman", roman, "--music", env["media"], "--lang", "yue", "--realign", "--no-romaji",
        "--cantonese-style", "jyutping", "--whisper-model", "large-v3", "--out", tmp_path / "o", "--overwrite",
        "--timeline-start", "0", "--quiet",
    ) == 0  # fmt: skip
    inputs, opts, _ = env["runs"][0]
    assert inputs == [env["media"]]
    assert (opts.lyrics, opts.roman, opts.out) == (lyrics, roman, tmp_path / "o")
    assert (opts.lang, opts.cantonese_style, opts.whisper_model, opts.timeline_start_s) == ("yue", "jyutping", "large-v3", 0.0)
    assert opts.music and opts.realign and opts.no_romaji and opts.overwrite and opts.quiet


def test_files_and_flags_mix_in_any_order(env, tmp_path):
    b = tmp_path / "b.mp3"
    b.write_bytes(b"x")
    assert run(env["media"], "--music", b, "--lang", "ko") == 0
    inputs, opts, _ = env["runs"][0]
    assert inputs == sorted([env["media"], b]) and opts.music and opts.lang == "ko"


def test_flags_are_not_abbreviated(env):
    assert run(env["media"], "--over") == 2


def test_lang_auto_means_none(env):
    run(env["media"], "--lang", "auto")
    assert env["runs"][0][1].lang is None


def test_hf_offline_set_for_runs(env, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    run(env["media"])
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_ctrl_c_exits_130(env, monkeypatch, capsys):
    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr("audio_tool.transcribe.pipeline.run", interrupted)
    assert run(env["media"]) == 130
    assert "interrupted" in capsys.readouterr().err


def test_model_failure_during_run_exits_2(env, monkeypatch, capsys):
    calls = []

    def missing(*a, **k):
        calls.append(1)
        raise model_store.ModelMissing("Run 'audio-tool setup' \u2014 whisper-large-v3 not found")

    monkeypatch.setattr("audio_tool.common.transcriber.Transcriber", missing)

    def run_two_files(inputs, opts, engines, ui):
        out = []
        for m in inputs * 2:
            try:
                engines.transcriber_factory()
            except model_store.ModelMissing as e:
                out.append(FileResult(m, "failed", None, {}, 0, 0, f"native: {e}"))
        return out

    monkeypatch.setattr("audio_tool.transcribe.pipeline.run", run_two_files)
    assert run(env["media"]) == 2
    assert len(calls) == 1
    assert "audio-tool setup" in capsys.readouterr().err


def test_energy_factory_returns_a_callable_over_time_spans(monkeypatch):
    class FakeEnergy:
        def __init__(self, path):
            self.path = path

        def __call__(self, start, end):
            return -12.5

    monkeypatch.setattr("audio_tool.transcribe.energy.VocalEnergy", FakeEnergy)
    energy = cli._build_engines().energy_factory(Path("vocals.wav"))
    assert energy(1.0, 2.0) == -12.5  # the pipeline and guard call energy(start, end)


def test_timeline_start_defaults_to_one_hour(env):
    run(env["media"])
    assert env["runs"][0][1].timeline_start_s == 3600.0


def test_timeline_start_zero_and_custom(env):
    run(env["media"], "--timeline-start", "0")
    run(env["media"], "--timeline-start", "00:00:10.5")
    assert [r[1].timeline_start_s for r in env["runs"]] == [0.0, 10.5]


@pytest.mark.parametrize("bad", ["01:00:00:00", "soon", "25:61:00"])
def test_bad_timeline_start_is_usage_error(env, capsys, bad):
    assert run(env["media"], "--timeline-start", bad) == 2
    assert "--timeline-start" in capsys.readouterr().err
    assert env["runs"] == []


# ------------------------------------------------------------------ with and without an NVIDIA card


def _only_in_store(env, *names):
    env["missing_models"].update(set(model_store.MANIFESTS) - set(names))


def _built(env, monkeypatch):
    """Build the engines of the last run with stand-ins: ([Transcriber arguments], [VocalSeparator arguments])."""
    heard, split = [], []
    monkeypatch.setattr("audio_tool.common.transcriber.Transcriber", lambda *a, **kw: heard.append((a, kw)))
    monkeypatch.setattr("audio_tool.common.separate.VocalSeparator", lambda *a, **kw: split.append((a, kw)))
    engines = env["runs"][-1][2]
    engines.transcriber_factory()
    engines.separator_factory()
    return heard, split


def test_without_a_card_transcribe_uses_turbo(env, monkeypatch):
    monkeypatch.setattr(gpu, "pick_device", lambda: "cpu")
    _only_in_store(env, "whisper-large-v3-turbo")
    assert run(env["media"]) == 0
    assert env["runs"][0][1].whisper_model == "large-v3-turbo"
    assert _built(env, monkeypatch)[0] == [(("whisper-large-v3-turbo", "cpu"), {})]


def test_with_a_card_transcribe_uses_large_v3(env, monkeypatch):
    _only_in_store(env, "whisper-large-v3")
    assert run(env["media"]) == 0
    assert env["runs"][0][1].whisper_model == "large-v3"
    assert _built(env, monkeypatch)[0] == [(("whisper-large-v3", "cuda"), {})]


def test_a_named_model_wins_without_a_card(env, monkeypatch):
    monkeypatch.setattr(gpu, "pick_device", lambda: "cpu")
    _only_in_store(env, "whisper-large-v3")
    assert run(env["media"], "--whisper-model", "large-v3") == 0
    assert _built(env, monkeypatch)[0] == [(("whisper-large-v3", "cpu"), {})]


def test_missing_named_model_says_how_to_get_it(env, monkeypatch, capsys):
    monkeypatch.setattr(gpu, "pick_device", lambda: "cpu")
    _only_in_store(env, "whisper-large-v3-turbo")
    assert run(env["media"], "--whisper-model", "large-v3") == 2
    assert "audio-tool setup --whisper-model large-v3" in capsys.readouterr().err
    assert env["runs"] == []


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_the_separator_gets_the_device(env, monkeypatch, device):
    monkeypatch.setattr(gpu, "pick_device", lambda: device)
    assert run(env["media"], "--music") == 0
    assert _built(env, monkeypatch)[1] == [((), {"device": device})]


def test_a_wrong_command_line_does_not_look_for_a_card(env, monkeypatch):
    """Asking torch takes seconds, so help and mistakes must not wait for it."""
    monkeypatch.setattr(gpu, "pick_device", lambda: pytest.fail("looked for a card"))
    assert run("--help") == 0
    assert run() == 2
    assert run(env["media"], "--whisper-model", "tiny") == 2
    assert run(env["media"], "--timeline-start", "soon") == 2
