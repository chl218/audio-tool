from pathlib import Path

import pytest
from fakes import InstalledModels

from audio_tool.cli import main
from audio_tool.common.models import TrackKind
from audio_tool.common.progress import FileResult
from audio_tool.translate import cli


def _result(path, status="ok"):
    return FileResult(Path(path), status, "ja", {TrackKind.EN: "generated"}, 4, 0, "")


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Ollama healthy, nothing else installed; pipeline.run replaced by a recorder."""
    state = {"ollama": InstalledModels(), "urls": [], "runs": [], "status": "ok"}
    monkeypatch.setattr("shutil.which", lambda name: None)  # no ffmpeg
    monkeypatch.setattr("audio_tool.transcribe.cli.model_present", lambda name: False)

    def client(url):
        state["urls"].append(url)
        return state["ollama"]

    monkeypatch.setattr(cli, "ollama_client", client)

    def fake_run(inputs, opts, client, ui):
        state["runs"].append((inputs, opts))
        return [_result(p, state["status"]) for p in inputs]

    monkeypatch.setattr("audio_tool.translate.pipeline.run", fake_run)
    srt = tmp_path / "song.ja.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n", encoding="utf-8")
    state["srt"] = srt
    return state


def run(*args):
    return main(["translate", *map(str, args)])


def test_runs_without_ffmpeg_or_transcription_models(env):
    assert run(env["srt"]) == 0
    assert env["runs"][0][0] == [env["srt"]]


def test_every_flag_reaches_the_options(env, tmp_path):
    english = tmp_path / "english.txt"
    english.write_text("Hello", encoding="utf-8")
    env["ollama"] = InstalledModels("a:1", "b:2")
    assert run(
        "--translation", english, "--music", env["srt"], "--lang", "yue", "--llm", "a:1", "--check", "--check-llm", "b:2",
        "--ollama-url", "http://localhost:9999", "--out", tmp_path / "o", "--overwrite", "--lyric-marks", "italic", "--quiet",
    ) == 0  # fmt: skip
    [(inputs, opts)] = env["runs"]
    assert inputs == [env["srt"]] and env["urls"] == ["http://localhost:9999"]
    assert (opts.translation, opts.out, opts.lang) == (english, tmp_path / "o", "yue")
    assert (opts.llm, opts.check_llm, opts.lyric_marks) == ("a:1", "b:2", "italic")
    assert opts.music and opts.check and opts.overwrite


def test_defaults(env):
    run(env["srt"])
    opts = env["runs"][0][1]
    assert (opts.llm, opts.check_llm, opts.lyric_marks, opts.lang) == ("qwen3.5:9b", None, "none", None)
    assert env["urls"] == ["http://localhost:11434"]
    assert not (opts.check or opts.music or opts.overwrite)


def test_files_and_flags_mix_in_any_order(env, tmp_path):
    lrc = tmp_path / "other.lrc"
    lrc.write_text("[00:01.00]こんにちは", encoding="utf-8")
    assert run(env["srt"], "--overwrite", lrc, "--lang", "ja") == 0
    inputs, opts = env["runs"][0]
    assert inputs == sorted([env["srt"], lrc]) and opts.overwrite and opts.lang == "ja"


def test_bad_choices_are_usage_errors(env):
    assert run(env["srt"], "--lyric-marks", "bold") == 2
    assert run(env["srt"], "--lang", "en") == 2


def test_no_files_exits_2_and_mentions_help(env, capsys):
    assert run() == 2
    assert "audio-tool translate --help" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name, reason",
    [
        ("song.ja-en.srt", "romanized or English track"),
        ("song.ja-romaji.srt", "romanized or English track"),
        ("song.en.txt", "published file"),
        ("song.mp3", "audio-tool transcribe"),
        ("notes.docx", "not a .srt, .lrc or .txt"),
    ],
)
def test_files_it_cannot_translate_exit_2_with_the_reason(env, tmp_path, capsys, name, reason):
    (tmp_path / name).write_text("x", encoding="utf-8")
    assert run(tmp_path / name) == 2
    err = capsys.readouterr().err
    assert name in err and reason in err
    assert env["runs"] == []


def test_a_folder_gives_only_native_srts(env, tmp_path):
    for name in ("song.ja-en.srt", "song.ja-romaji.srt", "song.lrc", "song.txt", "song.mp3", "talk.ko.srt"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert run(tmp_path) == 0
    assert [p.name for p in env["runs"][0][0]] == ["song.ja.srt", "talk.ko.srt"]


def test_a_pattern_finds_lyrics_and_drops_generated_files(env, tmp_path, monkeypatch):
    for name in ("a.lrc", "b.lrc", "b.ja-en.lrc"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert run("*.lrc") == 0
    assert [p.name for p in env["runs"][0][0]] == ["a.lrc", "b.lrc"]


def test_a_folder_without_srts_exits_2(env, tmp_path, capsys):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "song.lrc").write_text("x", encoding="utf-8")
    assert run(tmp_path / "sub") == 2
    assert ".srt" in capsys.readouterr().err


def test_translation_works_with_one_input_only(env, tmp_path, capsys):
    english, other = tmp_path / "english.txt", tmp_path / "talk.ko.srt"
    english.write_text("Hello", encoding="utf-8")
    other.write_text("x", encoding="utf-8")
    assert run(env["srt"], other, "--translation", english) == 2
    assert "--translation" in capsys.readouterr().err
    assert run(env["srt"], "--translation", tmp_path / "nope.txt") == 2
    assert "nope.txt" in capsys.readouterr().err
    assert env["runs"] == []


def test_ollama_down_exit_2(env, capsys):
    env["ollama"] = InstalledModels(down=True)
    assert run(env["srt"]) == 2
    assert "Ollama is not running at http://localhost:11434" in capsys.readouterr().err
    assert env["runs"] == []


def test_missing_model_exit_2_before_any_work(env, capsys):
    env["ollama"] = InstalledModels("other:1b")
    assert run(env["srt"]) == 2
    assert "ollama pull qwen3.5:9b" in capsys.readouterr().err
    assert env["runs"] == []


def test_check_needs_no_second_model(env):
    env["ollama"] = InstalledModels("qwen3.5:9b")
    assert run(env["srt"], "--check") == 0


def test_a_named_check_model_is_needed_only_with_check(env, capsys):
    env["ollama"] = InstalledModels("qwen3.5:9b")
    assert run(env["srt"], "--check-llm", "b:2") == 0
    assert run(env["srt"], "--check", "--check-llm", "b:2") == 2
    assert "ollama pull b:2" in capsys.readouterr().err


def test_a_model_without_a_tag_means_latest(env):
    env["ollama"] = InstalledModels("mymodel:latest")
    assert run(env["srt"], "--llm", "mymodel") == 0


def test_non_local_ollama_url_warns(env, capsys):
    assert run(env["srt"], "--ollama-url", "http://192.168.1.5:11434") == 0
    err = capsys.readouterr().err
    assert "leave the machine" in err and "192.168.1.5" in err


@pytest.mark.parametrize("url", ["http://localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434"])
def test_localhost_variants_do_not_warn(env, capsys, url):
    assert run(env["srt"], "--ollama-url", url) == 0
    assert "leave the machine" not in capsys.readouterr().err


def test_exit_codes(env, monkeypatch, capsys):
    env["status"] = "skipped"
    assert run(env["srt"]) == 0
    env["status"] = "failed"
    assert run(env["srt"]) == 1

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr("audio_tool.translate.pipeline.run", interrupted)
    assert run(env["srt"]) == 130
    assert "interrupted" in capsys.readouterr().err
