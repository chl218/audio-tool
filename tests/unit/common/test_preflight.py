import shutil

import pytest

from audio_tool.common import model_store
from audio_tool.common.preflight import ffmpeg_problem, hinted, model_present, setup_hint


def test_a_missing_model_is_remembered_and_not_hashed_again():
    calls, failures = [], []

    def missing():
        calls.append(1)
        raise model_store.ModelMissing("Run 'audio-tool setup' \u2014 whisper-large-v3 not found")

    build = hinted(missing, failures)
    for _ in range(3):
        with pytest.raises(model_store.ModelMissing) as e:
            build()
    assert len(calls) == 1 and len(failures) == 1
    assert str(e.value).count("audio-tool setup") == 1  # no doubled hint


def test_a_corrupt_model_hints_setup():
    def corrupt():
        raise model_store.ModelCorrupt("whisper-large-v3: failed SHA-256 check: model.bin")

    with pytest.raises(model_store.ModelCorrupt, match="audio-tool setup"):
        hinted(corrupt, [])()


def test_ffmpeg_problem_names_what_is_missing(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None if name == "ffprobe" else f"/bin/{name}")
    assert ffmpeg_problem().startswith("ffprobe not found on PATH")
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    assert ffmpeg_problem() is None


def test_presence_check_does_not_hash(monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIO_TOOL_HOME", str(tmp_path))
    monkeypatch.setattr(model_store, "verify", lambda name: pytest.fail("must not hash"))
    assert model_present("whisper-large-v3") is False
    folder = model_store.model_path("whisper-large-v3")
    folder.mkdir(parents=True)
    for rel in model_store.MANIFESTS["whisper-large-v3"].files:
        (folder / rel).write_bytes(b"x")
    assert model_present("whisper-large-v3") is True


@pytest.mark.parametrize(
    "model, device, command",
    [
        ("htdemucs", "cpu", "audio-tool setup"),
        ("whisper-large-v3", "cuda", "audio-tool setup"),
        ("whisper-large-v3-turbo", "cpu", "audio-tool setup"),
        ("whisper-large-v3", "cpu", "audio-tool setup --whisper-model large-v3"),
        ("whisper-large-v3-turbo", "cuda", "audio-tool setup --whisper-model large-v3-turbo"),
    ],
)
def test_the_hint_is_a_command_that_fetches_the_model(model, device, command):
    assert setup_hint(model, device) == f"run '{command}'"


def test_a_damaged_named_model_also_gets_the_command_that_fetches_it():
    def damaged():
        raise model_store.ModelMissing("Run 'audio-tool setup' \u2014 whisper-large-v3 not found")

    with pytest.raises(model_store.ModelMissing) as e:
        hinted(damaged, [], setup_hint("whisper-large-v3", "cpu"))()
    assert str(e.value) == "Run 'audio-tool setup --whisper-model large-v3' \u2014 whisper-large-v3 not found"
