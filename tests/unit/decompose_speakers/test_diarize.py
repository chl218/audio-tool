import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import soundfile as sf

from audio_tool.common import model_store
from audio_tool.decompose_speakers import diarize
from audio_tool.decompose_speakers.diarize import MAX_SPEAKERS, NEMOTRON, SpeakerFinder, Turn


class Inputs(dict):
    attention_mask = "the mask"

    def to(self, device):
        self["device"] = device
        return self


class FakeTransformers:
    """The processor, the model and the two Auto classes that load them."""

    def __init__(self, rows):
        self.rows, self.loads, self.heard = rows, [], []
        self.device = None
        self.AutoProcessor = NS(from_pretrained=self._load("processor", self))
        self.AutoModelForAudioFrameClassification = NS(from_pretrained=self._load("model", self))
        self.extract_speaker_dict = lambda logits, mask: [self.rows] if (logits, mask) == ("logits", "the mask") else None

    def _load(self, what, result):
        return lambda folder, **kw: self.loads.append((what, str(folder), kw)) or (result if what == "processor" else FakeModel(self))

    def __call__(self, audio, sampling_rate):
        self.heard.append((audio, sampling_rate))
        return Inputs(audio=audio)


class FakeModel:
    def __init__(self, owner):
        self.owner = owner

    def eval(self):
        return self

    def to(self, device):
        self.owner.device = device
        return self

    def __call__(self, audio, device):
        assert device == self.owner.device  # the sound is where the model is
        return NS(logits="logits")


@pytest.fixture
def wav16(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.full(16000, 0.5), 16000, subtype="PCM_16")
    return path


@pytest.fixture
def load(monkeypatch, tmp_path):
    def make(rows=(), device="cpu"):
        fake = FakeTransformers(list(rows))
        monkeypatch.setattr(model_store, "ensure_present", lambda name: tmp_path / name)
        monkeypatch.setattr(diarize, "_import_transformers", lambda: fake)
        return SpeakerFinder(device), fake

    return make


def row(start, end, speaker):
    return {"Start": start, "End": end, "Speaker": speaker}


def test_nemotron_is_pinned():
    m = model_store.MANIFESTS[NEMOTRON]
    assert (m.name, m.kind, m.source) == ("nemotron-3-diarization", "hf", "nvidia/Nemotron-3-Diarization")
    assert m.revision == "52a432672732425e4c19765b9fec9b5810e6f4ba"
    assert m.files == {
        "config.json": "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873",
        "processor_config.json": "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
        "model.safetensors": "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
    }
    assert MAX_SPEAKERS == 8


def test_turns_come_sorted_by_start(load, wav16):
    finder, fake = load([row(5.0, 9.0, 1), row(1.0, 4.0, 0), row(3.5, 6.0, 2)], "cuda")
    assert finder.find(wav16) == [Turn(1.0, 4.0, 0), Turn(3.5, 6.0, 2), Turn(5.0, 9.0, 1)]
    [(audio, rate)] = fake.heard
    assert rate == 16000 and audio.shape == (16000,) and audio.dtype == np.float32
    assert audio[0] == pytest.approx(0.5, abs=1e-3)
    assert fake.device == "cuda"


def test_no_speech_gives_no_turns(load, wav16):
    assert load([])[0].find(wav16) == []


def test_loads_locally_and_safely(load, tmp_path):
    _, fake = load()
    folder = str(tmp_path / NEMOTRON)
    assert sorted(fake.loads) == [
        ("model", folder, {"local_files_only": True, "use_safetensors": True}),
        ("processor", folder, {"local_files_only": True}),
    ]


def test_other_audio_is_refused(load, tmp_path):
    path = tmp_path / "cd.wav"
    sf.write(path, np.zeros((100, 2)), 44100)
    with pytest.raises(ValueError, match="cd.wav"):
        load()[0].find(path)


def test_close_can_be_called_twice(load, wav16):
    finder, _ = load()
    finder.close()
    finder.close()
    with pytest.raises(RuntimeError, match="closed"):
        finder.find(wav16)


def test_the_import_is_offline(monkeypatch):
    import os

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    quiet = []
    logging = NS(disable_progress_bar=lambda: quiet.append(True))
    monkeypatch.setitem(sys.modules, "transformers", NS(utils=NS(logging=logging)))
    diarize._import_transformers()
    assert os.environ["HF_HUB_OFFLINE"] == "1" and quiet == [True]
