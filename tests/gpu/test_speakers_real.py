"""decompose-speakers on a real conversation. The sample and anything made from it stay out of git."""

from pathlib import Path

import pytest

from audio_tool.common import gpu
from audio_tool.common.audio import extract_audio

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "conversationSample1.audio.wav"

pytestmark = [pytest.mark.e2e, pytest.mark.skipif(not SAMPLE.is_file(), reason="samples/ is not in git")]


@pytest.fixture(scope="module")
def sample16(tmp_path_factory):
    return extract_audio(SAMPLE, tmp_path_factory.mktemp("sample") / "16.wav", 16000, 1)


@pytest.fixture(scope="module")
def finder():
    from audio_tool.decompose_speakers.diarize import SpeakerFinder

    f = SpeakerFinder(gpu.pick_device())
    yield f
    f.close()


def test_the_sample_has_six_voices(finder, sample16):
    turns = finder.find(sample16)
    talk = {s: sum(t.end - t.start for t in turns if t.speaker == s) for s in {t.speaker for t in turns}}
    assert len(talk) == 6
    assert sorted(round(v) for v in talk.values())[-2:] == pytest.approx([78, 94], abs=4)
    assert finder.find(sample16) == turns
