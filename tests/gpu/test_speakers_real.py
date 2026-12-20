"""decompose-speakers on a real conversation. The sample and anything made from it stay out of git."""

from pathlib import Path

import pytest

from audio_tool.common import gpu
from audio_tool.common.audio import extract_audio
from audio_tool.decompose_speakers.cuts import join_voices, plan_cuts

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "conversationSample1.audio.wav"
LENGTH_S = 289.6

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


def test_joining_each_actor_with_their_film_character_leaves_four_people(finder, sample16):
    turns = finder.find(sample16)
    cuts = plan_cuts(join_voices(turns, LENGTH_S, [{2, 5}, {3, 4}]), LENGTH_S)
    assert [round(s.talk_s) for s in cuts.speakers] == pytest.approx([6, 96, 108, 5], abs=4)


def test_every_speaker_gets_files_and_nobody_shares_a_moment(tmp_path):
    import numpy as np
    import soundfile as sf

    from audio_tool.cli import main

    assert main(["decompose-speakers", str(SAMPLE), "--timeline-start", "0", "--out", str(tmp_path), "--quiet"]) == 0

    stem = SAMPLE.stem
    speakers = [tmp_path / f"{stem}.speaker{n}.wav" for n in range(1, 7)]
    subtitles = [tmp_path / f"{stem}.speaker{n}.en.srt" for n in range(1, 7)]
    background = tmp_path / f"{stem}.background.wav"
    assert sorted(tmp_path.iterdir()) == sorted([*speakers, *subtitles, background])

    assert len({sf.info(str(f)).frames for f in [*speakers, background]}) == 1
    blocks = [sf.blocks(str(f), blocksize=1 << 20, dtype="int16", always_2d=True) for f in speakers]
    heard = np.zeros(len(speakers), bool)
    for together in zip(*blocks, strict=True):
        sound = np.stack([block.any(axis=1) for block in together])
        assert sound.sum(axis=0).max() <= 1
        heard |= sound.any(axis=1)
    assert heard.all()
    # Transcribed in one go, "My" came out 28 seconds early, at the end of the turn before.
    assert "my name is joel" in " ".join(subtitles[4].read_text(encoding="utf-8").split()).lower()
