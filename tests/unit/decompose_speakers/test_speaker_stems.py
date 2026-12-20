import numpy as np
import pytest
import soundfile as sf

from audio_tool.decompose_speakers import stems
from audio_tool.decompose_speakers.stems import Saved, save_speakers
from tones import RATE, sine

STEP = 1 / 32768
SPANS = [[(0.5, 1.5), (3.0, 3.25)], [(2.0, 2.75)]]


def db(level: float) -> float:
    """The peak of a sine whose RMS is `level` dBFS."""
    return 10 ** (level / 20) * 2**0.5


def hz(seconds, amp, freq):
    return amp * np.sin(2 * np.pi * freq * np.arange(int(seconds * RATE)) / RATE)


@pytest.fixture
def save(tmp_path):
    """save(vocals, background, spans) -> (Saved, speaker samples, background samples or None)."""

    def run(vocals, background, spans=SPANS, **kw):
        mix, voice = tmp_path / "mix.wav", tmp_path / "v.wav"
        sf.write(voice, np.stack([vocals, vocals * 0.5], axis=1), RATE, subtype="FLOAT")
        both = vocals + background
        sf.write(mix, np.stack([both, vocals * 0.5 + background], axis=1), RATE, subtype="FLOAT")
        outs = [tmp_path / f"s{n}.wav" for n in range(len(spans))]
        back = tmp_path / "b.wav"
        back.unlink(missing_ok=True)
        saved = save_speakers(mix, voice, list(zip(spans, outs)), back, **kw)
        assert back.exists() == saved.background
        run.files = [*outs, *([back] if saved.background else [])]
        return saved, [_read(p) for p in outs], _read(back) if saved.background else None

    return run


def _read(path):
    return sf.read(str(path), always_2d=True)[0]


def test_files_match_the_recording(save):
    save(hz(4.1, 0.4, 440), hz(4.1, 0.1, 150))
    assert len(save.files) == 3
    for path in save.files:
        info = sf.info(str(path))
        assert (info.format, info.subtype, info.samplerate, info.channels) == ("WAV", "PCM_16", RATE, 2)
        assert info.frames == int(4.1 * RATE)


def test_silent_outside_the_spans(save):
    voice = hz(4.0, 0.4, 440)
    saved, speakers, _ = save(voice, np.zeros_like(voice))
    assert saved.gain == 1.0
    stereo = np.stack([voice, voice * 0.5], axis=1)
    time = np.arange(len(voice)) / RATE
    for spans, samples in zip(SPANS, speakers):
        outside = np.ones(len(voice), bool)
        for start, end in spans:
            outside &= (time < start) | (time >= end)
            middle = (time >= start + 0.011) & (time < end - 0.011)
            assert np.abs(samples[middle] - stereo[middle]).max() <= STEP
        assert not samples[outside].any()


def test_cuts_fade(save):
    flat = np.full(RATE * 4, 0.5)
    _, [first, _], _ = save(flat, np.zeros_like(flat))
    start, end, fade = RATE // 2, RATE * 3 // 2, RATE // 100
    level = first[:, 0]
    assert level[start] == 0 and level[start + fade] == pytest.approx(0.5, abs=STEP)
    assert level[start + fade // 2] == pytest.approx(0.25, abs=0.001)
    assert level[end - fade] == pytest.approx(0.5, abs=STEP) and 0 < level[end - 1] < 0.002
    assert (np.diff(level[start : start + fade]) >= 0).all() and (np.diff(level[end - fade : end]) <= 0).all()


def test_a_span_shorter_than_two_fades_still_fades(save):
    flat = np.full(RATE, 0.5)
    _, [only], _ = save(flat, np.zeros_like(flat), [[(0.5, 0.51)]])
    level = only[:, 0]
    assert level[RATE // 2] == 0 and level.max() == pytest.approx(0.5, abs=0.002)
    assert np.abs(np.diff(level)).max() < 0.003  # no click


def test_spans_across_blocks(save, monkeypatch):
    voice, back = hz(4.3, 0.8, 440), hz(4.3, 0.9, 150)
    save(voice, back)
    whole = [p.read_bytes() for p in save.files]
    monkeypatch.setattr(stems, "_BLOCK_S", 1)
    seen = []
    save(voice, back, on_progress=seen.append)
    assert len(whole) == 3 and [p.read_bytes() for p in save.files] == whole
    assert len(seen) == 10 and seen == sorted(seen) and seen[-1] == pytest.approx(4.3, abs=1e-3)


def test_background_is_the_recording_minus_the_voices(save):
    voice, music = hz(4.0, 0.4, 440), hz(4.0, 0.1, 150)
    _, _, back = save(voice, music, [[(0.5, 1.5)]])  # most of the voice is in no speaker file, as in an overlap
    assert np.abs(back - music[:, None]).max() <= STEP


@pytest.mark.parametrize("level, written", [(-60, False), (-40, True)])
def test_a_quiet_background_is_not_written(save, level, written):
    saved, _, _ = save(hz(4.0, 0.4, 440), hz(4.0, db(level), 150))
    assert saved == Saved(gain=1.0, background=written)


def test_a_short_sound_is_a_background(save):
    back = np.zeros(RATE * 10)
    back[int(4.5 * RATE) : int(5.5 * RATE)] = hz(1.0, db(-30), 150)
    assert save(sine(10.0, 0.4), back)[0].background


def test_all_files_are_turned_down_together(save):
    voice, music = hz(4.0, 1.5, 440), hz(4.0, 0.2, 150)
    saved, [first, _], back = save(voice, music)
    assert saved.gain == pytest.approx(32767 * STEP / 1.5, rel=1e-3)
    middle = slice(RATE * 3 // 4, RATE)
    assert np.abs(first[middle, 0] - voice[middle] * saved.gain).max() <= STEP
    assert np.abs(back[:, 0] - music * saved.gain).max() <= STEP


def test_a_loud_voice_that_is_in_no_file_turns_nothing_down(save):
    voice = hz(4.0, 0.4, 440)
    voice[RATE * 3 : RATE * 3 + 100] = 1.5
    assert save(voice, np.zeros_like(voice), [[(0.5, 1.5)]])[0].gain == 1.0


def test_different_lengths_are_refused(tmp_path):
    mix, voice = tmp_path / "mix.wav", tmp_path / "v.wav"
    sf.write(mix, np.zeros((RATE, 2)), RATE)
    sf.write(voice, np.zeros((RATE - 1, 2)), RATE, subtype="FLOAT")
    with pytest.raises(ValueError, match="length"):
        save_speakers(mix, voice, [([(0, 1)], tmp_path / "s.wav")], tmp_path / "b.wav")
    assert not (tmp_path / "s.wav").exists()
