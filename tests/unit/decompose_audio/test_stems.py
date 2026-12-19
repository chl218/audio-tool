import numpy as np
import pytest
import soundfile as sf

from audio_tool.decompose_audio import stems
from audio_tool.decompose_audio.stems import save_stems
from tones import RATE

STEP = 1 / 32768


def _inputs(tmp_path, vocal_peak=0.4, frames=RATE * 2 + 17):
    """A 16-bit stereo mix, as ffmpeg writes it, and float vocals, as the model writes them."""
    rng = np.random.default_rng(3)
    mix, vocals = tmp_path / "mix.wav", tmp_path / "v.wav"
    sf.write(mix, rng.integers(-16000, 16000, (frames, 2), dtype="int16"), RATE, subtype="PCM_16")
    sf.write(vocals, rng.uniform(-vocal_peak, vocal_peak, (frames, 2)), RATE, subtype="FLOAT")
    return mix, vocals


def _save(tmp_path, mix, vocals, **kw):
    v, m = tmp_path / "out.vocals.wav", tmp_path / "out.music.wav"
    return save_stems(mix, vocals, vocals_to=v, music_to=m, **kw), v, m


def _read(path):
    return sf.read(str(path), always_2d=True)[0]


def test_stems_add_back_to_the_mix(tmp_path):
    mix, vocals = _inputs(tmp_path)
    gain, v, m = _save(tmp_path, mix, vocals)
    assert gain == 1.0
    assert np.abs(_read(v) + _read(m) - _read(mix)).max() <= STEP
    assert np.abs(_read(v) - _read(vocals)).max() <= STEP  # vocals are the model's, not something else that adds up
    for path in (v, m):
        info = sf.info(str(path))
        assert (info.format, info.subtype, info.samplerate, info.channels) == ("WAV", "PCM_16", RATE, 2)
        assert info.frames == sf.info(str(mix)).frames


def test_loud_stems_are_turned_down_together(tmp_path):
    mix, vocals = _inputs(tmp_path, vocal_peak=1.5)
    gain, v, m = _save(tmp_path, mix, vocals)
    loudest = max(np.abs(_read(vocals)).max(), np.abs(_read(mix) - _read(vocals)).max())
    assert gain == pytest.approx(32767 * STEP / loudest)
    assert max(np.abs(_read(v)).max(), np.abs(_read(m)).max()) == pytest.approx(32767 * STEP)
    assert np.abs(_read(v) - _read(vocals) * gain).max() <= STEP  # scaled, not cut off at the top
    assert np.abs(_read(v) + _read(m) - _read(mix) * gain).max() <= STEP


def test_loud_music_alone_also_turns_both_down(tmp_path):
    mix, vocals = tmp_path / "mix.wav", tmp_path / "v.wav"
    sf.write(mix, np.full((100, 2), 0.9), RATE, subtype="PCM_16")
    sf.write(vocals, np.full((100, 2), -0.3), RATE, subtype="FLOAT")  # out of phase: the music is 1.2
    gain, v, m = _save(tmp_path, mix, vocals)
    assert gain == pytest.approx(1 / 1.2, abs=1e-3)
    assert _read(m).max() == pytest.approx(32767 * STEP) and _read(v).min() == pytest.approx(-0.25, abs=1e-3)


@pytest.mark.parametrize("peak", [0.4, 1.5])
def test_gain_is_the_same_when_one_file_is_written(tmp_path, peak):
    mix, vocals = _inputs(tmp_path, vocal_peak=peak)
    gain, v, m = _save(tmp_path, mix, vocals)
    alone = tmp_path / "alone.wav"
    assert save_stems(mix, vocals, vocals_to=None, music_to=alone) == gain
    assert alone.read_bytes() == m.read_bytes()
    assert save_stems(mix, vocals, vocals_to=alone, music_to=None) == gain
    assert alone.read_bytes() == v.read_bytes()


def test_long_files_are_read_in_blocks(tmp_path, monkeypatch):
    mix, vocals = _inputs(tmp_path, vocal_peak=1.5)
    _, v, m = _save(tmp_path, mix, vocals)
    whole = v.read_bytes(), m.read_bytes()
    monkeypatch.setattr(stems, "_BLOCK", 1000)
    seen = []
    _, v, m = _save(tmp_path, mix, vocals, on_progress=seen.append)
    assert (v.read_bytes(), m.read_bytes()) == whole
    assert len(seen) > 100 and seen == sorted(seen)
    assert seen[-1] == sf.info(str(mix)).frames / RATE


def test_a_part_name_is_still_a_wav(tmp_path):
    mix, vocals = _inputs(tmp_path)
    part = tmp_path / ".song.vocals.wav.part"
    save_stems(mix, vocals, vocals_to=part, music_to=None)
    assert part.read_bytes()[:4] == b"RIFF"


def test_lengths_must_match(tmp_path):
    mix, vocals = _inputs(tmp_path)
    sf.write(vocals, np.zeros((RATE, 2)), RATE, subtype="FLOAT")
    with pytest.raises(ValueError, match="length"):
        save_stems(mix, vocals, vocals_to=tmp_path / "o.wav", music_to=None)
