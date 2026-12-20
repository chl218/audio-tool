import shutil
import tempfile

import numpy as np
import pytest
import soundfile as sf

from audio_tool.decompose_audio import pipeline
from fakes import FakeUi
from tones import sine, video, wav

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


class FakeModel:
    """Says the vocals are `share` of the song."""

    def __init__(self, share=0.25, crash_on=0):
        self.share, self.crash_on = share, crash_on
        self.made = self.closed = 0
        self.inputs = []

    def __call__(self):
        self.made += 1
        return self

    def separate(self, wav44, out_dir, on_progress=None):
        info = sf.info(str(wav44))
        self.inputs.append((info.samplerate, info.channels))
        if len(self.inputs) == self.crash_on:
            raise RuntimeError("out of memory")
        out_dir.mkdir(parents=True, exist_ok=True)
        pcm, rate = sf.read(str(wav44), always_2d=True)
        sf.write(out_dir / "vocals.wav", pcm * self.share, rate, subtype="FLOAT")
        if on_progress:
            for part in (0.5, 1.0):
                on_progress(info.frames * part / info.samplerate)
        return out_dir / "vocals.wav"

    def close(self):
        self.closed += 1


@pytest.fixture(autouse=True)
def temp(tmp_path, monkeypatch):
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def _song(tmp_path, name="song.wav", amp=0.5):
    return wav(tmp_path / name, sine(1.0, amp))


def _run(inputs, model, ui=None, out=None, overwrite=False):
    return pipeline.run(inputs, out=out, overwrite=overwrite, separator=model, ui=ui or FakeUi())


def _peak(path):
    return np.abs(sf.read(str(path))[0]).max()


def test_song_gives_vocals_and_music(tmp_path, temp):
    model = FakeModel()
    [res] = _run([_song(tmp_path)], model)
    assert (res.status, res.message) == ("ok", "")
    assert [p.name for p in res.written] == ["song.vocals.wav", "song.music.wav"]
    assert _peak(tmp_path / "song.vocals.wav") == pytest.approx(0.125, abs=1e-3)
    assert _peak(tmp_path / "song.music.wav") == pytest.approx(0.375, abs=1e-3)
    assert list(temp.iterdir()) == []
    assert sorted(p.name for p in tmp_path.glob("*.*")) == ["song.music.wav", "song.vocals.wav", "song.wav"]


def test_the_model_gets_44100_hz_stereo(tmp_path):
    model = FakeModel()
    [res] = _run([video(tmp_path / "mv.mp4", rate=48000)], model)  # a music video, named directly
    assert res.status == "ok" and model.inputs == [(44100, 2)]


def test_only_the_missing_file_is_written(tmp_path):
    song = _song(tmp_path)
    _run([song], FakeModel())
    music = (tmp_path / "song.music.wav").read_bytes()
    (tmp_path / "song.music.wav").unlink()
    (tmp_path / "song.vocals.wav").write_bytes(b"edited")
    [res] = _run([song], FakeModel())
    assert [p.name for p in res.written] == ["song.music.wav"]
    assert (tmp_path / "song.music.wav").read_bytes() == music
    assert (tmp_path / "song.vocals.wav").read_bytes() == b"edited"


@pytest.mark.parametrize("share, amount", [(3.0, "3.5 dB"), (2.0001, "less than 0.1 dB")])
def test_turned_down_is_in_the_summary(tmp_path, share, amount):
    [res] = _run([_song(tmp_path)], FakeModel(share))
    assert res.status == "ok"
    assert "turned down" in res.message and amount in res.message


def test_separator_is_made_once_and_closed(tmp_path, temp):
    songs = [_song(tmp_path, f"{n}.wav") for n in "abc"]
    model = FakeModel(crash_on=2)
    results = _run(songs, model)
    assert [r.status for r in results] == ["ok", "failed", "ok"]
    assert "out of memory" in results[1].message
    assert (model.made, model.closed) == (1, 1)
    assert not (tmp_path / "b.vocals.wav").exists()
    assert list(temp.iterdir()) == []


def test_ctrl_c_closes_the_model_and_leaves_nothing(tmp_path, temp, monkeypatch):
    def interrupt(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "save_stems", interrupt)
    model = FakeModel()
    with pytest.raises(KeyboardInterrupt):
        _run([_song(tmp_path)], model)
    assert model.closed == 1 and list(temp.iterdir()) == []
    assert [p.name for p in tmp_path.glob("*.*")] == ["song.wav"]


def test_nothing_loaded_when_all_are_skipped(tmp_path):
    song = _song(tmp_path)
    _run([song], FakeModel())
    model = FakeModel()
    assert [r.status for r in _run([song], model)] == ["skipped"]
    assert model.made == 0


def test_an_empty_file_fails(tmp_path):
    model = FakeModel()
    [res] = _run([wav(tmp_path / "empty.wav", np.zeros(0))], model)
    assert res.status == "failed" and "empty.wav" in res.message and model.made == 0


def test_progress_for_each_stage(tmp_path):
    ui = FakeUi()
    _run([_song(tmp_path)], FakeModel(), ui)
    assert ui.stages == ["audio", "separate", "save"]
    for stage in ui.stages:
        seen = [(done, total) for name, done, total in ui.progressed if name == stage]
        assert [d for d, _ in seen] == sorted(d for d, _ in seen)
        assert seen[-1] == (1.0, 1.0)


def test_a_cut_off_song_is_split_with_a_warning(tmp_path):
    song = tmp_path / "song.flac"
    rng = np.random.default_rng(1)
    sf.write(song, rng.uniform(-0.5, 0.5, (44100 * 10, 2)), 44100)
    song.write_bytes(song.read_bytes()[: song.stat().st_size // 2])
    [res] = _run([song], FakeModel(share=3.0))
    assert res.status == "ok"
    assert "may be incomplete" in res.message and "the file says 10.0 s" in res.message
    assert "turned down" in res.message  # one note does not hide the other


def test_a_song_above_full_volume_is_not_clipped_first(tmp_path):
    """MP3 and float files can decode above full volume. It must be turned down, not cut off."""
    song = tmp_path / "song.wav"
    tone = np.stack([sine(1.0, 2.0)] * 2, axis=1)
    sf.write(song, tone, 44100, subtype="FLOAT")
    [res] = _run([song], FakeModel(share=0.25))
    assert "turned down 3.5 dB" in res.message  # the music peaks at 1.5
    both = sum(sf.read(str(p))[0] for p in res.written)
    assert np.abs(both - tone * (32767 / 32768 / 1.5)).max() <= 1.1 / 32768


# ------------------------------------------------------------------ songs that are too long


def test_a_song_that_is_too_long_fails_before_any_work(tmp_path, temp, monkeypatch):
    monkeypatch.setattr(pipeline.audio, "duration_if_known", lambda src: 4 * 3600 + 30.0)
    monkeypatch.setattr(pipeline.audio, "extract_checked", lambda *a, **kw: pytest.fail("decoded it"))
    model, ui = FakeModel(), FakeUi()
    [res] = _run([_song(tmp_path)], model, ui)
    assert (res.status, res.message) == ("failed", "song.wav: 4 h 1 min is too long; cut it into parts of at most 3 h 22 min")
    assert model.made == 0 and ui.stages == [] and list(temp.iterdir()) == []


def test_an_unrecorded_length_is_checked_before_separating(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.audio, "duration_if_known", lambda src: None)
    monkeypatch.setattr(pipeline.audio, "_LONGEST_S", 0.5)
    model, ui = FakeModel(), FakeUi()
    [res] = _run([_song(tmp_path)], model, ui)
    assert res.status == "failed" and "too long" in res.message
    assert model.made == 0 and ui.stages == ["audio"]


def test_a_song_at_the_limit_is_split_and_a_long_one_does_not_stop_the_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.audio, "_LONGEST_S", 1.0)
    long = wav(tmp_path / "long.wav", sine(1.5, 0.5))
    results = _run([long, _song(tmp_path)], FakeModel())
    assert [r.status for r in results] == ["failed", "ok"]


def test_the_longest_song_fits_in_a_wav():
    """The separated vocals are 32-bit stereo, and a WAV loses whatever is past 4 GB without an error."""
    assert pipeline.audio._LONGEST_S * 44100 * 2 * 4 < 2**32 - 1024
