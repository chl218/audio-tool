import shutil
import tempfile

import numpy as np
import pytest
import soundfile as sf

from audio_tool.common.models import Word
from audio_tool.common.transcriber import Transcript
from audio_tool.decompose_speakers import pipeline
from audio_tool.decompose_speakers.diarize import Turn
from audio_tool.decompose_speakers.pipeline import Engines, Options, output_names
from fakes import FakeUi, texts, timing_lines
from tones import sine, wav

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

TWO = [Turn(0.5, 3.0, 0), Turn(3.5, 6.0, 1)]
TWO_FILES = ["talk.background.wav", "talk.speaker1.en.srt", "talk.speaker1.wav", "talk.speaker2.en.srt", "talk.speaker2.wav"]


class Engine:
    """A stand-in that is its own factory, and counts how often it is made and closed."""

    def __init__(self, fail_on=0, error=None):
        self.made = self.closed = self.uses = 0
        self.fail_on, self.error = fail_on, error or RuntimeError("out of memory")

    def __call__(self):
        self.made += 1
        return self

    def used(self):
        self.uses += 1
        if self.uses == self.fail_on:
            raise self.error

    def close(self):
        self.closed += 1


class Separator(Engine):
    """Says the voices are `share` of the recording."""

    def __init__(self, share=0.5, **kw):
        super().__init__(**kw)
        self.share = share

    def separate(self, wav44, out_dir, on_progress=None):
        self.used()
        out_dir.mkdir(parents=True, exist_ok=True)
        pcm, rate = sf.read(str(wav44), always_2d=True)
        assert rate == 44100 and pcm.shape[1] == 2
        sf.write(out_dir / "vocals.wav", pcm * self.share, rate, subtype="FLOAT")
        on_progress(len(pcm) / rate)
        return out_dir / "vocals.wav"


class Finder(Engine):
    def __init__(self, turns=TWO, **kw):
        super().__init__(**kw)
        self.turns, self.heard = turns, []

    def find(self, wav16):
        self.used()
        info = sf.info(str(wav16))
        self.heard.append((info.samplerate, info.channels, float(np.abs(sf.read(str(wav16))[0]).max())))
        return self.turns


class Transcriber(Engine):
    """Hears one word where the sound starts, or nothing for the speakers in `silent`."""

    def __init__(self, lang="en", silent=(), **kw):
        super().__init__(**kw)
        self.lang, self.silent = lang, silent
        self.detected, self.calls = [], []

    def detect_language(self, wav16):
        self.detected.append(float(np.abs(sf.read(str(wav16))[0]).max()))
        return self.lang

    def transcribe(self, wav16, lang, vad, on_progress):
        self.used()
        pcm, rate = sf.read(str(wav16))
        assert rate == 16000 and pcm.ndim == 1
        loud = np.flatnonzero(np.abs(pcm) > 0.05) / rate
        self.calls.append((lang, vad, round(loud[0], 1), round(loud[-1], 1)))
        on_progress(len(pcm) / rate)
        n = len(self.calls)
        words = [] if n in self.silent else [Word(loud[0], loud[0] + 1, f"words{n}", 0.9)]
        return Transcript(lang, words, [])


@pytest.fixture(autouse=True)
def temp(tmp_path, monkeypatch):
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    yield folder
    assert list(folder.iterdir()) == []  # nothing is ever left behind


@pytest.fixture
def talk(tmp_path):
    return wav(tmp_path / "talk.wav", sine(8.0, 0.5))


def _run(inputs, separator=None, finder=None, transcriber=None, ui=None, **opts):
    engines = Engines(separator or Separator(), finder or Finder(), transcriber or Transcriber())
    options = Options(**{"lang": None, "timeline_start_s": 0.0, "out": None, "overwrite": False, **opts})
    return pipeline.run(inputs if isinstance(inputs, list) else [inputs], options, engines, ui or FakeUi())


def _made(folder, stem="talk"):
    return sorted(p.name for p in folder.iterdir() if p.name.startswith((stem + ".", ".")) and p.suffix != ".mp3" and p.name != stem + ".wav")


# ------------------------------------------------------------------ files


def test_two_speakers_and_a_background(tmp_path, talk):
    [res] = _run(talk)
    assert res.status == "ok"
    assert _made(tmp_path) == TWO_FILES == sorted(p.name for p in res.written)
    frames = sf.info(str(talk)).frames
    assert {sf.info(str(tmp_path / n)).frames for n in TWO_FILES if n.endswith(".wav")} == {frames}
    assert texts(tmp_path / "talk.speaker1.en.srt") == ["words1"] and texts(tmp_path / "talk.speaker2.en.srt") == ["words2"]


def test_no_background(tmp_path, talk):
    _run(talk, Separator(share=1.0))
    assert _made(tmp_path) == TWO_FILES[1:]


def test_output_names(tmp_path):
    names = output_names(tmp_path / "talk.mp3")
    assert len(names) == 49
    assert {"talk.speaker1.wav", "talk.speaker8.wav", "talk.speaker8.yue.srt", "talk.background.wav"} <= names
    assert "talk.speaker9.wav" not in names


def test_speakers_are_found_in_the_original(talk):
    finder = Finder()
    _run(talk, finder=finder)
    assert finder.heard == [(16000, 1, pytest.approx(0.5, abs=0.02))]  # the separated voices peak at 0.25


# ------------------------------------------------------------------ subtitles


def test_each_speaker_is_transcribed_from_its_own_file(talk):
    transcriber = Transcriber(lang="ko")
    _run(talk, transcriber=transcriber)
    assert transcriber.calls == [("ko", True, 0.0, 2.7), ("ko", True, 0.0, 2.7)]  # only the part with their talk
    assert transcriber.detected == [pytest.approx(0.5, abs=0.02)]  # once, in the whole recording


def test_talk_after_a_long_pause_is_transcribed_on_its_own(tmp_path, talk):
    """Whisper puts the first word after a long pause at the end of the sentence before it."""
    transcriber = Transcriber()
    _run(talk, finder=Finder([Turn(0.5, 2.0, 0), Turn(5.0, 7.5, 0)]), transcriber=transcriber)
    assert [(a, b) for _, _, a, b in transcriber.calls] == [(0.0, 1.7), (0.0, 2.7)]
    assert texts(tmp_path / "talk.speaker1.en.srt") == ["words1", "words2"]
    first, second = timing_lines(tmp_path / "talk.speaker1.en.srt")
    assert first.startswith("00:00:00,3") and second.startswith("00:00:04,8")


def test_talk_after_a_short_pause_stays_together(talk):
    transcriber = Transcriber()
    _run(talk, finder=Finder([Turn(0.5, 2.0, 0), Turn(3.0, 5.5, 0)]), transcriber=transcriber)
    assert [(a, b) for _, _, a, b in transcriber.calls] == [(0.0, 5.2)]


def test_a_part_without_words_does_not_lose_the_others(tmp_path, talk):
    [res] = _run(talk, finder=Finder([Turn(0.5, 2.0, 0), Turn(5.0, 7.5, 0)]), transcriber=Transcriber(silent=[1]))
    assert texts(tmp_path / "talk.speaker1.en.srt") == ["words2"] and "no words" not in res.message


def test_lang_skips_detection(tmp_path, talk):
    transcriber = Transcriber()
    _run(talk, transcriber=transcriber, lang="ja")
    assert transcriber.detected == [] and (tmp_path / "talk.speaker1.ja.srt").exists()


def test_another_language_replaces_the_old_subtitles(tmp_path, talk):
    _run(talk, lang="en")
    _run(talk, lang="ja", overwrite=True)
    assert _made(tmp_path) == [n.replace(".en.", ".ja.") for n in TWO_FILES]


@pytest.mark.parametrize("offset, start", [(3600.0, "01:00:00,"), (0.0, "00:00:00,")])
def test_timeline_start(tmp_path, talk, offset, start):
    _run(talk, timeline_start_s=offset)
    assert timing_lines(tmp_path / "talk.speaker1.en.srt")[0].startswith(start)


def test_chinese_is_written_in_traditional(tmp_path, talk, monkeypatch):
    transcriber = Transcriber()
    monkeypatch.setattr(
        transcriber, "transcribe", lambda wav16, lang, vad, on_progress: Transcript(lang, [Word(1, 2, "说话", 0.9)], [])
    )
    _run(talk, transcriber=transcriber, lang="zh")
    assert texts(tmp_path / "talk.speaker1.zh.srt") == ["說話"]


# ------------------------------------------------------------------ the summary


def test_summary_message(tmp_path):
    long = wav(tmp_path / "long.wav", np.zeros(44100 * 100) + 0.3)
    turns = [Turn(1.0, 9.0, 0), Turn(9.0, 12.0, 0), Turn(9.0, 12.0, 1), Turn(12.0, 90.0, 1)]
    [res] = _run(long, finder=Finder(turns))
    assert res.message == "2 speakers: 1 (0:08)  2 (1:18); 3 s left out"


def test_one_speaker_message(talk):
    [res] = _run(talk, finder=Finder([Turn(0.1, 7.7, 3), Turn(7.7, 7.9, 1)]))
    assert res.message == "1 speaker: 1 (0:08)"


def test_hours_in_the_message():
    assert [pipeline._clock(s) for s in (4.6, 59.6, 3599.4, 3661.0)] == ["0:05", "1:00", "59:59", "1:01:01"]


def test_eight_voices_warn(tmp_path):
    long = wav(tmp_path / "talk.wav", sine(24.0, 0.5))
    [res] = _run(long, finder=Finder([Turn(3.0 * n, 3.0 * n + 2.5, n) for n in range(8)]))
    assert "8 speakers" in res.message and "all 8 voices used; more people may share a file" in res.message
    [res] = _run(long, finder=Finder([Turn(3.0 * n, 3.0 * n + 2.5, n) for n in range(7)]), overwrite=True)
    assert "7 speakers" in res.message and "share a file" not in res.message


def test_no_words_for_a_speaker(tmp_path, talk):
    [res] = _run(talk, transcriber=Transcriber(silent=[2]))
    assert res.status == "ok" and "no words recognised for speaker 2" in res.message
    assert _made(tmp_path) == [n for n in TWO_FILES if n != "talk.speaker2.en.srt"]


def test_warnings_reach_the_summary(tmp_path):
    song = tmp_path / "talk.flac"
    rng = np.random.default_rng(1)
    sf.write(song, rng.uniform(-0.5, 0.5, (44100 * 20, 2)), 44100)
    song.write_bytes(song.read_bytes()[: song.stat().st_size // 2])
    [res] = _run(song, Separator(share=3.0))
    assert res.status == "ok"
    assert "may be incomplete" in res.message and "turned down" in res.message and "2 speakers" in res.message


# ------------------------------------------------------------------ failures


@pytest.mark.parametrize(
    "turns, message",
    [([], "no speech found"), ([Turn(1, 2.5, 0), Turn(3, 4, 1)], "nobody speaks alone for 2 seconds")],
)
def test_no_speech_fails_before_separating(tmp_path, talk, turns, message):
    separator, transcriber = Separator(), Transcriber()
    [res] = _run(talk, separator, Finder(turns), transcriber)
    assert res.status == "failed" and message in res.message and "talk.wav" in res.message
    assert separator.made == transcriber.made == 0 and _made(tmp_path) == []


def test_too_long_fails_before_any_model(talk, monkeypatch):
    monkeypatch.setattr(pipeline.audio, "duration_if_known", lambda src: 12200.0)
    monkeypatch.setattr(pipeline.audio, "extract_checked", lambda *a, **kw: pytest.fail("decoded it"))
    separator, finder, transcriber = Separator(), Finder(), Transcriber()
    [res] = _run(talk, separator, finder, transcriber)
    assert res.status == "failed" and "too long" in res.message
    assert separator.made == finder.made == transcriber.made == 0


def test_an_unrecorded_length_is_checked_before_any_model(talk, monkeypatch):
    monkeypatch.setattr(pipeline.audio, "duration_if_known", lambda src: None)
    monkeypatch.setattr(pipeline.audio, "_LONGEST_S", 5.0)
    finder = Finder()
    [res] = _run(talk, finder=finder)
    assert res.status == "failed" and "too long" in res.message and finder.made == 0


@pytest.mark.parametrize("step", ["finder", "separator", "saving", "transcriber"])
def test_a_failure_in_any_step_leaves_nothing(tmp_path, talk, monkeypatch, step):
    other = wav(tmp_path / "zother.wav", sine(8.0, 0.5))
    engines = {"finder": Finder, "separator": Separator, "transcriber": Transcriber}
    given = {name: kind(fail_on=1 if name == step else 0) for name, kind in engines.items()}
    if step == "saving":
        real, failure = pipeline.save_speakers, Engine(fail_on=1)

        def save(mix, vocals, speakers, *rest):
            speakers[0][1].write_bytes(b"half")
            failure.used()
            return real(mix, vocals, speakers, *rest)

        monkeypatch.setattr(pipeline, "save_speakers", save)
    first, second = _run([talk, other], **given)
    assert (first.status, first.message) == ("failed", "out of memory") and second.status == "ok"
    assert _made(tmp_path) == []
    assert len(_made(tmp_path, "zother")) == 5


# ------------------------------------------------------------------ engines and progress


def test_engines_are_made_once_and_closed(tmp_path, talk):
    other = wav(tmp_path / "other.wav", sine(8.0, 0.5))
    made = [Separator(), Finder(), Transcriber()]
    assert [r.status for r in _run([talk, other], *made)] == ["ok", "ok"]
    assert [(e.made, e.uses, e.closed) for e in made] == [(1, 2, 1), (1, 2, 1), (1, 4, 1)]


def test_ctrl_c_closes_the_engines_and_leaves_nothing(tmp_path, talk):
    made = [Separator(), Finder(), Transcriber(fail_on=2, error=KeyboardInterrupt())]
    with pytest.raises(KeyboardInterrupt):
        _run(talk, *made)
    assert [e.closed for e in made] == [1, 1, 1] and _made(tmp_path) == []


def test_an_engine_that_does_not_close_hides_no_results(talk):
    class Stuck(Separator):
        def close(self):
            raise RuntimeError("still busy")

    ui, finder, transcriber = FakeUi(), Finder(), Transcriber()
    [res] = _run(talk, Stuck(), finder, transcriber, ui)
    assert res.status == "ok" and "still busy" in ui.warnings[0]
    assert finder.closed == transcriber.closed == 1


def test_nothing_is_loaded_for_a_skipped_recording(tmp_path, talk):
    (tmp_path / "talk.speaker4.ja.srt").write_bytes(b"")
    finder = Finder()
    assert _run(talk, finder=finder)[0].status == "skipped" and finder.made == 0


def test_progress_for_each_stage(talk):
    ui = FakeUi()
    _run(talk, ui=ui)
    assert ui.stages == ["audio", "speakers", "separate", "save", "speech"]
    for stage in ("audio", "separate", "save", "speech"):
        seen = [(done, total) for name, done, total in ui.progressed if name == stage]
        assert [d for d, _ in seen] == sorted(d for d, _ in seen)
        assert seen[-1] == (pytest.approx(8.0), pytest.approx(8.0))


# ------------------------------------------------------------------ joining


def test_joined_speakers_share_a_file_and_the_old_ones_go(talk):
    three = [Turn(0.5, 3.0, 0), Turn(3.2, 5.4, 1), Turn(5.6, 7.9, 2)]
    _run([talk], finder=Finder(three))
    assert (talk.parent / "talk.speaker3.wav").exists()
    [r] = _run([talk], finder=Finder(three), overwrite=True, join=({1, 3},))
    assert r.status == "ok" and sorted(p.name for p in r.written) == TWO_FILES
    assert "2 speakers: 1 (0:05)  2 (0:02); joined 1+3 of 3" in r.message
    assert not (talk.parent / "talk.speaker3.wav").exists()


def test_joining_a_speaker_that_was_not_found_fails_before_the_slow_steps(talk):
    separator = Separator()
    [r] = _run([talk], separator=separator, join=({1, 3},))
    assert r.status == "failed" and "talk.wav: no speaker 3 to join; 2 were found" in r.message
    assert separator.made == 0


def test_joining_keeps_the_warning_that_all_voices_are_used(talk):
    eight = [Turn(0, 2.5, 0), Turn(3, 5.5, 1), *(Turn(6 + n / 4, 6.2 + n / 4, n) for n in range(2, 8))]
    [r] = _run([talk], finder=Finder(eight), join=({1, 2},))
    assert "all 8 voices used" in r.message
