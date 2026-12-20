from pathlib import Path

import pytest

from fakes import FakeAudio, FakeSeparator, FakeTranscriber, FakeUi, media, srt_blocks, texts, timing_lines
from audio_tool.common.audio import MediaError
from audio_tool.common.config import LEAD_S, LINGER_S, MAX_CAPTION_MUSIC_S
from audio_tool.common.models import Word, TrackKind
from audio_tool.transcribe.pipeline import Engines, RunOptions, existing_outputs, run
from audio_tool.common.transcriber import AlignedLine


def make_opts(**kw):
    return RunOptions(**{"quiet": True, **kw})


class Rig:
    def __init__(self, **kw):
        self.events = []
        self.audio = kw.pop("audio", None) or FakeAudio()
        self.transcriber = kw.pop("transcriber", None) or FakeTranscriber(self.events)
        self.separator = FakeSeparator()
        self.factory_calls = 0
        self.ui = FakeUi()

    def engines(self):
        def tf():
            self.factory_calls += 1
            return self.transcriber

        return Engines(
            transcriber_factory=tf,
            separator_factory=lambda: self.separator,
            energy_factory=lambda p: (lambda s, e: -20.0),
            audio=self.audio,
        )

    def run(self, inputs, **opt_kw):
        return run(inputs, make_opts(**opt_kw), self.engines(), self.ui)


def test_published_roman_file_is_used(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text("こんにちは\n世界\n", encoding="utf-8")
    (tmp_path / "song.roman.txt").write_text("kon\nsekai\n", encoding="utf-8")
    [res] = Rig().run([m])
    assert res.sources[TrackKind.ROMAN] == "published"
    assert texts(tmp_path / "song.ja-romaji.srt") == ["kon", "sekai"]


def test_published_roman_without_lyrics_is_ignored_with_warning(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.roman.txt").write_text("kon\nsekai\nsayo\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert res.sources[TrackKind.ROMAN] == "generated"
    assert texts(tmp_path / "song.ja-romaji.srt")[0].startswith("konnichi")
    report = (tmp_path / "song.transcribe-report.txt").read_text(encoding="utf-8")
    assert "published file ignored: no lyrics to pair with (song.roman.txt)" in report
    assert any("no lyrics to pair with" in w for w in rig.ui.warnings)


def test_language_comes_from_lyrics_not_audio(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text("안녕하세요\n세계\n", encoding="utf-8")
    rig = Rig(transcriber=FakeTranscriber([], lang="ja"))
    [res] = rig.run([m])
    assert res.lang == "ko"
    assert rig.transcriber.detect_calls == 0
    assert (tmp_path / "song.ko-romaji.srt").exists()


def test_lang_flag_overrides_lyrics_detection(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text("こんにちは\n", encoding="utf-8")
    [res] = Rig().run([m], lang="en")
    assert res.lang == "en"
    assert (tmp_path / "song.en.srt").exists()
    assert not (tmp_path / "song.en-romaji.srt").exists()


def test_existing_outputs_skip_without_overwrite(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.ja.srt").write_text("old", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert res.status == "skipped"
    assert rig.factory_calls == 0
    assert (tmp_path / "song.ja.srt").read_text(encoding="utf-8") == "old"
    [res2] = Rig().run([m], overwrite=True)
    assert res2.status == "ok"


def test_existing_outputs_matching(tmp_path):
    m = media(tmp_path, "a.b [x].mp3")
    for name in ("a.b [x].ja.srt", "a.b [x].ja-romaji.srt", "a.b [x].english.srt", "a.b [x].mp3.srt", "other.ja.srt"):
        (tmp_path / name).write_text("x")
    found = sorted(p.name for p in existing_outputs(m, tmp_path))
    assert found == ["a.b [x].ja-romaji.srt", "a.b [x].ja.srt"]
    assert existing_outputs(m, tmp_path / "missing") == []


def test_batch_continues_after_failure_and_reports_failed(tmp_path):
    m1, m2 = media(tmp_path, "a.mp3"), media(tmp_path, "b.mp3")
    rig = Rig(audio=FakeAudio({"a.mp3": MediaError("a.mp3: no audio stream")}))
    r1, r2 = rig.run([m1, m2])
    assert r1.status == "failed" and "a.mp3" in r1.message
    assert r2.status == "ok"
    assert [r.status for r in rig.ui.finished] == ["failed", "ok"]


def test_bad_lyrics_encoding_fails_only_that_file(tmp_path):
    m1, m2 = media(tmp_path, "a.mp3"), media(tmp_path, "b.mp3")
    (tmp_path / "a.txt").write_bytes("こんにちは\n世界\n".encode("shift_jis"))
    r1, r2 = Rig().run([m1, m2])
    assert r1.status == "failed" and "a.txt" in r1.message
    assert r2.status == "ok"


def test_model_loaded_once_per_batch(tmp_path):
    ms = [media(tmp_path, f"s{i}.mp3") for i in range(3)]
    rig = Rig()
    results = rig.run(ms)
    assert [r.status for r in results] == ["ok"] * 3
    assert rig.factory_calls == 1
    assert rig.events.count("close") == 1  # closed once, at the end of the run


def test_cantonese_lrc_traditional_and_yale(tmp_path):
    m = media(tmp_path, "a.mp3")
    (tmp_path / "a.lrc").write_text("[00:00.00]我爱你\n[00:05.00]佢哋喺度\n", encoding="utf-8")
    [res] = Rig().run([m])
    assert res.status == "ok" and res.lang == "yue"
    assert texts(tmp_path / "a.yue.srt")[0] == "我愛你"
    assert texts(tmp_path / "a.yue-yale.srt")[0] == "ngóh oi néih"


def test_mandarin_lrc_gives_zh_pinyin_tracks(tmp_path):
    m = media(tmp_path, "a.mp3")
    (tmp_path / "a.lrc").write_text("[00:00.00]我爱你\n[00:05.00]再见\n", encoding="utf-8")
    [res] = Rig().run([m])
    assert res.status == "ok" and res.lang == "zh"
    assert texts(tmp_path / "a.zh.srt")[0] == "我愛你"
    assert texts(tmp_path / "a.zh-pinyin.srt")[0] == "wǒ ài nǐ"


def test_chinese_detected_from_audio_is_processed(tmp_path):
    m = media(tmp_path)
    rig = Rig(transcriber=FakeTranscriber([], lang="zh"))
    [res] = rig.run([m])
    assert res.status == "ok" and res.lang == "zh"
    assert (tmp_path / "song.zh.srt").exists() and (tmp_path / "song.zh-pinyin.srt").exists()


def test_no_romaji_skips_roman_track(tmp_path):
    [res] = Rig().run([media(tmp_path)], no_romaji=True)
    assert res.status == "ok" and TrackKind.ROMAN not in res.sources
    assert not (tmp_path / "song.ja-romaji.srt").exists()


def test_temp_dirs_removed_on_success_and_failure(tmp_path):
    m1, m2 = media(tmp_path, "a.mp3"), media(tmp_path, "b.mp3")
    audio = FakeAudio()
    rig = Rig(audio=audio, transcriber=FakeTranscriber([], crash=RuntimeError("boom")))
    assert rig.run([m1])[0].status == "failed"
    rig2 = Rig(audio=audio)
    rig2.run([m2])
    assert audio.dsts
    assert all(not d.parent.exists() for d in audio.dsts)


def test_music_mode_separates_and_guards(tmp_path):
    m = media(tmp_path)
    audio = FakeAudio()
    rig = Rig(audio=audio)
    [res] = rig.run([m], music=True)
    assert res.status == "ok"
    names = [d.name for d in audio.dsts]
    assert names == ["audio16.wav", "audio44.wav", "vocals16.wav"]
    assert "separate" in rig.ui.stages


def test_music_job_transcribes_without_previous_text_conditioning(tmp_path):
    tr = FakeTranscriber([])
    Rig(transcriber=tr).run([media(tmp_path)], music=True)
    assert tr.condition_calls == [False]


def test_low_confidence_threshold_depends_on_the_mode(tmp_path):
    from audio_tool.common.config import LOW_CONF_LOGPROB
    from audio_tool.transcribe.config import LOW_CONF_LOGPROB_MUSIC

    tr = FakeTranscriber([])
    Rig(transcriber=tr).run([media(tmp_path)], music=True)
    Rig(transcriber=tr).run([media(tmp_path, "talk.mp3")])
    assert tr.threshold_calls == [LOW_CONF_LOGPROB_MUSIC, LOW_CONF_LOGPROB]


def test_speech_job_keeps_previous_text_conditioning(tmp_path):
    tr = FakeTranscriber([])
    Rig(transcriber=tr).run([media(tmp_path)])
    assert tr.condition_calls == [True]


def test_guard_drops_silent_captions_in_music_mode(tmp_path):
    m = media(tmp_path)
    rig = Rig()
    eng = rig.engines()
    eng.energy_factory = lambda p: (lambda s, e: -80.0 if s == 2.0 else -20.0)
    [res] = run([m], make_opts(music=True), eng, rig.ui)
    assert res.captions == 2
    assert res.flags >= 1
    assert "dropped by hallucination guard" in (tmp_path / "song.transcribe-report.txt").read_text(encoding="utf-8")


def test_guessed_lines_are_clamped_to_music_max(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text("こんにちは\n世界\nさようなら\n", encoding="utf-8")
    aligned = [AlignedLine(0.0, 2.0, 0.9), None, AlignedLine(50.0, 52.0, 0.9)]
    rig = Rig(transcriber=FakeTranscriber([], aligned=aligned))
    [res] = rig.run([m])
    assert res.status == "ok"
    blocks = timing_lines(tmp_path / "song.ja.srt")
    start, end = blocks[1].split(" --> ")

    def secs(t):
        h, mi, rest = t.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000

    assert secs(end) - secs(start) <= MAX_CAPTION_MUSIC_S + LEAD_S + LINGER_S + 0.001  # written times carry lead and linger
    assert "lyric line placed with low confidence" in (tmp_path / "song.transcribe-report.txt").read_text(encoding="utf-8")


def test_flags_on_lines_that_start_together_show_their_own_text(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text("こんにちは\n世界𠮷\nさようなら\n", encoding="utf-8")
    aligned = [AlignedLine(10.0, 10.0, 0.9), None, AlignedLine(20.0, 22.0, 0.9)]  # the second is guessed at 10 s too
    Rig(transcriber=FakeTranscriber([], aligned=aligned)).run([m])
    report = (tmp_path / "song.transcribe-report.txt").read_text(encoding="utf-8")
    entries = {e.splitlines()[0].split("]  ")[1]: e for e in report.split("\n\n") if "]  " in e}
    assert "native: 世界𠮷" in entries["lyric line placed with low confidence"]
    assert "native: 世界𠮷" in entries["unknown characters in romanization"]


LRC3 = "[00:00.00]こんにちは\n[00:10.00]さよなら\n[00:20.00]こんにちは\n"


def test_lrc_with_trilingual_txt_uses_its_romanization(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    (tmp_path / "song.txt").write_text(
        "こんにちは\nkonnichiwa\nGood afternoon to you all friends\n\n"
        "さよなら\nsayonara\nGoodbye for now my dear friend\n",
        encoding="utf-8",
    )
    rig = Rig()
    [res] = rig.run([m])
    assert res.sources[TrackKind.ROMAN] == "published"
    assert texts(tmp_path / "song.ja-romaji.srt") == ["konnichiwa", "sayonara", "konnichiwa"]
    report = (tmp_path / "song.transcribe-report.txt").read_text(encoding="utf-8")
    assert "native + romanization + English triples" in report
    assert "3 of 3 lines matched" in report


def test_plain_txt_beside_lrc_is_ignored_silently(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    (tmp_path / "song.txt").write_text("こんにちは\nさよなら\nこんにちは\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert res.sources[TrackKind.ROMAN] == "generated"
    assert rig.ui.warnings == []


def test_trilingual_fragments_and_joins_carry_roman(tmp_path):
    lrc = "[00:00.00]こんに\n[00:05.00]ちは\n[00:10.00]さよならありがとう\n"
    txt = (
        "こんにちは\nkonnichiwa\nGood afternoon to you all friends\n\n"
        "さよなら\nsayonara\nGoodbye for now my dear friend\n\n"
        "ありがとう\narigatou\nThank you so very much indeed\n"
    )
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(lrc, encoding="utf-8")
    (tmp_path / "song.txt").write_text(txt, encoding="utf-8")
    Rig().run([m])
    assert texts(tmp_path / "song.ja-romaji.srt") == ["konnichiwa", "konnichiwa", "sayonara arigatou"]


def _first_times(path: Path):
    return [b[1].split(" --> ")[0] for b in srt_blocks(path)]


def test_default_timeline_offset_applies_to_every_srt_not_the_report(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    Rig().run([m], timeline_start_s=3600.0)
    for suffix in ("ja", "ja-romaji"):
        assert _first_times(tmp_path / f"song.{suffix}.srt")[:2] == ["01:00:00,000", "01:00:09,950"]
    report = (tmp_path / "song.transcribe-report.txt").read_text(encoding="utf-8")
    assert "offset by 01:00:00 for the Resolve timeline" in report


def test_zero_timeline_start_gives_zero_based_srts_and_no_note(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    Rig().run([m], timeline_start_s=0.0)
    assert _first_times(tmp_path / "song.ja.srt")[:2] == ["00:00:00,000", "00:00:09,950"]
    assert "offset by" not in (tmp_path / "song.transcribe-report.txt").read_text(encoding="utf-8")


def test_written_srts_get_timing_rules_and_match_across_tracks(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text("[00:10.00]こんにちは\n[00:12.00]\n", encoding="utf-8")
    [res] = Rig().run([m])
    assert res.status == "ok"
    for suffix in ("ja", "ja-romaji"):
        assert timing_lines(tmp_path / f"song.{suffix}.srt") == ["01:00:09,950 --> 01:00:12,500"]
    report = (tmp_path / "song.transcribe-report.txt").read_text(encoding="utf-8")
    assert "09,950" not in report and "12,500" not in report


class OnsetEnergy:
    """Callable energy with an onsets() method, like VocalEnergy."""

    def __init__(self, found):
        self.found = found
        self.calls = []

    def __call__(self, start, end):
        return -20.0

    def onsets(self, threshold_db, quiet_s, window_s):
        self.calls.append((threshold_db, quiet_s, window_s))
        return list(self.found)


SIX_WORDS = [Word(10.0 + i, 11.0 + i, ch, 0.9) for i, ch in enumerate("あいうえおか")]


def _run_with_energy(tmp_path, energy, **opt_kw):
    rig = Rig(transcriber=FakeTranscriber([], words=SIX_WORDS))
    eng = rig.engines()
    eng.energy_factory = lambda p: energy
    [res] = run([media(tmp_path)], make_opts(**opt_kw), eng, rig.ui)
    return res


def test_song_mode_splits_captions_at_vocal_onsets(tmp_path):
    energy = OnsetEnergy([13.0])
    res = _run_with_energy(tmp_path, energy, music=True)
    assert res.captions == 2
    assert energy.calls == [(-35.0, 0.15, 0.05)]


def test_speech_mode_does_not_ask_for_onsets(tmp_path):
    energy = OnsetEnergy([13.0])
    res = _run_with_energy(tmp_path, energy)
    assert res.captions == 1
    assert energy.calls == []


def test_song_mode_without_onset_source_does_not_split(tmp_path):
    res = _run_with_energy(tmp_path, lambda s, e: -20.0, music=True)
    assert res.captions == 1


def test_song_mode_with_no_energy_does_not_crash(tmp_path):
    res = _run_with_energy(tmp_path, None, music=True)
    assert res.captions == 1


MIXED_WORDS = [
    Word(0.0, 0.3, "君が", 0.9),
    Word(0.3, 0.6, "好き", 0.9),
    Word(0.6, 0.8, " I", 0.9),
    Word(0.8, 1.0, " love", 0.9),
    Word(1.0, 1.2, " you", 0.9),
    Word(1.2, 1.4, " so", 0.9),
    Word(1.4, 1.6, " much", 0.9),
    Word(3.0, 3.3, " Hold", 0.9),
    Word(3.3, 3.6, " me", 0.9),
    Word(3.6, 3.9, " tight", 0.9),
]


def test_mixed_english_keeps_spaces_on_every_track(tmp_path):
    m = media(tmp_path)
    rig = Rig(transcriber=FakeTranscriber([], words=MIXED_WORDS))
    [res] = rig.run([m], lang="ja")
    assert res.status == "ok"
    assert texts(tmp_path / "song.ja.srt") == ["君が好きI love you\nso much", "Hold me tight"]
    roman = texts(tmp_path / "song.ja-romaji.srt")
    assert roman[0].replace("\n", " ").endswith("I love you so much")
    assert roman[1] == "Hold me tight"


def report(folder):
    return (folder / "song.transcribe-report.txt").read_text(encoding="utf-8")


def test_writes_no_english(tmp_path):
    m = media(tmp_path)
    [res] = Rig().run([m])
    assert (res.status, res.lang, res.captions) == ("ok", "ja", 3)
    assert res.sources == {TrackKind.NATIVE: "transcribed", TrackKind.ROMAN: "generated"}
    written = sorted(p.name for p in tmp_path.iterdir())
    assert written == ["song.ja-romaji.srt", "song.ja.srt", "song.mp3", "song.transcribe-report.txt"]
    assert timing_lines(tmp_path / "song.ja-romaji.srt") == timing_lines(tmp_path / "song.ja.srt")
    assert texts(tmp_path / "song.ja-romaji.srt")[0].startswith("konnichi")
    assert report(tmp_path).startswith("audio-tool transcribe report: song.mp3\n")
    assert "audio-tool translate" not in report(tmp_path)


@pytest.mark.parametrize(
    "name, text",
    [
        ("song.en.txt", "Hello\nWorld\n"),
        ("song.txt", "こんにちは\nHello\n\n世界\nWorld\n"),
        ("song.lrc", "[00:00.00]こんにちは\n[00:00.00]Hello\n"),
    ],
)
def test_published_english_is_mentioned(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")
    rig = Rig()
    rig.run([media(tmp_path)])
    assert f"{name} has published English; run 'audio-tool translate' on song.ja.srt to use it" in report(tmp_path)
    assert any("audio-tool translate" in w for w in rig.ui.warnings)


def test_english_beside_the_lrc_is_mentioned(tmp_path):
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    (tmp_path / "song.txt").write_text("こんにちは\nHello\n", encoding="utf-8")
    Rig().run([media(tmp_path)])
    assert "song.txt has published English" in report(tmp_path)


def test_bilingual_txt_is_read_as_lyrics(tmp_path):
    (tmp_path / "song.txt").write_text("こんにちは\nHello\n\n世界\nWorld\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([media(tmp_path)])
    assert rig.transcriber.align_calls == [["こんにちは", "世界"]]
    assert res.sources[TrackKind.NATIVE] == "lyrics"
    assert "native + Latin line pairs" in report(tmp_path)


def test_trilingual_txt_without_lrc(tmp_path):
    (tmp_path / "song.txt").write_text(
        "こんにちは\nkonnichiwa\nGood afternoon to you all friends\n\n"
        "さよなら\nsayonara\nGoodbye for now my dear friend\n",
        encoding="utf-8",
    )
    rig = Rig()
    rig.run([media(tmp_path)])
    assert rig.transcriber.align_calls == [["こんにちは", "さよなら"]]
    assert texts(tmp_path / "song.ja-romaji.srt") == ["konnichiwa", "sayonara"]


def test_published_roman_count_mismatch_falls_back_and_reports(tmp_path):
    (tmp_path / "song.txt").write_text("こんにちは\n世界\n", encoding="utf-8")
    (tmp_path / "song.roman.txt").write_text("only one\n", encoding="utf-8")
    [res] = Rig().run([media(tmp_path)])
    assert res.sources[TrackKind.ROMAN] == "generated"
    assert "whole file  [roman]  published file ignored\n    detail: song.roman.txt: 1 lines, expected 2\n" in report(tmp_path)
    assert "native: \n" not in report(tmp_path)


def test_old_english_alone_does_not_skip(tmp_path):
    (tmp_path / "song.ja-en.srt").write_text("old", encoding="utf-8")
    assert Rig().run([media(tmp_path)])[0].status == "ok"


def test_overwrite_warns_about_stale_english(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.ja.srt").write_text("old", encoding="utf-8")
    (tmp_path / "song.ja-en.srt").write_text("old English", encoding="utf-8")
    rig = Rig()
    rig.run([m], overwrite=True)
    [warning] = [w for w in rig.ui.warnings if "song.ja-en.srt" in w]
    assert "out of date" in warning and "audio-tool translate --overwrite" in warning
    assert (tmp_path / "song.ja-en.srt").read_text(encoding="utf-8") == "old English"


def test_native_srt_is_kept_when_a_later_stage_crashes(tmp_path, monkeypatch):
    def crash(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr("audio_tool.transcribe.pipeline.romanize", crash)
    [res] = Rig().run([media(tmp_path)])
    assert res.status == "failed" and "boom" in res.message
    assert (tmp_path / "song.ja.srt").exists() and "boom" in report(tmp_path)


def test_chinese_lines_in_a_japanese_lrc_are_not_called_english(tmp_path):
    (tmp_path / "song.lrc").write_text("[00:00.00]こんにちは\n[00:00.00]你好\n", encoding="utf-8")
    Rig().run([media(tmp_path)])
    assert "published English" not in report(tmp_path)


def test_transcribe_reports_progress_for_audio_and_separation(tmp_path):
    rig = Rig()
    rig.run([media(tmp_path)], music=True)
    by_stage = {s: [(d, t) for name, d, t in rig.ui.progressed if name == s] for s in ("audio", "separate")}
    assert by_stage["audio"] == [(15.0, 60.0), (30.0, 60.0), (45.0, 60.0), (60.0, 60.0)]  # two extractions, half each
    assert by_stage["separate"] == [(30.0, 60.0), (60.0, 60.0)]


def test_speech_audio_progress_is_one_extraction(tmp_path):
    rig = Rig()
    rig.run([media(tmp_path)])
    assert [(d, t) for name, d, t in rig.ui.progressed if name == "audio"] == [(30.0, 60.0), (60.0, 60.0)]
