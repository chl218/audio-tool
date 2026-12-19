import json
import re

import pytest

from audio_tool.common.models import Caption, TrackKind
from audio_tool.common.srt import parse_srt, render_srt
from audio_tool.translate.ollama_client import OllamaUnavailable
from audio_tool.translate.pipeline import TranslateOptions, run
from fakes import FakeOllama, FakeUi, texts, timing_lines

THREE = ("こんにちは", "さよなら", "こんにちは")
LRC3 = "[00:00.00]こんにちは\n[00:10.00]さよなら\n[00:20.00]こんにちは\n"


def srt(folder, lines=THREE, name="song.ja.srt", step=10.0):
    p = folder / name
    p.write_bytes(render_srt([Caption(i * step, i * step + 2.0, t) for i, t in enumerate(lines)]).encode("utf-8"))
    return p


class Rig:
    def __init__(self, ollama=None):
        self.ollama = ollama or FakeOllama()
        self.ui = FakeUi()
        self.sleeps = []

    def run(self, inputs, **opts):
        return run(inputs, TranslateOptions(**opts), self.ollama, self.ui, self.sleeps.append)

    @property
    def sent(self):
        return "\n".join(self.ollama.translate_calls + self.ollama.match_calls + self.ollama.check_calls)


def report(folder, name="song.translate-report.txt"):
    return (folder / name).read_text("utf-8")


# ------------------------------------------------------------------ plain translation


def test_srt_is_translated_at_its_own_times(tmp_path):
    src = srt(tmp_path, ("こんにちは", "世界", "さようなら"))
    [res] = Rig().run([src])
    assert (res.status, res.lang, res.captions) == ("ok", "ja", 3)
    assert res.sources[TrackKind.EN] == "generated"
    assert texts(tmp_path / "song.ja-en.srt") == ["T1", "T2", "T3"]
    assert timing_lines(tmp_path / "song.ja-en.srt") == timing_lines(src)


def test_lrc_and_txt_keep_their_format(tmp_path):
    (tmp_path / "a.lrc").write_text(LRC3, "utf-8")
    (tmp_path / "b.txt").write_text("猫がいる\n\n歩く\n", "utf-8")
    assert [r.status for r in Rig().run([tmp_path / "a.lrc", tmp_path / "b.txt"])] == ["ok", "ok"]
    assert (tmp_path / "a.ja-en.lrc").read_text("utf-8").startswith("[00:00.00]T1\n")
    assert (tmp_path / "b.ja-en.txt").read_text("utf-8") == "T3\n\nT4\n"


@pytest.mark.parametrize("published", [True, False])
def test_captions_without_words_pass_through(tmp_path, published):
    src = srt(tmp_path, ("こんにちは", "", "♪", "123", "世界"))
    if published:
        (tmp_path / "song.en.txt").write_text("Hello\nWorld\n", "utf-8")
    rig = Rig()
    [res] = rig.run([src], check=True)
    got = [c.text for c in parse_srt((tmp_path / "song.ja-en.srt").read_text("utf-8"))]
    assert len(got) == res.captions == 5 and got[1:4] == ["", "♪", "123"]
    assert got[0] == ("Hello" if published else "T1")
    assert "♪" not in rig.sent and "123" not in rig.sent
    assert "not from the published" not in report(tmp_path)


def test_out_of_order_captions_keep_order_and_times(tmp_path):
    src = tmp_path / "song.ja.srt"
    caps = [Caption(10.0, 14.0, "世界"), Caption(2.0, 3.0, "こんにちは"), Caption(12.0, 13.0, "愛")]
    src.write_bytes(render_srt(caps).encode("utf-8"))
    Rig().run([src], music=True)
    assert timing_lines(tmp_path / "song.ja-en.srt") == timing_lines(src)
    assert texts(tmp_path / "song.ja-en.srt") == ["T1", "T2", "T3"]


def test_summary_says_song_or_speech(tmp_path):
    src = srt(tmp_path)
    assert Rig().run([src])[0].message == "as speech"
    assert Rig().run([src], music=True, overwrite=True)[0].message == "as song"


class _LongEnglishOllama(FakeOllama):
    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        if '"translations"' in system:
            ids = [int(m) for m in re.findall(r"^\[(\d+)\]", user, re.M)]
            return json.dumps({"translations": [{"n": n, "en": "the rain keeps falling on us all."} for n in ids]})
        return super().chat_json(model, system, user, temperature, schema)


def test_english_is_formatted_and_reading_speed_flagged(tmp_path):
    src = tmp_path / "song.ja.srt"
    src.write_bytes(render_srt([Caption(0, 1, "こんにちは"), Caption(1, 6, "世界")]).encode("utf-8"))
    Rig(_LongEnglishOllama()).run([src], music=True)
    assert texts(tmp_path / "song.ja-en.srt") == ["The rain keeps falling on us all"] * 2
    assert report(tmp_path).count("reading speed above 20 characters per second") == 1
    assert "00:00:00,000  [en]  reading speed" in report(tmp_path)


# ------------------------------------------------------------------ published English


def test_published_by_count_for_lyrics(tmp_path):
    (tmp_path / "song.lrc").write_text(LRC3, "utf-8")
    (tmp_path / "song.en.txt").write_text("One\nTwo\nThree\n", "utf-8")
    rig = Rig()
    [res] = rig.run([srt(tmp_path)])
    assert texts(tmp_path / "song.ja-en.srt") == ["One", "Two", "Three"]
    assert res.sources[TrackKind.EN] == "published (3/3 captions from song.en.txt)"
    assert rig.sent == ""


def test_wrong_count_for_lyrics_is_ignored_with_warning(tmp_path):
    (tmp_path / "song.lrc").write_text(LRC3, "utf-8")
    (tmp_path / "song.en.txt").write_text("only one\n", "utf-8")
    rig = Rig()
    [res] = rig.run([srt(tmp_path)])
    assert res.sources[TrackKind.EN] == "generated"
    assert texts(tmp_path / "song.ja-en.srt") == ["T1", "T2", "T1"]
    assert report(tmp_path).endswith(
        "whole file  [en]  published file ignored\n    detail: song.en.txt: 1 lines, expected 3\n"
    )
    assert any("song.en.txt" in w for w in rig.ui.warnings)


def test_wrong_count_for_txt_lyrics_still_gets_a_report(tmp_path):
    (tmp_path / "song.txt").write_text("猫がいる\n歩く\n", "utf-8")
    (tmp_path / "song.en.txt").write_text("only one\n", "utf-8")
    [res] = Rig().run([tmp_path / "song.txt"])
    assert res.status == "ok", res.message
    assert "whole file  [en]  published file ignored" in report(tmp_path, "song.txt.translate-report.txt")


def test_partial_published_sends_only_the_rest(tmp_path):
    (tmp_path / "song.lrc").write_text(LRC3, "utf-8")
    (tmp_path / "song.txt").write_text("こんにちは\nHello\n", "utf-8")
    rig = Rig()
    rig.run([srt(tmp_path)])
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello", "T1", "Hello"]
    assert "2 of 3 lines matched" in report(tmp_path)
    assert "さよなら" in rig.sent and "こんにちは" not in rig.sent


def test_partial_published_flags_only_the_rest(tmp_path):
    (tmp_path / "song.lrc").write_text(LRC3, "utf-8")
    (tmp_path / "song.txt").write_text("こんにちは\nHello\n", "utf-8")
    Rig(FakeOllama(crash=OllamaUnavailable("down"))).run([srt(tmp_path)])
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello", "[translation failed]", "Hello"]
    assert report(tmp_path).count("[en]  translation failed") == 1


@pytest.mark.parametrize(
    "lyrics, txt, english, matched",
    [
        (("こんに", "ちは", "さよ", "な", "ら"), "こんにちは\nHello there\n\nさよなら\nGoodbye now\n",
         ["Hello there"] * 2 + ["Goodbye now"] * 3, "5 of 5 lines matched (0 exact, 5 fragments, 0 joined)"),
        (("こんにちはさようなら", "ありがとう"), "こんにちは\nHello\n\nさようなら\nGoodbye\n\nありがとう\nThanks\n",
         ["Hello Goodbye", "Thanks"], "2 of 2 lines matched (1 exact, 0 fragments, 1 joined)"),
        (("こんに", "ちはさ"), "こんにちは\nHello\n\nさようなら\nGoodbye\n", ["T1", "T2"], "0 of 2 lines matched"),
        (("こんにちは", "さよなら"),
         "こんにちは\nkonnichiwa\nGood afternoon to you all friends\n\nさよなら\nsayonara\nGoodbye for now my dear friend\n",
         ["Good afternoon to you all friends", "Goodbye for now my dear friend"], "2 of 2 lines matched"),
    ],
)  # fmt: skip
def test_native_line_pairing(tmp_path, lyrics, txt, english, matched):
    (tmp_path / "song.lrc").write_text("".join(f"[00:{i * 5:02d}.00]{t}\n" for i, t in enumerate(lyrics)), "utf-8")
    (tmp_path / "song.txt").write_text(txt, "utf-8")
    Rig().run([tmp_path / "song.lrc"])
    got = [line[10:] for line in (tmp_path / "song.ja-en.lrc").read_text("utf-8").splitlines() if line[10:]]
    assert got == english
    assert matched in report(tmp_path, "song.lrc.translate-report.txt")


def test_equal_counts_are_not_trusted_for_transcribed_songs(tmp_path):
    (tmp_path / "song.en.txt").write_text("Hello\nWorld\nGoodbye\n", "utf-8")
    rig = Rig()
    [res] = rig.run([srt(tmp_path, ("こんにちは", "世界", "さようなら"))])
    assert rig.ollama.translate_calls and len(rig.ollama.match_calls) == 1  # drafts first, then matching
    assert res.sources[TrackKind.EN] == "published (3/3 captions from song.en.txt)"
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello", "World", "Goodbye"]
    assert "en=published (3/3 captions from song.en.txt)" in report(tmp_path)


def test_unmatched_caption_keeps_the_draft_is_flagged_and_checked(tmp_path):
    en = tmp_path / "mine.txt"
    en.write_text("Hello\nWorld\n", "utf-8")
    rig = Rig()
    rig.run([srt(tmp_path, ("こんにちは", "世界", "さようなら"))], translation=en, check=True)
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello", "World", "T3"]
    assert "not from the published translation" in report(tmp_path)
    [checked] = rig.ollama.check_calls
    assert "さようなら" in checked and "世界" not in checked


class _RetryingOllama(FakeOllama):
    """Drops the first item of every first translation request, so each batch is retried."""

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        reply = super().chat_json(model, system, user, temperature, schema)
        if '"translations"' in system and temperature == 0.2:
            data = json.loads(reply)
            data["translations"] = data["translations"][1:]
            return json.dumps(data)
        return reply


def test_draft_flags_only_on_captions_without_file_english(tmp_path):
    en = tmp_path / "mine.txt"
    en.write_text("Hello\nWorld\n", "utf-8")
    Rig(_RetryingOllama()).run([srt(tmp_path, ("こんにちは", "世界", "さようなら"))], translation=en)
    assert "translation retried" not in report(tmp_path)  # only caption 1 was, and it shows the file's English


# ------------------------------------------------------------------ check, Ollama and marks


def test_check_runs_after_all_translations(tmp_path):
    ollama = FakeOllama()
    a, b = srt(tmp_path, ("猫",), "a.ja.srt"), srt(tmp_path, ("傘",), "b.ja.srt")
    results = Rig(ollama).run([a, b], check=True)
    assert [r.status for r in results] == ["ok", "ok"]
    assert ollama.events == ["translate", "translate", "check", "check"]  # one model, so it stays loaded
    assert "check=qwen3.5:9b" in report(tmp_path, "a.translate-report.txt")


def test_check_uses_the_model_that_translated(tmp_path):
    Rig().run([srt(tmp_path, ("猫",))], check=True, llm="a:1")
    assert "check=a:1" in report(tmp_path)


def test_a_second_check_model_is_loaded_after_the_first_is_unloaded(tmp_path):
    ollama = FakeOllama()
    Rig(ollama).run([srt(tmp_path, ("猫",))], check=True, check_llm="b:2")
    assert ollama.events == ["translate", "unload:qwen3.5:9b", "check"]
    assert "check=b:2" in report(tmp_path)


def test_ollama_500_after_a_model_load_is_retried(tmp_path):
    rig = Rig(FakeOllama(fail_first=2))
    rig.run([srt(tmp_path, ("猫",))])
    assert texts(tmp_path / "song.ja-en.srt") == ["T1"] and rig.sleeps == [2.0, 2.0]


def test_ollama_retry_gives_up_after_three_tries(tmp_path):
    rig = Rig(FakeOllama(fail_first=99))
    [res] = rig.run([srt(tmp_path)])
    assert res.status == "failed" and rig.ollama.attempts == 3
    assert texts(tmp_path / "song.ja-en.srt") == ["[translation failed]"] * 3


def test_lyric_marks_on_songs(tmp_path):
    Rig().run([srt(tmp_path)], music=True, lyric_marks="italic")
    assert all(t.startswith("<i>") and t.endswith("</i>") for t in texts(tmp_path / "song.ja-en.srt"))


def test_lyric_marks_on_lrc_warn(tmp_path):
    (tmp_path / "a.lrc").write_text(LRC3, "utf-8")
    rig = Rig()
    rig.run([tmp_path / "a.lrc"], lyric_marks="notes")
    assert "\u266a" not in (tmp_path / "a.ja-en.lrc").read_text("utf-8")
    assert len([w for w in rig.ui.warnings if "--lyric-marks" in w]) == 1


# ------------------------------------------------------------------ files


def test_english_input_is_skipped(tmp_path):
    [res] = Rig(FakeOllama(forbid=True)).run([srt(tmp_path, ("Hello",), "song.en.srt")])
    assert res.status == "skipped" and "English" in res.message


def test_existing_output_is_skipped_without_overwrite(tmp_path):
    src = srt(tmp_path)
    (tmp_path / "song.ja-en.srt").write_text("mine", "utf-8")
    [res] = Rig(FakeOllama(forbid=True)).run([src])
    assert res.status == "skipped" and "--overwrite" in res.message
    assert (tmp_path / "song.ja-en.srt").read_text("utf-8") == "mine"
    assert Rig().run([src], overwrite=True)[0].status == "ok"


def test_two_inputs_never_write_the_same_file(tmp_path):
    a, b = srt(tmp_path, ("猫",), "song.ja.srt"), srt(tmp_path, ("傘をさす",), "song.srt")
    results = Rig().run([a, b], overwrite=True)
    assert [r.status for r in results] == ["ok", "failed"]
    assert "song.ja-en.srt" in results[1].message


def test_one_bad_file_does_not_stop_the_batch(tmp_path):
    bad = tmp_path / "bad.srt"
    bad.write_bytes("猫".encode("shift-jis"))
    results = Rig().run([bad, srt(tmp_path)])
    assert [r.status for r in results] == ["failed", "ok"]
    assert "bad.srt: not UTF-8 text" in results[0].message


def test_out_folder_is_created(tmp_path):
    Rig().run([srt(tmp_path)], out=tmp_path / "subs")
    assert (tmp_path / "subs" / "song.ja-en.srt").exists()
    assert (tmp_path / "subs" / "song.translate-report.txt").exists()


def test_report_contents(tmp_path):
    Rig().run([srt(tmp_path)], music=True)
    text = report(tmp_path)
    assert text.startswith("audio-tool translate report: song.ja.srt\n")
    assert "Read as a song." in text and "Times below are those in the input file." in text
    assert "translate=qwen3.5:9b" in text
    (tmp_path / "b.txt").write_text("猫がいる\n\n歩く\n", "utf-8")
    Rig(FakeOllama(crash=OllamaUnavailable("down"))).run([tmp_path / "b.txt"])
    assert "line 2  [en]  translation failed" in report(tmp_path, "b.txt.translate-report.txt")


# ------------------------------------------------------------------ found in the final review


@pytest.mark.parametrize("odd", ["1, 2, 3, 4!", "...", "The word 猫 means cat"])
@pytest.mark.parametrize("name", ["song.lrc", "song.ja.srt"])
def test_english_file_with_an_odd_line_still_pairs_by_count(tmp_path, odd, name):
    (tmp_path / "song.lrc").write_text(LRC3, "utf-8")
    srt(tmp_path)
    (tmp_path / "song.en.txt").write_text(f"A cat\n{odd}\nWalking\n", "utf-8")
    rig = Rig()
    [res] = rig.run([tmp_path / name])
    assert res.sources[TrackKind.EN] == "published (3/3 captions from song.en.txt)"
    assert rig.ollama.translate_calls == []


def test_bilingual_lines_are_never_paired_by_count(tmp_path):
    (tmp_path / "song.lrc").write_text("[00:00.00]猫\n[00:05.00]犬\n[00:10.00]鳥が\n[00:15.00]歩く\n", "utf-8")
    (tmp_path / "song.en.txt").write_text("猫\nCat\n犬\nDog\n", "utf-8")
    Rig().run([tmp_path / "song.lrc"])
    out = (tmp_path / "song.ja-en.lrc").read_text("utf-8")
    assert "[00:00.00]Cat" in out and "[00:05.00]Dog" in out and "猫" not in out


def test_a_chinese_translation_in_the_lrc_is_not_english(tmp_path):
    (tmp_path / "song.lrc").write_text("[00:01.00]猫がいる\n[00:01.00]有一只猫\n[00:05.00]歩く\n[00:05.00]Walking\n", "utf-8")
    rig = Rig()
    [res] = rig.run([tmp_path / "song.lrc"])
    out = (tmp_path / "song.ja-en.lrc").read_text("utf-8")
    assert "有一只猫" not in out and "Walking" in out
    assert res.sources[TrackKind.EN] == "published (1/2 captions from song.lrc)"
    assert any("not English" in w for w in rig.ui.warnings)


@pytest.mark.parametrize("name", ["song.lrc", "song.ja.srt"])
def test_lrc_english_is_used_when_the_txt_matches_nothing(tmp_path, name):
    (tmp_path / "song.lrc").write_text("[00:00.00]猫がいる\n[00:00.00]A cat\n", "utf-8")
    (tmp_path / "song.txt").write_text("全然違う歌詞\nUnrelated\n", "utf-8")
    srt(tmp_path, ("猫がいる",))
    rig = Rig()
    [res] = rig.run([tmp_path / name])
    assert res.sources[TrackKind.EN] == "published (1/1 captions from song.lrc)"
    assert rig.ollama.translate_calls == []
    assert not any("used instead" in w for w in rig.ui.warnings)


@pytest.mark.parametrize("marks", ["none", "notes", "italic"])
def test_captions_without_words_are_written_exactly_as_they_were(tmp_path, marks):
    src = srt(tmp_path, ("こんにちは", "", "♪", "10\n20"))
    Rig().run([src], music=True, lyric_marks=marks)
    got = [c.text for c in parse_srt((tmp_path / "song.ja-en.srt").read_text("utf-8"))]
    assert got[1:] == ["", "♪", "10\n20"]


def test_the_report_says_which_english_won(tmp_path):
    (tmp_path / "song.lrc").write_text("[00:00.00]猫がいる\n[00:00.00]From lrc\n", "utf-8")
    (tmp_path / "song.txt").write_text("猫がいる\nFrom txt\n", "utf-8")
    rig = Rig()
    rig.run([tmp_path / "song.lrc"])
    assert "From txt" in (tmp_path / "song.ja-en.lrc").read_text("utf-8")
    assert any("song.txt used instead of the English lines in song.lrc" in w for w in rig.ui.warnings)


# ------------------------------------------------------------------ captions that start together


def _together(folder, *lines):
    """Captions that all start at 1 s, as when two people speak at once."""
    src = folder / "song.ja.srt"
    src.write_bytes(render_srt([Caption(1.0, 3.0, t) for t in lines]).encode("utf-8"))
    return src


def _flagged(folder, reason):
    """The lines below each report entry with this reason."""
    entries = report(folder).split("\n\n")
    return [[line.strip() for line in e.strip().splitlines()[1:]] for e in entries if reason in e.splitlines()[0]]


def test_failed_captions_that_start_together_show_their_own_text(tmp_path):
    Rig(FakeOllama(crash=OllamaUnavailable("down"))).run([_together(tmp_path, "こんにちは", "世界")])
    assert _flagged(tmp_path, "translation failed") == [
        ["native: こんにちは", "en: [translation failed]"],
        ["native: 世界", "en: [translation failed]"],
    ]


class _SecondIsBad(FakeOllama):
    """Good, short English for the first caption; long English for the second, which the check dislikes."""

    long = "this english line is far too long to read in the time"

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        ids = [int(m) for m in re.findall(r"^\[(\d+)\]", user, re.M)]
        if '"translations"' in system:
            return json.dumps({"translations": [{"n": n, "en": self.long if n == 2 else "Hi"} for n in ids]})
        if '"results"' in system:
            bad = {"ok": False, "reason": "wrong", "perspective_flip": True, "stiff": True}
            return json.dumps({"results": [{"n": n, "ok": True, "reason": ""} | (bad if n == 2 else {}) for n in ids]})
        return super().chat_json(model, system, user, temperature, schema)


@pytest.mark.parametrize("reason", ["reading speed", "meaning mismatch", "perspective changes", "stiff or literal"])
def test_second_caption_of_a_shared_start_shows_its_own_text(tmp_path, reason):
    Rig(_SecondIsBad()).run([_together(tmp_path, "こんにちは", "世界")], music=True, check=True)
    [lines] = _flagged(tmp_path, reason)
    assert lines[-2:] == ["native: 世界", "en: This english line is far too long to read in the time"]


def test_check_that_could_not_run_shows_the_first_caption_it_missed(tmp_path):
    class NoSecond(FakeOllama):
        def chat_json(self, model, system, user, temperature=0.2, schema=None):
            if '"results"' in system:
                return json.dumps({"results": [{"n": 1, "ok": True, "reason": ""}]})
            return super().chat_json(model, system, user, temperature, schema)

    Rig(NoSecond()).run([_together(tmp_path, "こんにちは", "世界")], check=True)
    [lines] = _flagged(tmp_path, "check could not run")
    assert lines[-2:] == ["native: 世界", "en: T2"]


def test_unmatched_caption_after_one_without_words_shows_its_own_text(tmp_path):
    src = _together(tmp_path, "♪", "こんにちは", "世界")
    (tmp_path / "song.en.txt").write_text("Hello\n", "utf-8")
    Rig().run([src])
    assert texts(tmp_path / "song.ja-en.srt") == ["♪", "Hello", "T2"]
    assert _flagged(tmp_path, "not from the published") == [["detail: T2", "native: 世界", "en: T2"]]


# ------------------------------------------------------------------ Ollama stops answering


class _Flaky(FakeOllama):
    """Ollama that does not answer the calls `down` is true for (calls count from 1)."""

    def __init__(self, down):
        super().__init__()
        self.down, self.calls = down, 0

    def chat_json(self, *args, **kwargs):
        self.calls += 1
        if self.down(self.calls):
            raise OllamaUnavailable("down")
        return super().chat_json(*args, **kwargs)


WORDS = ("猫", "犬", "鳥", "魚")
FAILED = "[translation failed]"
UNFINISHED = "2 of 4 captions not translated (Ollama stopped answering); run it again to redo this file"


def _two_stanzas(folder, name="song.ja.srt"):
    """Four captions sent two at a time: in a song, call 1 reads the meaning, 2 and 3 translate."""
    src = folder / name
    times = (0.0, 3.0, 60.0, 63.0)
    src.write_bytes(render_srt([Caption(s, s + 2.0, w) for s, w in zip(times, WORDS)]).encode("utf-8"))
    return src


def _unfinished(folder, **opts):
    """A song whose second half was not translated because Ollama went away."""
    src = _two_stanzas(folder)
    [res] = Rig(_Flaky(lambda n: n > 2)).run([src], music=True, **opts)
    return src, res


def test_a_brief_failure_in_the_middle_is_retried(tmp_path):
    rig = Rig(_Flaky(lambda n: n in (3, 4)))
    [res] = rig.run([_two_stanzas(tmp_path)], music=True)
    assert res.status == "ok" and rig.sleeps == [2.0, 2.0]
    assert texts(tmp_path / "song.ja-en.srt") == ["T1", "T2", "T3", "T4"]


def test_a_file_ollama_did_not_finish_is_failed(tmp_path):
    _, res = _unfinished(tmp_path)
    assert (res.status, res.message) == ("failed", UNFINISHED)
    assert texts(tmp_path / "song.ja-en.srt") == ["T1", "T2", FAILED, FAILED]
    assert f"  - {UNFINISHED}\n" in report(tmp_path)
    assert report(tmp_path).count("[en]  translation failed") == 2


def test_the_next_file_is_still_tried(tmp_path):
    a, b = _two_stanzas(tmp_path, "a.ja.srt"), _two_stanzas(tmp_path, "b.ja.srt")
    results = Rig(_Flaky(lambda n: 3 <= n <= 5)).run([a, b], music=True)
    assert [r.status for r in results] == ["failed", "ok"]


def test_an_unfinished_file_is_not_checked(tmp_path):
    src = _two_stanzas(tmp_path)
    rig = Rig(_Flaky(lambda n: 3 <= n <= 5))
    [res] = rig.run([src], music=True, check=True)
    assert res.message == UNFINISHED and rig.ollama.check_calls == []


def test_unusable_replies_do_not_make_a_file_unfinished(tmp_path):
    class Useless(FakeOllama):
        def chat_json(self, *args, **kwargs):
            return "{}"

    src = srt(tmp_path)
    assert Rig(Useless()).run([src])[0].status == "ok"
    assert texts(tmp_path / "song.ja-en.srt") == [FAILED] * 3
    assert Rig().run([src])[0].status == "skipped"


def test_a_file_fully_covered_by_published_english_is_finished(tmp_path):
    (tmp_path / "song.en.txt").write_text("Hello\n", "utf-8")
    rig = Rig(_Flaky(lambda n: n <= 3))  # the drafts fail, then the matching works
    [res] = rig.run([srt(tmp_path, ("こんにちは",))])
    assert res.status == "ok" and texts(tmp_path / "song.ja-en.srt") == ["Hello"]


@pytest.mark.parametrize("name", ["song.ja.srt", "song.lrc", "song.txt"])
def test_the_next_run_redoes_an_unfinished_file(tmp_path, name):
    src = tmp_path / name
    if name.endswith("srt"):
        srt(tmp_path)
    else:
        src.write_text(LRC3 if name.endswith("lrc") else "猫がいる\n歩く\n", "utf-8")
    assert Rig(FakeOllama(crash=OllamaUnavailable("down"))).run([src])[0].status == "failed"
    assert Rig(FakeOllama(crash=OllamaUnavailable("down"))).run([src])[0].status == "failed"
    assert Rig().run([src])[0].status == "ok"
    assert FAILED not in (tmp_path / f"song.ja-en{src.suffix}").read_text("utf-8")
    assert Rig(FakeOllama(forbid=True)).run([src])[0].status == "skipped"


def test_an_unfinished_file_in_the_out_folder_is_redone(tmp_path):
    src, _ = _unfinished(tmp_path, out=tmp_path / "subs")
    assert Rig().run([src], music=True, out=tmp_path / "subs")[0].status == "ok"


def test_an_unfinished_file_edited_by_hand_is_kept(tmp_path):
    src, _ = _unfinished(tmp_path)
    out = tmp_path / "song.ja-en.srt"
    mine = out.read_bytes().replace(b"T1", b"My own line")
    out.write_bytes(mine)
    [res] = Rig(FakeOllama(forbid=True)).run([src], music=True)
    assert res.status == "skipped" and out.read_bytes() == mine
    assert res.message == "unfinished, but song.ja-en.srt was changed since; use --overwrite to redo it"


def test_an_unfinished_file_without_its_report_is_kept(tmp_path):
    src, _ = _unfinished(tmp_path)
    (tmp_path / "song.translate-report.txt").unlink()
    [res] = Rig(FakeOllama(forbid=True)).run([src], music=True)
    assert res.status == "skipped" and "output exists" in res.message
