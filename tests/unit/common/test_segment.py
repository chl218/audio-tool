from audio_tool.common.config import MAX_CHARS_LATIN
from audio_tool.common.config import MAX_CHARS_CJK, MAX_LINES_NATIVE
from audio_tool.common.models import Word
from audio_tool.common.text import wrap_text
from audio_tool.common.segment import build_captions, group_words, native_limits, split_at_onsets


def w(t, s, e):
    return Word(s, e, t, 0.9)


def test_speech_caption_breaks_at_max_duration():
    words = [w(f"word{i} ", i * 0.5, i * 0.5 + 0.4) for i in range(30)]
    caps = build_captions(words, "en", "speech")
    assert all(c.end - c.start <= 6.0 for c in caps)
    assert "".join(c.text.replace("\n", " ") + " " for c in caps).split() == [
        f"word{i}" for i in range(30)
    ]


def test_breaks_prefer_pause_and_punctuation():
    words = [w("Hello, ", 0, 0.4), w("there. ", 0.5, 0.9), w("Next ", 2.5, 2.9), w("line ", 3.0, 3.4)]
    assert [c.text for c in build_captions(words, "en", "speech")] == ["Hello, there.", "Next line"]


def test_overflow_breaks_at_last_punctuation():
    words = [w("a" * 20 + ", ", 0, 0.3)] + [w(c * 20 + " ", 0.3 * i, 0.3 * i + 0.3) for i, c in enumerate("bcde", 1)]
    caps = build_captions(words, "en", "speech")
    assert [c.text.replace("\n", " ") for c in caps][0] == "a" * 20 + ","
    assert len(caps) == 2


def test_music_allows_8s_and_min_1s():
    words = [w("ら", i * 1.0, i * 1.0 + 0.9) for i in range(8)]
    caps = build_captions(words, "ja", "music")
    assert len(caps) == 1 and caps[0].end - caps[0].start <= 8.0
    assert all(c.end - c.start >= 1.0 for c in build_captions([w("あ", 0, 0.2)], "ja", "music"))


def test_short_caption_extends_only_to_next_start():
    # a 0.7 s pause forces a break; the short first caption stops at the next start
    words = [w("あ", 0, 0.2), w("い", 0.9, 1.9)]
    caps = build_captions(words, "ja", "speech")
    assert [c.text for c in caps] == ["あ", "い"]
    assert caps[0].end == 0.9


def test_cjk_joins_without_spaces_korean_keeps_spaces():
    assert build_captions([w("東", 0, 0.3), w("京", 0.3, 0.6)], "ja", "speech")[0].text == "東京"
    assert build_captions([w(" 사랑", 0, 0.3), w(" 해", 0.3, 0.6)], "ko", "speech")[0].text == "사랑 해"


def test_empty_input():
    assert build_captions([], "en", "speech") == []


def test_wrap_text_lines_and_overflow():
    assert wrap_text("a" * 10, 16, 2) == "a" * 10
    assert wrap_text("one two three four", 9, 2) == "one two\nthree four"
    assert wrap_text("aa bb cc dd ee ff", 5, 2) == "aa bb\ncc dd ee ff"
    assert wrap_text("東" * 40, 16, 2).split("\n") == ["東" * 16, "東" * 24]


def test_native_limits():
    assert native_limits("en") == (MAX_CHARS_LATIN, MAX_LINES_NATIVE)
    assert native_limits("ja") == (MAX_CHARS_CJK, MAX_LINES_NATIVE)


def test_wrapped_lines_stay_within_per_line_limit():
    words = [w(" " + "a" * 13, 0, 0.3), w(" " + "b" * 14, 0.3, 0.6), w(" " + "c" * 2, 0.6, 0.9)]
    caps = build_captions(words, "ko", "speech")
    for c in caps:
        lines = c.text.split("\n")
        assert len(lines) <= MAX_LINES_NATIVE
        assert all(len(line) <= MAX_CHARS_CJK for line in lines)


def test_single_stretched_word_is_capped_at_max_duration():
    caps = build_captions([w("long ", 10.0, 31.0)], "en", "speech")
    assert (caps[0].start, caps[0].end) == (10.0, 16.0)
    caps = build_captions([w("long ", 10.0, 31.0)], "en", "music")
    assert caps[0].end == 18.0


def _six():
    """Six 1 s words over [10, 16], no pauses."""
    return [w(f"w{i}", 10.0 + i, 11.0 + i) for i in range(6)]


def _groups(words, lang="en"):
    return group_words(words, lang, "music")


def test_group_words_matches_build_captions_grouping():
    words = _six()
    assert _groups(words) == [words]
    assert len(build_captions(words, "en", "music")) == 1


def test_split_at_onset_cuts_at_nearest_word_and_starts_at_onset():
    caps = split_at_onsets(_groups(_six()), [13.0], "en")
    assert [c.text for c in caps] == ["w0 w1 w2", "w3 w4 w5"]
    assert caps[1].start == 13.0
    assert caps[0].start == 10.0 and caps[0].end == 13.0  # last word ends at 13.0, capped at the onset


def test_split_cuts_at_word_nearest_the_onset_not_the_onset_itself():
    caps = split_at_onsets(_groups(_six()), [13.4], "en")  # word 3 starts 13.0, word 4 at 14.0
    assert [c.text for c in caps] == ["w0 w1 w2", "w3 w4 w5"]
    assert caps[1].start == 13.4
    assert caps[0].end == 13.0  # last word's end, not stretched to the onset


def test_split_piece_before_is_capped_at_the_onset():
    words = _six()
    caps = split_at_onsets(_groups(words), [12.7], "en")  # nearest word start is 13.0, but the onset is 12.7
    assert [c.text for c in caps] == ["w0 w1 w2", "w3 w4 w5"]
    assert caps[0].end == 12.7


def test_onset_inside_the_head_is_not_split():
    assert len(split_at_onsets(_groups(_six()), [10.5], "en")) == 1


def test_onset_inside_the_tail_is_not_split():
    assert len(split_at_onsets(_groups(_six()), [15.7], "en")) == 1


def test_two_onsets_make_three_captions():
    caps = split_at_onsets(_groups(_six()), [12.0, 14.0], "en")
    assert [c.text for c in caps] == ["w0 w1", "w2 w3", "w4 w5"]
    assert [c.start for c in caps] == [10.0, 12.0, 14.0]


def test_onset_nearest_the_first_word_does_not_split():
    words = [w("a", 10.0, 11.0), w("b", 11.5, 12.5), w("c", 12.5, 16.0)]
    # the onset is past the head margin but nearest the first word, so a piece would be empty
    assert len(split_at_onsets(_groups(words), [10.7], "en")) == 1


def test_two_onsets_with_the_same_nearest_word_cut_once():
    caps = split_at_onsets(_groups(_six()), [13.0, 13.2], "en")
    assert len(caps) == 2


def test_cjk_pieces_are_joined_without_spaces():
    words = [w(ch, 10.0 + i, 11.0 + i) for i, ch in enumerate("你好世界今天")]
    caps = split_at_onsets(_groups(words, "zh"), [13.0], "zh")
    assert [c.text for c in caps] == ["你好世", "界今天"]


def test_latin_pieces_are_joined_with_spaces_and_wrapped():
    word = "abcdefghijklmnopqrstu"  # 21 chars: two of them with a space are 43, over the 42-char line limit
    words = [w(word, 10.0 + i, 11.0 + i) for i in range(3)]
    caps = split_at_onsets(_groups(words), [12.0], "en")
    assert [c.text for c in caps] == [f"{word}\n{word}", word]


def test_split_pieces_conserve_every_word_in_order():
    for n, onsets in ((6, [12.0, 14.0]), (8, [11.2, 12.4, 13.1, 15.0, 16.9]), (5, [12.0, 12.0, 11.0, 99.0])):
        words = [w(f"w{i}", 10.0 + i, 11.0 + i) for i in range(n)]
        for caption_onsets in (onsets, sorted(onsets)):
            caps = split_at_onsets(_groups(words), caption_onsets, "en")
            assert " ".join(c.text.replace("\n", " ") for c in caps).split() == [x.text for x in words]
            assert all(c.text for c in caps)


def test_each_caption_is_cut_by_its_own_onsets_only():
    words = [w("a", 0.0, 1.0), w("b", 1.0, 2.0), w("c", 2.0, 3.0), w("d", 3.0, 4.0), w("e", 10.0, 11.0), w("f", 11.0, 12.0)]
    caps = split_at_onsets(_groups(words), [2.0], "en")
    assert [c.text for c in caps] == ["a b", "c d", "e f"]


def test_short_pieces_get_the_minimum_duration():
    words = [w("a", 10.0, 10.2), w("b", 10.2, 10.4)] + [w(f"x{i}", 10.5 + i, 11.5 + i) for i in range(5)]
    caps = split_at_onsets(_groups(words), [10.9], "en")
    assert [c.text for c in caps] == ["a b", "x0 x1 x2 x3 x4"]
    assert caps[0].end == 10.9  # raised towards 1.0 s, but never past the next caption's start


def test_no_onsets_equals_build_captions():
    words = _six()
    assert split_at_onsets(_groups(words), [], "en") == build_captions(words, "en", "music")


# Mixed English: a space wherever both sides of a join are Latin.


def test_english_inside_japanese_keeps_its_spaces():
    words = [w("愛し", 0, 0.3), w("てる", 0.3, 0.6), w(" I", 0.6, 0.8), w(" love", 0.8, 1.0), w(" you", 1.0, 1.2)]
    assert build_captions(words, "ja", "speech")[0].text == "愛してるI love you"


def test_english_inside_chinese_and_cantonese_keeps_its_spaces():
    for lang in ("zh", "yue"):
        words = [w(" I", 0, 0.2), w(" love", 0.2, 0.4), w(" you", 0.4, 0.6), w("我", 0.6, 0.8), w("愛", 0.8, 1.0)]
        assert build_captions(words, lang, "speech")[0].text == "I love you我愛"


def test_english_after_latin_punctuation_and_digits_keeps_spaces():
    words = [w(" Oh,", 0, 0.2), w(" baby", 0.2, 0.4), w(" 2", 0.4, 0.6), w("大好き", 0.6, 0.8)]
    assert build_captions(words, "ja", "speech")[0].text == "Oh, baby 2大好き"


def test_join_without_latin_on_both_sides_adds_no_space():
    words = [w("好き", 0, 0.2), w(" OK", 0.2, 0.4), w("。", 0.4, 0.5), w(" Yes", 0.5, 0.7)]
    assert build_captions(words, "ja", "speech")[0].text == "好きOK。Yes"


def test_unwrapped_captions_keep_the_line_as_one():
    words = [w(t, i * 0.2, i * 0.2 + 0.2) for i, t in enumerate(["君が", "好き", " I", " love", " you", " so", " much"])]
    assert build_captions(words, "ja", "speech")[0].text == "君が好きI love you\nso much"
    assert build_captions(words, "ja", "speech", wrap=False)[0].text == "君が好きI love you so much"
    groups = group_words(words, "ja", "music")
    assert split_at_onsets(groups, [], "ja", "music", wrap=False)[0].text == "君が好きI love you so much"


# N1: Whisper splits an English word into token pieces; only a piece with a leading space starts a word.


def _pieces(texts, lang="ja"):
    words = [w(t, i * 0.1, i * 0.1 + 0.1) for i, t in enumerate(texts)]
    return build_captions(words, lang, "speech", wrap=False)[0].text


def test_multi_token_english_words_stay_whole():
    assert _pieces([" But", "ter", "fly", "夢", "の", "中"]) == "Butterfly夢の中"
    assert _pieces([" M", "erry", " Christmas"]) == "Merry Christmas"
    assert _pieces([" d", "reaming", " of", " tomorrow"]) == "dreaming of tomorrow"
    assert _pieces([" Super", "star", "我的"], "zh") == "Superstar我的"


def test_split_digits_stay_together():
    assert _pieces(["我", "在", "20", "26", "年"], "zh") == "我在2026年"
    assert _pieces(["我", "在", " 20", "26", "年"], "yue") == "我在2026年"


def test_cjk_to_latin_joins_are_unchanged():
    assert _pieces(["好き", " OK", "。", " Yes"]) == "好きOK。Yes"
    assert _pieces(["愛し", "てる", " I", " love", " you"]) == "愛してるI love you"
    assert _pieces([" baby", "大好き"]) == "baby大好き"


def test_opening_quote_after_a_latin_word_keeps_its_space():
    assert _pieces([" say", ' "', "Hello", '"']) == 'say "Hello"'
