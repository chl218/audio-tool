
import pytest

from audio_tool.common.models import FlagReason, TrackKind
from audio_tool.common.sources import (
    InputError,
    MEDIA_INPUTS,
    SONG_INPUTS,
    VIDEO_INPUTS,
    InputRules,
    TextFileError,
    expand_inputs,
    is_split_off,
    find_sidecars,
    pair_published,
    read_lines,
    split_bilingual_txt,
    split_trilingual_txt,
    text_blocks,
)


def test_sidecars_lrc_wins_and_en_txt_not_lyrics(tmp_path):
    for n in ["song.mp3", "song.txt", "song.lrc", "song.en.txt", "song.roman.txt"]:
        (tmp_path / n).write_text("x", "utf-8")
    s = find_sidecars(tmp_path / "song.mp3")
    assert (s.lyrics.name, s.translation.name, s.roman.name) == ("song.lrc", "song.en.txt", "song.roman.txt")


def test_sidecars_txt_only_and_none(tmp_path):
    (tmp_path / "a.mp3").write_text("x", "utf-8")
    (tmp_path / "a.txt").write_text("x", "utf-8")
    (tmp_path / "b.mp3").write_text("x", "utf-8")
    s = find_sidecars(tmp_path / "a.mp3")
    assert s.lyrics.name == "a.txt" and s.translation is None and s.roman is None
    s = find_sidecars(tmp_path / "b.mp3")
    assert (s.lyrics, s.translation, s.roman) == (None, None, None)


def test_sidecars_for_dotted_and_unicode_names(tmp_path):
    for n in ["BIGBANG.-.Blue.mp3", "BIGBANG.-.Blue.lrc", "宇多田 & 友.mp3", "宇多田 & 友.txt"]:
        (tmp_path / n).write_text("x", "utf-8")
    assert find_sidecars(tmp_path / "BIGBANG.-.Blue.mp3").lyrics.name == "BIGBANG.-.Blue.lrc"
    assert find_sidecars(tmp_path / "宇多田 & 友.mp3").lyrics.name == "宇多田 & 友.txt"


def test_sidecars_ignore_case(tmp_path):
    (tmp_path / "Song.MP3").write_text("x", "utf-8")
    (tmp_path / "song.LRC").write_text("x", "utf-8")
    assert find_sidecars(tmp_path / "Song.MP3").lyrics.name == "song.LRC"


def test_expand_inputs_folder_one_level_and_skips_text(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"")
    (tmp_path / "a.lrc").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.mp3").write_bytes(b"")
    assert expand_inputs([str(tmp_path)]) == [tmp_path / "a.mp3"]


def test_expand_inputs_glob_dedupe_and_sort(tmp_path):
    for n in ["b.mp3", "a.mp3", "c.txt"]:
        (tmp_path / n).write_bytes(b"")
    got = expand_inputs([str(tmp_path / "*.mp3"), str(tmp_path / "a.mp3")])
    assert got == [tmp_path / "a.mp3", tmp_path / "b.mp3"]


def test_expand_inputs_missing_raises(tmp_path):
    with pytest.raises(InputError, match="nope.mp3"):
        expand_inputs([str(tmp_path / "nope.mp3")])
    with pytest.raises(InputError):
        expand_inputs([str(tmp_path / "*.flac")])


def test_read_lines_strips_bom_and_crlf(tmp_path):
    p = tmp_path / "l.txt"
    p.write_bytes(b"\xef\xbb\xbf\xe4\xb8\x80\r\n\r\n\xe4\xba\x8c\r\n")
    assert read_lines(p) == ["一", "二"]


def test_read_lines_non_utf8_raises_named_error(tmp_path):
    p = tmp_path / "sjis.txt"
    p.write_bytes("最後のキス".encode("shift_jis"))
    with pytest.raises(TextFileError, match="sjis.txt"):
        read_lines(p)


def test_pair_published_match_and_none():
    assert pair_published(["a", "b"], 2, TrackKind.EN, "s.en.txt") == (["a", "b"], None)
    assert pair_published(None, 2, TrackKind.EN, "s.en.txt") == (None, None)


def test_pair_published_mismatch_flags():
    lines, flag = pair_published(["a", "b"], 3, TrackKind.EN, "song.en.txt")
    assert lines is None and flag.reason == FlagReason.PUBLISHED_IGNORED and "expected 3" in flag.detail


def test_expand_inputs_dedupes_relative_and_absolute(tmp_path, monkeypatch):
    (tmp_path / "song.mp3").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    got = expand_inputs([str(tmp_path / "song.mp3"), "song.mp3", "./song.mp3", "."])
    assert len(got) == 1


def test_bilingual_txt_pairs(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("最後のキス\nThe last kiss\n東京\nTokyo\n\nI love you\nI love you\n愛してる\nI love you too\n", "utf-8")
    b = split_bilingual_txt(p)
    assert b.lyrics == ["最後のキス", "東京", "I love you", "愛してる"]
    assert b.translation == ["The last kiss", "Tokyo", "I love you", "I love you too"]


def test_plain_lyrics_txt_is_not_bilingual(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("最後のキス\n東京\n\n愛してる\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_odd_block_is_not_bilingual(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("一\nOne\n二\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_latin_pair_must_repeat(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("東京\nTokyo\nhello\ngoodbye\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_latin_pair_repeat_ignores_case_and_space(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("東京\nTokyo\nHello \n hello\n", "utf-8")
    assert split_bilingual_txt(p).lyrics == ["東京", "Hello"]


def test_all_latin_file_is_not_bilingual(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("hello\nhello\nbye\nbye\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_second_line_must_be_latin(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("東京\n大阪\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_blank_file_is_not_bilingual(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("\n  \n\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_bilingual_bom_and_crlf(tmp_path):
    p = tmp_path / "s.txt"
    p.write_bytes("\ufeff東京\r\nTokyo\r\n \t \r\n\r\n愛\r\nLove\r\n".encode("utf-8"))
    b = split_bilingual_txt(p)
    assert b.lyrics == ["東京", "愛"]
    assert b.translation == ["Tokyo", "Love"]


def test_bilingual_not_utf8_raises(tmp_path):
    p = tmp_path / "jp.txt"
    p.write_bytes("東京\nTokyo\n".encode("shift_jis"))
    with pytest.raises(TextFileError, match="jp.txt"):
        split_bilingual_txt(p)



TRIPLES = "你好世界\nni hao shi jie\nHello to the whole wide world\n\n再见朋友\nzai jian peng you\nGoodbye for now my dear friend\n"


def write(tmp_path, text, name="song.txt"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_split_trilingual_txt_detects_triples(tmp_path):
    got = split_trilingual_txt(write(tmp_path, TRIPLES))
    assert got is not None
    assert got.lyrics == ["你好世界", "再见朋友"]
    assert got.roman == ["ni hao shi jie", "zai jian peng you"]
    assert got.translation == ["Hello to the whole wide world", "Goodbye for now my dear friend"]


def test_split_trilingual_txt_rejects_mixed_blocks(tmp_path):
    assert split_trilingual_txt(write(tmp_path, TRIPLES + "\n你好\nni hao\n")) is None
    # a Latin first line is not a native line
    assert split_trilingual_txt(write(tmp_path, "Hello there\nni hao\nHello to the whole world\n")) is None
    # a native second line is not Latin
    assert split_trilingual_txt(write(tmp_path, "你好世界\n你好世界\nHello to the whole wide world\n")) is None


def test_bilingual_preferred_when_both_fit(tmp_path):
    # six lines in one block fit native/Latin pairs when lines 3 and 5 are native too
    text = "你好\nHello\n世界\nWorld\n朋友\nFriend\n"
    p = write(tmp_path, text)
    assert split_bilingual_txt(p) is not None
    assert split_trilingual_txt(p) is None


def test_roman_line_heuristic_picks_line_2_or_3(tmp_path):
    swapped = (
        "你好世界\nHello to the whole wide world\nni hao shi jie\n\n"
        "再见朋友\nGoodbye for now my dear friend\nzai jian peng you\n"
    )
    got = split_trilingual_txt(write(tmp_path, swapped))
    assert got is not None
    assert got.roman == ["ni hao shi jie", "zai jian peng you"]
    assert got.translation[0] == "Hello to the whole wide world"
    # neither Latin line is roughly one syllable per character
    long = "你好\nthis is a very long first line indeed\nanother quite long second line here\n"
    assert split_trilingual_txt(write(tmp_path, long)) is None


_LYRICS = InputRules(
    what="lyrics",
    problem=lambda p: None if p.suffix == ".txt" else "only .txt files",
    in_pattern=lambda p: p.suffix == ".txt",
    in_folder=lambda p: p.name.startswith("in"),
)


def test_input_rules_for_named_files_patterns_and_folders(tmp_path):
    for n in ["in.txt", "b.txt", "c.mp3"]:
        (tmp_path / n).write_bytes(b"")
    assert expand_inputs([str(tmp_path)], _LYRICS) == [tmp_path / "in.txt"]
    assert expand_inputs([str(tmp_path / "*")], _LYRICS) == [tmp_path / "b.txt", tmp_path / "in.txt"]
    with pytest.raises(InputError, match="c.mp3: only .txt files"):
        expand_inputs([str(tmp_path / "c.mp3")], _LYRICS)
    with pytest.raises(InputError, match="no lyrics match"):
        expand_inputs([str(tmp_path / "*.mp3")], _LYRICS)


def test_text_blocks_split_at_blank_lines(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("\n a\nb \n\n \n\nc\n", "utf-8")
    assert text_blocks(p) == [["a", "b"], ["c"]]
    p.write_text("\n", "utf-8")
    assert text_blocks(p) == []


# ------------------------------------------------------------------ files split off another one

_FOLDERS = [
    # files in the folder, what transcribe takes, what decompose-audio takes, what decompose-video takes
    ("song.mp3 song.vocals.wav song.music.wav", "song.mp3", "song.mp3", ""),
    ("clip.mp4 clip.audio.wav", "clip.mp4", "clip.audio.wav", "clip.mp4"),
    ("song.vocals.wav", "song.vocals.wav", "song.vocals.wav", ""),
    ("SONG.MP3 song.Vocals.WAV", "SONG.MP3", "SONG.MP3", ""),
    ("talk.mp3 talk.speaker1.wav talk.Speaker8.wav talk.background.wav", "talk.mp3", "talk.mp3", ""),
    ("talk.mp3 talk.speaker9.wav talk.speaker.wav", "talk.mp3 talk.speaker.wav talk.speaker9.wav", "talk.mp3 talk.speaker.wav talk.speaker9.wav", ""),
    ("talk.speaker1.wav", "talk.speaker1.wav", "talk.speaker1.wav", ""),
    ("clip.mp4 clip.audio.wav clip.audio.speaker1.wav clip.audio.background.wav", "clip.mp4", "clip.audio.wav", "clip.mp4"),
    ("a.mp3 b.music.wav", "a.mp3 b.music.wav", "a.mp3 b.music.wav", ""),
    ("talk.mp3 talk.audio.wav", "talk.audio.wav talk.mp3", "talk.audio.wav talk.mp3", ""),  # no video: not split off
    (
        "clip.mp4 clip.audio.wav clip.audio.vocals.wav clip.audio.music.wav",  # both tools, one after the other
        "clip.mp4", "clip.audio.wav", "clip.mp4",
    ),
]  # fmt: skip


@pytest.mark.parametrize("by", ["folder", "pattern"])
@pytest.mark.parametrize("names, transcribe, song, video", _FOLDERS)
def test_split_off_files_are_not_new_inputs(tmp_path, by, names, transcribe, song, video):
    for name in names.split():
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")
    arg = str(tmp_path if by == "folder" else tmp_path / "*")
    for rules, expected in ((MEDIA_INPUTS, transcribe), (SONG_INPUTS, song), (VIDEO_INPUTS, video)):
        if by == "pattern" and not expected:
            with pytest.raises(InputError, match=f"no {rules.what} match"):
                expand_inputs([arg], rules)
        else:
            assert [p.name for p in expand_inputs([arg], rules)] == expected.split()


def test_split_off_files_can_be_named(tmp_path):
    names = ["clip.audio.wav", "clip.mp4", "song.mp3", "song.music.wav", "song.vocals.wav"]
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    args = [str(tmp_path / name) for name in names]
    assert [p.name for p in expand_inputs(args, MEDIA_INPUTS)] == names
    assert [p.name for p in expand_inputs(args, SONG_INPUTS)] == names  # also the video


@pytest.mark.parametrize("name", ["song.mp3", "clip.audio.wav", "A.FLAC"])
def test_video_tool_refuses_a_named_audio_file(tmp_path, name):
    (tmp_path / name).write_bytes(b"x")
    with pytest.raises(InputError, match=f"{name}: is already audio"):
        expand_inputs([str(tmp_path / name)], VIDEO_INPUTS)


def test_is_split_off_looks_only_for_the_kinds_asked(tmp_path):
    for name in ("clip.mp4", "clip.audio.wav", "clip.vocals.wav", "clip.vocals.mp3"):
        (tmp_path / name).write_bytes(b"x")
    assert is_split_off(tmp_path / "clip.audio.wav")
    assert not is_split_off(tmp_path / "clip.audio.wav", ("vocals", "music"))
    assert is_split_off(tmp_path / "clip.vocals.wav", ("vocals", "music"))
    assert not is_split_off(tmp_path / "clip.vocals.mp3")  # the tools write only .wav
    assert not is_split_off(tmp_path / "clip.mp4")


def test_a_speaker_file_can_be_named(tmp_path):
    for name in ("talk.mp3", "talk.speaker1.wav"):
        (tmp_path / name).write_bytes(b"x")
    for rules in (MEDIA_INPUTS, SONG_INPUTS):
        assert [p.name for p in expand_inputs([str(tmp_path / "talk.speaker1.wav")], rules)] == ["talk.speaker1.wav"]


def test_every_audio_file_decompose_speakers_writes_is_known_as_split_off(tmp_path):
    from audio_tool.decompose_speakers.pipeline import output_names

    talk = tmp_path / "talk.mp3"
    talk.write_bytes(b"x")
    assert all(is_split_off(tmp_path / name) for name in output_names(talk) if name.endswith(".wav"))
