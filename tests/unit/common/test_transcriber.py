import struct
import subprocess
import sys
import wave
from types import SimpleNamespace as NS

import pytest

from audio_tool.common.config import LOW_ALIGN_CONF, LOW_CONF_LOGPROB
from audio_tool.common.models import Word
from audio_tool.common.text import normalize_for_match
from audio_tool.common import model_store, transcriber
from audio_tool.common.transcriber import (
    AlignedLine,
    MonotonicProgress,
    detection_windows,
    Transcriber,
    _read_wav,
    default_whisper,
    fill_unplaced,
    lines_from_segments,
    low_conf_spans,
    pick_language,
    vote_languages,
    window_starts,
    words_from_segments,
)


def _w(start, end, word, probability):
    return NS(start=start, end=end, word=word, probability=probability)


def _seg(start, end, words, text="", avg_logprob=-0.2):
    return NS(start=start, end=end, words=words, text=text, avg_logprob=avg_logprob)


def test_import_is_cheap():
    code = (
        "import sys, audio_tool.common.transcriber; "
        "print(sorted(m for m in ('torch', 'faster_whisper', 'stable_whisper', 'ctranslate2')"
        " if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_pick_language_restricted():
    assert pick_language({"fr": 0.6, "ja": 0.3, "zh": 0.1}) == "ja"
    assert pick_language({"yue": 0.5, "zh": 0.4}) == "yue"


def test_pick_language_no_supported_language_raises():
    with pytest.raises(ValueError):
        pick_language({"fr": 0.9, "de": 0.1})


def test_fill_unplaced_interpolates_between_neighbours():
    lines, guessed = fill_unplaced(
        [AlignedLine(0, 2, 0.9), None, None, AlignedLine(8, 10, 0.9)], 12.0
    )
    assert guessed == [1, 2]
    assert [(l.start, l.end) for l in lines[1:3]] == [(2.0, 5.0), (5.0, 8.0)]
    assert lines[0] == AlignedLine(0, 2, 0.9) and lines[3] == AlignedLine(8, 10, 0.9)


def test_fill_unplaced_at_edges():
    lines, guessed = fill_unplaced([None, None, AlignedLine(4, 6, 0.8), None], 30.0)
    assert guessed == [0, 1, 3]
    assert [(l.start, l.end) for l in lines] == [(0.0, 2.0), (2.0, 4.0), (4, 6), (6.0, 14.0)]
    lines, _ = fill_unplaced([AlignedLine(0, 2, 0.8), None], 5.0)
    assert (lines[1].start, lines[1].end) == (2.0, 5.0)


def test_fill_unplaced_guessed_lines_have_zero_confidence():
    lines, _ = fill_unplaced([None], 3.0)
    assert lines == [AlignedLine(0.0, 3.0, 0.0)]


def test_fill_unplaced_overlapping_neighbours_never_go_backwards():
    lines, guessed = fill_unplaced([AlignedLine(0, 5, 0.9), None, AlignedLine(4, 6, 0.9)], 10.0)
    assert guessed == [1]
    assert lines[1].start == 5 and lines[1].end == 5


def test_fill_unplaced_nothing_to_fill():
    aligned = [AlignedLine(0, 1, 0.9), AlignedLine(1, 2, 0.7)]
    assert fill_unplaced(aligned, 5.0) == (aligned, [])
    assert fill_unplaced([], 5.0) == ([], [])


def _line_seg(start, end, text, prob=0.9):
    """A segment whose words spell `text` (one word per space-separated token)."""
    toks = text.split() or [text]
    step = (end - start) / len(toks)
    words = [_w(start + i * step, start + (i + 1) * step, " " + t, prob) for i, t in enumerate(toks)]
    return _seg(start, end, words)


def test_lines_from_segments_maps_in_order_with_confidence():
    segs = [
        _seg(1.0, 2.0, [_w(1.0, 1.5, " la", 0.8), _w(1.5, 2.0, " la", 0.6)]),
        _seg(3.0, 4.0, [_w(3.0, 4.0, " da", 0.9)]),
    ]
    out = lines_from_segments(segs, ["la la", "da"])
    assert out[0] == AlignedLine(1.0, 2.0, pytest.approx(0.7))
    assert out[1] == AlignedLine(3.0, 4.0, pytest.approx(0.9))


def test_lines_from_segments_low_confidence_or_no_words_is_none():
    low = LOW_ALIGN_CONF - 0.1
    segs = [_seg(0, 1, [_w(0, 1, "a", low)]), _seg(1, 2, []), _seg(2, 3, None)]
    assert lines_from_segments(segs, ["a", "b", "c"]) == [None, None, None]


def test_lines_from_segments_count_mismatch_does_not_crash():
    out = lines_from_segments([_line_seg(0, 1, "a")], ["a", "b", "c"])
    assert out[0] == AlignedLine(0, 1, 0.9) and out[1:] == [None, None]
    many = [_line_seg(i, i + 1, "x") for i in range(4)]
    assert len(lines_from_segments(many, ["x", "x"])) == 2


def test_lines_from_segments_dropped_segment_mid_song_stays_local():
    lines = ["one sun", "two moons", "three stars", "four winds", "five seas"]
    segs = [_line_seg(i * 2, i * 2 + 1, t) for i, t in enumerate(lines) if i != 2]
    out = lines_from_segments(segs, lines)
    assert out[2] is None
    assert [(o.start, o.end) for o in out if o] == [(0, 1), (2, 3), (6, 7), (8, 9)]


def test_lines_from_segments_merged_segment_maps_to_none_not_neighbour():
    lines = ["one sun", "two moons", "three stars"]
    merged = _seg(2, 5, _line_seg(2, 3, "two moons").words + _line_seg(3, 5, "three stars").words)
    out = lines_from_segments([_line_seg(0, 1, "one sun"), merged], lines)
    assert out == [AlignedLine(0, 1, 0.9), None, None]


def test_lines_from_segments_zero_duration_high_probability_is_none():
    out = lines_from_segments([_line_seg(3, 3, "a b", prob=0.99), _line_seg(4, 5, "c")], ["a b", "c"])
    assert out == [None, AlignedLine(4, 5, 0.9)]


def test_lines_from_segments_ignores_case_space_and_punctuation():
    segs = [_line_seg(0, 1, "Hello, World!"), _line_seg(1, 2, "\u541b\u3092 \u60f3\u3046\u3002")]
    out = lines_from_segments(segs, ["hello world", "\u300c\u541b\u3092\u60f3\u3046\u300d"])
    assert out == [AlignedLine(0, 1, 0.9), AlignedLine(1, 2, 0.9)]


def test_lines_from_segments_repeated_chorus_matches_in_order():
    lines = ["la la", "hey", "la la", "hey"]
    segs = [_line_seg(0, 1, "la la"), _line_seg(4, 5, "la la"), _line_seg(6, 7, "hey")]
    out = lines_from_segments(segs, lines)
    assert out[0].start == 0 and out[1] is None and out[2].start == 4 and out[3].start == 6


def test_lines_from_segments_symbol_only_line_is_none():
    out = lines_from_segments([_line_seg(0, 1, "\u266a")], ["\u266a"])
    assert out == [None]


def test_normalize_for_match():
    assert normalize_for_match("  Hello,  WORLD! \u266a") == "helloworld"
    assert normalize_for_match("\u541b\u3092\u3001\u60f3\u3046") == "\u541b\u3092\u60f3\u3046"


def test_window_starts_spread_and_non_overlapping():
    assert window_starts(10, 30, 5) == [0]
    assert window_starts(30, 30, 5) == [0]
    assert window_starts(70, 30, 5) == [0, 40]
    starts = window_starts(1000, 30, 5)
    assert len(starts) == 5 and starts[0] == 0 and starts[-1] == 970
    assert all(b - a >= 30 for a, b in zip(starts, starts[1:]))


def test_detection_windows_skip_leading_instrumental():
    # 300 s file, voice from 60 s on: windows start at the onset, spread to the end
    starts = detection_windows(300, [(60, 120), (150, 290)], window=30, max_windows=5)
    assert starts[0] == 60 and starts[-1] == 270 and len(starts) == 5


def test_detection_windows_drop_windows_without_voice():
    starts = detection_windows(300, [(60, 70), (280, 290)], window=30, max_windows=5)
    assert starts == [60, 270]


def test_detection_windows_no_voice_uses_start_of_file():
    assert detection_windows(300, [], window=30, max_windows=5) == [0, 67, 135, 202, 270]
    assert detection_windows(10, [], window=30, max_windows=5) == [0]


def test_detection_windows_late_onset_shifts_back_to_a_full_window():
    assert detection_windows(65, [(58, 65)], window=30, max_windows=5) == [35]


def test_vote_languages_leading_instrumental():
    windows = [
        {"en": 0.30, "ja": 0.10, "fr": 0.20},
        {"ja": 0.85, "en": 0.05},
        {"ja": 0.80, "ko": 0.10},
        {"ja": 0.90},
    ]
    assert vote_languages(windows) == "ja"


def test_vote_languages_sums_only_supported():
    windows = [{"fr": 0.9, "ko": 0.05}, {"fr": 0.9, "ko": 0.02, "en": 0.01}]
    assert vote_languages(windows) == "ko"
    with pytest.raises(ValueError):
        vote_languages([])


def test_words_from_segments_flattens_and_strips():
    segs = [
        _seg(0, 2, [_w(0, 1, " hello", 0.9), _w(1, 2, " ", 0.5)]),
        _seg(2, 3, [_w(2, 3, "world ", 0.8)]),
        _seg(3, 4, None),
    ]
    assert words_from_segments(segs) == [Word(0, 1, "hello", 0.9, space_before=True), Word(2, 3, "world", 0.8)]


def test_words_from_segments_keeps_the_word_start_marker():
    segs = [_seg(0, 3, [_w(0, 1, " But", 0.9), _w(1, 2, "ter", 0.9), _w(2, 3, "fly", 0.9)])]
    assert [w.space_before for w in words_from_segments(segs)] == [True, False, False]


def test_low_conf_spans_uses_threshold():
    segs = [
        _seg(0, 1, [], text=" keep ", avg_logprob=LOW_CONF_LOGPROB - 0.01),
        _seg(1, 2, [], text="fine", avg_logprob=LOW_CONF_LOGPROB),
        _seg(2, 3, [], text="none", avg_logprob=None),
    ]
    assert low_conf_spans(segs) == [(0, 1, "keep")]


def test_monotonic_progress_never_goes_backwards_and_clamps():
    seen = []
    p = MonotonicProgress(seen.append, duration=10.0)
    for t in [1.0, 3.0, 2.0, 3.0, 12.0, 5.0]:
        p(t)
    p.finish()
    assert seen == [1.0, 3.0, 10.0]
    assert all(isinstance(x, float) for x in seen)


def test_monotonic_progress_finish_reports_duration():
    seen = []
    p = MonotonicProgress(seen.append, duration=4.0)
    p(1.5)
    p.finish()
    assert seen == [1.5, 4.0]


class _FakeModel:
    def __init__(self, segments):
        self.segments = segments
        self.calls = []
        self.model = NS(unload_model=lambda: self.calls.append("unload"))

    def align(self, audio, text, **kw):
        self.calls.append((audio, text, kw))
        return NS(segments=self.segments)

    def transcribe(self, audio, **kw):
        self.calls.append((audio, kw))
        return NS(segments=self.segments)


def _write_wav(path, frames, rate=16000, sample=16384):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<h", sample) * frames)
    return path


def _fake_transcriber(model):
    t = object.__new__(Transcriber)
    t._model = model
    return t


def test_align_skips_blank_lines_and_maps_back(tmp_path):
    fake = _FakeModel([_line_seg(0, 1, "la la"), _line_seg(2, 3, "da da")])
    t = _fake_transcriber(fake)
    out = t.align(_write_wav(tmp_path / "v.wav", 1600), ["la  la", "  ", "da da"], "ja")
    assert out == [AlignedLine(0, 1, 0.9), None, AlignedLine(2, 3, 0.9)]
    audio, text, kw = fake.calls[0]
    assert len(audio) == 1600  # decoded array, not a path
    assert text == "la la\nda da"
    assert kw["language"] == "ja" and kw["original_split"] is True


@pytest.mark.parametrize("flag", [True, False])
def test_transcribe_passes_condition_on_previous_text(tmp_path, flag):
    fake = _FakeModel([])
    t = _fake_transcriber(fake)
    wav = _write_wav(tmp_path / "v.wav", 1600)
    t.transcribe(wav, "ja", False, lambda s: None, condition_on_previous_text=flag)
    assert fake.calls[0][1]["condition_on_previous_text"] is flag


def test_transcribe_conditions_on_previous_text_by_default(tmp_path):
    fake = _FakeModel([])
    _fake_transcriber(fake).transcribe(_write_wav(tmp_path / "v.wav", 1600), "ja", False, lambda s: None)
    assert fake.calls[0][1]["condition_on_previous_text"] is True


def test_align_all_blank_does_not_call_model(tmp_path):
    fake = _FakeModel([])
    assert _fake_transcriber(fake).align(tmp_path / "v.wav", ["", " "], "ko") == [None, None]
    assert fake.calls == []


def test_close_unloads_once_and_blocks_further_use(tmp_path):
    fake = _FakeModel([])
    t = _fake_transcriber(fake)
    t.close()
    t.close()
    assert fake.calls == ["unload"]
    with pytest.raises(RuntimeError):
        t.align(tmp_path / "v.wav", ["la"], "ja")


def test_read_wav_reads_only_the_first_seconds(tmp_path):
    path = _write_wav(tmp_path / "t.wav", 16000 * 3)
    pcm = _read_wav(path, 2)
    assert len(pcm) == 32000 and str(pcm.dtype) == "float32"
    assert abs(float(pcm[0]) - 0.5) < 1e-6
    assert len(_read_wav(path)) == 48000


def test_read_wav_rejects_other_rates(tmp_path):
    path = _write_wav(tmp_path / "t.wav", 10, rate=44100)
    with pytest.raises(ValueError, match="t.wav"):
        _read_wav(path)


def test_low_conf_spans_takes_the_threshold_it_is_given():
    segs = [
        _seg(0, 1, [], text="bad", avg_logprob=-0.8),
        _seg(1, 2, [], text="fine", avg_logprob=-0.3),
    ]
    assert low_conf_spans(segs) == []  # above the speech threshold of -1.0
    assert low_conf_spans(segs, -0.75) == [(0, 1, "bad")]


def test_song_threshold_is_tighter_than_speech():
    from audio_tool.transcribe.config import LOW_CONF_LOGPROB_MUSIC

    assert LOW_CONF_LOGPROB < LOW_CONF_LOGPROB_MUSIC < 0


# ------------------------------------------------------------------ which model on which device


def test_default_whisper():
    assert default_whisper("cuda") == "whisper-large-v3"
    assert default_whisper("cpu") == "whisper-large-v3-turbo"


def test_the_transcriber_loads_the_named_model(monkeypatch, tmp_path):
    import torch

    loaded = []
    monkeypatch.setattr(model_store, "ensure_present", lambda name: tmp_path / name)
    fake = NS(load_faster_whisper=lambda path, **kw: loaded.append((path, kw)) or _FakeModel([]))
    monkeypatch.setattr(transcriber, "_import_stable_whisper", lambda: fake)
    Transcriber("whisper-large-v3-turbo", "cpu")
    Transcriber("whisper-large-v3", "cuda")
    Transcriber()
    large = (str(tmp_path / "whisper-large-v3"), {"device": "cuda", "compute_type": "float16"})
    assert loaded == [
        (
            str(tmp_path / "whisper-large-v3-turbo"),
            {"device": "cpu", "compute_type": "int8", "cpu_threads": torch.get_num_threads()},
        ),
        large,
        large,
    ]
