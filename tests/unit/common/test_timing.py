import pytest

from audio_tool.common.config import LEAD_S, MIN_CAPTION_S
from audio_tool.common.config import MAX_EARLY_S, MIN_GAP_S
from audio_tool.common.models import Caption
from audio_tool.common.timing import apply_timing_rules


def cap(s, e, t="x"):
    return Caption(s, e, t)


def test_lone_caption_gets_lead_and_linger():
    [c] = apply_timing_rules([cap(10.0, 12.0)])
    assert c.start == pytest.approx(9.95) and c.end == pytest.approx(12.5)


def test_start_never_negative():
    [c] = apply_timing_rules([cap(0.02, 3.0)])
    assert c.start == 0.0


def test_linger_capped_by_gap():
    a, b = apply_timing_rules([cap(10, 12), cap(12.3, 14)])
    assert a.end == pytest.approx(12.25 - MIN_GAP_S)
    assert b.start == pytest.approx(12.25)


def test_min_duration_alone_and_gap_beats_min():
    [a] = apply_timing_rules([cap(10, 10.2)])
    assert a.end == pytest.approx(a.start + MIN_CAPTION_S)
    a, b = apply_timing_rules([cap(10, 10.2), cap(10.5, 12)])
    assert b.start == pytest.approx(10.5)  # lead fully given up first
    assert a.end == pytest.approx(10.5 - MIN_GAP_S)


def test_lead_yields_first():
    a, b = apply_timing_rules([cap(10, 10.5), cap(10.1, 11)])
    assert b.start <= 10.1 and b.start > 10.05
    assert b.start - a.end >= MIN_GAP_S - 1e-9
    assert a.end > a.start


def test_degenerate_close_and_identical_starts():
    raw = [cap(5.0, 5.5), cap(5.05, 6.0), cap(5.05, 7.0), cap(5.05, 8.0), cap(0.0, 1), cap(0.0, 2)]
    out = apply_timing_rules(raw)
    srt = sorted(raw, key=lambda c: c.start)
    assert len(out) == len(raw)
    assert [c.text for c in out] == [c.text for c in srt]
    for o, r in zip(out, srt):
        assert o.end > o.start
        assert o.start <= r.start + 1e-9
        assert o.start >= r.start - MAX_EARLY_S - 1e-9


def test_never_late_and_gap_over_varied_cases():
    import random

    rnd = random.Random(3)
    for _ in range(200):
        t, raw = 0.0, []
        for _ in range(12):
            t += rnd.choice([0.0, 0.03, 0.2, 0.6, 1.5, 4.0])
            raw.append(cap(t, t + rnd.choice([0.1, 0.8, 2.0, 6.0])))
        out = apply_timing_rules(raw)
        for o, r in zip(out, raw):
            assert r.start - MAX_EARLY_S - 1e-9 <= o.start <= r.start + 1e-9
            assert o.end > o.start
        for p, n in zip(out, out[1:]):
            assert n.start >= p.start
            if n.start - p.start >= LEAD_S + MIN_GAP_S + 0.042 + 1e-9 and p.end - p.start >= 0.042:
                assert n.start - p.end >= MIN_GAP_S - 1e-9 or p.end == n.start


def test_input_not_mutated_and_sorted():
    raw = [cap(20, 21), cap(10, 12)]
    out = apply_timing_rules(raw)
    assert raw == [cap(20, 21), cap(10, 12)]
    assert out[0].start < out[1].start


def test_lead_yields_to_restore_minimum_duration():
    a, b = apply_timing_rules([cap(10, 10.2), cap(11.06, 13)])
    assert a.end - a.start == pytest.approx(MIN_CAPTION_S)
    assert b.start == pytest.approx(a.end + MIN_GAP_S)  # lead reduced just enough
    assert 11.01 < b.start < 11.06
    assert b.start - a.end >= MIN_GAP_S - 1e-9


def test_lead_yields_partly_when_raw_start_is_too_close_for_full_minimum():
    a, b = apply_timing_rules([cap(10, 10.2), cap(10.5, 12)])
    assert b.start == pytest.approx(10.5)
    assert a.end == pytest.approx(10.5 - MIN_GAP_S)


def test_no_sub_frame_cue_when_lead_yields():
    for gap in (0.1, 0.12, 0.15, 0.2, 0.3):
        a, b = apply_timing_rules([cap(10, 10.2), cap(10 + gap, 12)])
        assert a.end - a.start >= 1 / 24 - 1e-9, gap


def test_degenerate_exact_ends():
    a, b = apply_timing_rules([cap(5.0, 5.5), cap(5.05, 6.0)])
    assert b.start == pytest.approx(5.05)
    assert a.end == pytest.approx(b.start)  # gap dropped
    a, b = apply_timing_rules([cap(0.0, 1.0), cap(0.0, 2.0)])
    assert (a.start, a.end, b.start) == (0.0, pytest.approx(0.001), 0.0)


def test_written_cue_may_pass_the_duration_cap_by_lead_and_linger():
    from audio_tool.common.config import LEAD_S, LINGER_S, MAX_CAPTION_MUSIC_S

    [cue] = apply_timing_rules([Caption(10.0, 10.0 + MAX_CAPTION_MUSIC_S, "x")])
    assert cue.end - cue.start == pytest.approx(MAX_CAPTION_MUSIC_S + LEAD_S + LINGER_S)
