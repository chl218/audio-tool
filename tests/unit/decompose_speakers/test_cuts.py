import pytest

from audio_tool.decompose_speakers.cuts import Cuts, join_voices, nearby, plan_cuts
from audio_tool.decompose_speakers.diarize import Turn as T


def check(turns, spans, talk=None, left_out=0.0, voices=None, length=20.0):
    cuts = plan_cuts(turns, length)
    got = [[edge for span in s.spans for edge in span] for s in cuts.speakers]
    want = [[edge for span in one for edge in span] for one in spans]
    assert [len(g) for g in got] == [len(w) for w in want], got
    for g, w in zip(got, want):
        assert g == pytest.approx(w)
    if talk is not None:
        assert [s.talk_s for s in cuts.speakers] == pytest.approx(talk)
    assert cuts.left_out_s == pytest.approx(left_out)
    if voices is not None:
        assert cuts.voices == voices


def test_margins_are_added():
    check([T(1, 4, 0), T(5, 9, 1)], [[(0.9, 4.1)], [(4.9, 9.1)]], talk=[3, 4])


def test_margins_share_a_short_gap():
    check([T(1, 4, 0), T(4.1, 8, 1)], [[(0.9, 4.05)], [(4.05, 8.1)]])


def test_overlap_belongs_to_nobody():
    check([T(1, 5, 0), T(4, 8, 1)], [[(0.9, 4)], [(5, 8.1)]], talk=[3, 3], left_out=1)


def test_margins_stay_inside_the_recording():
    check([T(0, 20.04, 0)], [[(0, 20)]], talk=[20])


def test_numbered_by_first_speech():
    check([T(5, 9, 2), T(1, 4, 5)], [[(0.9, 4.1)], [(4.9, 9.1)]])


def test_short_voices_do_not_count():
    check([T(1, 4, 0), T(4, 5.9, 1), T(5.9, 9, 0)], [[(0.9, 4), (5.9, 9.1)]], left_out=1.9, voices=2)


def test_exactly_two_seconds_counts():
    check([T(1, 3, 0)], [[(0.9, 3.1)]], talk=[2])
    check([T(0.1, 0.4, 0), T(5.3, 7.0, 0)], [[(0, 0.5), (5.2, 7.1)]], talk=[2])  # adds up to 1.9999999999999998


def test_only_time_alone_counts():
    check([T(0, 10, 0), T(5, 7.5, 1)], [[(0, 5), (7.5, 10.1)]], talk=[7.5], left_out=2.5, voices=2)


def test_a_tiny_pause_is_not_cut():
    check([T(1, 3, 0), T(3.15, 5, 0)], [[(0.9, 5.1)]], talk=[3.85])


def test_a_voice_overlapping_itself_is_one_voice():
    check([T(1, 4, 0), T(3, 6, 0)], [[(0.9, 6.1)]], talk=[5])


def test_three_voices_at_once():
    check([T(0, 10, 0), T(3, 8, 1), T(4, 12.5, 2)], [[(0, 3)], [(10, 12.6)]], talk=[3, 2.5], left_out=7, voices=3)


@pytest.mark.parametrize("count", [7, 8])
def test_seven_and_eight_speakers(count):
    turns = [T(3 * i, 3 * i + 3, i) for i in range(count)]
    check(turns, [[(3 * i, min(24, 3 * i + 3 + (0.1 if i == count - 1 else 0)))] for i in range(count)], voices=count, length=24.0)


def test_turns_past_the_end_are_ignored():
    check([T(1, 4, 0), T(20.1, 23, 1)], [[(0.9, 4.1)]], voices=2)


def test_no_speech():
    assert plan_cuts([], 20.0) == Cuts([], 0, 0)


# ------------------------------------------------------------------ joining voices that are one person

# In the order they first speak: voice 4 is speaker 1, 7 is 2 and 2 is 3. Voice 5 says too little to be one.
VOICES = [T(1, 4, 4), T(4.5, 5, 5), T(6, 9, 7), T(10, 13, 2), T(14, 16, 4)]


def test_joined_voices_become_one_speaker():
    cuts = plan_cuts(join_voices(VOICES, 20.0, [{1, 3}]), 20.0)
    assert [s.talk_s for s in cuts.speakers] == pytest.approx([8, 3])
    assert cuts.left_out_s == pytest.approx(0.5)


def test_two_groups_are_joined_and_renumbered():
    turns = [T(1, 4, 0), T(5, 8, 1), T(9, 12, 2), T(13, 17, 3)]
    cuts = plan_cuts(join_voices(turns, 20.0, [{2, 4}, {1, 3}]), 20.0)
    assert [s.talk_s for s in cuts.speakers] == pytest.approx([6, 7])


def test_voices_of_one_person_do_not_silence_each_other():
    turns = [T(1, 5, 0), T(4, 8, 1)]
    cuts = plan_cuts(join_voices(turns, 20.0, [{1, 2}]), 20.0)
    [only] = cuts.speakers
    assert only.talk_s == pytest.approx(7) and cuts.left_out_s == pytest.approx(0)


def test_a_number_that_was_not_found():
    with pytest.raises(ValueError, match="no speaker 4 to join; 3 were found"):
        join_voices(VOICES, 20.0, [{1, 4}])


def test_nearby_spans_are_grouped():
    assert nearby([(0, 2), (3, 4), (5.5, 6), (8, 9)], 1.5) == [(0, 4), (5.5, 6), (8, 9)]
    assert nearby([], 1.5) == []
