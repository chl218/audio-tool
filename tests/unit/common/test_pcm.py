import numpy as np
import pytest

from audio_tool.common.pcm import gain_for, to_pcm16


def test_quiet_audio_keeps_its_level():
    assert gain_for(0.5) == 1.0


def test_loud_audio_is_turned_down_to_just_fit():
    gain = gain_for(2.0)
    assert to_pcm16(np.array([2.0, -2.0]), gain).tolist() == [32767, -32767]


def test_samples_past_full_volume_are_cut_off_not_wrapped_round():
    pcm = to_pcm16(np.array([1.5, -1.5]), 1.0)
    assert pcm.dtype == np.int16 and pcm.tolist() == [32767, -32768]


def test_full_volume_itself_is_turned_down():
    assert gain_for(1.0) == pytest.approx(32767 / 32768)  # 16-bit has no +1.0
