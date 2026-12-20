"""Turning float audio into 16-bit samples without clipping. numpy is imported only when used."""

from __future__ import annotations

from typing import Any

STEPS = 32768  # 16-bit steps in full volume
_LOUDEST = (STEPS - 1) / STEPS


def gain_for(peak: float) -> float:
    """What to multiply audio with this peak by so that it fits: 1.0 unless it is too loud."""
    return _LOUDEST / peak if peak > _LOUDEST else 1.0


def to_pcm16(samples: Any, gain: float) -> Any:
    """Float samples (full volume is 1.0) as 16-bit integers, after the gain."""
    import numpy as np

    return np.clip(np.rint(samples * gain * STEPS), -STEPS, STEPS - 1).astype("int16")
