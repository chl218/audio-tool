"""Write-time subtitle timing rules (spec: Timing rules).

Priority when they conflict: never late > gap > minimum duration > linger > lead.
"""

from audio_tool.common.config import LEAD_S, LINGER_S, MIN_CAPTION_S, MIN_GAP_S
from audio_tool.common.models import Caption

_FRAME_S = 1 / 24  # the shortest cue worth keeping a gap for
_TINY_S = 0.001  # duration given to a cue whose next cue starts at the same instant


def apply_timing_rules(captions: list[Caption]) -> list[Caption]:
    """Return new captions with lead, linger, minimum duration and gap applied.

    Input is sorted by start (stable); the input list and its captions are not changed.

    - Start: `raw - LEAD_S`, never below 0, so never later than the raw start and never more
      than MAX_EARLY_S early.
    - End: `raw end + LINGER_S`, at least MIN_CAPTION_S long, then cut back so it ends
      MIN_GAP_S before the next caption's start (gap beats minimum duration and linger).
    - If that leaves less than MIN_CAPTION_S, the next caption's lead is reduced first: its
      start is raised toward, never past, its raw start, until this caption gets its full
      minimum or the next start reaches its raw start.
    - Degenerate case: when even with no lead there is no room for the gap plus at least one
      frame (1/24 s), the order is kept, nothing is dropped, and the end is the next start (the gap
      is dropped, never-late is kept). When the next start equals this start, this caption
      lasts 0.001 s and the next keeps its start (the only case where cues overlap).
    - The last caption has no next, so only start and end/linger/minimum apply.
    """
    raw = sorted(captions, key=lambda c: c.start)
    starts = [max(0.0, c.start - LEAD_S) for c in raw]
    out: list[Caption] = []
    for i, c in enumerate(raw):
        start = starts[i]
        end = max(c.end + LINGER_S, start + MIN_CAPTION_S)
        if i + 1 < len(raw):
            nxt = starts[i + 1]
            end = min(end, nxt - MIN_GAP_S)
            if end - start < MIN_CAPTION_S - 1e-9:  # lead yields to the gap and the minimum duration
                nxt = starts[i + 1] = min(raw[i + 1].start, max(nxt, start + MIN_CAPTION_S + MIN_GAP_S))
                end = min(max(c.end + LINGER_S, start + MIN_CAPTION_S), nxt - MIN_GAP_S)
                if end - start < _FRAME_S - 1e-9:
                    end = nxt if nxt > start else start + _TINY_S
        out.append(Caption(start, end, c.text))
    return out
