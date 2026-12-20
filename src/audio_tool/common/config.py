"""Constants more than one tool uses, and where the models live."""

import os
from pathlib import Path

MAX_CHARS_LATIN = 42
MAX_CHARS_CJK = 16
MAX_LINES_NATIVE = 2
MAX_LINES_DERIVED = 3
MIN_CAPTION_S = 1.0
LEAD_S = 0.05  # target lead before the first syllable (1-2 frames)
LINGER_S = 0.5  # out-time past the end of the vocals
MAX_EARLY_S = 0.1  # a caption may start at most this much early, never late
MIN_GAP_S = 0.084  # between one caption's end and the next start (2 frames at 24 fps)
# Caption length caps when captions are built. The written cue adds LEAD_S and LINGER_S on
# purpose, so an SRT cue can reach the cap + 0.55 s (spec, Timing rules).
MAX_CAPTION_SPEECH_S = 6.0
MAX_CAPTION_MUSIC_S = 8.0
SPLIT_MIN_HEAD_S = 0.6  # only split at an onset more than this after the caption's start
SPLIT_MIN_TAIL_S = 0.4  # only split at an onset more than this before the caption's end
LOW_CONF_LOGPROB = -1.0  # speech: a Whisper segment below this avg_logprob is flagged in the report
LOW_ALIGN_CONF = 0.5
DEFAULT_TIMELINE_START = "01:00:00"  # a Resolve timeline's default start
LRC_BREAK_MERGE_S = 0.5
DEMUCS_SEED = 0  # Demucs's random time shift is seeded, so a re-run separates (and captions) the same


def models_dir() -> Path:
    """Model cache folder: $AUDIO_TOOL_HOME/models, else ~/.cache/audio-tool/models."""
    home = os.environ.get("AUDIO_TOOL_HOME")
    if home:
        return Path(home) / "models"
    return Path.home() / ".cache" / "audio-tool" / "models"
