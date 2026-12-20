"""Constants of the transcribe tool."""

DEFAULT_WHISPER = "large-v3"

SILENCE_DB = -45.0

# Song mode splits a caption where the vocals stem goes quiet and the voice comes
# back in (2026-12-17 diagnosis).
SPLIT_ONSET_DB = -35.0  # the voice "comes in" when the short-window level crosses up through this
SPLIT_QUIET_S = 0.15  # the level must have stayed below SPLIT_ONSET_DB this long just before
SPLIT_WINDOW_S = 0.05  # window of the short-window level, sampled every 10 ms frame
# Songs decode without previous-text conditioning, which keeps avg_logprob near -0.2 on good
# vocals. Measured 2026-12-17 on the 4 samples (song mode): good windows sat at -0.08..-0.36;
# every window below -0.75 had a local CER of 0.5 or more (5 of 152 segments); -1.0 flagged none.
LOW_CONF_LOGPROB_MUSIC = -0.75
