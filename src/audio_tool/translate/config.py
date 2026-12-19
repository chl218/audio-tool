"""Constants of the translate tool."""

TRANSLATE_BATCH = 20
STANZA_GAP_S = 2.0  # a vocal gap this long starts a new stanza
STANZA_MAX = 12
MAX_CPS = 20  # English reading speed limit, characters per second
TRANSLATION_FAILED = "[translation failed]"
# A published English translation on a transcribed song is matched to the captions per stanza.
MATCH_MARGIN = 6  # file lines added on each side of a stanza's proportional share of the file
MATCH_NATIVE_SIM = 0.6  # native-text similarity at which a caption takes a file line without the LLM
DEFAULT_LLM = "qwen3.5:9b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
