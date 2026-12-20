"""Word -> caption segmentation and line wrapping."""

from typing import Literal

from audio_tool.common.config import (
    MAX_CAPTION_MUSIC_S,
    MAX_CAPTION_SPEECH_S,
    MAX_CHARS_CJK,
    MAX_CHARS_LATIN,
    MAX_LINES_NATIVE,
    MIN_CAPTION_S,
    SPLIT_MIN_HEAD_S,
    SPLIT_MIN_TAIL_S,
)
from audio_tool.common.text import is_latin_char, wrap_text
from audio_tool.common.models import Caption, Lang, Word

PAUSE_BREAK_S = 0.6
BREAK_PUNCT = ".,!?。、！？，"


def native_limits(lang: Lang) -> tuple[int, int]:
    """(max chars per line, max lines) for a native track."""
    if lang == "en":
        return MAX_CHARS_LATIN, MAX_LINES_NATIVE
    return MAX_CHARS_CJK, MAX_LINES_NATIVE


_LATIN_TAIL_PUNCT = ",.!?;:'\")"
_LATIN_OPEN_PUNCT = "\"'(["


def join_pieces(parts: list[tuple[str, bool]], lang: Lang) -> str:
    """Join (text, starts_word) pieces: with spaces for English and Korean. Otherwise
    without, except that a space stays where a piece starts a new word (Whisper's leading
    space) and both sides of the join are Latin (mixed English). Token pieces of one
    word or number ("But" "ter" "fly", "20" "26") are glued back together."""
    texts = [t.strip() for t, _ in parts]
    if lang in ("en", "ko"):
        return " ".join(t for t in texts if t)
    out = ""
    for text, (_, starts_word) in zip(texts, parts):
        if not text:
            continue
        right = is_latin_char(text[0]) or text[0] in _LATIN_OPEN_PUNCT
        left = bool(out) and (is_latin_char(out[-1]) or out[-1] in _LATIN_TAIL_PUNCT)
        if starts_word and left and right:
            out += " "
        out += text
    return out


def _join(words: list[Word], lang: Lang) -> str:
    return join_pieces([(w.text, w.space_before or w.text[:1].isspace()) for w in words], lang)


def _fits(text: str, max_chars: int, max_lines: int) -> bool:
    """True if the wrapped layout stays within both the line and line-count limits."""
    lines = wrap_text(text, max_chars, max_lines).split("\n")
    return len(lines) <= max_lines and all(len(line) <= max_chars for line in lines)


def _ends_with_punct(word: Word) -> bool:
    t = word.text.strip()
    return bool(t) and t[-1] in BREAK_PUNCT


def group_words(words: list[Word], lang: Lang, mode: Literal["speech", "music"]) -> list[list[Word]]:
    """Split words into caption-sized groups at pauses, punctuation and the length limits."""
    max_chars, max_lines = native_limits(lang)
    max_dur = MAX_CAPTION_MUSIC_S if mode == "music" else MAX_CAPTION_SPEECH_S

    groups: list[list[Word]] = []
    cur: list[Word] = []
    for word in (w for w in words if w.text.strip()):
        while cur:
            if word.start - cur[-1].end >= PAUSE_BREAK_S:
                groups.append(cur)
                cur = []
                break
            overflow = (
                word.end - cur[0].start > max_dur
                or not _fits(_join(cur + [word], lang), max_chars, max_lines)
            )
            if not overflow:
                break
            cut = next(
                (i + 1 for i in range(len(cur) - 2, -1, -1) if _ends_with_punct(cur[i])),
                len(cur),
            )
            groups.append(cur[:cut])
            cur = cur[cut:]
        cur.append(word)
    if cur:
        groups.append(cur)
    return groups


def _caption(group: list[Word], start: float, end: float, lang: Lang, wrap: bool = True) -> Caption:
    text = _join(group, lang)
    if wrap:
        text = wrap_text(text, *native_limits(lang))
    return Caption(start, end, text)


def _raise_to_minimum(captions: list[Caption]) -> list[Caption]:
    for i, cap in enumerate(captions):
        if cap.end - cap.start < MIN_CAPTION_S:
            target = cap.start + MIN_CAPTION_S
            if i + 1 < len(captions):
                target = min(target, captions[i + 1].start)
            cap.end = max(cap.end, target)
    return captions


def build_captions(
    words: list[Word], lang: Lang, mode: Literal["speech", "music"], wrap: bool = True
) -> list[Caption]:
    """Captions from words. With wrap=False each caption's text stays one line."""
    return split_at_onsets(group_words(words, lang, mode), [], lang, mode, wrap)


def _cuts(group: list[Word], start: float, end: float, onsets: list[float]) -> list[tuple[int, float]]:
    """(index of the first word of the new piece, onset) for each usable onset in the caption."""
    cuts: list[tuple[int, float]] = []
    for onset in onsets:
        if not start + SPLIT_MIN_HEAD_S < onset < end - SPLIT_MIN_TAIL_S:
            continue
        idx = min(range(len(group)), key=lambda i: abs(group[i].start - onset))
        if idx > 0 and (not cuts or idx > cuts[-1][0]):
            cuts.append((idx, onset))
    return cuts


def split_at_onsets(
    groups: list[list[Word]],
    onsets: list[float],
    lang: Lang,
    mode: Literal["speech", "music"] = "music",
    wrap: bool = True,
) -> list[Caption]:
    """Captions from word groups, each cut where the voice comes back in after a quiet stretch.

    `onsets` are times in seconds, ascending. For each caption, an onset strictly
    inside (start + SPLIT_MIN_HEAD_S, end - SPLIT_MIN_TAIL_S) cuts the group before the
    word whose start is nearest the onset, provided both pieces keep a word and the
    cuts stay strictly increasing. A new piece starts at the onset (Whisper's word
    starts run early), and the piece before it ends at its last word's end, capped
    at the onset. With wrap=False each caption's text stays one line.
    """
    max_dur = MAX_CAPTION_MUSIC_S if mode == "music" else MAX_CAPTION_SPEECH_S
    captions: list[Caption] = []
    for g in groups:
        start = g[0].start
        end = min(g[-1].end, start + max_dur)  # one stretched word cannot be split, so cap at max_dur
        cuts = _cuts(g, start, end, onsets)
        bounds = [0] + [i for i, _ in cuts] + [len(g)]
        piece_starts = [start] + [t for _, t in cuts]
        for n, (a, b) in enumerate(zip(bounds, bounds[1:])):
            piece = g[a:b]
            piece_end = min(piece[-1].end, end)
            if n < len(cuts):
                piece_end = min(piece_end, cuts[n][1])
            else:
                piece_end = min(piece_end, piece_starts[n] + max_dur)
            captions.append(_caption(piece, piece_starts[n], piece_end, lang, wrap))
    return _raise_to_minimum(captions)
