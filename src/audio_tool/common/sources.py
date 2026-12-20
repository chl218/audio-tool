"""Input expansion, matching files, lyrics text reading and published pairing."""

from __future__ import annotations

import glob
import os
import re
import unicodedata
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path

from audio_tool.common.models import Flag, FlagReason, TrackKind
from audio_tool.common.scripts import is_latin_only

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mxf"}
MEDIA_EXTS = AUDIO_EXTS | VIDEO_EXTS

_GLOB_CHARS = set("*?[")

# What decompose-speakers writes: up to 8 speakers, the most its model can tell apart, and the background.
_SPEAKER_KINDS = (*(f"speaker{n}" for n in range(1, 9)), "background")
_SONG_KINDS = ("vocals", "music", *_SPEAKER_KINDS)


class InputError(Exception):
    """An input path does not exist or matches nothing."""


class TextFileError(Exception):
    """A text file could not be read; the message names the file."""


@dataclass
class Sidecars:
    lyrics: Path | None
    translation: Path | None
    roman: Path | None


def is_media(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in MEDIA_EXTS


def is_split_off(path: Path, kinds: Collection[str] = (*_SONG_KINDS, "audio")) -> bool:
    """`<name>.<kind>.wav`, as the decompose tools write it, with the file it came from beside it.

    Only a video has its audio split off, so `<name>.audio.wav` needs a video beside it.
    """
    name, dot, kind = path.stem.rpartition(".")
    if not dot or kind.casefold() not in kinds or path.suffix.lower() != ".wav":
        return False
    sources = VIDEO_EXTS if kind.casefold() == "audio" else MEDIA_EXTS
    return any(
        c.stem.casefold() == name.casefold() and c.suffix.lower() in sources and c.is_file()
        for c in path.parent.iterdir()
    )


@dataclass(frozen=True)
class InputRules:
    """Which files a tool takes, depending on how the user gave them."""

    what: str  # for messages, e.g. "media files"
    problem: Callable[[Path], str | None]  # a file named directly: why it is refused, or None
    in_pattern: Callable[[Path], bool]
    in_folder: Callable[[Path], bool]


def _media_input(p: Path) -> bool:
    return is_media(p) and not is_split_off(p)


def _song_input(p: Path) -> bool:
    # A video's extracted audio is a recording like any other; only what was split off one is left out.
    return p.suffix.lower() in AUDIO_EXTS and not is_split_off(p, _SONG_KINDS)


def _video_input(p: Path) -> bool:
    return p.suffix.lower() in VIDEO_EXTS


def _not_video(p: Path) -> str | None:
    return "is already audio" if p.suffix.lower() in AUDIO_EXTS else None


MEDIA_INPUTS = InputRules("media files", lambda p: None, _media_input, _media_input)
SONG_INPUTS = InputRules("audio files", lambda p: None, _song_input, _song_input)
VIDEO_INPUTS = InputRules("video files", _not_video, _video_input, _video_input)


def expand_inputs(args: list[str], rules: InputRules = MEDIA_INPUTS) -> list[Path]:
    found: dict[str, Path] = {}
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            matches = [c for c in p.iterdir() if c.is_file() and rules.in_folder(c)]
        elif p.exists():
            problem = rules.problem(p)
            if problem:
                raise InputError(f"{p.name}: {problem}")
            matches = [p]
        elif _GLOB_CHARS & set(arg):
            matches = [c for c in map(Path, glob.glob(arg)) if c.is_file() and rules.in_pattern(c)]
            if not matches:
                raise InputError(f"no {rules.what} match: {arg}")
        else:
            raise InputError(f"not found: {arg}")
        for m in matches:
            found.setdefault(os.path.normcase(os.path.abspath(m)), m)
    return sorted(found.values(), key=lambda m: (m.name.casefold(), str(m).casefold()))


def _find_ci(media: Path, suffix: str) -> Path | None:
    """Find media.stem + suffix in the same folder, ignoring case."""
    want = (media.stem + suffix).casefold()
    try:
        for c in media.parent.iterdir():
            if c.name.casefold() == want and c.is_file():
                return c
    except OSError:
        return None
    return None


def find_sidecars(media: Path) -> Sidecars:
    lyrics = _find_ci(media, ".lrc") or _find_ci(media, ".txt")
    return Sidecars(lyrics, _find_ci(media, ".en.txt"), _find_ci(media, ".roman.txt"))


def _read_text(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise TextFileError(f"{path.name}: not UTF-8 text") from e


def read_lines(path: Path) -> list[str]:
    lines = (line.strip() for line in _read_text(path).splitlines())
    return [line for line in lines if line]


def text_blocks(path: Path) -> list[list[str]]:
    """The file's non-empty lines, stripped, grouped by the blank lines between them."""
    blocks: list[list[str]] = [[]]
    for raw in _read_text(path).splitlines():
        line = raw.strip()
        if line:
            blocks[-1].append(line)
        elif blocks[-1]:
            blocks.append([])
    if not blocks[-1]:
        blocks.pop()
    return blocks


@dataclass
class BilingualText:
    lyrics: list[str]
    translation: list[str]


def split_bilingual_txt(path: Path) -> BilingualText | None:
    """Split an interleaved (native line, English line) text file, or None if it isn't one."""
    blocks = text_blocks(path)
    if not blocks or any(len(b) % 2 for b in blocks):
        return None
    lyrics: list[str] = []
    translation: list[str] = []
    for block in blocks:
        for first, second in zip(block[::2], block[1::2]):
            if not is_latin_only(second):
                return None
            if is_latin_only(first) and first.casefold() != second.casefold():
                return None
            lyrics.append(first)
            translation.append(second)
    if all(is_latin_only(x) for x in lyrics):
        return None
    return BilingualText(lyrics, translation)


@dataclass
class TrilingualText:
    lyrics: list[str]
    roman: list[str]
    translation: list[str]


_VOWEL_GROUP = re.compile(r"[aeiouy]+")
_SYLLABLE_RATIO = (0.7, 1.3)  # romanization syllables / native characters, within +-30 %
_SYLLABLE_SHARE = 0.8  # of triples that must fit


def _latin_syllables(text: str) -> int:
    """Vowel groups in the text with accents stripped; a rough syllable count."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    return len(_VOWEL_GROUP.findall(plain))


def _native_chars(text: str) -> int:
    return sum(1 for c in text if not c.isascii() and c.isalpha())


def _fit(native: list[str], latin: list[str]) -> tuple[float, float] | None:
    """(share of triples within the ratio, mean distance from 1.0), or None if too few fit."""
    lo, hi = _SYLLABLE_RATIO
    ratios = [_latin_syllables(l) / max(_native_chars(n), 1) for n, l in zip(native, latin)]
    share = sum(lo <= r <= hi for r in ratios) / len(ratios)
    if share < _SYLLABLE_SHARE:
        return None
    return share, sum(abs(r - 1.0) for r in ratios) / len(ratios)


def split_trilingual_txt(path: Path) -> TrilingualText | None:
    """Split a text file of (native, romanization, English) triples, or None if it isn't one.

    Every block must hold a multiple of 3 lines; in each triple line 1 has non-Latin
    letters and lines 2 and 3 are Latin-only. Which of lines 2 and 3 is the
    romanization is decided by length: a romanization has about one syllable (vowel
    group) per native character, within +-30 % for at least 80 % of the triples,
    while an English line is usually much longer. If neither line fits, or both fit
    equally, the file is not read as triples. A file that also reads as native/Latin
    pairs is bilingual, so None is returned for it.
    """
    if split_bilingual_txt(path) is not None:
        return None
    blocks = text_blocks(path)
    if not blocks or any(len(b) % 3 for b in blocks):
        return None
    native: list[str] = []
    second: list[str] = []
    third: list[str] = []
    for block in blocks:
        for a, b, c in zip(block[0::3], block[1::3], block[2::3]):
            if is_latin_only(a) or not _native_chars(a) or not is_latin_only(b) or not is_latin_only(c):
                return None
            native.append(a)
            second.append(b)
            third.append(c)
    fit2, fit3 = _fit(native, second), _fit(native, third)
    if fit2 is None and fit3 is None:
        return None
    if fit2 is not None and fit3 is not None and abs(fit2[1] - fit3[1]) < 1e-9:
        return None
    if fit3 is None or (fit2 is not None and fit2[1] < fit3[1]):
        return TrilingualText(native, second, third)
    return TrilingualText(native, third, second)


def find_sibling_text(media: Path) -> Path | None:
    """The song.txt beside the media, if any."""
    return _find_ci(media, ".txt")


def pair_published(
    lines: list[str] | None, expected: int, track: TrackKind, source_name: str
) -> tuple[list[str] | None, Flag | None]:
    if lines is None or len(lines) == expected:
        return lines, None
    detail = f"{source_name}: {len(lines)} lines, expected {expected}"
    return None, Flag(0.0, track, FlagReason.PUBLISHED_IGNORED, "", detail)
