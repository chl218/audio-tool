"""Decides what goes in each speaker's file. Pure: turns in, spans of seconds per speaker out."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

from audio_tool.decompose_speakers.diarize import Turn

MIN_TALK_S = 2.0  # a voice that talks alone for less than this in total is not a speaker
MARGIN_S = 0.1  # kept before and after speech, so that words are not clipped
_ROUNDING_S = 1e-6

type Span = tuple[float, float]
type _Piece = tuple[float, float, frozenset[int]]  # start, end and the voices active throughout


@dataclass(frozen=True)
class Speaker:
    spans: list[Span]  # what goes in the file, margins included
    talk_s: float  # time alone, without the margins


@dataclass(frozen=True)
class Cuts:
    speakers: list[Speaker]  # in the order they first speak
    left_out_s: float  # speech that is in no file: overlaps, and voices that do not count
    voices: int  # how many the model found


def _pieces(turns: list[Turn], length_s: float) -> list[_Piece]:
    """The stretches with speech, cut wherever a voice starts or stops."""
    changes: defaultdict[float, Counter[int]] = defaultdict(Counter)
    for t in turns:
        start, end = max(0.0, t.start), min(length_s, t.end)
        if end > start:
            changes[start][t.speaker] += 1
            changes[end][t.speaker] -= 1
    pieces: list[_Piece] = []
    active: Counter[int] = Counter()
    before = 0.0
    for time in sorted(changes):
        if voices := frozenset(v for v, n in active.items() if n > 0):
            pieces.append((before, time, voices))
        active.update(changes[time])
        before = time
    return pieces


def _alone(pieces: list[_Piece], length_s: float) -> dict[int, list[Span]]:
    """Each voice's spans alone, widened by the margin, but at most halfway to another voice's speech."""
    starts = [0.0] * len(pieces)
    last: dict[int, float] = {}  # voice -> when it last spoke
    for i, (start, end, voices) in enumerate(pieces):
        other = max((t for v, t in last.items() if v not in voices), default=-math.inf)
        starts[i] = max(0.0, start - MARGIN_S, (start + other) / 2)
        last.update(dict.fromkeys(voices, end))
    spans: defaultdict[int, list[Span]] = defaultdict(list)
    following: dict[int, float] = {}  # voice -> when it next speaks
    for i in range(len(pieces) - 1, -1, -1):
        start, end, voices = pieces[i]
        other = min((t for v, t in following.items() if v not in voices), default=math.inf)
        following.update(dict.fromkeys(voices, start))
        if len(voices) == 1:
            (voice,) = voices
            spans[voice].append((starts[i], min(length_s, end + MARGIN_S, (end + other) / 2)))
    return {voice: _joined(found[::-1]) for voice, found in spans.items()}


def _joined(spans: list[Span]) -> list[Span]:
    """Spans whose margins meet become one, so a tiny pause is not cut."""
    out: list[Span] = []
    for start, end in spans:
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(end, out[-1][1]))
        else:
            out.append((start, end))
    return out


def nearby(spans: list[Span], pause_s: float) -> list[Span]:
    """Spans with less than `pause_s` between them become one, pauses included."""
    out: list[Span] = []
    for start, end in spans:
        if out and start - out[-1][1] < pause_s:
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def _speakers(pieces: list[_Piece]) -> tuple[list[int], dict[int, float]]:
    """The voices that count as speakers, in the order they first speak, and how long each voice talks alone."""
    talk: defaultdict[int, float] = defaultdict(float)
    for start, end, voices in pieces:
        if len(voices) == 1:
            talk[min(voices)] += end - start
    first: dict[int, float] = {}
    for start, _, voices in pieces:
        for voice in sorted(voices):
            first.setdefault(voice, start)
    return [v for v in sorted(first, key=lambda v: first[v]) if talk[v] >= MIN_TALK_S - _ROUNDING_S], talk


def join_voices(turns: list[Turn], length_s: float, groups: Sequence[Collection[int]]) -> list[Turn]:
    """The turns with each group of speakers made one voice. Numbers are those `plan_cuts` gives without joining."""
    speakers, _ = _speakers(_pieces(turns, length_s))
    same: dict[int, int] = {}  # voice -> the voice it becomes
    for group in groups:
        for number in sorted(group):
            if number > len(speakers):
                raise ValueError(f"no speaker {number} to join; {len(speakers)} were found")
            same[speakers[number - 1]] = speakers[min(group) - 1]
    return [replace(t, speaker=same.get(t.speaker, t.speaker)) for t in turns]


def plan_cuts(turns: list[Turn], length_s: float) -> Cuts:
    """Who gets a file and what is in it, for a recording of `length_s` seconds."""
    pieces = _pieces(turns, length_s)
    counted, talk = _speakers(pieces)
    spans = _alone(pieces, length_s)
    speech = sum(end - start for start, end, _ in pieces)
    return Cuts(
        speakers=[Speaker(spans[v], talk[v]) for v in counted],
        left_out_s=max(0.0, speech - sum(talk[v] for v in counted)),
        voices=len({t.speaker for t in turns}),
    )
