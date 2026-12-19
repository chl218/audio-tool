"""The translate pipeline: subtitles or lyrics in, English in the same format out.

Stages for one file: read, english, check, write. The English is written at the end of
`english` and the report at the end, so a failed check still leaves the English. An
exception marks that file failed ("<stage>: <error>") and the run continues.

With --check every file is translated first, then every file is checked. The same model does both,
unless another is named: the first is then unloaded in between, as two may not fit in GPU memory.

When Ollama stops answering, the English is written with placeholders, the file counts as
failed, and its report lets the next run redo it, unless the English was edited since.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Protocol

from audio_tool.common.models import Caption, Flag, Lang, TrackKind
from audio_tool.common.progress import FileResult, Status, UiLike
from audio_tool.common.report import write_report
from audio_tool.common.text import has_words
from audio_tool.translate.check import check_translations
from audio_tool.translate.config import DEFAULT_LLM, TRANSLATION_FAILED
from audio_tool.translate.documents import (
    Document,
    english_captions,
    output_path,
    read_document,
    report_path,
    time_label,
    write_document,
)
from audio_tool.translate.match_translation import match_published
from audio_tool.translate.ollama_client import ChatClient, OllamaUnavailable
from audio_tool.translate.published import Published, find_published, pair_lyric_lines
from audio_tool.translate.translator import reading_speed_flags, translate_captions

_TRIES = 3
_RETRY_DELAY_S = 2.0
_UNFINISHED = "Unfinished:"  # starts the report line that lets the next run redo the file


class UnloadingChatClient(ChatClient, Protocol):
    def unload(self, model: str) -> None: ...


@dataclass
class TranslateOptions:
    music: bool = False
    lang: Lang | None = None
    translation: Path | None = None
    out: Path | None = None
    overwrite: bool = False
    llm: str = DEFAULT_LLM
    check: bool = False
    check_llm: str | None = None  # None: the model that translates
    lyric_marks: Literal["none", "notes", "italic"] = "none"

    @property
    def checker(self) -> str:
        return self.check_llm or self.llm


class _Retry:
    """Retries a call Ollama did not answer.

    Ollama intermittently answers HTTP 500 when a model is loaded right after another
    was unloaded, and one such moment must not cost the rest of a file.
    """

    def __init__(self, inner: ChatClient, sleep: Callable[[float], None]):
        self._inner = inner
        self._sleep = sleep

    def chat_json(
        self, model: str, system: str, user: str, temperature: float = 0.2, schema: dict | None = None
    ) -> str:
        for attempt in range(_TRIES):
            try:
                return self._inner.chat_json(model, system, user, temperature, schema)
            except OllamaUnavailable:
                if attempt == _TRIES - 1:
                    raise
                self._sleep(_RETRY_DELAY_S)
        raise AssertionError("unreachable")


@dataclass
class _Job:
    path: Path
    index: int
    status: Status = "ok"
    message: str = ""
    doc: Document | None = None
    english: list[str] = field(default_factory=list)
    from_file: list[bool] = field(default_factory=list)
    source: str = ""
    published_name: str = ""  # the file the English came from
    used_llm: bool = False
    checked: bool = False
    gave_up: bool = False  # Ollama stopped answering during the translation
    unfinished: str = ""  # why the English has to be redone
    flags: list[Flag] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def document(self) -> Document:
        assert self.doc is not None
        return self.doc


@dataclass
class _Runtime:
    opts: TranslateOptions
    chat: _Retry
    ui: UiLike
    written: set[Path] = field(default_factory=set)


def _warn(job: _Job, rt: _Runtime, message: str) -> None:
    job.warnings.append(message)
    rt.ui.warn(f"{job.path.name}: {message}")


# ------------------------------------------------------------------ unfinished files


def _fingerprint(target: Path) -> str:
    return f"SHA-256 {hashlib.sha256(target.read_bytes()).hexdigest()}"


def _mark_unfinished(target: Path, report: Path) -> None:
    """Note in the report that `target` has to be redone, and what it looked like."""
    with report.open("a", encoding="utf-8", newline="\n") as f:
        f.write(f"\n{_UNFINISHED} the next run redoes {target.name} unless it was changed ({_fingerprint(target)}).\n")


def _why_keep(target: Path, report: Path) -> str | None:
    """Why existing English is not replaced; None when it is unfinished and nobody touched it since."""
    text = report.read_text("utf-8", errors="replace") if report.exists() else ""
    mark = next((line for line in text.splitlines() if line.startswith(_UNFINISHED)), None)
    if mark is None:
        return f"output exists ({target.name}); use --overwrite"
    if _fingerprint(target) not in mark:
        return f"unfinished, but {target.name} was changed since; use --overwrite to redo it"
    return None


# ------------------------------------------------------------------ stages


def _stage_read(job: _Job, rt: _Runtime) -> None:
    opts = rt.opts
    doc = job.doc = read_document(job.path, lang=opts.lang, music=opts.music)
    if doc.lang == "en":
        job.status, job.message = "skipped", "already English"
        return
    target = output_path(doc, opts.out)
    if target.resolve() in rt.written:
        raise ValueError(f"another input in this run already writes {target.name}")
    if target.exists() and not opts.overwrite:
        keep = _why_keep(target, report_path(doc, opts.out))
        if keep is not None:
            job.status, job.message = "skipped", keep
            return
    rt.written.add(target.resolve())
    if opts.lyric_marks != "none" and not (doc.fmt == "srt" and doc.music):
        _warn(job, rt, "--lyric-marks ignored: it applies only to the .srt of a song")


def _lyric_english(job: _Job, rt: _Runtime, pub: Published | None, known: list[str | None]) -> list[str]:
    """English for lyric lines, or with no published file: the file's lines where they pair up,
    the model's for the rest."""
    doc = job.document
    while pub is not None:
        paired, flag = pair_lyric_lines(doc, pub)
        if flag is not None:
            job.flags.append(flag)
            _warn(job, rt, f"{flag.reason.value}: {flag.detail}")
        if paired is None:  # nothing fits: try the next place that has English
            pub = pub.fallback
            continue
        job.published_name = pub.name
        if pub.fallback is not None:
            _warn(job, rt, f"{pub.name} used instead of the English lines in {pub.fallback.name}")
        for i, line in enumerate(paired):
            if line and known[i] is None:
                known[i], job.from_file[i] = line, True
        break
    if all(known):
        return [k or "" for k in known]
    job.used_llm = True
    outcome = translate_captions(
        rt.chat, rt.opts.llm, doc.captions, doc.lang, doc.mode,
        lambda done, total: rt.ui.progress(job.path, done, total), known=known, stanza_gap=doc.stanza_gap,
    )  # fmt: skip
    job.gave_up = outcome.gave_up
    job.flags += outcome.flags  # captions with published English are neither sent nor flagged
    return outcome.texts


def _matched_english(job: _Job, rt: _Runtime, pub: Published, known: list[str | None]) -> list[str]:
    """English for transcribed captions: a draft of every caption, then the file's lines matched
    to them. A caption the file does not cover keeps its draft."""
    doc, llm = job.document, rt.opts.llm

    def on_batch(done: int, total: int) -> None:
        rt.ui.progress(job.path, done, total)

    job.used_llm = True
    drafts = translate_captions(
        rt.chat, llm, doc.captions, doc.lang, doc.mode, on_batch, known=known, stanza_gap=doc.stanza_gap
    )
    job.gave_up = drafts.gave_up
    ask = [i for i, text in enumerate(known) if text is None]  # captions without words have nothing to match
    captions = [doc.captions[i] for i in ask]
    outcome = match_published(
        rt.chat, llm, captions, [c.text for c in captions], [drafts.texts[i] for i in ask], pub.lines,
        doc.lang, doc.mode, file_natives=pub.natives, on_batch=on_batch, stanza_gap=doc.stanza_gap,
    )  # fmt: skip
    texts = list(drafts.texts)
    for i, text, from_file in zip(ask, outcome.texts, outcome.from_file):
        texts[i], job.from_file[i] = text, from_file
    # A caption that shows the file's English is not a failed or retried translation.
    job.flags += [f for f, i in zip(drafts.flags, drafts.flagged) if not job.from_file[i]]
    job.flags += [replace(f, caption=ask[f.caption]) for f in outcome.flags]  # back to places in the whole file
    return texts


def _stage_english(job: _Job, rt: _Runtime) -> None:
    doc, opts = job.document, rt.opts
    pub = find_published(doc, opts.translation)
    job.from_file = [False] * len(doc.captions)
    # Captions without words (♪, numbers, nothing at all) are kept and never sent; " " stands for an empty one.
    known: list[str | None] = [None if has_words(c.text) else c.text or " " for c in doc.captions]
    if pub is not None and not doc.lyric_lines:
        job.published_name = pub.name
        texts = _matched_english(job, rt, pub, known)
    else:
        texts = _lyric_english(job, rt, pub, known)
    job.english = [t if has_words(c.text) else c.text for c, t in zip(doc.captions, texts)]
    for message in doc.warnings:
        _warn(job, rt, message)
    missing = job.english.count(TRANSLATION_FAILED)
    if job.gave_up and missing:
        job.unfinished = (
            f"{missing} of {len(doc.captions)} captions not translated (Ollama stopped answering); "
            "run it again to redo this file"
        )
        _warn(job, rt, job.unfinished)
    used = sum(job.from_file)
    job.source = f"published ({used}/{len(doc.captions)} captions from {job.published_name})" if used else "generated"
    job.flags += reading_speed_flags(doc.captions, english_captions(doc, job.english))
    target = output_path(doc, opts.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_document(doc, job.english, target, opts.lyric_marks)


def _stage_check(job: _Job, rt: _Runtime) -> None:
    if job.unfinished:
        return
    doc = job.document
    skip = {n for n, (c, used) in enumerate(zip(doc.captions, job.from_file), start=1) if used or not has_words(c.text)}
    if len(skip) == len(doc.captions):
        return
    job.flags += check_translations(
        rt.chat, rt.opts.checker, doc.captions, job.english, skip,
        lambda done, total: rt.ui.progress(job.path, done, total), doc.mode, stanza_gap=doc.stanza_gap,
    )  # fmt: skip
    job.checked = True


def _stage_write(job: _Job, rt: _Runtime) -> None:
    doc, opts = job.document, rt.opts
    models = {}
    if job.used_llm:
        models["translate"] = opts.llm
    if job.checked:
        models["check"] = opts.checker
    read_as = "Read as a song." if doc.music else "Read as speech (give --music if it is a song)."
    places = "Line numbers below count lyric lines." if doc.fmt == "txt" else "Times below are those in the input file."
    tracks: dict[TrackKind, list[Caption]] = {
        TrackKind.NATIVE: doc.captions,
        TrackKind.EN: english_captions(doc, job.english),
    }
    write_report(
        report_path(doc, opts.out), tool="translate", media_name=job.path.name, lang=doc.lang,
        sources={TrackKind.EN: job.source}, models=models, flags=job.flags, captions_by_track=tracks,
        warnings=job.warnings, time_label=time_label(doc), time_note=f"{read_as} {places}",
    )  # fmt: skip
    if job.unfinished:
        _mark_unfinished(output_path(doc, opts.out), report_path(doc, opts.out))


# ------------------------------------------------------------------ runner

_Stage = tuple[str, Callable[[_Job, _Runtime], None]]
_TRANSLATE: list[_Stage] = [("read", _stage_read), ("english", _stage_english)]
_CHECK: list[_Stage] = [("check", _stage_check)]
_WRITE: list[_Stage] = [("write", _stage_write)]


def _run_stages(job: _Job, rt: _Runtime, stages: list[_Stage]) -> None:
    for name, stage in stages:
        if job.status != "ok":
            return
        rt.ui.stage(job.path, name)
        try:
            stage(job, rt)
        except Exception as e:
            job.status, job.message = "failed", f"{name}: {e}"
            if name == "check":  # the English is already written; keep a record of it
                job.warnings.append(f"stopped: {job.message}")
                _stage_write(job, rt)


def _finish(job: _Job, rt: _Runtime) -> FileResult:
    doc = job.doc
    if job.status == "ok" and job.unfinished:
        job.status, job.message = "failed", job.unfinished
    if job.status == "ok" and doc is not None:
        job.message = "as song" if doc.music else "as speech"
    result = FileResult(
        media=job.path,
        status=job.status,
        lang=doc.lang if doc else None,
        sources={TrackKind.EN: job.source} if job.source else {},
        captions=len(doc.captions) if doc else 0,
        flags=len(job.flags),
        message=job.message,
    )
    rt.ui.file_finish(result)
    return result


def run(
    inputs: list[Path],
    opts: TranslateOptions,
    client: UnloadingChatClient,
    ui: UiLike,
    sleep: Callable[[float], None] = time.sleep,
) -> list[FileResult]:
    rt = _Runtime(opts, _Retry(client, sleep), ui)
    jobs = [_Job(path, i) for i, path in enumerate(inputs, start=1)]
    results = []
    for job in jobs:
        ui.file_start(job.path, job.index, len(jobs))
        _run_stages(job, rt, _TRANSLATE if opts.check else _TRANSLATE + _WRITE)
        if not opts.check:
            results.append(_finish(job, rt))
    if not opts.check:
        return results
    if opts.checker != opts.llm:
        try:
            client.unload(opts.llm)
        except OllamaUnavailable as e:
            ui.warn(f"could not unload {opts.llm}: {e}")
    for job in jobs:
        _run_stages(job, rt, _CHECK + _WRITE)
    return [_finish(job, rt) for job in jobs]
