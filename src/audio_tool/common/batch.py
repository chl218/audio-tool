"""Runs one job per input file and writes its files safely. Used by the decompose tools.

`run_batch` is for outputs whose names are known beforehand, so it can make only the missing ones.
`run_group_batch` is for outputs known only after the work: they are published all at once.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from audio_tool.common.progress import SavedResult, UiLike


@contextmanager
def finished_file(target: Path) -> Iterator[Path]:
    """Yield a temporary path beside `target`; it becomes `target` only if the block completes.

    On any exception, also Ctrl+C, it is removed and an older `target` is left as it was.
    """
    part = target.with_name(f".{target.name}.part")
    try:
        yield part
        os.replace(part, target)
    except BaseException:
        with suppress(OSError):
            part.unlink(missing_ok=True)
        raise


def _key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def _names(paths: list[Path]) -> str:
    return " and ".join(p.name for p in paths)


def run_batch(
    inputs: list[Path],
    *,
    out: Path | None,
    overwrite: bool,
    names: Callable[[Path], list[str]],
    work: Callable[[Path, list[Path]], str],
    ui: UiLike,
) -> list[SavedResult]:
    """Make the files `names(media)` for every input, beside it or in `out`.

    `work(media, targets)` writes the targets that are still to be made and returns a message for
    the summary, or "". An exception from it fails that file only.
    """
    given = {_key(m) for m in inputs}
    claimed: dict[str, Path] = {}  # output -> the input that makes it

    def outputs(media: Path) -> list[Path]:
        return [(out or media.parent) / name for name in names(media)]

    def one(media: Path) -> SavedResult:
        targets = outputs(media)
        for t in targets:
            if _key(t) in claimed:
                return SavedResult(media, "failed", [], f"{t.name} is already made from {claimed[_key(t)].name}")
        if overwrite:
            for t in targets:
                if _key(t) in given:
                    return SavedResult(media, "failed", [], f"{t.name} is also an input and would be replaced")
        kept = [] if overwrite else [t for t in targets if t.exists()]
        if len(kept) == len(targets):
            verb = "exists" if len(kept) == 1 else "exist"
            return SavedResult(media, "skipped", [], f"{_names(kept)} {verb}; use --overwrite")
        todo = [t for t in targets if t not in kept]
        try:
            todo[0].parent.mkdir(parents=True, exist_ok=True)
            message = work(media, todo)
        except Exception as e:
            return SavedResult(media, "failed", [], str(e) or type(e).__name__)
        notes = [message, f"kept {_names(kept)}" if kept else ""]
        return SavedResult(media, "ok", todo, "; ".join(n for n in notes if n))

    results = []
    for index, media in enumerate(inputs, start=1):
        ui.file_start(media, index, len(inputs))
        result = one(media)
        if result.status != "failed":  # a failed input leaves its names to a later one
            claimed.update({_key(t): media for t in outputs(media)})
        results.append(result)
        ui.file_finish(results[-1])
    return results


# ------------------------------------------------------------------ outputs known only after the work


def _present(folder: Path, names: set[str]) -> list[Path]:
    """The files in `folder` with one of these casefolded names. A listing, as names can hold [ and ]."""
    return sorted(p for p in folder.iterdir() if p.name.casefold() in names and p.is_file())


def _move(src: Path, dst: Path) -> None:
    try:
        os.replace(src, dst)
    except OSError as e:
        raise RuntimeError(f"cannot replace {src.name} ({e.strerror or e}); is it open in another program?") from e


class _Publisher:
    """Puts finished files in place of the old ones, or leaves everything as it was."""

    def __init__(self, target: Path, ui: UiLike):
        self.target, self.ui = target, ui
        self.root = Path(tempfile.mkdtemp(prefix=".audio-tool-", dir=target))  # same drive, so moves are instant
        self.new, self.old = self.root / "new", self.root / "old"
        self.keep = False  # while the only copy of an old file may be in here
        self.new.mkdir()
        self.old.mkdir()

    def publish(self, replaced: list[Path]) -> list[Path]:
        made = sorted(self.new.iterdir())
        self.keep = True
        try:
            for p in replaced:
                _move(p, self.old / p.name)
            for p in made:
                _move(p, self.target / p.name)
        except BaseException as e:
            self._undo(made)
            if not self.keep:
                raise
            kept = f"the old files are in {self.old}"
            if isinstance(e, Exception):
                raise RuntimeError(f"{e}; {kept}") from e
            self.ui.warn(kept)  # Ctrl+C must still stop the batch
            raise
        self.keep = False
        return [self.target / p.name for p in made]

    def _undo(self, made: list[Path]) -> None:
        for p in made:
            if not p.exists():  # it was published
                with suppress(OSError):
                    (self.target / p.name).unlink()
        for p in self.old.iterdir():
            with suppress(OSError):
                os.replace(p, self.target / p.name)
        self.keep = any(self.old.iterdir())

    def close(self) -> None:
        if not self.keep:
            shutil.rmtree(self.root, ignore_errors=True)


def run_group_batch(
    inputs: list[Path],
    *,
    out: Path | None,
    overwrite: bool,
    names: Callable[[Path], Collection[str]],
    work: Callable[[Path, Path], str],
    ui: UiLike,
) -> list[SavedResult]:
    """Make a group of files for every input, beside it or in `out`, when only the work shows which ones.

    `names(media)` is every name the tool could write for it. If one exists, the input is skipped, or
    with `overwrite` all of them are replaced by the new group, so old and new results never mix.
    `work(media, folder)` writes into the empty `folder` and returns a message for the summary, or "".
    Its files appear together once it returns. An exception fails that input only and changes nothing.
    """
    given = {_key(m) for m in inputs}
    claimed: dict[tuple[str, str], Path] = {}  # output folder and stem -> the input that has them

    def claim(media: Path) -> tuple[str, str]:
        return _key(out or media.parent), media.stem.casefold()

    def make(media: Path) -> SavedResult:
        if claim(media) in claimed:
            return SavedResult(media, "failed", [], f"already made from {claimed[claim(media)].name}")
        target = out or media.parent
        target.mkdir(parents=True, exist_ok=True)
        possible = {n.casefold() for n in names(media)}
        existing = _present(target, possible)
        if existing and not overwrite:
            more = f" and {len(existing) - 1} more exist" if len(existing) > 1 else " exists"
            return SavedResult(media, "skipped", [], f"{existing[0].name}{more}; use --overwrite")
        for p in existing:
            if _key(p) in given:
                return SavedResult(media, "failed", [], f"{p.name} is also an input and would be replaced")

        files = _Publisher(target, ui)
        try:
            message = work(media, files.new)
            for p in files.new.iterdir():
                if p.name.casefold() not in possible:
                    raise RuntimeError(f"{p.name} is not a name this tool writes")
            existing = _present(target, possible)  # the work can take long
            if existing and not overwrite:
                raise RuntimeError(f"{existing[0].name} appeared meanwhile; use --overwrite")
            return SavedResult(media, "ok", files.publish(existing), message)
        finally:
            files.close()

    results = []
    for index, media in enumerate(inputs, start=1):
        ui.file_start(media, index, len(inputs))
        try:
            result = make(media)
        except Exception as e:
            result = SavedResult(media, "failed", [], str(e) or type(e).__name__)
        if result.status != "failed":  # a failed input leaves its names to a later one
            claimed[claim(media)] = media
        results.append(result)
        ui.file_finish(result)
    return results
