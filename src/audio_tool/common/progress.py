"""Terminal progress display and the final summary table (rich).

`Ui` is what the pipeline reports to (the `UiLike` protocol in pipeline.py). Bars
and warnings go to stderr; the summary table goes to stdout. Quiet mode hides the
bars and the file headers but keeps warnings and the summary.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from audio_tool.common.models import Lang, TrackKind

Status = Literal["ok", "skipped", "failed"]


@dataclass
class FileResult:
    media: Path
    status: Status
    lang: Lang | None
    sources: dict[TrackKind, str]
    captions: int
    flags: int
    message: str


@dataclass
class SavedResult:
    """One input of a tool that writes audio files."""

    media: Path
    status: Status
    written: list[Path]
    message: str = ""


class UiLike(Protocol):
    """What the pipeline tells the user interface (`Ui` is the rich one).

    For each file, in order: `file_start(media, index, total)` (1-based index), then
    `stage(media, name)` as each stage begins (names: prepare, audio, separate,
    native, roman, english, check, write, save, speakers, speech), `progress(media, done, total)` for long
    stages (transcription seconds, translation batches), and finally
    `file_finish(result)`. In phased mode all `file_start` calls come first and all
    `file_finish` calls last. `warn(message)` reports anything the user should know
    that is not a failure.
    """

    def file_start(self, media: Path, index: int, total: int) -> None: ...
    def stage(self, media: Path, name: str) -> None: ...
    def progress(self, media: Path, done: float, total: float) -> None: ...
    def file_finish(self, result: FileResult | SavedResult) -> None: ...
    def warn(self, message: str) -> None: ...


_LABELS = {
    "prepare": "read inputs",
    "read": "read text",
    "audio": "extract audio",
    "separate": "separate vocals",
    "native": "transcribe / align",
    "roman": "romanize",
    "english": "translate",
    "check": "check translation",
    "write": "write files",
    "save": "save files",
    "speakers": "find speakers",
    "speech": "transcribe speakers",
}


def format_elapsed(seconds: float) -> str:
    total = int(round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _status(result: FileResult | SavedResult) -> Text:
    return Text(result.status if not result.message else f"{result.status}: {result.message}")


class Ui:
    def __init__(self, quiet: bool):
        self.quiet = quiet
        self._err = Console(stderr=True, highlight=False)
        self._out = Console(highlight=False)
        self._progress: Progress | None = None
        self._totals: dict[Path, int] = {}
        self._current: dict[Path, TaskID] = {}

    # ------------------------------------------------------------ the pipeline's view

    def _bars(self) -> Progress:
        if self._progress is None:
            self._progress = Progress(
                TextColumn("{task.description}"),
                BarColumn(bar_width=30),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=self._err,
            )
            self._progress.start()
        return self._progress

    def _end_stage(self, media: Path) -> None:
        """Finish a stage: print a one-line record above the bars and drop its task."""
        task_id = self._current.pop(media, None)
        if task_id is None or self._progress is None:
            return
        task = self._progress.tasks[self._progress.task_ids.index(task_id)]
        line = f"  done: {task.fields['label']} ({format_elapsed(task.elapsed or 0.0)})"
        self._progress.remove_task(task_id)
        self._progress.console.print(line, markup=False, soft_wrap=True)

    def file_start(self, media: Path, index: int, total: int) -> None:
        self._totals[media] = total
        if self.quiet or total <= 1:
            return
        self._bars().console.print(f"file {index}/{total}: {media.name}", markup=False, style="bold")

    def stage(self, media: Path, name: str) -> None:
        if self.quiet:
            return
        for other in list(self._current):  # stages run one at a time, also in phased mode
            self._end_stage(other)
        label = _LABELS.get(name, name)
        if self._totals.get(media, 1) > 1:
            label = f"{media.name}: {label}"
        bars = self._bars()
        self._current[media] = bars.add_task(label.replace("[", "\\["), total=None, label=label)

    def progress(self, media: Path, done: float, total: float) -> None:
        task_id = self._current.get(media)
        if self.quiet or task_id is None or self._progress is None:
            return
        self._progress.update(task_id, total=total, completed=done)

    def file_finish(self, result: FileResult | SavedResult) -> None:
        if self.quiet:
            return
        self._end_stage(result.media)

    def warn(self, message: str) -> None:
        self._print_err(f"warning: {message}")

    def error(self, message: str) -> None:
        self._print_err(message)

    def _print_err(self, text: str) -> None:
        target = self._progress.console if self._progress is not None else self._err
        target.print(text, markup=False, soft_wrap=True)

    # ------------------------------------------------------------ lifecycle and summary

    def close(self) -> None:
        if self._progress is not None:
            for media in list(self._current):
                self._end_stage(media)
            self._progress.stop()
            self._progress = None

    def summary(self, results: list[FileResult], elapsed_s: float) -> None:
        self.close()
        table = Table(show_lines=False)
        table.add_column("File", overflow="fold")
        table.add_column("Lang", no_wrap=True)
        table.add_column("Sources", overflow="fold")
        table.add_column("Captions", justify="right", no_wrap=True)
        table.add_column("Flags", justify="right", no_wrap=True)
        table.add_column("Status", overflow="fold")
        for r in results:
            sources = ", ".join(f"{kind.value}: {src}" for kind, src in r.sources.items()) or "-"
            table.add_row(
                Text(r.media.name), r.lang or "-", Text(sources), str(r.captions), str(r.flags), _status(r)
            )
        self._print_summary(table, results, elapsed_s)

    def saved_summary(self, results: list[SavedResult], elapsed_s: float, note: str = "") -> None:
        self.close()
        table = Table(show_lines=False)
        for column in ("File", "Written", "Status"):
            table.add_column(column, overflow="fold")
        for r in results:
            table.add_row(Text(r.media.name), Text("\n".join(p.name for p in r.written) or "-"), _status(r))
        self._print_summary(table, results, elapsed_s, note)

    def _print_summary(
        self, table: Table, results: Sequence[FileResult | SavedResult], elapsed_s: float, note: str = ""
    ) -> None:
        self._out.print(table)
        failed = sum(r.status == "failed" for r in results)
        skipped = sum(r.status == "skipped" for r in results)
        self._out.print(
            f"{len(results)} file(s): {len(results) - failed - skipped} ok, {skipped} skipped, "
            f"{failed} failed. Total time {format_elapsed(elapsed_s)}." + (f" {note}" if note else ""),
            markup=False,
        )
