"""What a tool checks before it starts: ffmpeg and the model files."""

from __future__ import annotations

import shutil
from collections.abc import Callable

from audio_tool.common import model_store
from audio_tool.common.cli_support import UsageError
from audio_tool.common.gpu import Device
from audio_tool.common.transcriber import default_whisper

_SETUP = "'audio-tool setup'"
SETUP_HINT = f"run {_SETUP}"
WHISPER_PREFIX = "whisper-"


def named_whisper(value: str) -> str:
    """The model that a `--whisper-model` value names; UsageError if there is none."""
    name = WHISPER_PREFIX + value
    if name not in model_store.MANIFESTS:
        known = ", ".join(n.removeprefix(WHISPER_PREFIX) for n in model_store.MANIFESTS if n.startswith(WHISPER_PREFIX))
        raise UsageError(f"unknown --whisper-model '{value}' (available: {known})")
    return name


def setup_hint(model: str, device: Device) -> str:
    """How to get `model` on this PC. Plain setup fetches only the Whisper model the device uses by default."""
    if model.startswith(WHISPER_PREFIX) and model != default_whisper(device):
        return f"run 'audio-tool setup --whisper-model {model.removeprefix(WHISPER_PREFIX)}'"
    return SETUP_HINT


def model_present(name: str) -> bool:
    """Cheap preflight: every file of the model exists. The SHA-256 check happens once,
    in the engine constructor (model_store.ensure_present), not here."""
    folder = model_store.model_path(name)
    return all((folder / rel).is_file() for rel in model_store.MANIFESTS[name].files)


def ffmpeg_problem() -> str | None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        return f"{' and '.join(missing)} not found on PATH. Install ffmpeg (e.g. 'winget install Gyan.FFmpeg') and reopen the terminal."
    return None


def hinted[T](factory: Callable[[], T], failures: list[Exception], hint: str = SETUP_HINT) -> Callable[[], T]:
    """Wrap an engine constructor (which hashes the model once).

    A missing or corrupt model is remembered: later files re-raise the same error
    without hashing 3 GB again, and `failures` lets run() exit 2. The message
    always tells the user which setup command to run: the one in `hint`.
    """
    command = hint.removeprefix("run ")
    remembered: list[Exception] = []

    def build() -> T:
        if remembered:
            raise remembered[0]
        try:
            return factory()
        except (model_store.ModelMissing, model_store.ModelCorrupt) as e:
            message = str(e).replace(_SETUP, command)
            if command not in message:
                message = f"{message}. Repair the model files: {hint}"
            error = type(e)(message)
            remembered.append(error)
            failures.append(error)
            raise error from e

    return build
