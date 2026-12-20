"""Vocal separation (Demucs).

torch, demucs, numpy and soundfile are imported lazily, inside the functions that
need them, so importing this module stays cheap and torch-free.

The checkpoint is loaded only from the pinned file in the local model store, with
torch.load(weights_only=True). demucs.pretrained (which downloads) is never used.
"""

import gc
import math
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from audio_tool.common import gpu, model_store
from audio_tool.common.config import DEMUCS_SEED

HTDEMUCS = "htdemucs"
HTDEMUCS_FT_VOCALS = "htdemucs_ft-vocals"  # better vocals; its other stems are not for use
_VOCALS = "vocals"

# Separation streams the input in blocks so a 1 h+ file never sits in memory whole
# (1 h of 44.1 kHz stereo float32 is ~1.27 GB, and Demucs returns four stems of it).
# Each block is separated with `_CONTEXT_S` of extra audio on both sides, which is
# then discarded, so block seams fall well inside Demucs's own overlapping chunks.
_BLOCK_S = 300
_CONTEXT_S = 10
_READ_S = 60  # how much of the mix is read at a time


class Separator(Protocol):
    def separate(
        self, wav44: Path, out_dir: Path, on_progress: Callable[[float], None] | None = None
    ) -> Path: ...
    def close(self) -> None: ...


def blocks(length: int, block: int, context: int) -> list[tuple[int, int, int, int]]:
    """(read_start, read_end, keep_start, keep_end) sample ranges covering [0, length).

    Keep ranges are `block` long (the last may be shorter); each read range adds up
    to `context` samples on either side, clamped to the input.
    """
    out = []
    for keep_start in range(0, length, block):
        keep_end = min(length, keep_start + block)
        out.append((max(0, keep_start - context), min(length, keep_end + context), keep_start, keep_end))
    return out


def _import_torch():
    gpu.ensure_cuda_dlls()
    import torch

    return torch


def _safe_globals() -> list[Any]:
    """Globals the pinned Demucs checkpoints need, and nothing else.

    HTDemucs is the model class. Fraction is its `segment` argument; the numpy
    scalar and dtype entries only rebuild the float64 numbers in its saved metrics.
    """
    from fractions import Fraction

    import numpy as np
    from demucs.htdemucs import HTDemucs

    return [
        HTDemucs,
        Fraction,
        np.dtype,
        np.dtypes.Float64DType,
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
    ]


def load_demucs_safely(path: Path):
    """Rebuild a Demucs model from a checkpoint loaded with weights_only=True."""
    torch = _import_torch()
    from demucs.htdemucs import HTDemucs

    with torch.serialization.safe_globals(_safe_globals()):
        package = torch.load(path, map_location="cpu", weights_only=True)
    klass = package["klass"]
    if klass is not HTDemucs:
        raise ValueError(f"{Path(path).name}: not a Demucs model checkpoint ({klass!r})")
    model = klass(*package["args"], **package["kwargs"])
    model.load_state_dict(package["state"])
    return model.eval()


def _mix_stats(src: Any, block: int) -> tuple[float, float]:
    """Mean and standard deviation of the mono mix, streamed (as Demucs normalizes)."""
    import numpy as np

    n, total, total_sq = 0, 0.0, 0.0
    src.seek(0)
    while True:
        pcm = src.read(block, dtype="float32", always_2d=True)
        if not len(pcm):
            break
        mono = pcm.mean(axis=1, dtype=np.float64)
        n += len(mono)
        total += float(mono.sum())
        total_sq += float(np.square(mono).sum())
    if n == 0:
        return 0.0, 1.0
    mean = total / n
    var = max(0.0, total_sq / n - mean * mean) * n / max(1, n - 1)
    return mean, math.sqrt(var) + 1e-8


class VocalSeparator:
    """A Demucs model from the local model store; keeps only the vocals stem."""

    def __init__(self, model: str = HTDEMUCS, device: gpu.Device = "cuda"):
        folder = model_store.ensure_present(model)
        (checkpoint,) = model_store.MANIFESTS[model].files
        self._torch = _import_torch()
        self._device = device
        self._block_s = _BLOCK_S
        self._model = load_demucs_safely(folder / checkpoint).to(device)

    def _loaded(self):
        if self._model is None:
            raise RuntimeError("VocalSeparator is closed")
        return self._model

    def separate(
        self, wav44: Path, out_dir: Path, on_progress: Callable[[float], None] | None = None
    ) -> Path:
        """Write `out_dir/vocals.wav` (44.1 kHz stereo float) for a 44.1 kHz WAV.

        `on_progress` gets the seconds done so far; the last call is the file's length.
        """
        import soundfile as sf

        model = self._loaded()
        rate = model.samplerate
        stem = model.sources.index(_VOCALS)
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / "vocals.wav"
        with sf.SoundFile(str(wav44)) as src:
            if src.samplerate != rate:
                raise ValueError(f"{wav44.name}: expected {rate} Hz audio, got {src.samplerate} Hz")
            if src.channels not in (1, 2):
                raise ValueError(f"{wav44.name}: expected mono or stereo, got {src.channels} channels")
            mean, std = _mix_stats(src, _READ_S * rate)
            # Demucs draws its random time shift from Python's global RNG. Seeding it makes a
            # re-run give the same vocals (and so the same captions); the caller's RNG state is
            # put back afterwards.
            rng_state = random.getstate()
            random.seed(DEMUCS_SEED)
            try:
                self._write_vocals(src, dst, model, stem, mean, std, on_progress)
            finally:
                random.setstate(rng_state)
        return dst

    def _write_vocals(
        self,
        src: Any,
        dst: Path,
        model: Any,
        stem: int,
        mean: float,
        std: float,
        on_progress: Callable[[float], None] | None,
    ) -> None:
        import numpy as np
        import soundfile as sf
        from demucs.apply import apply_model

        torch = self._torch
        rate = model.samplerate
        done = 0.0

        def report(seconds: float) -> None:
            nonlocal done
            if on_progress is not None and seconds > done:
                done = seconds
                on_progress(seconds)

        with sf.SoundFile(str(dst), "w", samplerate=rate, channels=2, subtype="FLOAT") as out:
            for read_start, read_end, keep_start, keep_end in blocks(
                src.frames, self._block_s * rate, _CONTEXT_S * rate
            ):
                src.seek(read_start)
                pcm = src.read(read_end - read_start, dtype="float32", always_2d=True)
                if pcm.shape[1] == 1:
                    pcm = np.repeat(pcm, 2, axis=1)

                def segment_done(info: dict, start=keep_start, end=keep_end, length=len(pcm)) -> None:
                    # Offsets count from the start of the segment, so this runs a few seconds
                    # behind. Demucs's random shift can put the last one past the end.
                    if info["state"] == "end":
                        report((start + (end - start) * min(1.0, info["segment_offset"] / length)) / rate)

                mix = (torch.from_numpy(np.ascontiguousarray(pcm.T)) - mean) / std
                with torch.inference_mode():
                    # mix stays on the CPU; apply_model moves one ~8 s chunk at a time
                    # to the device, so VRAM use does not grow with the input length.
                    sources = apply_model(
                        model, mix[None], device=self._device, split=True, progress=False, callback=segment_done
                    )
                vocals = sources[0, stem] * std + mean
                del sources
                keep = vocals[:, keep_start - read_start : keep_end - read_start]
                out.write(np.ascontiguousarray(keep.T.numpy()))
                report(keep_end / rate)

    def close(self) -> None:
        """Release the model and its VRAM. Safe to call more than once."""
        self._model = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            # torch keeps a cuBLAS workspace (~9 MB here) per stream after the first
            # matmul; drop it too so the caching allocator can return everything.
            clear_cublas = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if clear_cublas is not None:
                clear_cublas()
            torch.cuda.empty_cache()

    def __enter__(self) -> "VocalSeparator":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
