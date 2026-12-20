"""Who speaks when, found with NVIDIA's Nemotron 3 Diarization model.

This is the only file that knows the model: audio in, a list of `Turn` out. torch and
transformers are imported only when a SpeakerFinder is made. The model is loaded from the pinned
files in the local model store, as safetensors and without any code from its repository.
"""

from __future__ import annotations

import gc
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audio_tool.common import gpu, model_store

NEMOTRON = "nemotron-3-diarization"
MAX_SPEAKERS = 8  # the most voices the model can tell apart
_RATE = 16000


@dataclass(frozen=True)
class Turn:
    """One voice speaking without a break, in seconds. `speaker` is the model's own number for the voice."""

    start: float
    end: float
    speaker: int


def _import_transformers() -> Any:
    os.environ["HF_HUB_OFFLINE"] = "1"
    gpu.ensure_cuda_dlls()
    import transformers

    transformers.utils.logging.disable_progress_bar()  # it would draw over our own bars
    return transformers


class SpeakerFinder:
    def __init__(self, device: gpu.Device = "cuda"):
        folder = model_store.ensure_present(NEMOTRON)
        transformers = _import_transformers()
        self._device = device
        self._processor = transformers.AutoProcessor.from_pretrained(folder, local_files_only=True)
        model = transformers.AutoModelForAudioFrameClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        )
        self._model: Any = model.eval().to(device)

    def find(self, wav16: Path) -> list[Turn]:
        """Every turn in a 16 kHz mono WAV, sorted by start. Turns of different voices can overlap."""
        import soundfile as sf
        import torch

        if self._model is None:
            raise RuntimeError("SpeakerFinder is closed")
        audio, rate = sf.read(str(wav16), dtype="float32")
        if rate != _RATE or audio.ndim != 1:
            raise ValueError(f"{wav16.name}: expected 16 kHz mono audio")
        inputs = self._processor(audio, sampling_rate=_RATE).to(self._device)
        with torch.inference_mode():
            logits = self._model(**inputs).logits
        rows = self._processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
        turns = [Turn(float(r["Start"]), float(r["End"]), int(r["Speaker"])) for r in rows]
        return sorted(turns, key=lambda t: (t.start, t.end, t.speaker))

    def close(self) -> None:
        """Release the model and its memory. Safe to call more than once."""
        self._model = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
