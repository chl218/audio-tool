"""Whether to use an NVIDIA card, and the CUDA DLL search path on Windows (nvidia-* wheels, torch/lib)."""

import os
import site
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

type Device = Literal["cuda", "cpu"]

_added: set[str] = set()


def _site_dirs() -> list[str]:
    dirs = list(site.getsitepackages())
    user = site.getusersitepackages()
    if user:
        dirs.append(user)
    return dirs


def ensure_cuda_dlls() -> None:
    """Register every site-packages/nvidia/*/bin folder, and site-packages/torch/lib.

    The CUDA build of torch for Windows ships cuBLAS 12 and cuDNN 9 in torch/lib,
    which CTranslate2 needs. CTranslate2 loads cuBLAS lazily with a plain
    LoadLibrary, which ignores os.add_dll_directory, so each folder is also put
    at the front of this process's PATH. Idempotent; no-op if none exist.
    """
    if sys.platform != "win32":
        return
    for base in _site_dirs():
        dirs = [*sorted(Path(base, "nvidia").glob("*/bin")), Path(base, "torch", "lib")]
        for bin_dir in dirs:
            key = str(bin_dir)
            if bin_dir.is_dir() and key not in _added:
                os.add_dll_directory(key)
                os.environ["PATH"] = key + os.pathsep + os.environ.get("PATH", "")
                _added.add(key)


@lru_cache(maxsize=1)
def pick_device() -> Device:
    """The NVIDIA card if PyTorch can use one, else the processor. Loads torch, which takes seconds.

    Call it as `gpu.pick_device()`, so tests can replace it in one place.
    """
    ensure_cuda_dlls()
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
