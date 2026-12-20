"""Pinned model manifest, download, verification and paths.

Only `audio-tool setup` may call download(); runs use ensure_present().
"""

import hashlib
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from audio_tool.common import config


class ModelMissing(Exception):
    """The model is not in the store."""


class ModelCorrupt(Exception):
    """A downloaded model file does not match its pinned SHA-256."""


@dataclass(frozen=True)
class Manifest:
    name: str
    kind: str  # "hf" | "url"
    source: str  # HF repo id, or an https URL
    revision: str  # HF commit SHA (url kind: informational)
    files: dict[str, str]  # relative path -> sha256


MANIFESTS: dict[str, Manifest] = {
    "whisper-large-v3": Manifest(
        name="whisper-large-v3",
        kind="hf",
        source="Systran/faster-whisper-large-v3",
        revision="edaa852ec7e145841d8ffdb056a99866b5f0a478",
        files={
            "config.json": "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9",
            "model.bin": "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1",
            "preprocessor_config.json": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
            "tokenizer.json": "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca",
            "vocabulary.json": "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
        },
    ),
    "whisper-large-v3-turbo": Manifest(
        name="whisper-large-v3-turbo",
        kind="hf",
        source="dropbox-dash/faster-whisper-large-v3-turbo",
        revision="0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        files={
            "config.json": "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e",
            "model.bin": "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
            "preprocessor_config.json": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
            "tokenizer.json": "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
            "vocabulary.json": "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
        },
    ),
    "htdemucs": Manifest(
        name="htdemucs",
        kind="url",
        source="https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",
        revision="955717e8-8726e21a",
        files={
            "955717e8-8726e21a.th": "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4",
        },
    ),
    # The fourth model of htdemucs_ft. That set's weights take the vocals from this one alone,
    # so running it by itself gives the set's vocals.
    "htdemucs_ft-vocals": Manifest(
        name="htdemucs_ft-vocals",
        kind="url",
        source="https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/04573f0d-f3cf25b2.th",
        revision="04573f0d-f3cf25b2",
        files={
            "04573f0d-f3cf25b2.th": "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49",
        },
    ),
    "nemotron-3-diarization": Manifest(
        name="nemotron-3-diarization",
        kind="hf",
        source="nvidia/Nemotron-3-Diarization",
        revision="52a432672732425e4c19765b9fec9b5810e6f4ba",
        files={
            "config.json": "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873",
            "processor_config.json": "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
            "model.safetensors": "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
        },
    ),
}

_CHUNK = 1024 * 1024


def _manifest(name: str) -> Manifest:
    return MANIFESTS[name]


def model_path(name: str) -> Path:
    _manifest(name)
    return config.models_dir() / name


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def verify(name: str) -> list[str]:
    """Return the files that are missing or whose SHA-256 differs from the pin."""
    folder = model_path(name)
    bad = []
    for rel, digest in _manifest(name).files.items():
        p = folder / rel
        if not p.is_file() or _sha256(p) != digest:
            bad.append(rel)
    return bad


def ensure_present(name: str) -> Path:
    if verify(name):
        raise ModelMissing(f"Run 'audio-tool setup' — {name} not found")
    return model_path(name)


def _snapshot_download(**kwargs) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(**kwargs)


def _download_url(m: Manifest, folder: Path, progress: Callable[[int, int], None] | None) -> None:
    if not m.source.startswith("https://"):
        raise ValueError(f"{m.name}: refusing non-https source")
    (rel,) = m.files
    target = folder / rel
    fd, tmp_name = tempfile.mkstemp(dir=folder, prefix=".part-")
    tmp = Path(tmp_name)
    try:
        h = hashlib.sha256()
        done = 0
        with os.fdopen(fd, "wb") as out, httpx.Client(follow_redirects=True, timeout=60) as client:
            with client.stream("GET", m.source) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                for chunk in resp.iter_bytes(_CHUNK):
                    out.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)
        if h.hexdigest() != m.files[rel]:
            raise ModelCorrupt(f"{m.name}: {rel} failed SHA-256 check")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def download(name: str, progress: Callable[[int, int], None] | None = None) -> Path:
    """Fetch the pinned model into the store and verify it.

    `progress(bytes_done, bytes_total)` is called as bytes arrive for "url" models
    (total is 0 if the server sent no length). "hf" downloads show huggingface_hub's
    own progress bars and do not call it. Files that fail their SHA-256 are deleted
    and ModelCorrupt is raised.
    """
    m = _manifest(name)
    folder = model_path(name)
    if m.kind == "hf":
        _snapshot_download(
            repo_id=m.source,
            revision=m.revision,
            local_dir=str(folder),
            allow_patterns=list(m.files),
        )
    elif m.kind == "url":
        folder.mkdir(parents=True, exist_ok=True)
        _download_url(m, folder, progress)
    else:
        raise ValueError(f"{name}: unknown kind {m.kind!r}")
    bad = verify(name)
    for rel in bad:
        (folder / rel).unlink(missing_ok=True)
    if bad:
        raise ModelCorrupt(f"{name}: failed SHA-256 check: {', '.join(bad)}")
    return folder
