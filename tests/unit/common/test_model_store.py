import hashlib
import os
import sys
from types import SimpleNamespace as NS

import httpx
import pytest

from audio_tool.common import gpu, model_store
from audio_tool.common.gpu import pick_device  # the real one: conftest replaces gpu.pick_device
from audio_tool.common.model_store import Manifest, ModelMissing


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIO_TOOL_HOME", str(tmp_path))
    return tmp_path


def fake(monkeypatch, name="fake", kind="hf", source="x/y", files=None):
    m = Manifest(name, kind, source, "rev", files or {"a.bin": sha(b"good")})
    monkeypatch.setitem(model_store.MANIFESTS, name, m)
    return m


def test_real_manifests_are_pinned():
    w = model_store.MANIFESTS["whisper-large-v3"]
    assert w.kind == "hf" and w.source == "Systran/faster-whisper-large-v3"
    assert len(w.revision) == 40 and "model.bin" in w.files
    d = model_store.MANIFESTS["htdemucs"]
    assert d.kind == "url" and d.source.startswith("https://")
    for m in (w, d):
        assert m.files and all(len(h) == 64 for h in m.files.values())


def test_verify_detects_mismatch(home, monkeypatch):
    fake(monkeypatch)
    folder = model_store.model_path("fake")
    folder.mkdir(parents=True)
    (folder / "a.bin").write_bytes(b"bad")
    assert model_store.verify("fake") == ["a.bin"]
    (folder / "a.bin").write_bytes(b"good")
    assert model_store.verify("fake") == []


def test_verify_reports_missing_file(home, monkeypatch):
    fake(monkeypatch)
    assert model_store.verify("fake") == ["a.bin"]


def test_ensure_present_missing_says_run_setup(home, monkeypatch):
    fake(monkeypatch)
    with pytest.raises(ModelMissing, match="audio-tool setup"):
        model_store.ensure_present("fake")


def test_ensure_present_returns_path(home, monkeypatch):
    fake(monkeypatch)
    folder = model_store.model_path("fake")
    folder.mkdir(parents=True)
    (folder / "a.bin").write_bytes(b"good")
    assert model_store.ensure_present("fake") == folder


def test_unknown_model_raises(home):
    with pytest.raises(KeyError):
        model_store.model_path("nope")


def url_manifest(monkeypatch, payload: bytes, good: bytes):
    return fake(
        monkeypatch,
        name="u",
        kind="url",
        source="https://example.test/w.th",
        files={"w.th": sha(good)},
    ), payload


def patch_stream(monkeypatch, payload: bytes):
    def handler(request):
        return httpx.Response(200, content=payload, headers={"content-length": str(len(payload))})

    real = httpx.Client
    monkeypatch.setattr(
        model_store.httpx,
        "Client",
        lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
    )


def test_download_url_success_reports_progress(home, monkeypatch):
    _, payload = url_manifest(monkeypatch, b"weights", b"weights")
    patch_stream(monkeypatch, payload)
    seen = []
    path = model_store.download("u", lambda done, total: seen.append((done, total)))
    assert (path / "w.th").read_bytes() == b"weights"
    assert seen[-1] == (7, 7)
    assert sorted(p.name for p in path.iterdir()) == ["w.th"]  # no temp left over


def test_download_url_mismatch_deletes_and_raises(home, monkeypatch):
    _, payload = url_manifest(monkeypatch, b"evil", b"weights")
    patch_stream(monkeypatch, payload)
    with pytest.raises(model_store.ModelCorrupt, match="w.th"):
        model_store.download("u", None)
    folder = model_store.model_path("u")
    assert not folder.exists() or list(folder.iterdir()) == []


def test_download_refuses_non_https(home, monkeypatch):
    fake(monkeypatch, name="u", kind="url", source="http://example.test/w.th", files={"w.th": sha(b"x")})
    with pytest.raises(ValueError, match="https"):
        model_store.download("u", None)


def test_download_hf_uses_pinned_revision_and_verifies(home, monkeypatch):
    fake(monkeypatch)
    calls = {}

    def snap(repo_id, revision, local_dir, allow_patterns):
        calls.update(repo_id=repo_id, revision=revision)
        os.makedirs(local_dir, exist_ok=True)
        (model_store.Path(local_dir) / "a.bin").write_bytes(b"bad")

    monkeypatch.setattr(model_store, "_snapshot_download", snap)
    with pytest.raises(model_store.ModelCorrupt):
        model_store.download("fake", None)
    assert calls == {"repo_id": "x/y", "revision": "rev"}
    assert not (model_store.model_path("fake") / "a.bin").exists()


def test_ensure_cuda_dlls_without_nvidia_is_noop(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "_site_dirs", lambda: [str(tmp_path)])
    added = []
    monkeypatch.setattr(os, "add_dll_directory", lambda p: added.append(p), raising=False)
    gpu.ensure_cuda_dlls()
    assert added == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL directories")
def test_ensure_cuda_dlls_adds_bin_dirs_once(monkeypatch, tmp_path):
    (tmp_path / "nvidia" / "cublas" / "bin").mkdir(parents=True)
    (tmp_path / "nvidia" / "cudnn" / "bin").mkdir(parents=True)
    (tmp_path / "nvidia" / "other").mkdir(parents=True)
    monkeypatch.setattr(gpu, "_site_dirs", lambda: [str(tmp_path)])
    monkeypatch.setattr(gpu, "_added", set())
    monkeypatch.setenv("PATH", "orig")
    added = []
    monkeypatch.setattr(os, "add_dll_directory", lambda p: added.append(p))
    gpu.ensure_cuda_dlls()
    gpu.ensure_cuda_dlls()
    assert len(added) == 2 and len(set(added)) == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL directories")
def test_ensure_cuda_dlls_adds_torch_lib(monkeypatch, tmp_path):
    (tmp_path / "torch" / "lib").mkdir(parents=True)
    (tmp_path / "nvidia" / "cublas" / "bin").mkdir(parents=True)
    monkeypatch.setattr(gpu, "_site_dirs", lambda: [str(tmp_path)])
    monkeypatch.setattr(gpu, "_added", set())
    monkeypatch.setenv("PATH", "orig")
    added = []
    monkeypatch.setattr(os, "add_dll_directory", lambda p: added.append(p))
    gpu.ensure_cuda_dlls()
    gpu.ensure_cuda_dlls()
    expected = [str(tmp_path / "torch" / "lib"), str(tmp_path / "nvidia" / "cublas" / "bin")]
    assert sorted(added) == sorted(expected)
    # CTranslate2 loads cuBLAS with a plain LoadLibrary, which only searches PATH.
    parts = os.environ["PATH"].split(os.pathsep)
    assert sorted(parts[:2]) == sorted(expected) and parts[2:] == ["orig"]


def test_the_vocals_model_is_pinned():
    m = model_store.MANIFESTS["htdemucs_ft-vocals"]
    assert (m.name, m.kind) == ("htdemucs_ft-vocals", "url")
    assert m.source == "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/04573f0d-f3cf25b2.th"
    assert m.files == {"04573f0d-f3cf25b2.th": "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49"}


def test_turbo_is_pinned():
    m = model_store.MANIFESTS["whisper-large-v3-turbo"]
    assert (m.name, m.kind, m.source) == ("whisper-large-v3-turbo", "hf", "dropbox-dash/faster-whisper-large-v3-turbo")
    assert m.revision == "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
    assert m.files == {
        "config.json": "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e",
        "model.bin": "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
        "preprocessor_config.json": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
        "tokenizer.json": "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
        "vocabulary.json": "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
    }


def test_pick_device_follows_torch(monkeypatch):
    monkeypatch.setattr(gpu, "ensure_cuda_dlls", lambda: None)
    seen = []
    for available in (True, False):
        monkeypatch.setitem(sys.modules, "torch", NS(cuda=NS(is_available=lambda found=available: found)))
        pick_device.cache_clear()
        seen.append(pick_device())
    pick_device.cache_clear()
    assert seen == ["cuda", "cpu"]
