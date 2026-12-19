"""End-to-end runs on the laptop: real Whisper, Demucs and Ollama over the sample songs.

Needs samples/ (gitignored, copyrighted: nothing from it is copied into this file),
CUDA and a live Ollama with qwen3.5:9b. Anything missing skips.
Run with: uv run pytest -m "e2e" -v -s
"""

from __future__ import annotations

import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from audio_tool import cli
from audio_tool.common.config import LEAD_S, LINGER_S
from audio_tool.common.progress import Ui
from audio_tool.transcribe.config import MAX_CAPTION_SPEECH_S

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.ollama]

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
FIRST_LOVE = "Utada.Hikaru.-.First.Love"
BLUE = "BIGBANG.-.Blue"
LI_XIANG_LAN = "Jacky.Cheung.-.Li.Xiang.Lan"
BIE_WEN_WO = "Linda.Wong.-.Bie.Wen.Wo.Shi.Shui"
_TIMING = re.compile(r"^\d\d:\d\d:\d\d,\d{3} --> \d\d:\d\d:\d\d,\d{3}$")


# ------------------------------------------------------------------ environment


def _need_samples() -> None:
    for stem in (FIRST_LOVE, BLUE):
        if not (SAMPLES / f"{stem}.mp3").is_file():
            pytest.skip(f"sample missing: {stem}.mp3")


def _need_cuda() -> None:
    try:
        from audio_tool.common import gpu

        gpu.ensure_cuda_dlls()
        import torch
    except ImportError:
        pytest.skip("torch not installed")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")


def _need_ollama() -> None:
    import httpx

    try:
        names = [m["name"] for m in httpx.get("http://127.0.0.1:11434/api/tags", timeout=3).json()["models"]]
    except (httpx.HTTPError, KeyError, ValueError):
        pytest.skip("Ollama is not running at 127.0.0.1:11434")
    if "qwen3.5:9b" not in names:
        pytest.skip("Ollama does not have qwen3.5:9b")


@pytest.fixture(autouse=True)
def _environment():
    _need_samples()
    _need_cuda()
    _need_ollama()


@pytest.fixture(autouse=True)
def _vram_and_time(request):
    """Print elapsed time and peak VRAM (nvidia-smi sampled every 0.5 s) for each test."""
    peak = [0]
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.split()  # fmt: skip
                peak[0] = max(peak[0], int(out[0]))
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                pass
            stop.wait(0.5)

    thread = threading.Thread(target=sample, daemon=True)
    started = time.monotonic()
    thread.start()
    yield
    stop.set()
    thread.join(timeout=10)
    print(f"\n[e2e] {request.node.name}: {time.monotonic() - started:.0f}s, peak VRAM used {peak[0]} MiB (whole GPU)")


# ------------------------------------------------------------------ helpers


def _copy(tmp_path: Path, stem: str, *exts: str) -> Path:
    """Copy `stem` + each ext from samples/ into tmp_path; return the mp3 there."""
    for ext in exts:
        shutil.copy2(SAMPLES / f"{stem}{ext}", tmp_path / f"{stem}{ext}")
    return tmp_path / f"{stem}.mp3"


def _parse_srt(path: Path) -> list[tuple[str, str]]:
    """(timing line, text) per caption; asserts the file is well-formed."""
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), f"{path.name} has a BOM"
    blocks = [b for b in raw.decode("utf-8").replace("\r\n", "\n").split("\n\n") if b.strip()]
    out = []
    for n, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        assert lines[0] == str(n), f"{path.name}: caption {n} is numbered {lines[0]}"
        assert _TIMING.match(lines[1]), f"{path.name}: bad timing line in caption {n}"
        out.append((lines[1], "\n".join(lines[2:])))
    return out


def _seconds(stamp: str) -> float:
    h, m, rest = stamp.split(":")
    sec, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000


def _tracks(folder: Path, stem: str, lang: str, roman: str = "romaji") -> dict[str, list[tuple[str, str]]]:
    tracks = {}
    for suffix in (lang, f"{lang}-{roman}", f"{lang}-en"):
        path = folder / f"{stem}.{suffix}.srt"
        assert path.is_file(), f"missing {path.name}"
        tracks[suffix] = _parse_srt(path)
    return tracks


def _assert_matched(tracks: dict[str, list[tuple[str, str]]]) -> int:
    counts = {k: len(v) for k, v in tracks.items()}
    assert len(set(counts.values())) == 1, f"caption counts differ: {counts}"
    timings = [[t for t, _ in v] for v in tracks.values()]
    assert all(t == timings[0] for t in timings), "timestamps differ between tracks"
    assert next(iter(counts.values())) > 0
    return next(iter(counts.values()))


def _run(media: Path, lang: str, *flags: str, transcribe: tuple[str, ...] = (), translate: tuple[str, ...] = ()) -> None:
    """Both tools, one after the other, as a user runs them."""
    assert cli.main(["transcribe", str(media), *flags, *transcribe, "--quiet"]) == 0
    native = media.with_name(f"{media.stem}.{lang}.srt")
    assert native.is_file(), f"missing {native.name}: {sorted(p.name for p in media.parent.glob('*.srt'))}"
    assert not native.with_name(f"{media.stem}.{lang}-en.srt").exists()
    assert cli.main(["translate", str(native), *flags, *translate, "--quiet"]) == 0


def _report(folder: Path, stem: str, tool: str = "transcribe") -> str:
    path = folder / f"{stem}.{tool}-report.txt"
    assert path.is_file()
    return path.read_text(encoding="utf-8")


def _flag_count(report: str) -> int:
    return int(re.search(r"^Flags: (\d+)$", report, re.M).group(1))


def _note(name: str, tracks: dict, report: str) -> None:
    reasons = re.findall(r"^\d\d:\d\d:\d\d,\d{3}  \[[^\]]+\]  (.+)$", report, re.M)
    counted = {r: reasons.count(r) for r in sorted(set(reasons))}
    over = sum(
        1 for k, v in tracks.items() if k != next(iter(tracks)) for _, text in v if len(text.split("\n")) > 3
    )
    print(f"[e2e] {name}: captions={len(next(iter(tracks.values())))} flags={_flag_count(report)} by_reason={counted} derived_over_3_lines={over}")


class _SpyUi(Ui):
    """The real Ui, plus a record of what the pipeline reported."""

    instances: list[_SpyUi] = []

    def __init__(self, quiet: bool):
        super().__init__(quiet)
        self.stages: list[str] = []
        self.progress_events = 0
        self.results: list = []
        _SpyUi.instances.append(self)

    def stage(self, media, name):
        self.stages.append(name)
        super().stage(media, name)

    def progress(self, media, done, total):
        self.progress_events += 1
        super().progress(media, done, total)

    def summary(self, results, elapsed_s):
        self.results = list(results)
        super().summary(results, elapsed_s)


@pytest.fixture
def spy(monkeypatch):
    _SpyUi.instances = []
    monkeypatch.setattr("audio_tool.transcribe.cli.Ui", _SpyUi)
    monkeypatch.setattr("audio_tool.translate.cli.Ui", _SpyUi)
    return _SpyUi


# ------------------------------------------------------------------ tests
# Every test copies the mp3 only.


def test_e2e_japanese_transcribed_music(tmp_path):
    _run(_copy(tmp_path, FIRST_LOVE, ".mp3"), "ja", "--music")
    tracks = _tracks(tmp_path, FIRST_LOVE, "ja")
    _assert_matched(tracks)
    report = _report(tmp_path, FIRST_LOVE)
    assert "Language: ja" in report and "native=transcribed" in report
    _note("japanese_transcribed", tracks, report)


def test_e2e_korean_transcribed_music(tmp_path):
    _run(_copy(tmp_path, BLUE, ".mp3"), "ko", "--music")
    report = _report(tmp_path, BLUE)
    print("[e2e] korean_transcribed: detected", re.search(r"^Language: (\w+)", report, re.M).group(1))
    assert "Language: ko" in report and "native=transcribed" in report
    tracks = _tracks(tmp_path, BLUE, "ko")
    _assert_matched(tracks)
    _note("korean_transcribed", tracks, report)


def test_e2e_batch_folder(tmp_path, spy):
    folder = tmp_path / "batch"
    folder.mkdir()
    _copy(folder, FIRST_LOVE, ".mp3")
    _copy(folder, BLUE, ".mp3")
    assert cli.main(["transcribe", str(folder), "--music", "--quiet"]) == 0
    assert cli.main(["translate", str(folder), "--music", "--quiet"]) == 0  # finds the two native SRTs
    transcribed, translated = (ui.results for ui in spy.instances)
    results = transcribed
    assert [r.media.name for r in translated] == [f"{BLUE}.ko.srt", f"{FIRST_LOVE}.ja.srt"]
    assert all(r.status == "ok" for r in translated)
    sources = {r.media.name: r.sources for r in results}
    from audio_tool.common.models import TrackKind

    by_name = {name: s[TrackKind.NATIVE] for name, s in sources.items()}
    assert by_name == {f"{FIRST_LOVE}.mp3": "transcribed", f"{BLUE}.mp3": "transcribed"}
    assert all(r.status == "ok" for r in results)


def test_e2e_check(tmp_path):
    _run(_copy(tmp_path, FIRST_LOVE, ".mp3"), "ja", "--music", translate=("--check",))
    report = _report(tmp_path, FIRST_LOVE, "translate")
    assert re.search(r"^Models: .*check=qwen3\.5:9b", report, re.M)
    _tracks(tmp_path, FIRST_LOVE, "ja")
    _note("check", _tracks(tmp_path, FIRST_LOVE, "ja"), report)


def _build_long_file(tmp_path: Path, minutes: float) -> Path:
    songs = [SAMPLES / f"{FIRST_LOVE}.mp3", SAMPLES / f"{BLUE}.mp3"]
    lengths = []
    for song in songs:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(song)],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        lengths.append(float(out))
    listing, total, n = [], 0.0, 0
    while total < minutes * 60:
        song, length = songs[n % 2], lengths[n % 2]
        listing.append("file '" + str(song).replace("\\", "/").replace("'", "'\\''") + "'")
        total += length
        n += 1
    concat = tmp_path / "list.txt"
    concat.write_text("\n".join(listing) + "\n", encoding="utf-8")
    target = tmp_path / "long.mp3"
    args = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat), "-vn", "-c:a", "libmp3lame", "-b:a", "64k", "-ar", "44100", "-ac", "1", str(target),
    ]  # fmt: skip
    subprocess.run(args, check=True, capture_output=True)
    return target


def test_e2e_long_input(tmp_path, spy):
    long_file = _build_long_file(tmp_path, 65)
    assert cli.main(["transcribe", str(long_file), "--quiet"]) == 0  # no --music: the speech path
    ui = spy.instances[-1]
    assert ui.progress_events > 0
    assert ui.results and ui.results[0].status == "ok"
    report = _report(tmp_path, "long")
    lang = re.search(r"^Language: (\w+)", report, re.M).group(1)
    assert cli.main(["translate", str(tmp_path / f"long.{lang}.srt"), "--quiet"]) == 0
    tracks = _tracks(tmp_path, "long", lang)
    count = _assert_matched(tracks)
    longest = MAX_CAPTION_SPEECH_S + LEAD_S + LINGER_S  # the write-time rules extend the cue at both ends
    for timing, _ in tracks[lang]:
        start, end = (_seconds(t) for t in timing.split(" --> "))
        assert end - start <= longest + 1e-6, timing
    print(f"[e2e] long_input: lang={lang} captions={count} flags={_flag_count(report)} progress_events={ui.progress_events}")
    _note("long_input", tracks, report)


def test_e2e_offline(tmp_path, monkeypatch):
    _copy(tmp_path, FIRST_LOVE, ".mp3")
    allowed = {"127.0.0.1", "::1", "localhost"}
    attempts: list[str] = []
    real_create = socket.create_connection
    real_connect = socket.socket.connect

    def guard(host) -> None:
        attempts.append(str(host))
        if host not in allowed:
            raise OSError(f"offline test: connection to {host} refused")

    def create_connection(address, *args, **kwargs):
        guard(address[0])
        return real_create(address, *args, **kwargs)

    def connect(self, address):
        if isinstance(address, tuple) and self.family in (socket.AF_INET, socket.AF_INET6):
            guard(address[0])
        return real_connect(self, address)

    monkeypatch.setattr(socket, "create_connection", create_connection)
    monkeypatch.setattr(socket.socket, "connect", connect)
    assert cli.main(["transcribe", str(tmp_path / f"{FIRST_LOVE}.mp3"), "--music", "--quiet"]) == 0
    assert attempts == [], "transcribe must not connect to anything"
    assert cli.main(["translate", str(tmp_path / f"{FIRST_LOVE}.ja.srt"), "--music", "--quiet"]) == 0
    assert attempts, "translate never connected to Ollama?"
    _assert_matched(_tracks(tmp_path, FIRST_LOVE, "ja"))


def _need_sample(stem: str, *exts: str) -> None:
    for ext in exts:
        if not (SAMPLES / f"{stem}{ext}").is_file():
            pytest.skip(f"sample missing: {stem}{ext}")


def _chinese_run(tmp_path: Path, stem: str, lang: str, roman: str, extra: list[str]):
    _run(_copy(tmp_path, stem, ".mp3"), lang, "--music", *extra)
    tracks = _tracks(tmp_path, stem, lang, roman)
    _assert_matched(tracks)
    report = _report(tmp_path, stem)
    assert f"Language: {lang}" in report and "native=transcribed" in report
    print("[e2e]", stem[:6], re.search(r"^Sources: .*$", report, re.M).group(0))
    _note(f"{lang}_{roman}", tracks, report)
    return tracks


def test_e2e_cantonese_transcribed_music(tmp_path):
    _need_sample(LI_XIANG_LAN, ".mp3")
    # Sung Cantonese is often written in standard Chinese, so detection says zh: --lang yue forces it.
    _chinese_run(tmp_path, LI_XIANG_LAN, "yue", "yale", ["--lang", "yue"])


def test_e2e_mandarin_transcribed_music(tmp_path):
    _need_sample(BIE_WEN_WO, ".mp3")
    _chinese_run(tmp_path, BIE_WEN_WO, "zh", "pinyin", [])
