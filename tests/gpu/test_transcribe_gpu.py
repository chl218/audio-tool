import subprocess
from pathlib import Path

import pytest

from audio_tool.common.audio import extract_audio

pytestmark = pytest.mark.gpu

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "Utada.Hikaru.-.First.Love.mp3"


@pytest.fixture(scope="module")
def transcriber():
    from audio_tool.common.transcriber import Transcriber

    t = Transcriber()
    yield t
    t.close()


def _sine(dst: Path) -> Path:
    args = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=f=440:d=3", "-ac", "1", "-ar", "16000", str(dst),
    ]  # fmt: skip
    subprocess.run(args, check=True, capture_output=True)
    return dst


def test_transcribe_sine_returns(transcriber, tmp_path):
    wav = _sine(tmp_path / "sine.wav")
    seen = []
    t = transcriber.transcribe(wav, "en", vad=False, on_progress=seen.append)
    assert t.lang == "en"
    assert isinstance(t.words, list) and isinstance(t.low_conf, list)
    assert seen and seen == sorted(seen) and seen[-1] == pytest.approx(3.0, abs=0.1)


def test_align_returns_one_entry_per_line(transcriber, tmp_path):
    from audio_tool.common.transcriber import AlignedLine

    wav = _sine(tmp_path / "sine.wav")
    out = transcriber.align(wav, ["hello there", "", "good morning"], "en")
    assert len(out) == 3 and out[1] is None
    assert all(x is None or isinstance(x, AlignedLine) for x in out)


def test_detect_language_japanese_sample(transcriber, tmp_path):
    if not SAMPLE.is_file():
        pytest.skip(f"sample not present: {SAMPLE.name} (samples/ is gitignored)")
    full = extract_audio(SAMPLE, tmp_path / "full.wav", 16000, 1)
    clip = tmp_path / "clip30.wav"
    args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(full), "-t", "30", str(clip)]
    subprocess.run(args, check=True, capture_output=True)
    assert transcriber.detect_language(clip) == "ja"


def test_detect_language_skips_leading_instrumental(transcriber, tmp_path):
    if not SAMPLE.is_file():
        pytest.skip(f"sample not present: {SAMPLE.name} (samples/ is gitignored)")
    song = extract_audio(SAMPLE, tmp_path / "full.wav", 16000, 1)
    clip = tmp_path / "intro_then_song.wav"
    args = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=f=440:d=35:sample_rate=16000", "-t", "30", "-i", str(song),
        "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1", "-ac", "1", "-ar", "16000", str(clip),
    ]  # fmt: skip
    subprocess.run(args, check=True, capture_output=True)
    assert transcriber.detect_language(clip) == "ja"


def test_close_frees_vram(tmp_path):
    import torch

    from audio_tool.common.transcriber import Transcriber

    torch.cuda.init()
    free_before_load, _ = torch.cuda.mem_get_info()
    t = Transcriber()
    t.transcribe(_sine(tmp_path / "s.wav"), "en", vad=False, on_progress=lambda s: None)
    free_loaded, _ = torch.cuda.mem_get_info()
    allocated_loaded = torch.cuda.memory_allocated()
    t.close()
    free_after, _ = torch.cuda.mem_get_info()
    mib = 1024**2
    print(
        f"\nVRAM free MiB: before load {free_before_load / mib:.0f}, loaded {free_loaded / mib:.0f}, "
        f"after close {free_after / mib:.0f}; torch allocated MiB loaded {allocated_loaded / mib:.0f}, "
        f"after close {torch.cuda.memory_allocated() / mib:.0f}"
    )
    assert free_before_load - free_loaded > 1000 * mib  # the model really was on the GPU
    assert free_after - free_loaded > 1000 * mib  # close() gave it back
    assert torch.cuda.memory_allocated() <= allocated_loaded
