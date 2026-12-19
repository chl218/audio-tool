"""The decompose tools on real songs. The samples and anything made from them stay out of git."""

import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from audio_tool.cli import main

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
FIRST_LOVE, BLUE = SAMPLES / "Utada.Hikaru.-.First.Love.mp3", SAMPLES / "BIGBANG.-.Blue.mp3"

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.e2e,
    pytest.mark.skipif(not (FIRST_LOVE.is_file() and BLUE.is_file()), reason="samples/ is not in git"),
]


@pytest.fixture(autouse=True)
def _needs_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _read(path: Path, subtype: str = "PCM_16"):
    """In 16-bit steps."""
    import soundfile as sf

    pcm, rate = sf.read(str(path), dtype="float64", always_2d=True)
    assert rate == 44100 and pcm.shape[1] == 2 and sf.info(str(path)).subtype == subtype
    return pcm * 32768


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def test_song_splits_and_adds_back(tmp_path):
    import torch

    song = Path(shutil.copy(FIRST_LOVE, tmp_path / "song.mp3"))
    decoded = tmp_path / "decoded.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(song), "-ac", "2", "-ar", "44100", "-c:a", "pcm_f32le", str(decoded)],
        check=True,
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    assert main(["decompose-audio", str(song)]) == 0
    took = time.perf_counter() - started
    mix, vocals, music = _read(decoded, "FLOAT"), _read(tmp_path / "song.vocals.wav"), _read(tmp_path / "song.music.wav")
    assert len(vocals) == len(music) == len(mix)

    both = vocals + music
    gain = float((both * mix).sum() / (mix * mix).sum())
    error = float(np.abs(both - mix * gain).max())
    print(f"\n{len(mix) / 44100:.0f} s song in {took:.1f} s, peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MB; "
          f"gain {gain:.5f}, largest difference {error:.2f} steps")  # fmt: skip
    assert 0.5 < gain <= 1.0001
    assert error <= 1.1  # one step of rounding, and a little for the gain being estimated here
    for stem in (vocals, music):  # both hold sound: neither is the song itself
        assert 0.05 < np.square(stem).mean() / np.square(mix).mean() < 0.98

    first = [(tmp_path / n).read_bytes() for n in ("song.vocals.wav", "song.music.wav")]
    assert main(["decompose-audio", str(song), "--overwrite"]) == 0
    assert [(tmp_path / n).read_bytes() for n in ("song.vocals.wav", "song.music.wav")] == first


def test_a_folder_of_songs(tmp_path, capsys):
    shutil.copy(FIRST_LOVE, tmp_path / "a.mp3")
    shutil.copy(BLUE, tmp_path / "b.mp3")
    expected = ["a.mp3", "a.music.wav", "a.vocals.wav", "b.mp3", "b.music.wav", "b.vocals.wav"]
    assert main(["decompose-audio", str(tmp_path)]) == 0
    assert _names(tmp_path) == expected
    assert "2 ok, 0 skipped" in capsys.readouterr().out
    assert main(["decompose-audio", str(tmp_path)]) == 0  # its own files are not new songs
    assert _names(tmp_path) == expected
    assert "0 ok, 2 skipped" in capsys.readouterr().out


def test_video_then_song(tmp_path):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=10", "-ss", "60", "-t", "20", "-i",
         str(FIRST_LOVE), "-map", "0:v", "-map", "1:a", "-shortest", str(tmp_path / "clip.mp4")],
        check=True,
    )  # fmt: skip
    assert main(["decompose-video", str(tmp_path)]) == 0
    assert main(["decompose-audio", str(tmp_path)]) == 0
    assert _names(tmp_path) == ["clip.audio.music.wav", "clip.audio.vocals.wav", "clip.audio.wav", "clip.mp4"]
