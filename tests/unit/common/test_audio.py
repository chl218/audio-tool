import subprocess
from subprocess import CompletedProcess

import pytest

from audio_tool.common.audio import (
    MediaError,
    duration_if_known,
    extract_audio,
    probe_duration,
    refuse_if_too_long,
    turned_down,
)
from audio_tool.common.sources import MEDIA_EXTS, VIDEO_EXTS


def test_extract_audio_passes_path_as_single_arg(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda args, **kw: calls.append((args, kw)) or CompletedProcess(args, 0, b"", b""),
    )
    src = tmp_path / "宇多田 & 友; rm -rf.mp4"
    extract_audio(src, tmp_path / "o.wav", 16000, 1)
    args, kw = calls[0]
    assert isinstance(args, list) and str(src) in args and kw.get("shell") in (None, False)
    assert args[args.index("-ar") + 1] == "16000" and args[args.index("-ac") + 1] == "1"


def test_extract_audio_failure_names_file(monkeypatch, tmp_path):
    monkeypatch.setattr(
        subprocess, "run", lambda args, **kw: CompletedProcess(args, 1, b"", b"boom")
    )
    src = tmp_path / "bad song.mp3"
    with pytest.raises(MediaError, match="bad song.mp3"):
        extract_audio(src, tmp_path / "o.wav", 16000, 1)


def test_probe_duration_no_audio_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(
        subprocess, "run", lambda args, **kw: CompletedProcess(args, 0, b"\n", b"")
    )
    with pytest.raises(MediaError, match="clip.mp4"):
        probe_duration(tmp_path / "clip.mp4")


def test_probe_duration_zero_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(
        subprocess, "run", lambda args, **kw: CompletedProcess(args, 0, b"0.000000\n", b"")
    )
    with pytest.raises(MediaError, match="clip.mp4"):
        probe_duration(tmp_path / "clip.mp4")


def test_probe_duration_reads_seconds(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda args, **kw: calls.append(args) or CompletedProcess(args, 0, b"12.5\n", b""),
    )
    assert probe_duration(tmp_path / "a b.mp3") == 12.5
    assert isinstance(calls[0], list) and str(tmp_path / "a b.mp3") in calls[0]


def _probe_by_entries(monkeypatch, stream_out: bytes, format_out: bytes):
    """Fake ffprobe: prints a section only if the call asks for it, like the real tool."""

    def run(args, **kw):
        entries = args[args.index("-show_entries") + 1]
        out = b""
        if "stream=" in entries:
            out += stream_out
        if "format=" in entries:
            out += format_out
        return CompletedProcess(args, 0, out, b"")

    monkeypatch.setattr(subprocess, "run", run)


def test_probe_duration_video_only_file_raises(monkeypatch, tmp_path):
    # No audio stream: the stream section is empty but the container still has a duration.
    _probe_by_entries(monkeypatch, b"", b"30.0\n")
    with pytest.raises(MediaError, match="clip.mp4"):
        probe_duration(tmp_path / "clip.mp4")


def test_probe_duration_stream_na_falls_back_to_format(monkeypatch, tmp_path):
    _probe_by_entries(monkeypatch, b"N/A\n", b"42.5\n")
    assert probe_duration(tmp_path / "clip.mkv") == 42.5


def test_probe_duration_stream_na_and_format_na_raises(monkeypatch, tmp_path):
    _probe_by_entries(monkeypatch, b"N/A\n", b"N/A\n")
    with pytest.raises(MediaError, match="clip.mkv"):
        probe_duration(tmp_path / "clip.mkv")


# ------------------------------------------------------------------ with the real ffmpeg


def _tone(path, seconds, rate=44100, channels=2):
    args = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=f=440:r={rate}:d={seconds}"]
    subprocess.run([*args, "-ac", str(channels), str(path)], check=True)
    return path


def test_extract_reports_ffmpeg_progress(tmp_path):
    seen = []
    out = extract_audio(_tone(tmp_path / "a.wav", 5), tmp_path / "o.wav", 16000, 1, seen.append)
    assert out.is_file()
    assert seen == sorted(seen)
    assert seen[-1] == pytest.approx(5.0, abs=0.1)


def test_extract_failure_with_progress_names_the_file(tmp_path):
    bad = tmp_path / "bad.mp3"
    bad.write_text("this is not audio", encoding="utf-8")
    with pytest.raises(MediaError, match=r"bad\.mp3: ffmpeg failed: .*\w"):
        extract_audio(bad, tmp_path / "o.wav", 16000, 1, lambda s: None)


def test_extract_stops_ffmpeg_when_the_callback_raises(tmp_path, monkeypatch):
    started = []
    real = subprocess.Popen

    class Spy(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            started.append(self)

    src = _tone(tmp_path / "a.wav", 5)
    monkeypatch.setattr(subprocess, "Popen", Spy)

    def interrupt(seconds):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        extract_audio(src, tmp_path / "o.wav", 16000, 1, interrupt)
    assert [p.poll() is not None for p in started] == [True]


@pytest.mark.parametrize("on_progress", [None, lambda s: None])
def test_extract_keeps_rate_and_channels_when_none(tmp_path, on_progress):
    import soundfile as sf

    src = _tone(tmp_path / "a.flac", 1, rate=48000, channels=1)
    info = sf.info(str(extract_audio(src, tmp_path / "o.wav", None, None, on_progress)))
    assert (info.samplerate, info.channels, info.subtype) == (48000, 1, "PCM_16")


# ------------------------------------------------------------------ files that point at other files


def _playlist(path, kind):
    """A playlist that plays the segments beside it. ffmpeg knows it by its content, whatever its name."""
    args = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=2", "-c:a", "aac", "-f", kind, path.name]
    subprocess.run(args, check=True, cwd=path.parent)
    return path


@pytest.mark.parametrize("name, kind", [("song.mp3", "dash"), ("song.m3u8", "hls")])
@pytest.mark.parametrize(
    "read",
    [
        duration_if_known,
        lambda src: extract_audio(src, src.with_name("o.wav"), 16000, 1),
        lambda src: extract_audio(src, src.with_name("o.wav"), 16000, 1, lambda s: None),
    ],
    ids=["ffprobe", "ffmpeg", "ffmpeg with progress"],
)
def test_playlists_are_refused(tmp_path, name, kind, read):
    # One could name a network share, and Windows would sign in to it as the user.
    src = _playlist(tmp_path / name, kind)
    with pytest.raises(MediaError, match=f"^{name}: not an audio or video format this tool reads$"):
        read(src)


def _media(path):
    if path.suffix in VIDEO_EXTS:
        video = ["-f", "lavfi", "-i", "testsrc=d=1:s=720x576:r=25"]
        codec = ["-c:v", "libvpx"] if path.suffix == ".webm" else ["-c:v", "mpeg2video"]
    else:
        video, codec = [], []
    sound = ["-f", "lavfi", "-i", "sine=r=48000:d=1"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *video, *sound, *codec, "-ac", "2", str(path)], check=True)
    return path


@pytest.mark.parametrize("ext", sorted(MEDIA_EXTS | {".aiff", ".ts", ".caf", ".ac3"}))
def test_every_media_format_is_still_read(tmp_path, ext):
    src = _media(tmp_path / f"a{ext}")
    duration_if_known(src)
    assert extract_audio(src, tmp_path / "o.wav", 16000, 1).stat().st_size > 16000


# ------------------------------------------------------------------ length that may be missing


def test_duration_if_known(monkeypatch, tmp_path):
    _probe_by_entries(monkeypatch, b"12.5\n", b"13.0\n")
    assert duration_if_known(tmp_path / "a.mp4") == 12.5
    _probe_by_entries(monkeypatch, b"N/A\n", b"N/A\n")
    assert duration_if_known(tmp_path / "a.webm") is None
    _probe_by_entries(monkeypatch, b"", b"30.0\n")
    with pytest.raises(MediaError, match="a.mp4: no audio stream"):
        duration_if_known(tmp_path / "a.mp4")


# ------------------------------------------------------------------ length limit and level


def test_too_long_recordings_are_refused(tmp_path):
    refuse_if_too_long(tmp_path / "a.mp3", None)
    refuse_if_too_long(tmp_path / "a.mp3", 12120.0)
    with pytest.raises(MediaError, match="a.mp3: 3 h 23 min is too long; cut it into parts of at most 3 h 22 min"):
        refuse_if_too_long(tmp_path / "a.mp3", 12121.0)


@pytest.mark.parametrize(
    "gain, note",
    [(1.0, ""), (0.5, "turned down 6.0 dB to avoid clipping"), (0.9999, "turned down less than 0.1 dB to avoid clipping")],
)
def test_turned_down_says_by_how_much(gain, note):
    assert turned_down(gain) == note
