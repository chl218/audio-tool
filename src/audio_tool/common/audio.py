"""ffmpeg / ffprobe wrappers. Always argument lists, never a shell."""

import math
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path


_SHORT_S = 1.0  # audio this much shorter than recorded is worth a warning; encoders round by far less
# Separated voices are a 32-bit stereo WAV, which holds 4 GB: 3 h 22 min 54 s.
_LONGEST_S = (3 * 60 + 22) * 60.0

# The only formats ffmpeg may read. It goes by a file's content, not its name, so without this a
# playlist named song.mp3 could make it open any file or network share, and Windows signs in to a
# share as the user. Never add a format that names other files: dash, hls, concat, imf, sdp.
_FORMATS = (
    "-format_whitelist",
    "mov,matroska,avi,mxf,mp3,wav,w64,flac,aac,ogg,asf,mpegts,mpeg,aiff,caf,ac3,eac3,loas,amr,flv",
)


class MediaError(Exception):
    """A media file could not be read or converted."""


def _tail(data: bytes | None) -> str:
    return (data or b"").decode("utf-8", "replace").strip()[-300:]


def _failure(src: Path, program: str, stderr: bytes) -> MediaError:
    if b"Format not on whitelist" in stderr:
        return MediaError(f"{src.name}: not an audio or video format this tool reads")
    return MediaError(f"{src.name}: {program} failed: {_tail(stderr)}")


def _ffprobe(src: Path, entries: str, *select: str) -> str:
    args = [
        "ffprobe", "-v", "error", *_FORMATS, *select, "-show_entries", entries,
        "-of", "default=noprint_wrappers=1:nokey=1", str(src),
    ]  # fmt: skip
    try:
        proc = subprocess.run(args, capture_output=True, check=False)
    except OSError as e:
        raise MediaError(f"{src.name}: cannot run ffprobe ({e})") from e
    if proc.returncode != 0:
        raise _failure(src, "ffprobe", proc.stderr)
    return proc.stdout.decode("utf-8", "replace").strip()


def duration_if_known(src: Path) -> float | None:
    """Duration in seconds of the first audio stream, or None if the file does not record one.

    MediaError if there is no audio stream, or ffprobe cannot read the file.
    """
    stream = _ffprobe(src, "stream=duration", "-select_streams", "a:0")
    if not stream:  # no audio stream at all (the container may still have a duration)
        raise MediaError(f"{src.name}: no audio stream")
    if stream == "N/A":  # stream reports no duration; use the container's
        stream = _ffprobe(src, "format=duration")
    try:
        seconds = float(stream)
    except ValueError:
        return None
    return seconds if seconds > 0 else None


def probe_duration(src: Path) -> float:
    """Duration in seconds of the first audio stream; MediaError if none or zero."""
    seconds = duration_if_known(src)
    if seconds is None:
        raise MediaError(f"{src.name}: audio has zero or unknown duration")
    return seconds


def _run_with_progress(args: list[str], on_progress: Callable[[float], None]) -> tuple[int, bytes]:
    """Run ffmpeg, passing on the seconds of audio written so far. Returns its exit code and stderr."""
    # stderr goes to a file: nobody reads it while ffmpeg runs, and a full pipe would hang it.
    with tempfile.TemporaryFile() as err:
        with subprocess.Popen(
            [args[0], "-progress", "pipe:1", "-nostats", *args[1:]], stdout=subprocess.PIPE, stderr=err
        ) as proc:
            assert proc.stdout is not None
            try:
                done = 0.0
                for line in proc.stdout:
                    key, _, value = line.decode("ascii", "replace").strip().partition("=")
                    if key == "out_time_us" and value.isdigit():  # "N/A" until the first packet
                        done = max(done, int(value) / 1e6)
                        on_progress(done)
            except BaseException:  # also Ctrl+C: never leave ffmpeg running
                proc.kill()
                raise
        err.seek(0)
        return proc.returncode, err.read()


def _decode(
    src: Path,
    dst: Path,
    rate: int | None,
    channels: int | None,
    on_progress: Callable[[float], None] | None,
    codec: str = "pcm_s16le",
) -> str:
    """Decode the first audio stream to WAV; return what ffmpeg complained about, which it may do and still succeed."""
    shape = [] if channels is None else ["-ac", str(channels)]
    shape += [] if rate is None else ["-ar", str(rate)]
    args = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        *_FORMATS, "-i", str(src), "-map", "0:a:0", "-vn",
        *shape, "-c:a", codec,
        "-f", "wav", "-rf64", "auto", str(dst),  # named here, as dst may be a .part; RF64 once past 4 GB
    ]  # fmt: skip
    try:
        if on_progress is None:
            proc = subprocess.run(args, capture_output=True, check=False)
            code, err = proc.returncode, proc.stderr
        else:
            code, err = _run_with_progress(args, on_progress)
    except OSError as e:
        raise MediaError(f"{src.name}: cannot run ffmpeg ({e})") from e
    if code != 0:
        raise _failure(src, "ffmpeg", err)
    return _tail(err)


def extract_audio(
    src: Path,
    dst: Path,
    rate: int | None,
    channels: int | None,
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    """Decode the first audio stream to 16-bit PCM WAV.

    `rate` and `channels` of None keep the source's. `on_progress` gets the seconds done so far.
    """
    _decode(src, dst, rate, channels, on_progress)
    return dst


def extract_checked(
    src: Path,
    dst: Path,
    rate: int | None,
    channels: int | None,
    on_progress: Callable[[float, float], None],
    *,
    floating: bool = False,
) -> tuple[float, str]:
    """Like extract_audio, but also return the seconds written and a warning if the file seems damaged, or "".

    ffmpeg succeeds on a cut-off or damaged file and writes what it could read. `on_progress` gets
    (seconds done, total), and is not called if the file does not record its length. `floating`
    writes 32-bit float, which keeps sound above full volume that 16-bit would cut off.
    """
    import soundfile as sf

    known = duration_if_known(src)

    def report(seconds: float) -> None:
        if known is not None:
            on_progress(min(seconds, known), known)

    errors = _decode(src, dst, rate, channels, report, "pcm_f32le" if floating else "pcm_s16le")
    length = sf.info(str(dst)).duration
    if not length:
        raise MediaError(f"{src.name}: the audio is empty")
    if known is not None and length < known - _SHORT_S:
        return length, f"may be incomplete: {length:.1f} s of audio, but the file says {known:.1f} s"
    if known is not None:
        report(known)
    return length, "may be damaged: ffmpeg reported errors while reading it" if errors else ""


def _hours(minutes: int) -> str:
    return f"{minutes // 60} h {minutes % 60} min"


def refuse_if_too_long(media: Path, seconds: float | None) -> None:
    """MediaError if the recording is longer than a separated-voices WAV can hold. None means unknown."""
    if seconds is not None and seconds > _LONGEST_S:
        raise MediaError(
            f"{media.name}: {_hours(math.ceil(seconds / 60))} is too long; "
            f"cut it into parts of at most {_hours(int(_LONGEST_S // 60))}"
        )


def turned_down(gain: float) -> str:
    """The summary's note about a gain below 1.0, or ""."""
    if gain >= 1.0:
        return ""
    db = -20 * math.log10(gain)
    amount = f"{db:.1f} dB" if db >= 0.05 else "less than 0.1 dB"
    return f"turned down {amount} to avoid clipping"
