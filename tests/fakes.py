"""Stand-ins for the engines, Ollama and the user interface, and readers for the SRTs a run wrote."""

import json
import re
from pathlib import Path

from audio_tool.common.models import Word
from audio_tool.common.transcriber import AlignedLine, Transcript
from audio_tool.translate.ollama_client import OllamaUnavailable

JA_WORDS = [
    Word(0.0, 1.0, "こんにちは", 0.9),
    Word(2.0, 3.0, "世界", 0.9),
    Word(4.0, 5.0, "さようなら", 0.9),
]


class FakeAudio:
    def __init__(self, durations=None):
        self.durations = durations or {}
        self.dsts: list[Path] = []

    def probe_duration(self, src):
        d = self.durations.get(src.name, 60.0)
        if isinstance(d, Exception):
            raise d
        return d

    def extract_audio(self, src, dst, rate, channels, on_progress=None):
        self.dsts.append(dst)
        if on_progress:
            for done in (30.0, 60.5):  # ffmpeg can run a little past the recorded length
                on_progress(done)
        return dst


class FakeTranscriber:
    def __init__(self, events, lang="ja", words=None, aligned=None, crash=None):
        self.events = events
        self.crash = crash
        self.lang = lang
        self.words = JA_WORDS if words is None else words
        self.aligned = aligned
        self.detect_calls = 0
        self.align_calls: list[list[str]] = []
        self.condition_calls: list[bool] = []
        self.threshold_calls: list[float | None] = []

    def detect_language(self, wav16):
        self.detect_calls += 1
        return self.lang

    def transcribe(self, wav16, lang, vad, on_progress, condition_on_previous_text=True, low_conf_logprob=None):
        if self.crash:
            raise self.crash
        self.condition_calls.append(condition_on_previous_text)
        self.threshold_calls.append(low_conf_logprob)
        self.events.append("transcribe")
        on_progress(1.0)
        return Transcript(lang, list(self.words), [(2.0, 3.0, "世界")])

    def align(self, wav16, lines, lang):
        self.align_calls.append(list(lines))
        if self.aligned is not None:
            return self.aligned
        return [AlignedLine(i * 3.0, i * 3.0 + 2.0, 0.9) for i in range(len(lines))]

    def close(self):
        self.events.append("close")


class FakeSeparator:
    def __init__(self):
        self.closed = False

    def separate(self, wav44, out_dir, on_progress=None):
        if on_progress:
            for done in (30.0, 60.5):
                on_progress(done)
        return out_dir / "vocals.wav"

    def close(self):
        self.closed = True


class FakeOllama:
    def __init__(self, events=None, sizes=None, fail_first=0, crash=None, forbid=False, audio=None):
        self.events = events if events is not None else []
        self.sizes = sizes or {}
        self.fail_first = fail_first
        self.crash = crash
        self.forbid = forbid
        self.audio = audio
        self.translate_calls: list[str] = []
        self.check_calls: list[str] = []
        self.match_calls: list[str] = []
        self.unloaded: list[str] = []
        self.attempts = 0
        self.items = 0

    def list_models(self):
        assert not self.forbid, "Ollama must not be called"
        return self.sizes

    def unload(self, model):
        assert not self.forbid
        self.events.append(f"unload:{model}")
        self.unloaded.append(model)

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        assert not self.forbid, "Ollama must not be called"
        self.attempts += 1
        if self.attempts <= self.fail_first:
            raise OllamaUnavailable("HTTP 500")
        if self.crash:
            raise self.crash
        ids = [int(m) for m in re.findall(r"^\[(\d+)\]", user, re.M)]
        if '"summary"' in system:  # the whole-song meaning pass of music mode
            return json.dumps({"summary": "A song.", "perspective": "I to you", "notes": []})
        if '"matches"' in system:  # published translation matching: caption n -> the window's n-th line, if any
            self.match_calls.append(user)
            window = [int(k) for k in re.findall(r"^L(\d+):", user, re.M)]
            ns = [int(m) for m in re.findall(r"^(\d+): ", user, re.M)]
            return json.dumps({"matches": [{"n": n, "lines": window[n - 1 : n]} for n in ns]})
        if '"translations"' in system:
            self.events.append("translate")
            if self.audio is not None:
                self.events.append(f"tmp-alive:{all(d.parent.is_dir() for d in self.audio.dsts)}")
            self.translate_calls.append(user)
            out = []
            for n in ids:  # requests number their items from 1, so the fake counts items itself
                self.items += 1
                out.append({"n": n, "en": f"T{self.items}"})
            return json.dumps({"translations": out})
        self.events.append("check")
        self.check_calls.append(user)
        return json.dumps({"results": [{"n": n, "ok": True, "reason": ""} for n in ids]})


class FakeUi:
    def __init__(self):
        self.warnings: list[str] = []
        self.finished = []
        self.stages: list[str] = []
        self.progressed: list[tuple[str, float, float]] = []  # (stage, done, total)

    def file_start(self, media, index, total):
        pass

    def stage(self, media, name):
        self.stages.append(name)

    def progress(self, media, done, total):
        self.progressed.append((self.stages[-1], done, total))

    def file_finish(self, result):
        self.finished.append(result)

    def warn(self, message):
        self.warnings.append(message)


def media(tmp_path, name="song.mp3"):
    p = tmp_path / name
    p.write_bytes(b"x")
    return p


def srt_blocks(path: Path):
    text = path.read_bytes().decode("utf-8")
    return [b.split("\r\n") for b in text.strip().split("\r\n\r\n")]


def timing_lines(path: Path):
    return [b[1] for b in srt_blocks(path)]


def texts(path: Path):
    return ["\n".join(b[2:]) for b in srt_blocks(path)]


class InstalledModels:
    """An Ollama client that only lists models; the default model unless some are named."""

    def __init__(self, *names, down=False):
        self.names, self.down = names or ("qwen3.5:9b",), down

    def list_models(self):
        if self.down:
            raise OllamaUnavailable("connection refused")
        return dict.fromkeys(self.names, 1)
