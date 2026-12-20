# Installing and updating

The commands are in the [README](../README.md#install). This page explains them.

## Pinned versions

`-c constraints.txt` is the supported install. `uv tool install` does not read `uv.lock`, so
`constraints.txt`, which is exported from the lock, pins every dependency to the tested and audited
versions. torch and torchaudio still come from the PyTorch cu126 index set in `pyproject.toml`.

After changing `uv.lock`, export it again. A unit test fails while the two differ.

```
uv export --frozen --no-dev --no-emit-project --no-hashes --format requirements-txt -o constraints.txt
```

## C++ Build Tools

A fresh Windows machine needs the
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
("Desktop development with C++"). The Japanese dependency `mojimoji` 0.0.13 (pulled in by cutlet) has
pre-built wheels only for Python 3.7 to 3.12, and this project needs 3.13 or newer, so it is compiled
from source during install.

## Setup

`audio-tool setup` downloads the pinned models, checks their SHA-256, and checks ffmpeg and Ollama. It downloads
only what is missing, so run it again after an update.

| Model | Size | Used by |
|---|---|---|
| Whisper large-v3 | 3.1 GB | `transcribe` and `decompose-speakers`, with an NVIDIA card |
| Whisper large-v3-turbo | 1.6 GB | the same two, without one |
| `htdemucs` | 84 MB | `transcribe`, for songs |
| `htdemucs_ft-vocals` | 84 MB | `decompose-audio` and `decompose-speakers` |
| Nemotron 3 Diarization | 397 MB | `decompose-speakers` |

Only the Whisper model that suits the PC is downloaded. To use the other one with
`transcribe --whisper-model large-v3`, get it first:

```
audio-tool setup --whisper-model large-v3
```

The models go into `%USERPROFILE%\.cache\audio-tool\models`, or into `models` inside the folder named by
`AUDIO_TOOL_HOME`. `audio-tool setup --verify` checks the files again and downloads
nothing.

Keep ffmpeg updated (`winget upgrade Gyan.FFmpeg`); old builds mis-read some containers.
