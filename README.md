# audio-tool

Offline command-line tools for songs and videos: subtitles in Japanese, Korean, Chinese and English,
and separated vocals and speakers for training voice models.

| Tool | What it does |
|---|---|
| [`transcribe`](src/audio_tool/transcribe/README.md) | Audio or video to subtitles, in the original script and romanized |
| [`translate`](src/audio_tool/translate/README.md) | Subtitles or lyrics to English |
| [`decompose-audio`](src/audio_tool/decompose_audio/README.md) | A song to its vocals and its music |
| [`decompose-speakers`](src/audio_tool/decompose_speakers/README.md) | A conversation to one audio file and one subtitle file per speaker |
| [`decompose-video`](src/audio_tool/decompose_video/README.md) | A video to its audio |

Everything runs on your machine. Only `audio-tool setup` downloads anything.

## Requirements

- Windows 11
- Optional, but much faster: an NVIDIA card with CUDA drivers (developed on an RTX 4090 Laptop, 16 GB). Without
  one, the processor does the work, and speech is recognised with the smaller Whisper large-v3-turbo
- [uv](https://docs.astral.sh/uv/)
- ffmpeg and ffprobe on PATH (`winget install Gyan.FFmpeg`)
- [Ollama](https://ollama.com), for `translate`
- [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with
  "Desktop development with C++", because one dependency is compiled during install

Once installed, `translate` alone needs only Ollama, and `decompose-video` only ffmpeg.

## Install

```
uv tool install . -c constraints.txt
uv tool update-shell         # once, then open a new terminal
audio-tool setup             # downloads the models (about 3.6 GB, or 2.2 GB without a card) and checks ffmpeg and Ollama
ollama pull qwen3.5:9b
```

To update, run the first line again with `--force`, then `audio-tool setup`. More in
[docs/install.md](docs/install.md).

## Usage

```
audio-tool transcribe "song.mp3" --music     # song.ja.srt and song.ja-romaji.srt
audio-tool translate "song.ja.srt" --music   # song.ja-en.srt
audio-tool decompose-audio "song.mp3"        # song.vocals.wav and song.music.wav
audio-tool decompose-speakers "talk.mp3"     # talk.speaker1.wav, talk.speaker1.en.srt, ... and talk.background.wav
audio-tool decompose-video "clip.mp4"        # clip.audio.wav
```

Every tool takes files, patterns such as `"*.mp3"`, or folders (one level deep). Results go next to each
input, or into `--out DIR`. Existing results are skipped unless you pass `--overwrite`, except
English that `translate` could not finish. `--quiet` hides the progress bars.

`audio-tool --help` lists the tools, and `audio-tool <tool> --help` lists a tool's flags.

Exit codes: 0 ok, 1 a file failed, 2 usage or setup problem, 130 interrupted.

## More

- [Lyrics and translation files the tools pick up by name](docs/file-names.md)
- [Importing the subtitles into DaVinci Resolve](docs/resolve.md)
- [Libraries, models and builds](docs/technical-notes.md)
- [Translation quality](docs/translation-quality.md)
- [Specs](docs/superpowers/specs/) and [plans](docs/superpowers/plans/)
