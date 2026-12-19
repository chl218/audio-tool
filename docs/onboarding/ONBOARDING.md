# audio-tool: onboarding guide

> Generated 2026-12-18 from commit `592522431815`. Sources: specs: `docs/superpowers/specs/2026-12-16-offline-subtitle-transcriber-design.md`, `docs/superpowers/specs/2026-12-18-audio-tool-split-design.md`, `docs/superpowers/specs/2026-12-18-decompose-tools-design.md`, `docs/technical-notes.md`, `docs/translation-quality.md`, `docs/file-names.md`, `docs/install.md`, `docs/resolve.md`; code; graphify output (current).

## Contents

- [What the software does](#what-the-software-does)
- [Glossary](#glossary)
- [Get it running](#get-it-running)
- [Architecture](#architecture)
- [Dependencies](#dependencies)
- [Workflows](#workflows)
- [Module reference](#module-reference)
- [Conventions and gotchas](#conventions-and-gotchas)
- [Spec drift and open questions](#spec-drift-and-open-questions)

## What the software does

`audio-tool` is an offline command-line program for songs and videos. It makes subtitles in Japanese, Korean, Chinese and English. It can also split a song into vocals and music, and save the audio of a video. The user is a video editor who imports the subtitles into DaVinci Resolve. All work happens on the local computer, and only `audio-tool setup` downloads files.

A normal run has two commands. Each command reads files and writes new files next to them.

```bash
audio-tool transcribe "song.mp3" --music     # song.ja.srt, song.ja-romaji.srt, song.transcribe-report.txt
audio-tool translate "song.ja.srt" --music   # song.ja-en.srt, song.translate-report.txt
```

During a run, the terminal shows a progress bar for each stage. At the end, it shows a table with the result of each file.

The tools share no state. Files on disk are the only link between them. This idea explains most of the structure.

## Glossary

| Term | Meaning |
|---|---|
| `tool` | One of the four jobs the program can do: `transcribe`, `translate`, `decompose-audio` or `decompose-video`. Each tool has its own folder. |
| `option` | A command-line argument such as `--music`. The help text and some messages call it a flag. |
| `flag` | One entry in a report. It names a place the tool is not sure about. The type is `Flag`. |
| `caption` | One timed piece of text in a subtitle file. The type is `Caption`. |
| `track` | One version of the subtitles: native, romanized or English. Each track is a separate file. |
| `native` | The text in the original script of the song or speech. |
| `romanization` | The native text in Latin letters, for example romaji or pinyin. |
| `SRT` | The main subtitle file format. It holds numbered captions with start and end times. |
| `LRC` | A lyrics file format with a start time for each line. |
| `song mode` | The mode for sung audio. The code calls it `music`. The other mode is `speech`. |
| `stem` | One part of a song after separation, for example the vocals. In path code, `stem` is the file name without its extension. |
| `separation` | The step that splits the vocals from the music. The Demucs model does this. |
| `matching file` | A file next to the input with the same base name, for example `song.lrc`. The code calls it a sidecar. |
| `published file` | Human-made English or romanization that the user supplies. The tools prefer it to generated text. |
| `draft` | English that the model makes first, before the code matches a published file. |
| `stanza` | A group of up to 12 song captions. The code sends each stanza to the model in one request. |
| `stage` | One step of a pipeline for one file, for example `native` or `write`. |
| `pipeline` | The module that runs the stages of one tool for each input file. |
| `job` | The object that holds the state of one input file during a run. The types are `FileJob` and `_Job`. |
| `engine` | An object that holds a loaded model, for example `Transcriber` or `VocalSeparator`. |
| `guard` | The code that drops captions Whisper invents over silence. |
| `onset` | The time when the voice starts again after a quiet part. |
| `alignment` | The step that finds the time of each known lyric line in the audio. |
| `report` | A text file that lists the flags and warnings for one input. |
| `model store` | The local folder that holds the Whisper and Demucs files. |
| `manifest` | The fixed source, revision and SHA-256 values of one model. The type is `Manifest`. |
| `kanagul` | The old name of this project. You can see it in old specs and plans. |

## Get it running

Not run by this guide. The commands come from `README.md` and `docs/install.md`.

You need Windows 11, an NVIDIA GPU with CUDA drivers, `uv`, ffmpeg, Ollama and the Microsoft C++ Build Tools. `translate` needs only Ollama at run time. `decompose-video` needs only ffmpeg at run time.

1. Install the program: `uv tool install . -c constraints.txt`.
2. Add the tool folder to PATH: `uv tool update-shell`. Then open a new terminal.
3. Download the models (about 3 GB) and check the computer: `audio-tool setup`.
4. Get the translation model: `ollama pull qwen3.5:9b`.
5. If you want to use `translate --check`, get the second model: `ollama pull gpt-oss:20b`.
6. To update later, run the first command again with `--force`. Then run `audio-tool setup`.

Note: `uv tool install` does not read `uv.lock`. After you change `uv.lock`, export `constraints.txt` again. The command is in `docs/install.md`.

For tests, the 2026-12-16 plan gives `uv run pytest`. `pyproject.toml` leaves out tests with the marks `gpu`, `ollama`, `e2e` and `network` by default.

## Architecture

The program is one Python package with one folder per tool. `cli.py` reads the first word of the command and starts that tool.

### Packages and how they connect

No tool imports another tool. `common` imports no tool.

```mermaid
flowchart TB
  arch_cli["cli.py<br/>selects the tool"]
  arch_ev["evaluate.py<br/>scores accuracy"]
  arch_tr["transcribe<br/>audio to subtitles"]
  arch_ro["transcribe.romanize<br/>native to Latin"]
  arch_tl["translate<br/>subtitles to English"]
  arch_ds["decompose_audio<br/>song to vocals and music"]
  arch_dv["decompose_video<br/>video to audio"]
  arch_co["common<br/>shared code"]
  arch_cli -->|starts| arch_tr
  arch_cli -->|starts, checks Ollama| arch_tl
  arch_cli -->|starts| arch_ds
  arch_cli -->|starts| arch_dv
  arch_cli -->|parser, models| arch_co
  arch_ev -->|runs tools| arch_cli
  arch_tr -->|romanizes| arch_ro
  arch_tr -->|ffmpeg, Demucs, files| arch_co
  arch_tl -->|files, report| arch_co
  arch_ds -->|batch, Demucs| arch_co
  arch_dv -->|batch, ffmpeg| arch_co
  arch_ro -->|scripts| arch_co
```

Each tool has the same shape. Its `cli` module checks the command line. Its `pipeline` module runs the stages for each file.

| Tool | Input | Output | Needs |
|---|---|---|---|
| `transcribe` | Audio or video, and optional lyrics | Native SRT, romanized SRT and a report | ffmpeg, GPU, Whisper, and Demucs for songs |
| `translate` | SRT, LRC or TXT | English in the same format, and a report | Ollama |
| `decompose-audio` | Audio or video | `song.vocals.wav` and `song.music.wav` | ffmpeg, GPU and Demucs |
| `decompose-video` | Video | `clip.audio.wav` | ffmpeg |

## Dependencies

These are all the direct dependencies in `pyproject.toml`: 16 runtime packages and 2 development packages.

| Package | Role | What it does here |
|---|---|---|
| `faster-whisper` | runtime | Runs the Whisper speech model and finds speech in audio. |
| `stable-ts` | runtime | Wraps `faster-whisper`. Gives word times and aligns lyrics to audio. |
| `demucs` | runtime | Separates vocals from music. The code uses only its model classes. |
| `torch` | runtime | Runs Demucs on the GPU. Its DLL files also serve Whisper. |
| `torchaudio` | runtime | Demucs needs it. No module here imports it. |
| `numpy` | runtime | Does the math on audio samples. |
| `soundfile` | runtime | Reads and writes WAV files in blocks. |
| `cutlet` | runtime | Turns Japanese text into romaji. |
| `fugashi` | runtime | Splits Japanese text into words for `cutlet`. |
| `unidic-lite` | runtime | Supplies the Japanese dictionary for `fugashi`. |
| `pypinyin` | runtime | Turns Mandarin text into pinyin. |
| `pycantonese` | runtime | Turns Cantonese text into Jyutping and Yale. |
| `opencc` | runtime | Changes Simplified Chinese into Traditional Chinese. |
| `httpx` | runtime | Sends requests to Ollama and downloads the Demucs files. |
| `huggingface-hub` | runtime | Downloads the Whisper files during `setup`. |
| `rich` | runtime | Draws the progress bars, tables and help screens. |
| `pytest` | development | Runs the tests. |
| `pip-audit` | development | Finds known security problems in the dependencies. |

Two programs are not Python packages: ffmpeg (with ffprobe) and Ollama. The code starts ffmpeg as a process and calls Ollama over HTTP.

Most modules in the next graph also import `common`. The exceptions are `transcribe.energy`, `decompose_audio.stems` and `translate.ollama_client`. `cli` loads the tool modules by name with `importlib`. It also imports `translate.cli` directly for `setup`.

### Internal imports between modules

The graph leaves out `common`, the `config` modules and the modules inside `romanize`.

```mermaid
flowchart LR
  imports_cli["cli"]
  imports_evaluate["evaluate"]
  imports_transcribe_cli["transcribe.cli"]
  imports_transcribe_pipeline["transcribe.pipeline"]
  imports_transcribe_engine["transcribe.engine"]
  imports_transcribe_energy["transcribe.energy"]
  imports_transcribe_guard["transcribe.guard"]
  imports_transcribe_segment["transcribe.segment"]
  imports_transcribe_timing["transcribe.timing"]
  imports_transcribe_romanize["transcribe.romanize"]
  imports_translate_cli["translate.cli"]
  imports_translate_pipeline["translate.pipeline"]
  imports_translate_documents["translate.documents"]
  imports_translate_published["translate.published"]
  imports_translate_match_translation["translate.match_translation"]
  imports_translate_translator["translate.translator"]
  imports_translate_check["translate.check"]
  imports_translate_ollama_client["translate.ollama_client"]
  imports_decompose_audio_cli["decompose_audio.cli"]
  imports_decompose_audio_pipeline["decompose_audio.pipeline"]
  imports_decompose_audio_stems["decompose_audio.stems"]
  imports_decompose_video_cli["decompose_video.cli"]
  imports_decompose_video_pipeline["decompose_video.pipeline"]
  imports_cli --> imports_transcribe_cli
  imports_cli --> imports_translate_cli
  imports_cli --> imports_translate_ollama_client
  imports_cli --> imports_decompose_audio_cli
  imports_cli --> imports_decompose_video_cli
  imports_evaluate --> imports_cli
  imports_evaluate --> imports_transcribe_romanize
  imports_evaluate --> imports_translate_ollama_client
  imports_transcribe_cli --> imports_transcribe_pipeline
  imports_transcribe_cli --> imports_transcribe_engine
  imports_transcribe_cli --> imports_transcribe_energy
  imports_transcribe_pipeline --> imports_transcribe_engine
  imports_transcribe_pipeline --> imports_transcribe_guard
  imports_transcribe_pipeline --> imports_transcribe_segment
  imports_transcribe_pipeline --> imports_transcribe_timing
  imports_transcribe_pipeline --> imports_transcribe_romanize
  imports_translate_cli --> imports_translate_pipeline
  imports_translate_cli --> imports_translate_ollama_client
  imports_translate_pipeline --> imports_translate_documents
  imports_translate_pipeline --> imports_translate_published
  imports_translate_pipeline --> imports_translate_match_translation
  imports_translate_pipeline --> imports_translate_translator
  imports_translate_pipeline --> imports_translate_check
  imports_translate_pipeline --> imports_translate_ollama_client
  imports_translate_published --> imports_translate_documents
  imports_translate_published --> imports_translate_match_translation
  imports_translate_match_translation --> imports_translate_translator
  imports_translate_match_translation --> imports_translate_ollama_client
  imports_translate_check --> imports_translate_translator
  imports_translate_check --> imports_translate_ollama_client
  imports_translate_translator --> imports_translate_ollama_client
  imports_decompose_audio_cli --> imports_decompose_audio_pipeline
  imports_decompose_audio_pipeline --> imports_decompose_audio_stems
  imports_decompose_video_cli --> imports_decompose_video_pipeline
```

## Workflows

Click a box to see the source of the method. A dashed arrow is a call through a list, a factory or an argument. The text gives the reason.

`audio-tool transcribe` runs when a user wants subtitles from audio or video. It makes the native and romanized tracks.

### Workflow: audio-tool transcribe

The numbers show the order of the stages. Stage 2, `_stage_audio`, calls ffmpeg and is not in the diagram.

```mermaid
flowchart TB
  wf_transcribe_main["cli.main"]
  wf_transcribe_rt["cli._run_tool"]
  wf_transcribe_crun["transcribe.cli.run"]
  wf_transcribe_prun["pipeline.run"]
  wf_transcribe_stages["_run_stages"]
  wf_transcribe_prep["_stage_prepare"]
  wf_transcribe_sep["_stage_separate"]
  wf_transcribe_demucs["VocalSeparator.separate"]
  wf_transcribe_native["_stage_native"]
  wf_transcribe_lyr["_lyric_captions"]
  wf_transcribe_tra["_transcribed_captions"]
  wf_transcribe_whisper["Transcriber.transcribe"]
  wf_transcribe_guard["apply_guard"]
  wf_transcribe_roman["_stage_roman"]
  wf_transcribe_write["_stage_write"]
  wf_transcribe_main -->|calls| wf_transcribe_rt
  wf_transcribe_rt -.->|starts| wf_transcribe_crun
  wf_transcribe_crun -->|calls| wf_transcribe_prun
  wf_transcribe_prun -->|each file| wf_transcribe_stages
  wf_transcribe_stages -.->|1| wf_transcribe_prep
  wf_transcribe_stages -.->|3| wf_transcribe_sep
  wf_transcribe_stages -.->|4| wf_transcribe_native
  wf_transcribe_stages -.->|5| wf_transcribe_roman
  wf_transcribe_stages -.->|6| wf_transcribe_write
  wf_transcribe_sep -.->|song mode| wf_transcribe_demucs
  wf_transcribe_native -->|with lyrics| wf_transcribe_lyr
  wf_transcribe_native -->|no lyrics| wf_transcribe_tra
  wf_transcribe_tra -.->|calls| wf_transcribe_whisper
  wf_transcribe_tra -->|song mode| wf_transcribe_guard
  classDef entry stroke-width:3px
  class wf_transcribe_main entry
```

| Step | Method | Location | What it does | Check |
|---|---|---|---|---|
| 1 | `main` | [`src/audio_tool/cli.py:166`](../../src/audio_tool/cli.py#L166) | Reads the first word and selects the tool. Changes a `UsageError` into exit code 2. | entry point |
| 2 | `_run_tool` | [`src/audio_tool/cli.py:72`](../../src/audio_tool/cli.py#L72) | Refuses options of other tools, then loads the tool module and starts it. | proven (AST graph) |
| 3 | `run` | [`src/audio_tool/transcribe/cli.py:130`](../../src/audio_tool/transcribe/cli.py#L130) | Checks the options, the inputs, ffmpeg and the model files. Then it starts the pipeline with `_build_engines`. | unverified |
| 4 | `run` | [`src/audio_tool/transcribe/pipeline.py:582`](../../src/audio_tool/transcribe/pipeline.py#L582) | Makes one job per input and runs the jobs in order. Closes the engines at the end. | proven (AST graph) |
| 5 | `_run_stages` | [`src/audio_tool/transcribe/pipeline.py:560`](../../src/audio_tool/transcribe/pipeline.py#L560) | Runs `prepare`, `audio`, `separate`, `native`, `roman` and `write`. An exception fails this file only. | proven (AST graph) |
| 6 | `_stage_prepare` | [`src/audio_tool/transcribe/pipeline.py:322`](../../src/audio_tool/transcribe/pipeline.py#L322) | Skips the file if outputs exist. Finds matching files, reads the lyrics and sets song mode. | unverified |
| 7 | `_stage_separate` | [`src/audio_tool/transcribe/pipeline.py:372`](../../src/audio_tool/transcribe/pipeline.py#L372) | Runs in song mode only. Makes a 16 kHz vocals file and measures its energy. | unverified |
| 8 | `_stage_native` | [`src/audio_tool/transcribe/pipeline.py:441`](../../src/audio_tool/transcribe/pipeline.py#L441) | Makes the native captions and writes the native SRT. `apply_timing_rules` sets the final times. | unverified |
| 9 | `_stage_roman` | [`src/audio_tool/transcribe/pipeline.py:474`](../../src/audio_tool/transcribe/pipeline.py#L474) | Uses published romanization where it exists. Calls `romanize` for the other lines. Writes the romanized SRT. | unverified |
| 10 | `_stage_write` | [`src/audio_tool/transcribe/pipeline.py:514`](../../src/audio_tool/transcribe/pipeline.py#L514) | Warns about unused or old English files. Writes the report. | unverified |
| 11 | `VocalSeparator.separate` | [`src/audio_tool/common/separate.py:126`](../../src/audio_tool/common/separate.py#L126) | Runs the Demucs model in blocks of 5 minutes and writes the vocals. | unverified |
| 12 | `_lyric_captions` | [`src/audio_tool/transcribe/pipeline.py:384`](../../src/audio_tool/transcribe/pipeline.py#L384) | Makes one caption per lyric line. Times come from the LRC, or from `Transcriber.align`. | proven (AST graph) |
| 13 | `_transcribed_captions` | [`src/audio_tool/transcribe/pipeline.py:408`](../../src/audio_tool/transcribe/pipeline.py#L408) | Detects the language, transcribes the audio and groups the words into captions. Runs when there are no lyrics. | proven (AST graph) |
| 14 | `Transcriber.transcribe` | [`src/audio_tool/transcribe/engine.py:305`](../../src/audio_tool/transcribe/engine.py#L305) | Runs Whisper on the audio. | unverified |
| 15 | `apply_guard` | [`src/audio_tool/transcribe/guard.py:33`](../../src/audio_tool/transcribe/guard.py#L33) | Drops captions where the vocals are almost silent. Adds a flag for each one. | proven (AST graph) |

`audio-tool translate` runs when a user wants English from an SRT, LRC or TXT file. The input can come from `transcribe` or from another source.

### Workflow: audio-tool translate

`_lyric_english` also runs when there is no published file.

```mermaid
flowchart TB
  wf_translate_main["cli.main"]
  wf_translate_rt["cli._run_tool"]
  wf_translate_crun["translate.cli.run"]
  wf_translate_prun["pipeline.run"]
  wf_translate_stages["_run_stages"]
  wf_translate_read["_stage_read"]
  wf_translate_doc["read_document"]
  wf_translate_eng["_stage_english"]
  wf_translate_lyr["_lyric_english"]
  wf_translate_mat["_matched_english"]
  wf_translate_tc["translate_captions"]
  wf_translate_mp["match_published"]
  wf_translate_chat["OllamaClient.chat_json"]
  wf_translate_check["_stage_check"]
  wf_translate_write["_stage_write"]
  wf_translate_main -->|calls| wf_translate_rt
  wf_translate_rt -.->|starts| wf_translate_crun
  wf_translate_crun -->|calls| wf_translate_prun
  wf_translate_prun -->|each file| wf_translate_stages
  wf_translate_stages -.->|1| wf_translate_read
  wf_translate_stages -.->|2| wf_translate_eng
  wf_translate_stages -.->|3, optional| wf_translate_check
  wf_translate_stages -.->|last| wf_translate_write
  wf_translate_read -->|calls| wf_translate_doc
  wf_translate_eng -->|lyric lines| wf_translate_lyr
  wf_translate_eng -->|other captions| wf_translate_mat
  wf_translate_lyr -->|calls| wf_translate_tc
  wf_translate_mat -->|1: drafts| wf_translate_tc
  wf_translate_mat -->|2: match| wf_translate_mp
  wf_translate_tc -.->|requests| wf_translate_chat
  wf_translate_mp -.->|requests| wf_translate_chat
  classDef entry stroke-width:3px
  class wf_translate_main entry
```

| Step | Method | Location | What it does | Check |
|---|---|---|---|---|
| 1 | `main` | [`src/audio_tool/cli.py:166`](../../src/audio_tool/cli.py#L166) | Reads the first word and selects the tool. | entry point |
| 2 | `_run_tool` | [`src/audio_tool/cli.py:72`](../../src/audio_tool/cli.py#L72) | Refuses options of other tools, then loads the tool module and starts it. | proven (AST graph) |
| 3 | `run` | [`src/audio_tool/translate/cli.py:117`](../../src/audio_tool/translate/cli.py#L117) | Checks the inputs. Checks that Ollama runs and has the models. Then it starts the pipeline. | unverified |
| 4 | `run` | [`src/audio_tool/translate/pipeline.py:337`](../../src/audio_tool/translate/pipeline.py#L337) | Runs each file. With `--check`, it translates all files first, unloads the model, then checks all files. | proven (AST graph) |
| 5 | `_run_stages` | [`src/audio_tool/translate/pipeline.py:304`](../../src/audio_tool/translate/pipeline.py#L304) | Runs the stages it receives. An exception fails this file only. | proven (AST graph) |
| 6 | `_stage_read` | [`src/audio_tool/translate/pipeline.py:153`](../../src/audio_tool/translate/pipeline.py#L153) | Reads the file. Skips English inputs and finished outputs. Redoes English that Ollama did not finish. | unverified |
| 7 | `_stage_english` | [`src/audio_tool/translate/pipeline.py:231`](../../src/audio_tool/translate/pipeline.py#L231) | Looks for published English with `find_published`. Makes the English and writes the output file. | unverified |
| 8 | `_stage_check` | [`src/audio_tool/translate/pipeline.py:260`](../../src/audio_tool/translate/pipeline.py#L260) | Runs only with `--check`. A second model adds flags. It never changes the English. | unverified |
| 9 | `_stage_write` | [`src/audio_tool/translate/pipeline.py:274`](../../src/audio_tool/translate/pipeline.py#L274) | Writes the report. Marks an unfinished file so that the next run redoes it. | unverified |
| 10 | `read_document` | [`src/audio_tool/translate/documents.py:109`](../../src/audio_tool/translate/documents.py#L109) | Reads an SRT, LRC or TXT file. Finds the language and the mode. | proven (AST graph) |
| 11 | `_lyric_english` | [`src/audio_tool/translate/pipeline.py:172`](../../src/audio_tool/translate/pipeline.py#L172) | Pairs published lines with lyric lines. The model translates the other lines. | proven (AST graph) |
| 12 | `_matched_english` | [`src/audio_tool/translate/pipeline.py:203`](../../src/audio_tool/translate/pipeline.py#L203) | Makes a draft of each caption, then matches the published lines to the captions. | proven (AST graph) |
| 13 | `translate_captions` | [`src/audio_tool/translate/translator.py:266`](../../src/audio_tool/translate/translator.py#L266) | Splits captions into groups, sends them to the model and checks each reply. | proven (AST graph) |
| 14 | `match_published` | [`src/audio_tool/translate/match_translation.py:187`](../../src/audio_tool/translate/match_translation.py#L187) | Finds the published line for each caption. Matches must go forward through the file. | proven (AST graph) |
| 15 | `OllamaClient.chat_json` | [`src/audio_tool/translate/ollama_client.py:54`](../../src/audio_tool/translate/ollama_client.py#L54) | Sends one chat request to Ollama. | unverified |

`audio-tool decompose-audio` runs when a user wants the vocals and the music as separate files. It shows the batch runner that both decompose tools use.

### Workflow: audio-tool decompose-audio

`decompose-video` uses the same `run_batch`, `finished_file` and `extract_checked`.

```mermaid
flowchart TB
  wf_decompose_main["cli.main"]
  wf_decompose_rt["cli._run_tool"]
  wf_decompose_crun["decompose_audio.cli.run"]
  wf_decompose_inp["_inputs"]
  wf_decompose_exp["expand_inputs"]
  wf_decompose_prun["pipeline.run"]
  wf_decompose_batch["run_batch"]
  wf_decompose_split["run.split"]
  wf_decompose_ext["extract_checked"]
  wf_decompose_dec["_decode"]
  wf_decompose_sep["VocalSeparator.separate"]
  wf_decompose_wv["VocalSeparator._write_vocals"]
  wf_decompose_save["save_stems"]
  wf_decompose_fin["finished_file"]
  wf_decompose_main -->|calls| wf_decompose_rt
  wf_decompose_rt -.->|starts| wf_decompose_crun
  wf_decompose_crun -->|1| wf_decompose_inp
  wf_decompose_inp -->|calls| wf_decompose_exp
  wf_decompose_crun -->|2| wf_decompose_prun
  wf_decompose_prun -->|calls| wf_decompose_batch
  wf_decompose_batch -.->|each song| wf_decompose_split
  wf_decompose_split -->|1| wf_decompose_ext
  wf_decompose_ext -->|calls| wf_decompose_dec
  wf_decompose_split -.->|2| wf_decompose_sep
  wf_decompose_sep -->|calls| wf_decompose_wv
  wf_decompose_split -->|3| wf_decompose_fin
  wf_decompose_split -->|4| wf_decompose_save
  classDef entry stroke-width:3px
  class wf_decompose_main entry
```

| Step | Method | Location | What it does | Check |
|---|---|---|---|---|
| 1 | `main` | [`src/audio_tool/cli.py:166`](../../src/audio_tool/cli.py#L166) | Reads the first word and selects the tool. | entry point |
| 2 | `_run_tool` | [`src/audio_tool/cli.py:72`](../../src/audio_tool/cli.py#L72) | Refuses options of other tools, then loads the tool module and starts it. | proven (AST graph) |
| 3 | `run` | [`src/audio_tool/decompose_audio/cli.py:64`](../../src/audio_tool/decompose_audio/cli.py#L64) | Checks ffmpeg and the vocals model. Then it starts the pipeline. | unverified |
| 4 | `_inputs` | [`src/audio_tool/decompose_audio/cli.py:46`](../../src/audio_tool/decompose_audio/cli.py#L46) | Turns the file arguments into input paths. Raises `UsageError` if there are none. | proven (AST graph) |
| 5 | `run` | [`src/audio_tool/decompose_audio/pipeline.py:54`](../../src/audio_tool/decompose_audio/pipeline.py#L54) | Defines the work for one song and gives it to the batch runner. Closes the engine at the end. | proven (AST graph) |
| 6 | `expand_inputs` | [`src/audio_tool/common/sources.py:89`](../../src/audio_tool/common/sources.py#L89) | Expands files, folders and patterns. `SONG_INPUTS` sets which files the tool takes. | proven (AST graph) |
| 7 | `run_batch` | [`src/audio_tool/common/batch.py:37`](../../src/audio_tool/common/batch.py#L37) | Calculates the output names and skips existing files. Calls the work function for each input. | proven (AST graph) |
| 8 | `run.split` | [`src/audio_tool/decompose_audio/pipeline.py:59`](../../src/audio_tool/decompose_audio/pipeline.py#L59) | Does the work for one song: extract, separate and save. Refuses songs longer than 3 h 22 min. | unverified |
| 9 | `extract_checked` | [`src/audio_tool/common/audio.py:126`](../../src/audio_tool/common/audio.py#L126) | Decodes the audio with ffmpeg. Warns if the file looks damaged. | proven (AST graph) |
| 10 | `VocalSeparator.separate` | [`src/audio_tool/common/separate.py:126`](../../src/audio_tool/common/separate.py#L126) | Checks the audio format, sets the random seed and starts the separation. | unverified |
| 11 | `finished_file` | [`src/audio_tool/common/batch.py:14`](../../src/audio_tool/common/batch.py#L14) | Gives a temporary path next to the output. Renames it only when the work is complete. | proven (AST graph) |
| 12 | `save_stems` | [`src/audio_tool/decompose_audio/stems.py:18`](../../src/audio_tool/decompose_audio/stems.py#L18) | Writes the vocals, and the song minus the vocals. Turns both down by the same gain if one is too loud. | proven (AST graph) |
| 13 | `_decode` | [`src/audio_tool/common/audio.py:81`](../../src/audio_tool/common/audio.py#L81) | Starts ffmpeg with an argument list and reads its errors. | proven (AST graph) |
| 14 | `VocalSeparator._write_vocals` | [`src/audio_tool/common/separate.py:157`](../../src/audio_tool/common/separate.py#L157) | Runs the Demucs model block by block, so that memory use does not grow. | proven (AST graph) |

`audio-tool setup` runs once after the installation and again after an update. It is the only command that downloads models.

### Workflow: audio-tool setup

With `--verify`, the command checks the files and downloads nothing.

```mermaid
flowchart TB
  wf_setup_main["cli.main"]
  wf_setup_setup["cli._setup"]
  wf_setup_ff["ffmpeg_problem"]
  wf_setup_ver["model_store.verify"]
  wf_setup_sha["_sha256"]
  wf_setup_dl["model_store.download"]
  wf_setup_hf["_snapshot_download"]
  wf_setup_url["_download_url"]
  wf_setup_oc["ollama_client"]
  wf_setup_lm["OllamaClient.list_models"]
  wf_setup_has["has_model"]
  wf_setup_main -->|calls| wf_setup_setup
  wf_setup_setup -->|1| wf_setup_ff
  wf_setup_setup -->|2: each model| wf_setup_ver
  wf_setup_ver -->|calls| wf_setup_sha
  wf_setup_setup -->|3: if not valid| wf_setup_dl
  wf_setup_dl -->|kind hf| wf_setup_hf
  wf_setup_dl -->|kind url| wf_setup_url
  wf_setup_dl -->|checks again| wf_setup_ver
  wf_setup_setup -->|4| wf_setup_oc
  wf_setup_setup -->|5| wf_setup_lm
  wf_setup_setup -->|6| wf_setup_has
  classDef entry stroke-width:3px
  class wf_setup_main entry
```

| Step | Method | Location | What it does | Check |
|---|---|---|---|---|
| 1 | `main` | [`src/audio_tool/cli.py:166`](../../src/audio_tool/cli.py#L166) | Reads the first word. The word `setup` starts this workflow. | entry point |
| 2 | `_setup` | [`src/audio_tool/cli.py:101`](../../src/audio_tool/cli.py#L101) | Checks ffmpeg, each model and Ollama. Counts the problems and returns exit code 2 if there are any. | proven (AST graph) |
| 3 | `ffmpeg_problem` | [`src/audio_tool/common/preflight.py:20`](../../src/audio_tool/common/preflight.py#L20) | Checks that `ffmpeg` and `ffprobe` are on PATH. | proven (AST graph) |
| 4 | `verify` | [`src/audio_tool/common/model_store.py:91`](../../src/audio_tool/common/model_store.py#L91) | Compares each model file with its SHA-256 value. | proven (AST graph) |
| 5 | `download` | [`src/audio_tool/common/model_store.py:141`](../../src/audio_tool/common/model_store.py#L141) | Gets one model, then verifies it. Deletes files that do not match. | proven (AST graph) |
| 6 | `ollama_client` | [`src/audio_tool/translate/cli.py:95`](../../src/audio_tool/translate/cli.py#L95) | Makes the Ollama client. | proven (AST graph) |
| 7 | `OllamaClient.list_models` | [`src/audio_tool/translate/ollama_client.py:46`](../../src/audio_tool/translate/ollama_client.py#L46) | Asks Ollama for its installed models. | proven (code) |
| 8 | `has_model` | [`src/audio_tool/translate/cli.py:99`](../../src/audio_tool/translate/cli.py#L99) | Checks if one model name is in the list. | proven (AST graph) |
| 9 | `_sha256` | [`src/audio_tool/common/model_store.py:83`](../../src/audio_tool/common/model_store.py#L83) | Calculates the SHA-256 of one file in pieces of 1 MB. | proven (AST graph) |
| 10 | `_snapshot_download` | [`src/audio_tool/common/model_store.py:108`](../../src/audio_tool/common/model_store.py#L108) | Downloads the Whisper files from Hugging Face at a fixed revision. | proven (AST graph) |
| 11 | `_download_url` | [`src/audio_tool/common/model_store.py:114`](../../src/audio_tool/common/model_store.py#L114) | Downloads one Demucs file over HTTPS. Renames it only if the SHA-256 is correct. | proven (AST graph) |

## Module reference

### `cli` (src/audio_tool/cli.py)

Holds the entry point. It selects the tool and runs `setup`.

| Symbol | What it does |
|---|---|
| `main` | Runs the command line and returns the exit code. |
| `TOOLS` | Lists the tools. Each entry has a name, a summary and a module. |
| `Tool` | Describes one tool. |

**Change here when:** you add a tool or change `setup`.

### `common` (src/audio_tool/common)

Holds the code that more than one tool uses. It never imports a tool.

| Symbol | What it does |
|---|---|
| `Caption` | Holds the start, end and text of one caption. Most modules use it. |
| `expand_inputs` | Turns files, folders and patterns into input paths. |
| `find_sidecars` | Finds the matching files of an input. |
| `write_report` | Writes the report of one input. |
| `run_batch` | Runs one job per file for the decompose tools. |
| `VocalSeparator` | Holds the Demucs model. |

**Change here when:** you change something that two or more tools need.

### `transcribe` (src/audio_tool/transcribe)

Turns audio or video into native and romanized subtitles.

| Symbol | What it does |
|---|---|
| `pipeline.run` | Runs the six stages for each file. |
| `Engines` | Holds the factories for the models, so that tests can use fakes. |
| `Transcriber` | Holds the Whisper model. Detects the language, transcribes and aligns. |
| `group_words` | Groups words into captions. |
| `apply_timing_rules` | Sets the final caption times. |
| `apply_guard` | Drops captions over silence. |

**Change here when:** you change how captions get their text or their times.

### `transcribe.romanize` (src/audio_tool/transcribe/romanize)

Turns native text into Latin letters. Each language has its own module.

| Symbol | What it does |
|---|---|
| `romanize` | Selects the language module. Returns the text and the unknown characters. |
| `romaji` | Romanizes Japanese. |
| `romanize_korean` | Romanizes Korean. |
| `pinyin` | Romanizes Mandarin. |
| `cantonese` | Romanizes Cantonese. |

**Change here when:** you fix a wrong reading or add a language.

### `translate` (src/audio_tool/translate)

Turns subtitles or lyrics into English with a local Ollama model.

| Symbol | What it does |
|---|---|
| `pipeline.run` | Runs the stages for each file. |
| `read_document` | Reads the input into a `Document`. |
| `translate_captions` | Translates captions in groups. Its module also holds the prompts. |
| `match_published` | Matches published English to captions. |
| `check_translations` | Asks a second model to check the English. |
| `OllamaClient` | Sends the HTTP requests to Ollama. |

**Change here when:** you change a prompt, a model default or the use of published English.

### `decompose_audio` (src/audio_tool/decompose_audio)

Splits a song into its vocals and its music.

| Symbol | What it does |
|---|---|
| `pipeline.run` | Extracts, separates and saves each song. |
| `Separator` | Describes the methods that a separation model must have. |
| `save_stems` | Writes the two output files. |

**Change here when:** you change the separation model or the output format.

### `decompose_video` (src/audio_tool/decompose_video)

Saves the first audio track of a video as a WAV file. It is the smallest tool, so read it first.

| Symbol | What it does |
|---|---|
| `cli.run` | Checks the command line and starts the pipeline. |
| `pipeline.run` | Extracts the audio of each video. |

**Change here when:** you change how the program saves the audio of a video.

### `evaluate` (src/audio_tool/evaluate.py)

Scores the output against reference songs. `scripts/evaluate.py` uses it, for development only.

| Symbol | What it does |
|---|---|
| `run_song` | Transcribes, translates and scores one song. |
| `SongResult` | Holds all scores of one song. |
| `format_result` | Makes the text report of one song. |

**Change here when:** you change how the project measures accuracy.

The `common` package has many small modules. This table shows where to look.

| Module in `common` | What it holds |
|---|---|
| `models.py` | The shared types: `Word`, `Caption`, `Flag`, `FlagReason`, `TrackKind` and `Lang`. |
| `sources.py` | Input rules, matching files, and the readers for TXT files. |
| `srt.py`, `lrc.py` | The readers and writers for SRT and LRC files. |
| `text.py`, `scripts.py` | Line wrapping, text comparison and language detection from text. |
| `pairing.py`, `naming.py` | Line pairing by native text, and the rules for file names. |
| `audio.py` | The ffmpeg and ffprobe calls. |
| `separate.py`, `gpu.py` | The Demucs model and the search path for CUDA DLL files. |
| `model_store.py`, `preflight.py` | The model manifests and downloads, and the checks before a run. |
| `batch.py` | The batch runner and safe file writing for the decompose tools. |
| `progress.py`, `report.py` | The terminal display and the report file. |
| `cli_support.py`, `help.py` | Exit codes, the argument parser and the help screens. |
| `config.py` | Shared constants and the model folder. |

## Conventions and gotchas

Structure:

- A tool is a folder with a `cli` module. The module must have `build_parser()` and `run(argv)`. Add one entry to `TOOLS` in `cli.py`.
- A tool must not import another tool. `common` must not import a tool. Only `cli.py` and `evaluate.py` can use more than one tool.
- There are no circular imports.
- Modules import heavy libraries inside functions. This keeps `--help` fast and keeps `translate` free of `torch`.
- The pipelines receive their models, the Ollama client and the display as arguments. Tests can then use fakes.
- Each `config.py` holds the constants of its package. Comments give the reason for many values.

Errors and exit codes:

- A wrong command line raises `UsageError`. `main` prints it and returns 2.
- An exception in a stage fails that file only. The run continues with the next file.
- Exit code 0 means ok. Exit code 1 means that a file failed. Exit code 2 means a usage or setup problem. Exit code 130 means that the user stopped the run.
- When a tool is not sure, it adds a `Flag` to the report. It never puts a warning inside an SRT.
- A failed translation becomes `[translation failed]` in the output. The caption count stays the same.

Data and files:

- Outputs go next to the input, or into `--out`. The tools skip existing outputs unless you give `--overwrite`.
- Temporary audio goes into a system temporary folder with the prefix `audio-tool-`.
- Models live in `~/.cache/audio-tool/models`. `AUDIO_TOOL_HOME` changes this place.
- SRT files use UTF-8 without a BOM and CRLF line ends.
- The code treats model replies as unsafe text. It parses them as JSON and checks each item.

Surprises:

- `transcribe` adds 01:00:00 to all SRT times, because a Resolve timeline starts there. Use `--timeline-start 0` for times from zero.
- The report of `transcribe` uses times relative to the audio, without that offset.
- `translate` reads an SRT as speech, unless you give `--music` or its lyrics are next to it.
- `Transcriber` always loads `whisper-large-v3`. The `--whisper-model` value reaches only a check and the report. To add a model, change `engine.py` too.
- The models run on `cuda` by default, and no option changes this. There is no CPU fallback.
- Two Demucs models exist. `transcribe` uses `htdemucs` and `decompose-audio` uses `htdemucs_ft-vocals`.
- `japanese.py` imports `jaconv`, but `pyproject.toml` does not list it. It arrives with `cutlet`.
- `finished_file` protects the WAV outputs of the decompose tools. SRT files and reports do not use it.

## Spec drift and open questions

The 2026-12-16 spec uses the old name `kanagul`. Its header says that a newer spec replaces its commands, report names and structure. The table lists the other differences.

| Document | What it says | What the code does |
|---|---|---|
| 2026-12-16 spec, "Who and where" | SRT times start at 0, and no offset option is necessary. | `--timeline-start` exists, and its default adds 01:00:00. |
| 2026-12-16 spec, "Security" | Normal runs check only that the model files are present. | Each run also calculates the SHA-256 when an engine starts (`ensure_present`). |
| 2026-12-16 spec, "Translation check" | The check sends captions in batches with context. | `check.py` sends no context lines. Songs go by stanza. |
| 2026-12-18 split spec, "Inputs and outputs" | `translate` skips an existing output unless the user gives `--overwrite`. | It also redoes English that Ollama did not finish, if nobody changed it. `README.md` is correct. |
| 2026-12-18 split spec, "Layout" | The ffmpeg, GPU, model store and separation code is in `transcribe/`. | It is in `common/`. The decompose spec explains this move. |
| `progress.py`, text of `UiLike` | With two phases, all `file_start` calls come first. | `translate --check` calls `file_start` before it translates each file. |
| `progress.py`, first lines | The `UiLike` protocol is in `pipeline.py`. | It is in `progress.py`. |
| `src/audio_tool/__init__.py` and `pyproject.toml` | The program makes subtitles and translations. | It also has two decompose tools. |

Open questions:

- Is `--whisper-model` for later use? Today it accepts only `large-v3`.
- `MAX_EARLY_S` in `transcribe/config.py` has no use in the code. Only a comment in `timing.py` names it.
- `README.md` and `docs/install.md` do not say how to set up a development copy or run the tests.
