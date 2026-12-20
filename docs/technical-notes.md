# Technical notes

The tools share no state. Files on disk are the only thing passed from one to the other.

For speech, `transcribe` uses voice activity detection (VAD) to find the spoken parts. For songs it works on
the vocals that Demucs isolates, and a guard drops text that Whisper reports over silence.

## Media formats

ffmpeg goes by a file's content, not its name. A playlist named `song.mp3` could make it open another file or a
network share, and Windows signs in to a share as the user. So `common/audio.py` gives ffmpeg and ffprobe a list of
the formats they may read. The list leaves out every format that names other files (`dash`, `hls`, `concat`, `imf`, `sdp`).
A file in a format not on the list is refused.

## Romanization libraries

- **Chinese:**
  - `opencc` 1.4.x (official wheels for Windows and Python 3.13) converts to Traditional with
    the `s2twp` and `s2hk` configurations.
  - `pypinyin` gives Mandarin pinyin with tone marks, one syllable per character.
  - `pycantonese` gives Cantonese Jyutping, which audio-tool turns into Yale (macron for tone 1,
    `h` for the low register). Its data ships inside the package, so it needs no download.
  - Characters with no reading stay as they are and are flagged in the report.
- **Japanese:** cutlet + fugashi + unidic-lite (modified Hepburn, with macrons added by audio-tool).
- **Korean:** an in-repo rule set (`src/audio_tool/transcribe/romanize/korean_rules.py`) applies the
  pronunciation changes (liaison, nasalization, palatalization, ㅎ aspiration and dropping,
  ㄹ nasalization and lateralization), then a Revised Romanization table. It needs no extra
  dependency. Candidates tried first and rejected:
  - `korean-romanizer` 0.28.0: wrong output for 같이, 감사합니다 and 국물 (gati, gamsahapnida,
    gukmul), and it is GPLv3.
  - `g2pk2` 0.0.3: not offline. It downloads the NLTK `cmudict` corpus on import and
    pip-installs `python-mecab-ko` the first time it is used.

## Card or processor

`common/gpu.py` asks PyTorch once whether it can use an NVIDIA card. Every model then runs there, or else on the
processor. Whisper runs large-v3 in `float16` on the card, and large-v3-turbo in `int8` on the processor
([`dropbox-dash/faster-whisper-large-v3-turbo`](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo), MIT).

## Finding speakers

- **Model:** [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization), licence OpenMDW
  1.1; its model card says it is ready for commercial use. It is loaded through `transformers` from the pinned
  `safetensors` file, without remote code and without the network. NVIDIA lists only Linux as supported; it was tested here
  on Windows 11.
- It listens to the original recording, not the separated voices. On the test recording that found the voices better
  (6 voices instead of 7).
- On that recording the card and the processor gave exactly the same turns.
- `decompose_speakers/diarize.py` is the only file that knows the model, so another one can take its place.

## PyTorch build

torch 2.13.0+cu126 from the PyTorch cu126 index (CUDA 12.x, so CTranslate2 finds the cuBLAS 12 and
cuDNN 9 DLLs in torch/lib). 2.13 is the first release that fixes PYSEC-2025-194. There is no
cu128 or cu129 build of torch 2.13 for Windows, and cu130 would ship cuBLAS 13 and break Whisper.
torchaudio has no 2.13 Windows build, so 2.11.0+cu126 is used (audio-tool needs only what Demucs does).

## Vocal separation

- **Separator:** `demucs` 4.1.0 from PyPI (Meta's package; it resolves cleanly against
  Python 3.13 and the CUDA torch 2.13 build, so no fork is needed). On Intel macOS the
  lock falls back to demucs 4.0.1, because 4.1.0 needs numpy < 2 there; that platform is
  not supported anyway.
- Only the model code (`demucs.htdemucs`, `demucs.apply`) is used. `demucs.pretrained`
  downloads from the internet and is never called. audio-tool loads its pinned
  checkpoints (SHA-256 checked) from the model store
  with `torch.load(weights_only=True)`, allowlisting only `HTDemucs`, `fractions.Fraction`
  (its `segment` argument) and the numpy scalar / float64 dtype entries that rebuild the
  numbers in the checkpoints' saved metrics. It never uses `weights_only=False`.
- Two models, both from Meta's Demucs:

  | Model | Used by | Why |
  |---|---|---|
  | `htdemucs` (`955717e8-8726e21a.th`) | `transcribe` | its captions and thresholds were tuned with it |
  | `htdemucs_ft-vocals` (`04573f0d-f3cf25b2.th`) | `decompose-audio`, `decompose-speakers` | cleaner vocals; it is the one model of the `htdemucs_ft` set that makes the vocals, so the other three are not needed |

  Demucs' code is MIT licensed. No licence was found for its trained models, so check before using
  them, or a voice model trained on their output, commercially. The rights to the songs are separate again.
- Separation streams the input in 5-minute blocks (with 10 s of context each side), and
  Demucs runs its own ~8 s chunks on the GPU, so memory does not grow with the length.
  Measured on the RTX 4090 Laptop: about 550 MB peak VRAM, 30 s of audio in about 1 s, and a
  1 h file in about 75 s with a host peak working set of about 2.9 GB. `decompose-audio` takes about 7 s
  for a 4-minute song.

