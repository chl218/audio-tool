# decompose-speakers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `audio-tool decompose-speakers talk.mp3` writes one `.wav` and one `.srt` per speaker, plus the background, on PCs with and without an NVIDIA card.

**Architecture:** A new tool folder `decompose_speakers/` with four small parts: find who speaks when (NVIDIA's model), plan the cuts (pure functions), write the audio, and a pipeline that joins them. The speech engine and caption code move from `transcribe/` to `common/`, which also learns to pick between the card and the processor. A second batch runner publishes a recording's files all at once.

**Tech Stack:** Python 3.13, `transformers` (Nemotron 3 Diarization), Demucs, faster-whisper through stable-ts, numpy, soundfile, ffmpeg, pytest, uv.

**Spec:** [docs/superpowers/specs/2026-12-19-decompose-speakers-design.md](../specs/2026-12-19-decompose-speakers-design.md)

## Global Constraints

- Python 3.13 or newer. The only new dependency is `transformers>=5.27.1`. No already locked package changes version.
- Speakers are found with NVIDIA's model only. At most 8 speakers.
- A voice counts with at least 2 seconds of speech. Where people overlap, every speaker file is silent.
- Speaker and background files: 16-bit, 44.1 kHz, stereo, exactly as long as the recording.
- Recordings over 3 h 22 min are refused.
- Only `audio-tool setup` uses the network. Every model is pinned by revision and SHA-256. No remote code; `safetensors` only.
- With an NVIDIA card, `transcribe` and `decompose-audio` behave exactly as before.
- Tools never import each other. torch, transformers, faster-whisper, demucs, numpy and soundfile are imported inside functions, never at the top of a module.
- Exit codes: 0 ok, 1 a file failed, 2 usage or setup problem, 130 interrupted.
- Commit messages hold only their own content: no co-author trailer and no AI attribution.
- Nothing from `samples/` and no separated audio is ever committed.

## Review Focus

Cases the spec implies but does not spell out, most likely first. Each has a test in the task named.

1. An old output is open in another program during `--overwrite`, which blocks replacing it on Windows: the recording fails, the message names the file, and all old files are still there (Task 6).
2. A PC without a card and `transcribe --whisper-model large-v3`: the message must give a command that really fetches that model (Task 2).
3. A speaker in whose file Whisper recognises no words, such as someone only laughing: the `.wav` is kept, no empty `.srt` is written, and the summary says so (Task 7).
4. `talk.mp3` and `talk.wav` in one `--overwrite` run: the second fails instead of replacing the first one's files (Task 6).
5. A second run with another `--lang`: the `.en.srt` files of the first run do not stay beside the new `.ja.srt` files (Task 7).

## Before Task 1

- [ ] The working tree holds an unrelated, finished change (`translate` uses Qwen only) in files this plan also edits. Have the user decide whether to commit it. Do not start on top of it uncommitted.
- [ ] Create the branch: `git switch -c decompose-speakers`
- [ ] Make a test environment. On a PC without an NVIDIA card do not use `uv run` or `uv sync`, which fetch the 2.6 GB CUDA build:

```bash
uv venv .venv --python 3.13
sed 's/+cu126/+cpu/' constraints.txt > .venv/constraints-cpu.txt
uv pip install --python .venv -e . pytest pip-audit -c .venv/constraints-cpu.txt --no-sources --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/Scripts/python -m pytest -q
```

Expected: everything passes except `test_install_constraints_match_the_lock`, which fails today because the installed uv writes one marker differently. Task 3 fixes it. Below, `pytest` means `.venv/Scripts/python -m pytest`.

## Files

| File | Responsibility |
|---|---|
| `common/transcriber.py` (from `transcribe/engine.py`) | Whisper: language, transcription, alignment, which model for which device |
| `common/segment.py`, `common/timing.py` (from `transcribe/`) | Words to captions; subtitle timing rules |
| `common/pcm.py` (new) | Avoiding clipping, and 16-bit conversion |
| `common/gpu.py` | Also: card or processor |
| `common/batch.py` | Also: `run_group_batch`, for outputs known only after the work |
| `decompose_speakers/diarize.py` (new) | Audio in, list of `Turn` out. The only file that knows NVIDIA's model |
| `decompose_speakers/cuts.py` (new) | Turns in, spans per numbered speaker out. Pure |
| `decompose_speakers/stems.py` (new) | Writes the speaker files and the background |
| `decompose_speakers/pipeline.py`, `cli.py`, `README.md` (new) | Joining the steps; the command; its manual |

All paths in this table are under `src/audio_tool/`.

---

### Task 1: Move the shared speech and audio code to `common/`

Nothing changes for the user. The existing tests are the check.

**Files:**
- Move with `git mv`: `transcribe/engine.py` → `common/transcriber.py`; `transcribe/segment.py`, `transcribe/timing.py` → `common/`; `tests/unit/transcribe/test_{segment,timing}.py` → `tests/unit/common/`; `tests/unit/transcribe/test_transcribe_logic.py` → `tests/unit/common/test_transcriber.py`
- Create: `src/audio_tool/common/pcm.py`
- Modify: `common/config.py`, `common/audio.py`, `common/separate.py`, `transcribe/{config,cli,guard,pipeline}.py`, `decompose_audio/{pipeline,stems}.py`, `evaluate.py`
- Test: `tests/unit/common/test_pcm.py`, `tests/unit/common/test_audio.py`; imports in `tests/fakes.py`, `tests/gpu/test_{e2e,transcribe_gpu}.py`, `tests/unit/transcribe/*`

**Interfaces — Produces:**
- `common.config`: `MAX_CHARS_CJK`, `MAX_LINES_NATIVE`, `MAX_EARLY_S`, `MIN_GAP_S`, `MAX_CAPTION_SPEECH_S`, `SPLIT_MIN_HEAD_S`, `SPLIT_MIN_TAIL_S`, `LOW_CONF_LOGPROB`, `LOW_ALIGN_CONF`, `DEFAULT_TIMELINE_START`, with their values and comments. The other constants stay in `transcribe.config`.
- `common.transcriber`, `common.segment`, `common.timing`: every existing name, unchanged.
- `common.pcm`: `gain_for(peak: float) -> float` and `to_pcm16(samples, gain: float)` (int16 array), taken from `save_stems`.
- `common.audio`: `refuse_if_too_long(media: Path, seconds: float | None) -> None` and `turned_down(gain: float) -> str`, taken from `decompose_audio/pipeline.py` with their constant and helper.
- `common.separate`: the `Separator` protocol, taken from `decompose_audio/pipeline.py`.

- [ ] **Step 1: Write the failing tests**

```python
def test_quiet_audio_keeps_its_level():
    assert gain_for(0.5) == 1.0

def test_loud_audio_is_turned_down_to_just_fit():
    gain = gain_for(2.0)
    assert to_pcm16(np.array([2.0, -2.0]), gain).tolist() == [32767, -32767]

def test_too_long_recordings_are_refused(tmp_path):
    refuse_if_too_long(tmp_path / "a.mp3", None)
    refuse_if_too_long(tmp_path / "a.mp3", 12120.0)
    with pytest.raises(MediaError, match="a.mp3: 3 h 23 min is too long; cut it into parts of at most 3 h 22 min"):
        refuse_if_too_long(tmp_path / "a.mp3", 12121.0)
```

- [ ] **Step 2:** `pytest tests/unit/common/test_pcm.py tests/unit/common/test_audio.py -q`. Expected: import errors.
- [ ] **Step 3:** Do the moves and update every import. Leave no forwarding modules behind. `git grep -nE "transcribe[./](engine|segment|timing)" -- src tests` prints nothing.
- [ ] **Step 4:** `pytest -q`. Expected: only the known failure. No assertion in a moved test was edited.
- [ ] **Step 5:** Commit: `Move the speech engine and caption code to common`

---

### Task 2: Run with or without an NVIDIA card, with turbo on the processor

**Files:**
- Modify: `common/gpu.py`, `common/transcriber.py`, `common/model_store.py`, `common/preflight.py`, `transcribe/{cli,config}.py`, `decompose_audio/cli.py`, `cli.py` (setup)
- Create: `tests/unit/conftest.py`
- Test: `tests/unit/common/test_model_store.py`, `tests/unit/common/test_transcriber.py`, `tests/unit/common/test_preflight.py`, `tests/unit/transcribe/test_transcribe_cli.py`, `tests/unit/decompose_audio/test_decompose_audio_cli.py`, `tests/unit/test_cli.py`

**Interfaces — Produces:**
- `common.gpu`: `type Device = Literal["cuda", "cpu"]`; `pick_device() -> Device`, cached, which calls `ensure_cuda_dlls()` and then asks `torch.cuda.is_available()`. Callers write `gpu.pick_device()`, so tests can replace it in one place.
- `common.transcriber`: `WHISPER_LARGE = "whisper-large-v3"`, `WHISPER_TURBO = "whisper-large-v3-turbo"`, `default_whisper(device: Device) -> str`, `Transcriber(model: str = WHISPER_LARGE, device: Device = "cuda")`.
- `common.preflight`: `setup_hint(model: str, device: Device) -> str`.
- `MANIFESTS["whisper-large-v3-turbo"]`: kind `hf`, source, revision and five hashes from the spec.

- [ ] **Step 1: Keep the existing tests on the card path.** In `tests/unit/conftest.py` add an autouse fixture that replaces `gpu.pick_device` with `lambda: "cuda"`. Tests of the function itself import it by name at the top of their file.
- [ ] **Step 2: Write the failing tests**

| Test | Asserts |
|---|---|
| `test_pick_device_follows_torch` | `"cuda"` or `"cpu"` with a stand-in `torch` in `sys.modules`; clear the cache between the two |
| `test_default_whisper` | `"cuda"` → `whisper-large-v3`; `"cpu"` → `whisper-large-v3-turbo` |
| `test_the_transcriber_loads_the_named_model` | Stand-in `_import_stable_whisper`: turbo on `"cpu"` gives the turbo folder, `device="cpu"`, `compute_type="int8"`, `cpu_threads=torch.get_num_threads()`; large on `"cuda"` gives `float16` and no `cpu_threads` |
| `test_turbo_is_pinned` | Source, revision and all five hashes equal the spec's |
| `test_without_a_card_transcribe_uses_turbo` | Only turbo is in the store; the run starts and `opts.whisper_model == "large-v3-turbo"` |
| `test_a_named_model_wins_without_a_card` | `--whisper-model large-v3` with that model in the store: it is the one built |
| `test_missing_named_model_says_how_to_get_it` | No card, `--whisper-model large-v3`, not in the store: exit 2 and the message has `audio-tool setup --whisper-model large-v3` |
| `test_the_separator_gets_the_device` | Both `transcribe` and `decompose-audio` build `VocalSeparator` with the picked device |
| `test_setup_fetches_the_whisper_model_for_this_pc` | With a card: every model but turbo. Without: every model but large-v3 |
| `test_setup_can_fetch_a_named_whisper_model` | `setup --whisper-model large-v3` without a card: turbo and large-v3 |
| `test_setup_verify_checks_the_same_models` | `--verify` on a PC without a card does not report large-v3 as missing |

Update the two existing setup tests that compare with all of `MANIFESTS`.

- [ ] **Step 3:** Run the six test files. Expected: the new tests fail.
- [ ] **Step 4: Implement.**
  - `Transcriber` passes `cpu_threads=torch.get_num_threads()` on the processor, because faster-whisper otherwise uses 4 threads.
  - `transcribe/cli.py` currently checks `--whisper-model` but never passes it on. Pass it to `Transcriber`.
  - The flag's default becomes `None`, with the help text `Speech recognition model  [default: large-v3, or large-v3-turbo without an NVIDIA card]`. Pick the device only after the arguments are checked, so `--help` and usage errors stay fast. Remove `DEFAULT_WHISPER`.
  - `setup` gains `--whisper-model NAME`, help `Also get this speech recognition model`. It is not in the spec; without it, `transcribe --whisper-model large-v3` could not work on a PC without a card.
  - `setup_hint` returns `SETUP_HINT`, with `--whisper-model NAME` added for a Whisper model that is not the device's default.
- [ ] **Step 5:** `pytest -q`. Expected: only the known failure.
- [ ] **Step 6:** Commit: `Run on the processor when there is no NVIDIA card`

---

### Task 3: Find who speaks when

**Files:**
- Create: `src/audio_tool/decompose_speakers/{__init__,diarize}.py`
- Modify: `common/model_store.py`, `pyproject.toml`, `uv.lock`, `constraints.txt`, `tests/unit/test_boundaries.py` (`TOOLS`), `tests/unit/test_cli.py` (cheap-import list)
- Test: `tests/unit/decompose_speakers/test_diarize.py`, `tests/gpu/test_speakers_real.py`

**Interfaces:**
- Consumes: `gpu.Device`, `model_store.ensure_present`
- Produces: `NEMOTRON = "nemotron-3-diarization"`, `MAX_SPEAKERS = 8`, `Turn(start: float, end: float, speaker: int)` (frozen dataclass, seconds), `SpeakerFinder(device: Device = "cuda")` with `find(wav16: Path) -> list[Turn]` and `close()`

- [ ] **Step 1: Add the dependency.** Add `"transformers>=5.27.1"` to `pyproject.toml`, run `uv lock`, then the `uv export` command from `docs/install.md`. `git diff uv.lock` shows added packages only; if an existing version changed, stop and find out why. Install it into `.venv` as before.
- [ ] **Step 2: Write the failing tests.** In the unit tests, stand-ins replace the processor and the model:

| Test | Asserts |
|---|---|
| `test_nemotron_is_pinned` | Source, revision and three hashes equal the spec's; no file but those three |
| `test_turns_come_sorted_by_start` | `{"Start", "End", "Speaker"}` dicts become `Turn`s sorted by start |
| `test_no_speech_gives_no_turns` | `[]` |
| `test_loads_locally_and_safely` | Both `from_pretrained` calls get `local_files_only=True` and not `trust_remote_code`; the model also gets `use_safetensors=True` |
| `test_close_can_be_called_twice` | No error |

`tests/gpu/test_speakers_real.py` is marked `e2e` and uses the picked device. It skips without `samples/conversationSample1.audio.wav`:

```python
def test_the_sample_has_six_voices(sample16):
    turns = finder.find(sample16)
    talk = {s: sum(t.end - t.start for t in turns if t.speaker == s) for s in {t.speaker for t in turns}}
    assert len(talk) == 6
    assert sorted(round(v) for v in talk.values())[-2:] == pytest.approx([78, 94], abs=4)
    assert finder.find(sample16) == turns
```

- [ ] **Step 3:** `pytest tests/unit/decompose_speakers -q`. Expected: import errors.
- [ ] **Step 4: Implement `diarize.py`.** This sequence worked on the user's PC:

```python
processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
model = AutoModelForAudioFrameClassification.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval().to(device)
inputs = processor(audio, sampling_rate=16000).to(device)
with torch.inference_mode():
    logits = model(**inputs).logits
rows = processor.extract_speaker_dict(logits, inputs.attention_mask)[0]  # [{"Start", "End", "Speaker"}]
```

  Set `HF_HUB_OFFLINE=1` and call `ensure_cuda_dlls()` before the import, as the other engines do. `transformers` draws its own "Loading weights" bar; turn it off with `transformers.utils.logging.disable_progress_bar()`.
- [ ] **Step 5:** `pytest -q`. Expected: all pass, including `test_install_constraints_match_the_lock` and the dependency audit.
- [ ] **Step 6:** Download the model with `.venv/Scripts/audio-tool setup`, then `pytest tests/gpu/test_speakers_real.py -m e2e -q`. Expected: PASS. Setup still exits 2 on a PC without Ollama; that is unrelated.
- [ ] **Step 7:** Commit: `Find who speaks when with NVIDIA's model`

---

### Task 4: Decide what goes in each file

**Files:** Create `src/audio_tool/decompose_speakers/cuts.py`; Test `tests/unit/decompose_speakers/test_cuts.py`

**Interfaces:**
- Consumes: `Turn`
- Produces: `type Span = tuple[float, float]`; `Speaker(spans: list[Span], talk_s: float)`; `Cuts(speakers: list[Speaker], left_out_s: float, voices: int)`; `plan_cuts(turns: list[Turn], length_s: float) -> Cuts`; `MIN_TALK_S = 2.0`, `MARGIN_S = 0.1`

Definitions: a voice's *time alone* is when only that voice is active. `talk_s` is time alone without margins, and the 2-second rule uses it, so every file holds at least 2 seconds. `left_out_s` is the time any voice is active minus all `talk_s` that counted. `voices` is the number the model found.

- [ ] **Step 1: Write the failing tests.** `T(a, b, s)` is a `Turn`; compare spans with `pytest.approx`.

| Test | Turns, length 20 | Expected |
|---|---|---|
| `test_margins_are_added` | `T(1,4,0) T(5,9,1)` | spans `[(0.9,4.1)]`, `[(4.9,9.1)]`; left out 0 |
| `test_margins_share_a_short_gap` | `T(1,4,0) T(4.1,8,1)` | first ends and second starts at 4.05 |
| `test_overlap_belongs_to_nobody` | `T(1,5,0) T(4,8,1)` | `[(0.9,4)]`, `[(5,8.1)]`; left out 1 |
| `test_margins_stay_inside_the_recording` | `T(0,20.04,0)` | `[(0,20)]` |
| `test_numbered_by_first_speech` | `T(1,4,5) T(5,9,2)` | voice 5 is the first speaker |
| `test_short_voices_do_not_count` | `T(1,4,0) T(4,5.9,1) T(5.9,9,0)` | one speaker, no margin at 4 or 5.9; left out 1.9; voices 2 |
| `test_exactly_two_seconds_counts` | `T(1,3,0)` | one speaker, `talk_s` 2 |
| `test_only_time_alone_counts` | `T(0,10,0) T(5,7.5,1)` | one speaker, `talk_s` 7.5; left out 2.5 |
| `test_a_tiny_pause_is_not_cut` | `T(1,3,0) T(3.15,5,0)` | one span `(0.9,5.1)`; `talk_s` 3.85 |
| `test_seven_and_eight_speakers` | 3 s each in a row, length 24 | 7 and 8 speakers |
| `test_no_speech` | none | `Cuts([], 0, 0)` |

- [ ] **Step 2:** Run the file. Expected: import error.
- [ ] **Step 3: Implement `plan_cuts`.** Walk the sorted start and end times once; each piece between two of them has a fixed set of active voices. A margin reaches at most halfway to a different voice's next or previous turn. Allow 1e-6 s for rounding in the 2-second rule.
- [ ] **Step 4:** Run the file. Expected: PASS.
- [ ] **Step 5:** Commit: `Plan the cuts for each speaker`

---

### Task 5: Write the speaker files and the background

**Files:** Create `src/audio_tool/decompose_speakers/stems.py`; Test `tests/unit/decompose_speakers/test_speaker_stems.py`

**Interfaces:**
- Consumes: `Span`, `pcm.gain_for`, `pcm.to_pcm16`
- Produces: `Saved(gain: float, background: bool)`; `save_speakers(mix: Path, vocals: Path, speakers: list[tuple[list[Span], Path]], background_to: Path, on_progress: Callable[[float], None] | None = None) -> Saved`; `FADE_S = 0.01`, `BACKGROUND_DB = -50.0`

- [ ] **Step 1: Write the failing tests**, with short generated tones from `tests/tones.py`:

| Test | Asserts |
|---|---|
| `test_files_match_the_recording` | Every file: 44.1 kHz, 2 channels, `PCM_16`, same number of frames as the mix |
| `test_silent_outside_the_spans` | All samples outside a speaker's spans are exactly 0; in the middle they equal the vocals within one 16-bit step |
| `test_cuts_fade` | The first sample of a span is 0, and full level is reached after 10 ms |
| `test_spans_across_blocks` | With the block size patched to 1 s, the files are the same as with 60 s |
| `test_background_is_the_recording_minus_the_voices` | Within one 16-bit step; overlapped voices are not in it |
| `test_a_quiet_background_is_not_written` | Residual at −60 dBFS: `background` is False and there is no file. At −40 dBFS: True |
| `test_a_short_sound_is_a_background` | 1 s at −30 dBFS in 10 s of silence counts |
| `test_all_files_are_turned_down_together` | Vocals peak at 1.5, background at 0.2: both files get the returned gain |
| `test_different_lengths_are_refused` | `ValueError`, as `save_stems` |

- [ ] **Step 2:** Run the file. Expected: import error.
- [ ] **Step 3: Implement.** Two passes in 60-second blocks, as `decompose_audio/stems.py`: first the peak of every file and the loudest 1-second RMS of the background, then writing. The background counts if that RMS is at least `BACKGROUND_DB`; if it does not count, its peak is ignored. The fade for a block is `np.interp` over the span corners, with fades inside the span and at most half its length.
- [ ] **Step 4:** Run the file. Expected: PASS.
- [ ] **Step 5:** Commit: `Write speaker files and the background`

---

### Task 6: Publish a recording's files all at once

**Files:** Modify `src/audio_tool/common/batch.py`; Test `tests/unit/common/test_batch.py`

**Interfaces — Produces:**

```python
def run_group_batch(
    inputs: list[Path], *, out: Path | None, overwrite: bool,
    names: Callable[[Path], Collection[str]],   # every name the tool could write for this input
    work: Callable[[Path, Path], str],          # (media, empty folder to write into) -> message for the summary
    ui: UiLike,
) -> list[SavedResult]
```

`run_batch` stays as it is.

- [ ] **Step 1: Write the failing tests**

| Test | Asserts |
|---|---|
| `test_group_files_appear_together` | While `work` runs, none of its files are in the output folder; afterwards all are, and `written` lists them by name |
| `test_group_skips_if_any_output_exists` | Only `talk.speaker2.wav` exists: skipped, with `use --overwrite` in the message; `work` is not called |
| `test_group_names_ignore_case` | `Talk.Speaker1.WAV` counts as existing |
| `test_group_overwrite_removes_leftovers` | Old speakers 1 to 3, new 1 and 2: 3 is gone; `talk.notes.txt` and `talk.vocals.wav` are untouched |
| `test_group_failure_leaves_everything` | `work` writes one file, then raises: old files keep their bytes, no temporary folder is left, and the next input still runs |
| `test_group_interrupt_leaves_everything` | The same for `KeyboardInterrupt`, which is passed on |
| `test_group_locked_file_restores_the_old_ones` | `os.replace` raises `PermissionError` for the second file: failed, the message names that file, and all old files are back |
| `test_group_failed_restore_keeps_the_old_files` | Putting a file back fails too: the folder with the old files stays and the message gives its path |
| `test_group_same_stem_twice` | `talk.mp3` and `talk.wav` with `overwrite=True`: the second fails with `already made from talk.mp3` |
| `test_group_never_replaces_an_input` | Inputs `talk.mp3` and `talk.speaker1.wav` with `overwrite=True`: `talk.mp3` fails before `work` is called |
| `test_group_brackets_in_the_name` | `Talk [1].mp3` finds its own old files |

- [ ] **Step 2:** Run the file. Expected: the new tests fail.
- [ ] **Step 3: Implement.** `work` gets a new folder, `tempfile.mkdtemp(prefix=".audio-tool-", dir=<output folder>)`, so the final moves stay on one drive. To publish: move the old files into a subfolder of it, move the new ones out, and undo both on any exception. Compare names with `casefold()` against a listing of the folder, not with glob patterns. Claim outputs by output folder and stem, also casefolded.
- [ ] **Step 4:** Run the file. Expected: PASS.
- [ ] **Step 5:** Commit: `Add a batch runner for outputs known only after the work`

---

### Task 7: Join the steps

**Files:**
- Create: `src/audio_tool/decompose_speakers/pipeline.py`
- Modify: `common/progress.py` (stage labels `speakers`: "find speakers", `speech`: "transcribe speakers")
- Test: `tests/unit/decompose_speakers/test_decompose_speakers_pipeline.py`

**Interfaces:**
- Consumes: everything above, plus `audio.extract_checked`, `audio.extract_audio`, `build_captions`, `apply_timing_rules`, `write_srt`, `track_suffixes`
- Produces: `Engines(separator, finder, transcriber)`, each a function without arguments that makes one; `Options(lang: Lang | None, timeline_start_s: float, out: Path | None, overwrite: bool)`; `output_names(media: Path) -> set[str]`; `run(inputs: list[Path], opts: Options, engines: Engines, ui: UiLike) -> list[SavedResult]`

- [ ] **Step 1: Write the failing tests**, with real ffmpeg, generated audio and stand-in engines:

| Test | Asserts |
|---|---|
| `test_two_speakers_and_a_background` | Exactly `talk.speaker1.wav`, `talk.speaker1.en.srt`, the same for 2, and `talk.background.wav` |
| `test_output_names` | 8 `.wav`, 8 times 5 languages `.srt`, 1 background: 49 names |
| `test_speakers_are_found_in_the_original` | The finder gets a 16 kHz mono file made from the recording, not from the vocals |
| `test_each_speaker_is_transcribed_from_its_own_file` | The transcriber gets one 16 kHz file per speaker, with `vad=True`, and the language of the whole recording; `detect_language` is called once, on the recording |
| `test_lang_skips_detection` | `Options(lang="ja")`: no detection, `.ja.srt` |
| `test_another_language_replaces_the_old_subtitles` | Run with `en`, then `ja` and `overwrite`: no `.en.srt` is left |
| `test_timeline_start` | Offset 3600: the first cue starts at `01:00:0…`. Offset 0: at `00:00:0…` |
| `test_summary_message` | `2 speakers: 1 (0:08)  2 (1:18); 3 s left out` |
| `test_one_speaker_message` | `1 speaker: 1 (0:08)`; nothing about seconds left out if under half a second |
| `test_eight_voices_warn` | Message has `all 8 voices used; more people may share a file` |
| `test_no_words_for_a_speaker` | The `.wav` is there, there is no `.srt`, and the message has `no words recognised for speaker 2` |
| `test_no_speech_fails_before_separating` | Failed with `no speech found`; the separator is never made |
| `test_only_short_voices_fails` | Failed with `nobody speaks alone for 2 seconds` |
| `test_too_long_fails_before_any_model` | `duration_if_known` patched to 12200: failed, no engine is made |
| `test_a_failure_in_any_step_leaves_nothing` | Once each for finder, separator, saving and transcriber: output folder unchanged, next recording is done |
| `test_engines_are_made_once_and_closed` | Two recordings: each engine is made once; all are closed, also after `KeyboardInterrupt` |
| `test_warnings_reach_the_summary` | A damaged file's warning and `turned down …` are both in the message |

- [ ] **Step 2:** Run the file. Expected: import error.
- [ ] **Step 3: Implement `run`** on `run_group_batch`. Stages in order: `audio`, `speakers`, `separate`, `save`, `speech`. Finding speakers comes before separating, so a recording without speech fails in seconds instead of minutes; the result is the same as in the spec's order. Captions are made as `transcribe` makes them for speech: `build_captions(words, lang, "speech", wrap=False)`, `normalize_native`, `wrap_text` with `native_limits`, `apply_timing_rules`. Message parts are joined with `; `. Times are `m:ss`, or `h:mm:ss` from one hour.
- [ ] **Step 4:** `pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `Split a recording into its speakers`

---

### Task 8: The command, the folder rules and the manuals

**Files:**
- Create: `src/audio_tool/decompose_speakers/{cli.py,README.md}`
- Modify: `src/audio_tool/cli.py`, `common/sources.py`, `common/progress.py`, `README.md`, `docs/install.md`, `docs/technical-notes.md`, `src/audio_tool/{transcribe,decompose_audio}/README.md`, `docs/onboarding/*`
- Test: `tests/unit/decompose_speakers/test_decompose_speakers_cli.py`, `tests/unit/common/{test_help,test_sources,test_progress}.py`, `tests/unit/test_cli.py`

**Interfaces:**
- Consumes: `pipeline.run`, `Options`, `Engines`, `gpu.pick_device`, `default_whisper`, `setup_hint`
- Produces: `Tool("decompose-speakers", "Conversation to one .wav and .srt per speaker", "audio_tool.decompose_speakers.cli")`, placed after `decompose-audio`; `Ui.saved_summary(results, elapsed_s, note: str = "")`

- [ ] **Step 1: Write the failing tests**
  - CLI, following `test_decompose_audio_cli.py`: flags are exactly `--lang --timeline-start --out --overwrite --quiet --help`; `--lang auto` becomes `None`; the timeline default is 3600 s and `0` works; a bad time, no files and an empty folder exit 2; a folder takes its audio files but not `mv.mp4`; a missing model exits 2 before any work, once each for `htdemucs_ft-vocals`, `nemotron-3-diarization` and the device's Whisper model; a failed file exits 1; Ctrl+C exits 130; `HF_HUB_OFFLINE` is `1`.
  - The summary's last line has `Ran on the NVIDIA card.` or `Ran on the processor (no NVIDIA card found).`
  - Folder rules: beside `talk.mp3`, `talk.speaker1.wav`, `talk.speaker8.wav` and `talk.background.wav` are skipped in folders and patterns by `MEDIA_INPUTS` and `SONG_INPUTS`. `talk.speaker9.wav` is not skipped, nor is `talk.speaker1.wav` without a `talk` media file. Naming one directly works.
  - Help: add the tool to `TOOL_NAMES`, and to `BOXES` with `["Input (required)", "Processing", "Output", "Examples"]`.
- [ ] **Step 2:** Run those files. Expected: the new tests fail.
- [ ] **Step 3: Implement**, following `decompose_audio/cli.py`.
- [ ] **Step 4:** `pytest -q`. Expected: all pass.
- [ ] **Step 5: Write the manuals.**
  - The tool's README covers: the example from the spec; about 10 MB per minute for each speaker file; on a PC without a card, about two and a half times the recording's length; the 8-speaker limit; that one person can come out as two speakers; that nothing longer than 29 minutes was tested and that memory use grows with length; that you must listen to the files before training on them; `--timeline-start 0` for training; and the spec's known limits.
  - Main README: the tool table, a usage line, and the requirements, where an NVIDIA card is now optional but much faster.
  - `docs/install.md`: which Whisper model setup fetches, and `setup --whisper-model`.
  - `docs/technical-notes.md`: the model, its licence and its source.
  - `docs/onboarding/`: the new tool and the moved files.
- [ ] **Step 6:** Commit: `Add decompose-speakers`

---

### Task 9: Check it on a real recording

**Files:** Modify `tests/gpu/test_speakers_real.py`; the READMEs if a number is wrong

- [ ] **Step 1:** Run `.venv/Scripts/audio-tool decompose-speakers samples/conversationSample1.audio.wav --timeline-start 0 --out <scratch folder>`. Expected: exit 0, 6 speakers with times close to 0:08, 1:18, 1:34, 0:15, 0:20 and 0:05, a background, and about 3 s left out.
- [ ] **Step 2:** Add the same as an `e2e` test: the names written, equal lengths, and no moment where two speaker files both have sound.
- [ ] **Step 3: Read the subtitles.** Transcribing speaker by speaker has not been tried yet. Compare each `.srt` with the words known from the test: interviewer, Jim Carrey, Kate Winslet, Clementine, Joel, doctor. Look for words cut off at the edges of a turn and for invented text in the silent stretches. If either is common, report it to the user with examples before changing margins or the design.
- [ ] **Step 4: Listen** to the first minute of each speaker file and to the background, or ask the user to. Check `BACKGROUND_DB` against this recording.
- [ ] **Step 5:** Run it again with `--overwrite`. The `.wav` files are identical.
- [ ] **Step 6:** Time the whole run and correct the README's estimate.
- [ ] **Step 7:** Run `decompose-audio` and `transcribe` on a short file on this PC. Both finish on the processor.
- [ ] **Step 8:** `git status` shows nothing from `samples/` or the output folder. Commit: `Check decompose-speakers on a real recording`
- [ ] **Step 9:** Tell the user what is still unchecked: recordings longer than 29 minutes, and everything that needs an NVIDIA card, which includes comparing `transcribe`'s output before and after Task 1.
