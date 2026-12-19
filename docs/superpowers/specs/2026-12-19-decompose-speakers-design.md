# decompose-speakers

Date: 2026-12-19
Status: waiting for the user's approval

"My call" marks choices the author of this document made without the user deciding them.

## Why

The user has recordings of conversations and wants each person's voice as its own file, the background as another,
and the timeline of what each person said. The assumed use is training voice models, as for the other decompose
tools, with the timelines giving the matching text. The user has seen that assumption and not corrected it.

```
audio-tool decompose-speakers "talk.mp3"
  talk.speaker1.wav   talk.speaker1.en.srt
  talk.speaker2.wav   talk.speaker2.en.srt
  talk.speaker3.wav   talk.speaker3.en.srt
  talk.background.wav
```

## Goals

1. Each speaker file holds one person's voice and nobody else's.
2. Every file lines up with the original recording, and so do the subtitle times.
3. Works on one file, several files, patterns and whole folders, like the other tools.
4. `transcribe` and `decompose-audio` give the same output as before.

Not in scope: singing; pulling apart people who talk at the same time; naming speakers, or recognising the same
person across files; romanized or English subtitles; cutting the speech into clips; training itself.

These would be failures: one person's voice in another's file without any warning, overwriting a file the user made,
a half-written file that looks finished, or a later folder run treating these outputs as new recordings.

## Decided by the user

- One file per speaker, one for the background if there is any, and the transcribed timelines.
- The input is conversation only. People mostly take turns, so overlaps are rare.
- NVIDIA's model is an option, and the tool may limit the number of speakers.

## Approaches considered

Where it lives:

| | Trade-off |
|---|---|
| New tool (picked) | Its own outputs, flags and limits. Shares code through `common/`. |
| Extend `decompose-audio` | One command fewer, but that tool always makes two files, treats its input as a song and needs no speech recognition. A flag would change all three. |

How to tell who speaks when:

| | Trade-off |
|---|---|
| A. sherpa-onnx | 2 new packages, direct download, no fixed speaker limit. Runs on the processor. Older speech-finding model. |
| B. pyannote community-1 | 57 new packages, and the model needs a Hugging Face account. No fixed speaker limit. |
| C. NVIDIA Nemotron 3 Diarization (picked) | 10 new packages, direct 397 MB download, up to 8 speakers. NVIDIA lists only Linux as supported. |

C is the author's recommendation, after the user asked for NVIDIA to be included and allowed a speaker limit. No test
was found that compares all three under the same conditions. A is the fallback (see Build order).

## What it does

1. Separates the voices from everything else with the model `decompose-audio` uses.
2. Finds who speaks when.
3. Cuts the voices into one file per speaker.
4. Transcribes each speaker's file.

### Files

- `talk.speaker1.wav` and so on, numbered in the order people first speak. 16-bit, 44.1 kHz stereo, like
  `decompose-audio` (my call).
- Each speaker file is as long as the recording and silent where that person is not speaking (my call). A time in
  one file is therefore the same moment in all of them.
- Where two or more people talk at once, every speaker file is silent. The summary says how many seconds were left
  out (my call).
- Cuts get a short fade so they do not click, and a small margin so words are not clipped. The margin never reaches
  into another person's speech (my call).
- `talk.background.wav` is the recording minus the voices. It is written only if it is loud enough to hear (my call).
- If any file would exceed full volume, all are turned down by the same amount and the summary says so (my call).

### Timelines

- One subtitle file per speaker, in the original script: `talk.speaker1.<lang>.srt`.
- Each is made from that speaker's own file, so the text matches the audio beside it (my call).
- It uses the speech settings and caption rules of `transcribe`.
- The language is detected once for the whole recording, because one speaker may say too little to judge by.
  `--lang` sets it directly (my call).
- `--timeline-start` works as in `transcribe`, with the same default of `01:00:00`. Use `0` for times that match the
  audio files exactly, which is what training needs (my call).
- `translate` works on these files. For romanized subtitles, run `transcribe` on a speaker's file with `--overwrite`.

### Speakers

- At most 4 (my call). In NVIDIA's DIHARD III test, errors rose from 9.13 % with 1-4 speakers to 27.58 % with 5-9.
- The model hears up to 8, so a fifth voice is noticed. The file then fails, nothing is written, and the message says
  how many speakers were found and what the limit is.
- A voice counts as a speaker only if it talks for at least 2 seconds in total, so a cough or a stray word does not
  become a person. The speech of a voice that does not count is left out and included in the seconds reported (my call).
- One speaker is fine. No speech at all is a failure with a message.
- There is no flag for the expected number, because the model cannot use one.

## Running it

- Flags: `--lang`, `--timeline-start`, `--out DIR`, `--overwrite`, `--quiet`, `--help`.
- Input: audio or video files, patterns or folders. In a folder it takes audio files only, as `decompose-audio` does
  (my call).
- If any of a recording's outputs exist, it is skipped. The number of speakers is not known beforehand, so a missing
  file cannot be spotted (my call).
- `--overwrite` makes everything again. If fewer speakers are found than last time, the extra old files are removed,
  so old and new results never mix. Only names this tool writes for that recording are touched (my call).
- A recording's files appear together once all are complete. If any step fails, none do (my call).
- Recordings over 3 h 22 min are refused, the limit `decompose-audio` has.
- Progress bars, exit codes, name collisions and one bad file not stopping the batch: as in the other tools.
- The summary shows the number of speakers, the files written and the seconds left out. There is no report file (my call).

## Later folder runs

`talk.speaker1.wav` to `talk.speaker4.wav` and `talk.background.wav` are skipped by every tool's folder runs and patterns
while a media file named `talk` is beside them. Naming one directly always works.

## Structure

- A new folder `decompose_speakers/` and one entry in the tool list. Tools still may not import each other, and the
  import test covers the new one.
- The parts of `transcribe/` this tool needs move to `common/`: the speech engine, caption building, timing rules and
  their constants. `transcribe` uses them from there, unchanged.
- The batch runner learns to handle outputs whose names are known only after the work is done.
- Finding who speaks sits behind one small interface: audio in, a list of (start, end, speaker) out. A could then
  replace C without touching the rest.

## The model

- `nvidia/Nemotron-3-Diarization`, revision `52a432672732425e4c19765b9fec9b5810e6f4ba`, licence OpenMDW 1.1. The model
  card says it is ready for commercial use.
- It is loaded through `transformers` (5.27.1 includes it) from the local model store, using the `safetensors` file only.
  No remote code and no network access at run time.
- `audio-tool setup` downloads it with pinned SHA-256 values, like the others. If it is missing, the run stops before
  any work and says to run setup (exit 2).
- It adds 10 packages. They resolve with the project's pinned versions, but have not been installed or run.

## Build order

The model comes first, because the rest depends on it working:

1. Run it on this Windows machine with one of the user's real recordings. Check by ear that the speakers are right, and
   compare feeding it the original recording with feeding it the separated voices. Use the better one.
2. If it does not run, or mixes people up, stop and bring the result to the user before switching to A.
3. Only then build the rest.

The user needs to supply that recording, ideally 2-4 people for a few minutes. It is never committed.

## Left to the builder

Module names, fade and margin lengths, the loudness at which a background counts, the summary layout and help wording.
The 2-second rule may be adjusted after step 1; say so if it is.

## Known limits

- Similar voices can be confused, and the tool cannot tell when that happens. The README must say to listen before
  training on the result.
- A person who is missed entirely, or speech the model does not notice, ends up in no file.
- NVIDIA says accuracy may drop on very long recordings, and with loud noise or strong echo.
- Laughter and breathing may land with a speaker or be left out.

## Testing

- Unit tests with stand-in engines: names and numbering, equal lengths, silence during overlaps, margins that stop at the
  next speaker, the 2-second rule, 0, 1, 4 and 5 speakers, no background, turning down, skipping, `--overwrite` with fewer
  speakers, a failure in each step leaving nothing behind, folder rules for all tools, help and import rules.
- On the GPU with a real recording: the speakers match what was heard in step 1, and a second run gives the same files.
- `transcribe` before and after the move: identical files for recordings that repeat exactly.
- Nothing from `samples/` or any separated audio is committed.
