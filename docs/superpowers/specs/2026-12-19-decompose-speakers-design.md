# decompose-speakers

Date: 2026-12-19, revised the same day after a test on a real recording
Status: approved 2026-12-19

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
- Speakers are found with NVIDIA's model only. The tool may limit the number of speakers.
- It must run on the user's PC, which has no NVIDIA card (Intel i7-1355U, 32 GB of memory).
- Every voice found gets a file, up to the model's maximum of 8. The user picks the ones to keep.
- Without an NVIDIA card, speech is transcribed with Whisper large-v3-turbo.

## Approaches considered

Where it lives:

| | Trade-off |
|---|---|
| New tool (picked) | Its own outputs, flags and limits. Shares code through `common/`. |
| Extend `decompose-audio` | One command fewer, but that tool always makes two files, treats its input as a song and needs no speech recognition. A flag would change all three. |

How to tell who speaks when:

| | Trade-off |
|---|---|
| A. sherpa-onnx | 2 new packages, direct download, no fixed speaker limit. Runs on the processor. Has to be told the number of people. |
| B. pyannote community-1 | 57 new packages, and the model needs a Hugging Face account. No fixed speaker limit. |
| C. NVIDIA Nemotron 3 Diarization (picked) | 10 new packages, direct 397 MB download, up to 8 speakers. NVIDIA lists only Linux as supported. |

The user picked C after a comparison on the test recording, on the user's PC. Guessing the number of people, A found 7 to 22
voices depending on one setting, and took 58 to 175 s against 13 s for C. Told to look for 6, it was about as
accurate as C, but the tool would have to ask for one. B was not run.

Which voices get a file:

| | Trade-off |
|---|---|
| Every voice found, up to 8 (picked) | Nothing is lost, but the user may have extra files to delete. |
| Refuse more than 4 | Would have refused the test recording. |
| Keep the few who talk most | Would have dropped the interviewer, who spoke for 8 s, and kept a film character. |

## What the test showed

A 4 min 50 s interview video with film scenes cut in, run on the user's PC without a graphics card. The user expected 3
main speakers.

| Step | Time |
|---|---|
| Separate the voices (`htdemucs_ft-vocals`) | 4 min 21 s |
| Find who speaks when | 13 s |
| Transcribe with turbo (`int8`) | 7 min 15 s, while another model was downloading |

- 6 voices were found for 4 people: the interviewer, Jim Carrey, Kate Winslet and a doctor in the film. Each actor's film
  character (Joel, Clementine) came out as a separate voice. The interviews were kept apart well.
- Mistakes were mostly in film scenes and quick exchanges: some lines matched nobody, and a few words went to the wrong
  person.
- Speaker detection did better on the original recording (6 voices) than on the separated voices (7).
- Two people talked at once for 2.8 s in total.
- Turbo's text was good enough to use. Whisper large-v3 was not timed here.
- The voices were transcribed together, not speaker by speaker as designed below, so that time and quality are untested.

## What it does

1. Separates the voices from everything else with the model `decompose-audio` uses.
2. Finds who speaks when, listening to the original recording.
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
- Talk after a pause of 1.5 s or more is transcribed on its own (decided by the user after trying it). In one go, Whisper
  often put the first word after a long silence at the end of the sentence before it: at 11 of 33 pauses in the first test
  recording and 7 of 23 in the second. Transcribed in parts, none were left.
- It uses the speech settings and caption rules of `transcribe`. With an NVIDIA card the model is Whisper large-v3, as in
  `transcribe`; without one it is turbo.
- The language is detected once for the whole recording, because one speaker may say too little to judge by.
  `--lang` sets it directly (my call).
- `--timeline-start` works as in `transcribe`, with the same default of `01:00:00`. Use `0` for times that match the
  audio files exactly, which is what training needs (my call).
- `translate` works on these files. For romanized subtitles, run `transcribe` on a speaker's file with `--overwrite`.

### Speakers

- Every voice found gets a file, up to 8, the most the model can tell apart.
- The summary lists how long each speaker talks, so the user can see which files matter:

```
talk.mp3   6 speakers: 1 (0:08)  2 (1:18)  3 (1:34)  4 (0:15)  5 (0:20)  6 (0:05); 3 s left out
```

- If all 8 are used, the summary warns that there may be more people than the tool can separate, and that some may share
  a file.
- A voice counts as a speaker only if it talks alone for at least 2 seconds in total, so a cough or a stray word does not
  become a person. The speech of a voice that does not count is left out and included in the seconds reported (my call).
- One speaker is fine. No speech at all is a failure with a message.
- There is no flag for the expected number, because the model cannot use one.
- One person can come out as two speakers, as both actors did in the test. The user says which speakers are the same person,
  with the numbers of a run without joining: `--join 2+5 --join 3+4` (added after the user's check: the test recording has
  4 people). It takes one recording at a time.
- The tool does not join voices or limit their number by itself. Tried on the test recording by giving the model two voices
  back to back: it heard Joel and Jim Carrey as one (0.83 and 0.85 of 1), but not Clementine and Kate Winslet (0.05 and 0.02).
  Clementine scored closer to the interviewer (0.25 and 0.07), so a limit of 4 could have mixed two people.

## Running it

- Flags: `--lang`, `--join`, `--timeline-start`, `--out DIR`, `--overwrite`, `--quiet`, `--help`.
- Input: audio or video files, patterns or folders. In a folder it takes audio files only, as `decompose-audio` does
  (my call).
- If any of a recording's outputs exist, it is skipped. The number of speakers is not known beforehand, so a missing
  file cannot be spotted (my call).
- `--overwrite` makes everything again. If fewer speakers are found than last time, the extra old files are removed,
  so old and new results never mix. Only names this tool writes for that recording are touched (my call).
- A recording's files appear together once all are complete. If any step fails, none do (my call).
- Recordings over 3 h 22 min are refused, the limit `decompose-audio` has.
- Progress bars, exit codes, name collisions and one bad file not stopping the batch: as in the other tools.
- The summary shows each speaker's time, the files written and the seconds left out. There is no report file (my call).

## Later folder runs

`talk.speaker1.wav` to `talk.speaker8.wav` and `talk.background.wav` are skipped by every tool's folder runs and patterns
while a media file named `talk` is beside them. Naming one directly always works.

## With and without an NVIDIA card

- The tool uses an NVIDIA card if there is one, otherwise the processor. The summary says which (my call).
- On the processor, expect three to five times the recording's length on the user's i7-1355U. That is an estimate: the 12
  minutes first expected for the test recording, doubled, because transcribing in parts doubled its time on an i9-14900HX
  (3 min 48 s to 7 min 46 s). On an NVIDIA card it made no difference. The README says so.
- The shared separation and speech code gets the same choice, so `transcribe` and `decompose-audio` also run on PCs
  without a card, where `transcribe` uses turbo unless `--whisper-model` names another. With a card nothing changes (my call).

## Structure

- A new folder `decompose_speakers/` and one entry in the tool list. Tools still may not import each other, and the
  import test covers the new one.
- The parts of `transcribe/` this tool needs move to `common/`: the speech engine, caption building, timing rules and
  their constants. `transcribe` uses them from there, unchanged.
- The batch runner learns to handle outputs whose names are known only after the work is done.
- Finding who speaks sits behind one small interface: audio in, a list of (start, end, speaker) out. A could then
  replace C without touching the rest.

## The model

Speakers: `nvidia/Nemotron-3-Diarization`, revision `52a432672732425e4c19765b9fec9b5810e6f4ba`, licence OpenMDW 1.1.
The model card says it is ready for commercial use.

- It is loaded through `transformers` (5.27.1 includes it) from the local model store, using the `safetensors` file only.
  No remote code and no network access at run time.
- It adds 10 packages. They were installed with the project's pinned versions and ran on Windows with Python 3.13.

Speech without an NVIDIA card: `dropbox-dash/faster-whisper-large-v3-turbo`, revision
`0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`, licence MIT, 1.6 GB, run as `int8`.

SHA-256 of the files that were tested:

| File | SHA-256 |
|---|---|
| Nemotron `config.json` | `dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873` |
| Nemotron `processor_config.json` | `91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e` |
| Nemotron `model.safetensors` | `c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6` |
| turbo `config.json` | `b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e` |
| turbo `model.bin` | `e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da` |
| turbo `preprocessor_config.json` | `7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711` |
| turbo `tokenizer.json` | `297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd` |
| turbo `vocabulary.json` | `c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1` |

`audio-tool setup` downloads them with those values pinned. It fetches large-v3 on a PC with an NVIDIA card and turbo on
one without. `audio-tool setup --whisper-model NAME` fetches another one as well, for `transcribe --whisper-model` (my
call). If a model is missing, the run stops before any work and says to run setup (exit 2).

Setup per tool, and a smaller PyTorch for PCs without a card, are separate changes and not part of this design.

## Build order

1. The choice between NVIDIA card and processor in the shared code, with turbo.
2. Finding the speakers, checked against the test recording: the same 6 voices.
3. Cutting the files, then the timelines, then the command itself.

The test recording stays in `samples/`, which git ignores, and is never committed.

## Left to the builder

Module names, fade and margin lengths, the loudness at which a background counts, the summary layout and help wording.

## Known limits

- Similar voices can be confused, and the tool cannot tell when that happens. The README must say to listen before
  training on the result.
- A person who is missed entirely, or speech the model does not notice, ends up in no file and is not in the seconds
  reported. This happened to some film lines in the test.
- In quick exchanges a word or two can land with the wrong person.
- NVIDIA says accuracy may drop on very long recordings, and with loud noise or strong echo.
- Finding speakers needs more memory the longer the recording is: 1.0 GB for 5 minutes and 2.4 GB for 29 (the test
  recording repeated 6 times, where a 7th voice appeared). At that rate 3 h 22 min would need about 12 GB. Nothing longer than
  29 minutes was tested. Running out of memory fails that recording only.
- Laughter and breathing may land with a speaker or be left out.

## Testing

- Unit tests with stand-in engines: names and numbering, equal lengths, silence during overlaps, margins that stop at the
  next speaker, the 2-second rule, 0, 1, 7 and 8 speakers, no background, turning down, skipping, `--overwrite` with fewer
  speakers, a failure in each step leaving nothing behind, folder rules for all tools, help and import rules.
- With the test recording on the processor: the same 6 voices, and a second run gives the same files. The same on an NVIDIA
  card when one is available.
- Choosing the device and the speech model, with and without a card.
- `transcribe` before and after the move: identical files for recordings that repeat exactly. This needs
  a PC with an NVIDIA card.
- Nothing from `samples/` or any separated audio is committed.
