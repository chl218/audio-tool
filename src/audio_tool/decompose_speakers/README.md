# decompose-speakers

Splits a conversation into one audio file and one subtitle file per speaker, plus the background. The files are
meant for training voice models, with the subtitles as the matching text.

```
audio-tool decompose-speakers "talk.mp3"
  talk.speaker1.wav   talk.speaker1.en.srt
  talk.speaker2.wav   talk.speaker2.en.srt
  talk.speaker3.wav   talk.speaker3.en.srt
  talk.background.wav

audio-tool decompose-speakers "C:\talks" --out speakers   # every recording in a folder
audio-tool decompose-speakers "talk.mp3" --timeline-start 0   # subtitle times match the .wav files
```

Speakers are numbered in the order they first speak, and the summary shows how long each one talks:

```
talk.mp3   6 speakers: 1 (0:06)  2 (1:15)  3 (1:33)  4 (0:15)  5 (0:20)  6 (0:05); 3 s left out
```

The audio files are 16-bit 44.1 kHz stereo and as long as the recording, so a time in one is the same moment in all.
A speaker's file is silent while that person is not talking. Each file takes about 10 MB per minute of the
recording, however little the person says.

## When one person comes out as two

The tool separates voices, not people. An actor in an interview and in a film scene can sound like two people to it. Above,
speaker 5 is speaker 2 in a film scene, and speaker 4 is speaker 3. Say so and run it again:

```
audio-tool decompose-speakers "talk.mp3" --overwrite --join 2+5 --join 3+4

talk.mp3   4 speakers: 1 (0:06)  2 (1:36)  3 (1:48)  4 (0:05); joined 2+5 and 3+4 of 6
```

- Use the numbers from a run without `--join`. The joined speakers are then numbered again.
- It works for one recording at a time, because each has its own numbers.
- Listen to the files first. Joining two different people puts both in one file.

## Before you train on the result

- **Listen to the files first.** Similar voices can be confused, and the tool cannot tell when that happens. In quick
  exchanges a word or two can land with the wrong person.
- Use `--timeline-start 0`. By default every subtitle time starts at `01:00:00`, for a DaVinci Resolve timeline.
- **Check the subtitles too.** Very short turns and film scenes are the likeliest to have wrong words.
- Check whether one person came out as two speakers, and join them as shown above.
- Laughter and breathing may land with a speaker or be left out.
- No licence was found for the trained model that separates the voices. Check before using the output commercially. See
  [technical notes](../../../docs/technical-notes.md#vocal-separation).

## What is left out

- Where people talk at the same time, every speaker file is silent.
- A voice that talks alone for less than 2 seconds in total gets no file.
- The summary says how many seconds these two add up to. Speech the model did not notice at all is in no file and not
  in that number.
- The model tells at most 8 voices apart. If it finds 8, the summary warns that more people may share a file.
- The background is everything except the voices. It is written only if it is loud enough to hear.

## Speed and length

- With an NVIDIA card (RTX 4090 Laptop), a 5-minute recording takes about 45 seconds.
- Without one, the tool uses the processor and the smaller speech model Whisper large-v3-turbo. On an
  Intel i9-14900HX an 8½-minute interview took about as long as it lasts, and 5 minutes with many short film scenes took
  8 minutes: every short turn costs extra. Expect three to five times the recording's length on an Intel i7-1355U (an
  estimate).
- Recordings over 3 h 22 min are refused. Nothing longer than 29 minutes was tested. Finding the speakers needs more
  memory the longer the recording is: 2.4 GB for 29 minutes, and at that rate about 12 GB for the longest. Accuracy
  may drop on very long recordings, and with loud noise or strong echo.

## Good to know

- `--lang` sets the language. Without it, the tool detects one language for the whole recording.
- If any of a recording's outputs exist, it is skipped. `--overwrite` makes everything again and removes the files of
  speakers that are no longer found. It also replaces files you edited, but touches only the names this tool writes.
- A recording's files appear together when all are complete. If a step fails, the old files stay as they were.
- `no words recognised for speaker 2` in the summary means that speaker has a `.wav` but no `.srt`.
- If any file would be louder than a `.wav` can hold, all are turned down by the same amount, and the summary says so.
- Folders are searched for audio files only. To split a video, name it.
- The files it writes are not taken for new recordings while `talk.mp3` is beside them. Naming a file directly always
  works.
- For English, run [`translate`](../translate/README.md) on an `.srt`. For romanized subtitles, run
  [`transcribe`](../transcribe/README.md) on a speaker's `.wav` with `--overwrite`.
- For songs, use [`decompose-audio`](../decompose_audio/README.md). This tool is for speech.
