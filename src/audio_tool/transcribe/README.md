# transcribe

Turns songs and speech into subtitles: one SRT in the original script and one romanized. It handles
Japanese, Korean, Mandarin, Cantonese and English. English audio gets a native track only.

```
audio-tool transcribe "song.mp3" --music
audio-tool transcribe "talk.mp4" --lang ja
audio-tool transcribe "C:\music\album" --music       # every media file in a folder
audio-tool transcribe "*.mp3" --out subs --overwrite
audio-tool transcribe "song.mp3" --realign           # re-time the .lrc lyrics against the audio
```

`song.mp3` gives:

- `song.<lang>.srt`
- `song.<lang>-romaji.srt` (`-pinyin` for Mandarin, `-yale` or `-jyutping` for Cantonese)
- `song.transcribe-report.txt`, which lists every caption the tool is unsure of

For English subtitles, run [`translate`](../translate/README.md) on the result. You can correct the
transcription by hand first.

## Songs and speech

Pass `--music` for songs. Demucs then isolates the vocals, text "heard" during silence is dropped, and
captions can run up to 8 s. A file with lyrics beside it is always treated as a song. Anything else is
treated as speech, with captions up to 6 s.

If `song.lrc` or `song.txt` is next to `song.mp3`, its lyrics become the captions. See [file names](../../../docs/file-names.md).

## Flags worth knowing

- `--realign`: use it when the `.lrc` times are off, for example lyrics timed for another version. The line
  count stays the same; only the times change.
- `--lang yue`: ask for Cantonese explicitly. Detection can label Cantonese speech as Mandarin, and sung
  Cantonese is often written in standard Chinese. `--cantonese-style jyutping` gives Jyutping instead of Yale.
- `--lang ja`, `ko` or `en`: skips language detection, which helps with mixed-language or very short audio.
- `--whisper-model`: the speech model is `large-v3` with an NVIDIA card and `large-v3-turbo` without one. To use the
  other one, get it first with `audio-tool setup --whisper-model NAME`.
- `--timeline-start`: every SRT time starts at `01:00:00` to match a DaVinci Resolve timeline. Use `0` for
  zero-based times. See [Resolve](../../../docs/resolve.md).

`audio-tool transcribe --help` lists them all.

## Good to know

- The native and romanized SRTs have the same number of captions and identical times.
- Chinese text is always written Traditional (OpenCC `s2twp` for Mandarin, `s2hk` for Cantonese), including
  text taken from an `.lrc`.
- If you transcribe again with `--overwrite`, an English track from before is out of date. `transcribe` says so
  and leaves it alone; `audio-tool translate --overwrite` refreshes it.
- In a folder, `song.vocals.wav`, `song.music.wav`, `song.background.wav` and `song.speaker1.wav` to `song.speaker8.wav`
  are left out while `song.mp3` is beside them, and `clip.audio.wav` while its video is. Naming a file directly always works.
