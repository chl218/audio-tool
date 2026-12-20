# decompose-audio

Splits a song into its vocals and its music. The vocals are meant for training voice models.

```
audio-tool decompose-audio "song.mp3"                    # song.vocals.wav and song.music.wav
audio-tool decompose-audio "C:\music\album" --out stems  # every song in a folder
```

Both files are 16-bit 44.1 kHz stereo. A 4-minute song takes about 7 seconds on an RTX 4090 Laptop.
Without an NVIDIA card the processor does the work: on an Intel i9-14900HX, a 7½-minute song took 2½ minutes. Run
`audio-tool setup` once first, for the 84 MB vocals model.

## Before you train on the result

- The vocals are every voice in the song, with harmonies, backing singers and reverb. For a voice model of
  one singer, pick songs or passages where only that person sings.
- `may be incomplete` or `may be damaged` in the summary means the song was cut off or damaged. It is saved as
  far as it could be read.
- No licence was found for Demucs' trained models. Check before using the output commercially. The rights to
  the songs are separate. See [technical notes](../../../docs/technical-notes.md#vocal-separation).

## Good to know

- Songs longer than 3 h 22 min are refused. Cut them up first.
- The music is the song minus the vocals, so the two files add back up to the song.
- If either file would be louder than a `.wav` can hold, both are turned down by the same amount, and the
  summary says by how much. This is common with loud songs.
- If only one of the two files exists, only the missing one is made. `--overwrite` makes both again.
- Folders are searched for audio files only. To split a music video, name it, or run
  [`decompose-video`](../decompose_video/README.md) on the folder first.
- The files it writes are not taken for new songs while `song.mp3` is beside them. Naming a file directly
  always works.
- To split a conversation into its speakers, use [`decompose-speakers`](../decompose_speakers/README.md).
- `song.mp3` and `song.flac` would write the same files, so the second one fails with a message.
