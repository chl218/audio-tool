# translate

Translates Japanese, Korean or Chinese subtitles and lyrics into English with a local Ollama model. The
result has the same format, lines and times as the input, so subtitles from anywhere will do.

```
audio-tool translate "song.ja.srt" --music
audio-tool translate "C:\music\album" --music        # every native .srt in a folder
audio-tool translate "*.lrc"
audio-tool translate "song.ja.srt" --check           # also flags doubtful lines
audio-tool translate "song.ja.srt" --music --lyric-marks notes   # ♪ line ♪
```

| Input | Output |
|---|---|
| `song.ja.srt` | `song.ja-en.srt`, `song.translate-report.txt` |
| `song.lrc` | `song.<lang>-en.lrc`, `song.lrc.translate-report.txt` |
| `song.txt` | `song.<lang>-en.txt`, `song.txt.translate-report.txt` |

The report lists every caption the tool is unsure of.

It needs Ollama running with `qwen3.5:9b`; `--llm` picks another model. `--check` uses the same one, so it can miss
its own mistakes. `--check-llm` names a different model for a second opinion.

Expect a rough translation, meant for dialogue and for songs that have no published one.

## Songs and speech

`.lrc` and `.txt` files are always songs. An `.srt` is a song with `--music`, or when its `song.lrc` or
`song.txt` is beside it; otherwise it is translated as speech. The summary says `as song` or `as speech`.

An SRT alone does not say that it was sung, so keep the lyrics in the same folder or pass `--music`. Watch for
this after `transcribe --out subs`, which puts the SRT away from its lyrics.

## If Ollama stops answering

A call that gets no answer is tried three times. If Ollama is still silent, the rest of that file is written as
`[translation failed]`, the file counts as failed (exit code 1), and the run goes on to the next one.

Run the same command again to redo it; `--overwrite` is not needed. If you have edited the unfinished English,
or deleted its report, the file is left alone.

## Flags worth knowing

- `--translation FILE`: use a published translation where it matches. A `song.en.txt` beside the input is
  found by itself. Do this where exact English matters; see
  [translation quality](../../../docs/translation-quality.md) and [file names](../../../docs/file-names.md).
- `--lang yue`: needed only when the file name does not say so, as `song.yue.srt` does.
- `--lyric-marks notes` or `italic`: marks the sung lines of a song, in SRT output only. `italic` writes
  `<i>...</i>`; check once in Resolve that its SRT import shows it as italics.

`audio-tool translate --help` lists them all.
