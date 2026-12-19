# Translation quality

On the four sample songs, 36-75 % of lines keep the same meaning and emotion as the published translation.
That is good enough for its purpose: a rough translation of dialogue, and of songs that have no published one.
Where exact English matters, give a published translation with `--translation`.

These numbers come from `scripts/evaluate.py`, which is for development only and needs `samples/`.

## How songs are translated

A first pass over the whole song records the story, the perspective and notes on idioms. The song is then
translated by stanza, at most 12 captions at a time. A vocal gap of 2 s or more, or a blank line in a `.txt`,
starts a new stanza.

Replies are requested as structured JSON with exactly one item per line and checked by item number. A
missing item is retried once inside its stanza.

English captions above 20 characters per second are flagged `reading speed` in the report. `--check` also
flags perspective changes and stiff English.

## Earlier measurements

These were made with the earlier per-batch prompt, before songs were translated by stanza, and have not been
repeated with the current one.

| Song language | Captions | Match exact / fuzzy / none | English-lyric skipped | Judged n | Same meaning |
|---|---|---|---|---|---|
| Japanese | 32 | 18 / 13 / 1 | 12 | 13 | 12 (92%) |
| Korean | 51 | 3 / 44 / 4 | 2 | 19 | 16 (84%) |

They come from `scripts/translation_probe.py <song.lrc> <bilingual.txt>` (development only). It translates a
sample `.lrc` with `qwen3.5:9b` in music mode, matches each caption to a published English line by its native
text, and has `gpt-oss:20b` judge whether the meanings agree. Our line must not omit or contradict the
published meaning. Wording, style, and extra published text that belongs to a neighbouring line do not
count as differences. Lines whose lyric is already English are skipped. Output goes to `samples/probe/`, which
git ignores.

Treat the table as a sanity check, not a benchmark:

- The samples are small, with one run per song, and the judge is noisy. One more mismatch would put the
  Korean song (Blue) under 80%.
- Blue's pairing is mostly fuzzy, because the `.lrc` splits lines differently from the published pairs.
- The mismatches were one dropped nuance (a question turned into a statement), one near-synonym verb that
  shifts the sense slightly (Korean), and lines that cover only part of a longer published line. The judge reads
  that last kind as an omission or a change of subject, but it comes from the matching, not the translation.
- At least one Korean mismatch, the first unit, is the judge's or the matching's fault. The judge flagged extra
  published text that belongs to the next caption, which its own rule says is not a difference. Applied
  consistently, Korean would be about 17/19 (89%).
- A per-caption first attempt scored lower because of line-splitting differences and was discarded.
- Ollama sometimes fails to load a model with a CUDA init error right after another model was unloaded. The
  probe waits and retries.
