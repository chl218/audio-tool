# decompose-video

Saves the audio of a video as a `.wav` file. It needs only ffmpeg: no GPU, and no models.

```
audio-tool decompose-video "clip.mp4"                # clip.audio.wav
audio-tool decompose-video "C:\videos" --out audio   # every video in a folder
```

It takes `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi` and `.mxf`. The result is 16-bit, with the sample rate and
channels of the video's audio.

## Good to know

- Only the first audio track is read.
- `may be incomplete` or `may be damaged` in the summary means the video was cut off or damaged. Its audio is
  saved as far as it could be read.
- `clip.mp4` and `clip.mkv` would write the same file, so the second one fails with a message.
- To split the audio of a folder of music videos, run [`decompose-audio`](../decompose_audio/README.md) on the
  same folder afterwards.
