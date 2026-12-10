# Dot Scene — Coastal Train Crossing

A seaside level crossing rendered as a 216×228 dot matrix, framed inside a fake
code editor: syntax-highlighted source listing on top, the scene in the middle,
a terminal line and a mascot at the bottom. Output is 720×1280, 30 fps, looping
every 20 s.

![contact sheet](screenshots/contact.png)

Per frame the scene is built as a `float32` RGB array, quantized onto the dot
grid, scaled 3× and composited into the editor chrome. The 20 s cycle runs day →
sunset → night with a 4-car train passing, barrier arms lowering and rising, sea
sparkle, lighthouse beam and blinking signals — all driven by one timeline so the
SFX land on the right frames.

## Run

```bash
py -3.10 -m pip install -r ../requirements.txt   # numpy + pygame, once
py -3.10 dot_scene.py                            # live window, song + SFX
```

| Command | Effect |
|---|---|
| `py -3.10 dot_scene.py` | live window (20 s loop) |
| `py -3.10 dot_scene.py --mute` | same, no sound |
| `py -3.10 dot_scene.py --music music/song_buche.wav` | live with a specific track |
| `py -3.10 dot_scene.py --frames 3,9,15` | PNG stills into `screenshots/` (headless) |
| `py -3.10 dot_scene.py --bench` | frame-rate benchmark |
| `py -3.10 dot_scene.py --record 20 out_silent.mp4` | silent MP4 (needs ffmpeg) |

Controls: `Space` pause (audio pauses too) · `R` restart · `M` mute · `S` screenshot · `Esc`/`Q` quit.

If the song file is missing the app prints `[audio] gagal memuat …` and runs
silently — visuals never depend on audio.

## Audio

`audio.py` synthesizes the ambience (sea, cicadas, wind), train rumble, rail
clacks, crossing bells, horn and chime, then mixes them under a music bed.

```bash
py -3.10 audio.py --sfx                          # sfx.wav — the 20 s SFX layer alone
py -3.10 audio.py --bed music/bed.wav            # audio.wav — 20 s preview mix (ships with repo)
py -3.10 audio.py --song music/yours.wav music/song_yours.wav   # level-match a full song for live play
py -3.10 audio.py --full music/yours.wav audio_full.wav         # long-form mix, SFX tiled every 20 s
py -3.10 scripts/mkbed.py                        # rebuild a seamless 20 s bed from a full song
```

`music/bed.wav` is the only audio file in the repo (3.5 MB, 20 s seamless loop).
The full song used for the preview is not redistributed — see credits in the
root README.

## Recording to MP4

```bash
py -3.10 dot_scene.py --record 20 out_silent.mp4
py -3.10 audio.py --bed music/bed.wav
ffmpeg -y -i out_silent.mp4 -i audio.wav -map 0:v:0 -map 1:a:0 \
       -c:v copy -c:a aac -b:a 192k -shortest -movflags +faststart preview.mp4
```

Rendering runs at roughly 13 fps of scene time, so a 20 s clip takes about a
minute. Long-form version: `--record 152 out_silent.mp4` with `audio_full.wav`.
