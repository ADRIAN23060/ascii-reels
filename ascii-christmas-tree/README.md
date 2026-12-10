# ASCII Christmas Tree

A rotating 3D Christmas tree drawn entirely with coloured text characters, then
built up stage by stage until the star blooms on top.

![build-up](screenshots/build_17.00s.png)

Everything is generated per frame from numpy: the tree is a set of needle points
in 3D, projected and shaded by depth, then mapped onto a character ramp and
coloured. Audio is synthesized in `audio.py` (pad, bells, effects) so the project
needs no media files at all.

## Run

```bash
py -3.10 -m pip install -r ../requirements.txt   # numpy + pygame, once
py -3.10 tree.py                                 # live window with audio
```

| Command | Effect |
|---|---|
| `py -3.10 tree.py` | live animation in a window |
| `py -3.10 tree.py --frames` | 7 stills into `screenshots/` (headless) |
| `py -3.10 tree.py --bench` | measure headless frame rate |
| `py -3.10 tree.py --record 18 out.mp4` | render 18 s to MP4 (needs ffmpeg) |

Controls: `Space` pause · `R` restart · `M` mute · `S` screenshot · `Esc`/`Q` quit.

## Timeline

| Time | What appears |
|---|---|
| 1.1 s | trunk |
| 1.3 – 6.3 s | needles, whorl by whorl from bottom to top |
| 3.0 – 6.5 s | gold spiral garland following the growth |
| 6.0 – 9.6 s | ornaments (`@` / `O`, red-gold-white) |
| 7.0 – 8.9 s | 12 gift boxes in a full circle + 3 stacked small ones |
| 9.0 – 13.0 s | 170 lights switching on one by one |
| 13.0 s | star on top (arms open in 0.45 s) + light burst |
| 13.5 s | "Merry Christmas" underneath |

The gifts sit on a 360° ring (radius 1.00–1.22, one every ~30°, faces pointing
outwards) and rotate with the tree, so no rotation angle leaves a side empty.

## Audio

`audio.py` synthesizes everything with numpy and mixes it live through
`pygame.mixer`. Drop `assets/music.mp3` (`.ogg` / `.wav` also work) into the
folder to use it as the backing track instead; otherwise the generated score is
used.

Offline helpers:

```bash
py -3.10 make_soundtrack.py   # soundtrack.wav + demo MP3 (music + SFX)
```

To use a track of your own instead of the synth, save it as `assets/music.wav`
(44.1 kHz stereo) and `tree.py` picks it up automatically.

## Recording to MP4

`--record` writes video only. To add sound, render the audio first, then mux:

```bash
py -3.10 make_soundtrack.py
ffmpeg -y -i out.mp4 -i soundtrack.wav -map 0:v -map 1:a \
       -c:v copy -c:a aac -b:a 192k -shortest -movflags +faststart final.mp4
```

The shipped `preview.mp4` was produced exactly this way (18 s, 720×1280).
