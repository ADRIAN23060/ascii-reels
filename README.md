# ASCII Reels

Two procedural animations written from scratch in Python — no sprites, no image
files, no stock footage. Every pixel (or character) and every sound is computed
per frame by numpy, then played back in a pygame window or piped into ffmpeg.

| Project | What it is | Look |
|---|---|---|
| [`ascii-christmas-tree`](ascii-christmas-tree) | A 3D Christmas tree drawn with coloured text characters, built up stage by stage: needles grow from the bottom up, garland wraps, gifts appear, 170 lights switch on one by one, star blooms on top | ![christmas tree](ascii-christmas-tree/screenshots/build_17.00s.png) |
| [`dot-scene`](dot-scene) | A coastal level-crossing scene rendered as a 216×228 dot matrix and framed inside a fake code editor. Day → sunset → night cycle, a 4-car train every 20 s, barrier arms that lower and rise on cue | ![dot scene](dot-scene/screenshots/sheet.png) |

Both projects render at a fixed 30 fps timeline, so recorded video stays in sync
with the synthesized audio.

- `ascii-christmas-tree/preview.mp4` — 18 s, with music and sound effects
- `dot-scene/preview.mp4` — 20 s, with the full soundtrack and crossing SFX

---

## Requirements

- **Python 3.10** (`py -3.10` on Windows; `python3.10` elsewhere)
- **numpy** and **pygame** — `pip install -r requirements.txt`
- **ffmpeg** — only needed for recording MP4. Put it on `PATH`, or pass its
  location through the `FFMPEG` environment variable.

```bash
# from the repo root
py -3.10 -m pip install -r requirements.txt
```

## Quick start

```bash
# Christmas tree — opens an 18 s looping build-up in a window
cd ascii-christmas-tree
py -3.10 tree.py

# Coastal train crossing — opens the 20 s looping scene with audio
cd ../dot-scene
py -3.10 dot_scene.py
```

Both windows close with `Esc` (or `Q`). Sound is synthesized on the fly if no
music file is present, so nothing else has to be downloaded to see them run.

---

## 1. ASCII Christmas Tree

A rotating tree made of characters. The build-up is a scripted timeline, not a
random animation: each element owns a time window and eases in.

```bash
cd ascii-christmas-tree

py -3.10 tree.py                    # live window, with audio
py -3.10 tree.py --frames           # 7 stills into screenshots/ (headless)
py -3.10 tree.py --bench            # measure headless frame rate
py -3.10 tree.py --record 18 out.mp4   # render 18 s to MP4 (needs ffmpeg)
```

| Key | Action |
|---|---|
| `Space` | pause / resume |
| `R` | restart from 0 s |
| `M` | mute / unmute |
| `S` | save a screenshot into `screenshots/` |
| `Esc` / `Q` | quit |

Timeline: trunk at 1.1 s → needles 1.3–6.3 s → garland 3.0–6.5 s → ornaments
6.0–9.6 s → 12 gifts in a full circle plus 3 stacked 7.0–8.9 s → 170 lights
9.0–13.0 s → star at 13.0 s → "Merry Christmas" underneath.

Audio: `audio.py` synthesizes the pad, bells and effects with numpy. If you drop
`assets/music.mp3` (or `.ogg` / `.wav`) into the folder it is used as the backing
track instead; otherwise the generated score is used. `make_soundtrack.py` is the
offline helper that renders `soundtrack.wav` (music + SFX) from that same synth.

See [`ascii-christmas-tree/README.md`](ascii-christmas-tree/README.md) for the
full element-by-element breakdown.

## 2. Dot Scene — coastal train crossing

The scene is one `float32` array of `228×216×3` per frame, quantized onto a
216×228 dot grid and scaled 3×, then framed as a 720×1280 code editor with a
syntax-highlighted source listing, a terminal line and a mascot.

```bash
cd dot-scene

py -3.10 dot_scene.py                       # live window, song + SFX
py -3.10 dot_scene.py --mute                # no sound
py -3.10 dot_scene.py --frames 1,6,11,16    # PNGs into screenshots/
py -3.10 dot_scene.py --bench 180           # frame-rate benchmark
py -3.10 dot_scene.py --record 20 out_silent.mp4   # silent MP4 (needs ffmpeg)
```

| Key | Action |
|---|---|
| `Space` | pause (audio pauses too) |
| `R` | restart animation and song |
| `M` | mute / unmute |
| `S` | screenshot |
| `Esc` / `Q` | quit |

### Adding the audio track to a recording

`--record` writes video only. Mux the soundtrack afterwards:

```bash
# 20 s loop preview (uses the pre-made 20 s bed)
py -3.10 audio.py --bed music/bed.wav
"/c/ffmpeg-9.0.1-essentials_build/bin/ffmpeg.exe" -y \
  -i out_silent.mp4 -i audio.wav \
  -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k -shortest \
  -movflags +faststart out.mp4
```

With ffmpeg already on `PATH`, drop the long path and just call `ffmpeg`.
On Windows the command above is written for git-bash; in PowerShell use
`ffmpeg.exe` and a native path such as `C:\ffmpeg\bin\ffmpeg.exe`.

### Music variants

The preview was scored with a royalty-free track (*Bûche de Noël*). The repo
ships only the 20 s bed (`music/bed.wav`) so it stays small. To use your own
song:

```bash
py -3.10 audio.py --song music/yours.wav music/song_yours.wav   # full song, leveled
py -3.10 audio.py --full music/yours.wav audio_full.wav          # long-form mix
py -3.10 dot_scene.py --music music/song_yours.wav               # play live with it
py -3.10 scripts/mkbed.py                                       # rebuild a seamless 20 s bed
```

If a track is missing the app prints `[audio] gagal memuat …` and keeps running
silently — the visuals never depend on the audio files.

---

## Repository layout

```
ascii-reels/
├── ascii-christmas-tree/
│   ├── tree.py              # scene + pygame player + --frames/--record/--bench
│   ├── audio.py             # numpy synthesizer + mixer
│   ├── make_soundtrack.py   # offline render of soundtrack.wav / demo MP3
│   ├── preview.mp4          # 18 s render with audio
│   └── screenshots/         # build-up stills
├── dot-scene/
│   ├── dot_scene.py         # scene + editor frame + CLI
│   ├── audio.py             # procedural SFX + song mixer (--sfx/--bed/--song/--full)
│   ├── scripts/mkbed.py     # seamless 20 s loop from a full song
│   ├── music/bed.wav        # 20 s bed used by --bed
│   ├── preview.mp4          # 20 s render with audio
│   └── screenshots/         # contact sheets
└── requirements.txt
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: numpy` / `pygame` | `py -3.10 -m pip install -r requirements.txt` |
| `py: command not found` | Use `python3.10` instead of `py -3.10` |
| `[audio] gagal memuat …` | Normal when a track is absent — the scene still runs. Generate one with `audio.py` as shown above |
| `--record` does nothing / `ffmpeg not found` | Install ffmpeg, or set `FFMPEG=/path/to/ffmpeg` before the command |
| Window is bigger than the screen | Both apps auto-fit; on very small screens close other windows or lower the OS scaling |
| Recording is slow | Encoding runs at ~13 fps of render time for `dot-scene`; a 20 s clip takes roughly 45–60 s |

## Credits

Scene and character logic are original implementations; the concept and the
build-up pacing were inspired by ASCII-art reels on Instagram
(`@leptoascii`, `@dwcminh.ascii`). Music in the previews is royalty-free
(*Bûche de Noël*, *Gingerbread Cookies* by tonboとんぼ). Everything else —
geometry, shading, quantization, synthesis — is generated by the code in this
repo.
