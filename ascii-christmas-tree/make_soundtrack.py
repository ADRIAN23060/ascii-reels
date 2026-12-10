"""Bangun soundtrack.wav (18 s, musik + SFX) dan demo MP3 dari audio.py."""
import os
import subprocess

import numpy as np

import audio

SR = audio.SR
DUR = 18.0
HERE = os.path.dirname(os.path.abspath(__file__))
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")


def build_soundtrack() -> np.ndarray:
    music = audio.last_christmas()
    n = int(SR * DUR)
    out = np.zeros(n, np.float32)
    out[:min(n, len(music))] += music[:min(n, len(music))] * 0.82

    def put(t, sig, amp=1.0):
        i = int(SR * t)
        seg = sig[:max(0, n - i)]
        out[i:i + len(seg)] += seg * amp

    put(0.0, audio.sfx_whoosh(1.25, 0.35))
    for k in range(6):                       # kado muncul
        put(7.00 + 0.22 * k, audio.sfx_pop(), 0.9)
    put(9.0, audio.sfx_sparkle(), 0.55)      # lampu mulai
    put(12.9, audio.sfx_sparkle(), 0.5)      # bintang
    put(13.10, audio.sfx_bell(1046.5, 1.3, 0.55), 1.0)
    put(13.45, audio.sfx_bell(1568.0, 1.3, 0.45), 1.0)

    f = int(SR * 0.30)
    out[:f] *= np.linspace(0, 1, f)
    g = int(SR * 1.5)
    out[-g:] *= np.linspace(1, 0, g)
    out = np.tanh(out * 1.25) * 0.90
    return out.astype(np.float32)


if __name__ == "__main__":
    st = build_soundtrack()
    wav = os.path.join(HERE, "soundtrack.wav")
    audio._write(wav, st)
    print("soundtrack.wav", os.path.getsize(wav), "bytes  peak %.3f" % float(np.max(np.abs(st))))

    demo = os.path.join(HERE, "last_christmas_demo.mp3")
    tmp = os.path.join(HERE, "assets", "cache", "last_christmas.wav")
    if not os.path.exists(tmp):
        audio._write(tmp, audio.last_christmas())
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", tmp, "-c:a", "libmp3lame",
                    "-b:a", "192k", demo], check=True)
    print("demo:", demo, os.path.getsize(demo), "bytes")
