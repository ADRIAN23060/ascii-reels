"""Build a seamless 20 s music bed (equal-power crossfade of the tail into the head).

usage: py -3.10 scripts/mkbed.py music/song.wav <start_sec> music/bed.wav
"""
import sys, wave, numpy as np

DUR, XF = 20.0, 1.2

def read(path):
    w = wave.open(path)
    sr, ch = w.getframerate(), w.getnchannels()
    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, ch)
    w.close()
    a = a.astype(np.float32) / 32768.0
    if ch == 1:
        a = np.repeat(a, 2, axis=1)
    if sr != 44100:                      # linear resample to 44.1 kHz
        idx = np.arange(int(len(a) * 44100 / sr)) * (sr / 44100.0)
        i0 = np.floor(idx).astype(np.int64).clip(0, len(a) - 1)
        i1 = np.minimum(i0 + 1, len(a) - 1)
        f = (idx - i0)[:, None].astype(np.float32)
        a = a[i0] * (1.0 - f) + a[i1] * f
    return a

def write(path, a):
    w = wave.open(path, "wb")
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(44100)
    w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())
    w.close()

src, start, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
a = read(src)
s0 = int(start * 44100)
n = int(DUR * 44100)
xf = int(XF * 44100)
x = a[s0:s0 + n + xf]
assert len(x) == n + xf, "source too short"

y = x[:n].copy()
t = np.linspace(0.0, 1.0, xf, endpoint=False, dtype=np.float32)
fin, fout = np.sin(0.5 * np.pi * t) ** 2, np.cos(0.5 * np.pi * t) ** 2
y[:xf] = x[:xf] * fin[:, None] + x[n:n + xf] * fout[:, None]
write(out, y)
print("wrote", out, "%.2f s" % (len(y) / 44100))
