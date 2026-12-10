"""Procedural soundtrack for sakura_crossing — 24 s, synced to the video timeline.

Everything is synthesised with numpy: no samples, no external assets.
Output: audio.wav (44.1 kHz, 16-bit, stereo).
"""
import math
import sys
import wave

import numpy as np

SR = 44100
DUR = 20.0
N = int(SR * DUR)
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- helpers


def tvec(n):
    return np.arange(n) / SR


def fft_filter(x, lo=None, hi=None, order=2):
    """Smooth band shaping in the frequency domain (no scipy needed)."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    g = np.ones_like(f)
    if hi:
        g = g / (1.0 + (f / hi) ** order)
    if lo:
        g = g / (1.0 + (lo / np.maximum(f, 1.0)) ** order)
    return np.fft.irfft(X * g, n=len(x)).astype(np.float32)


def adsr(n, a=0.01, d=0.1, s=0.7, r=0.2):
    a, d, r = (max(1, int(x * SR)) for x in (a, d, r))
    e = np.ones(n, dtype=np.float32) * s
    a = min(a, n)
    e[:a] = np.linspace(0.0, 1.0, a) ** 1.4
    d = min(d, n - a)
    if d > 0:
        e[a:a + d] = np.linspace(1.0, s, d)
    r = min(r, n)
    if r > 0:
        e[-r:] *= np.linspace(1.0, 0.0, r) ** 1.2
    return e


def add(buf, start, sig, gain=1.0):
    i = int(start * SR)
    if i >= len(buf) or i + len(sig) <= 0:
        return
    j = min(len(buf), i + len(sig))
    buf[i:j] += sig[: j - i] * gain


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


# ---------------------------------------------------------------- music


def pluck(freq, dur=1.6, bright=1.0):
    """Additive plucked string: harmonics with rising decay + soft transient."""
    n = int(dur * SR)
    t = tvec(n)
    out = np.zeros(n, dtype=np.float32)
    for h in range(1, 9):
        f = freq * h * (1.0 + 0.0007 * h * h)
        if f > SR * 0.45:
            break
        amp = (1.0 / h ** 1.55) * (bright ** (h - 1))
        dec = 1.1 + h * 1.15
        out += (amp * np.exp(-dec * t) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6))).astype(np.float32)
    # hammer noise
    nz = fft_filter(rng.normal(0, 1, n).astype(np.float32), lo=900, hi=5200)
    out += 0.09 * nz * np.exp(-70 * t)
    return out * adsr(n, 0.004, 0.05, 0.85, 0.5)


def pad_note(freq, dur, attack=1.6, release=2.2):
    n = int(dur * SR)
    t = tvec(n)
    out = np.zeros(n, dtype=np.float32)
    for det in (-0.6, 0.0, 0.7):
        for h in range(1, 7):
            f = freq * h + det * h
            amp = 1.0 / h ** 2.1
            out += (amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 6))).astype(np.float32)
    e = np.ones(n, dtype=np.float32)
    a = min(int(attack * SR), n)
    e[:a] = np.linspace(0.0, 1.0, a) ** 1.5
    r = min(int(release * SR), n)
    e[-r:] *= np.linspace(1.0, 0.0, r)
    return out * e * 0.16


def build_music():
    buf = np.zeros(N, dtype=np.float32)
    bars = [
        (0.0, [50, 57, 62, 66]),    # Dmaj7
        (6.0, [47, 54, 59, 62]),    # Bm7
        (12.0, [43, 50, 55, 59]),   # Gmaj7
        (18.0, [45, 52, 57, 61]),   # A6
    ]
    for start, chord in bars:
        for k, m in enumerate(chord):
            add(buf, start, pad_note(midi(m + 12), 7.4), 0.55 if k else 0.75)
        # sparse arpeggio over the bar
        tones = [m + 12 for m in chord] + [chord[0] + 24, chord[1] + 24]
        tt = start
        i = 0
        while tt < start + 5.9:
            m = tones[i % len(tones)] + (12 if i % 5 == 4 else 0)
            vel = 0.42 + 0.30 * rng.random()
            add(buf, tt, pluck(midi(m), 1.7, bright=0.62), vel * 0.42)
            tt += 0.5 * (1 if rng.random() < 0.78 else 2)
            i += 1
    return buf


# ---------------------------------------------------------------- ambience


def build_sea():
    nz = rng.normal(0, 1, N).astype(np.float32)
    sea = fft_filter(nz, lo=120, hi=1100, order=3)
    t = tvec(N)
    swell = 0.55 + 0.45 * np.sin(2 * np.pi * t / 7.3 - 1.1) ** 2
    swell *= 0.75 + 0.25 * np.sin(2 * np.pi * t / 3.1 + 0.4)
    return sea * swell * 0.055


def build_cicada():
    """Daytime buzz, fades out around dusk and returns at dawn."""
    t = tvec(N)
    nz = rng.normal(0, 1, N).astype(np.float32)
    band = fft_filter(nz, lo=3600, hi=6800, order=3)
    flutter = 0.6 + 0.4 * np.sin(2 * np.pi * 47 * t) * np.sin(2 * np.pi * 0.7 * t + 1.0)
    day = np.clip((np.cos(2 * np.pi * (t - 1.5) / 24.0) + 0.35) / 1.35, 0, 1) ** 1.6
    return band * flutter * day * 0.055


def build_wind():
    nz = rng.normal(0, 1, N).astype(np.float32)
    w = fft_filter(nz, lo=300, hi=1500, order=2)
    t = tvec(N)
    return w * (0.5 + 0.5 * np.sin(2 * np.pi * t / 5.4 + 2.0)) * 0.020


# ---------------------------------------------------------------- sfx


def bell(freq=1180.0, dur=0.5, gain=1.0):
    n = int(dur * SR)
    t = tvec(n)
    out = np.zeros(n, dtype=np.float32)
    for mult, amp, dec in ((1.0, 1.0, 9.0), (2.02, 0.45, 14.0), (3.01, 0.22, 19.0), (4.97, 0.10, 26.0)):
        out += (amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-dec * t)).astype(np.float32)
    return out * adsr(n, 0.002, 0.02, 0.9, 0.12) * gain


def build_crossing_bells():
    """Two-tone kan-kan-kan while each barrier is down (matches barrier_state)."""
    buf = np.zeros(N, dtype=np.float32)
    windows = [(1.8, 10.1, 4.6)]              # one crossing per 20 s cycle
    for w0, w1, head in windows:
        tt = w0
        k = 0
        while tt < w1 - 0.3:
            f = 1180.0 if k % 2 == 0 else 940.0
            # quieter once the train is already at the crossing
            g = 0.95 if tt < head else 0.55
            add(buf, tt, bell(f, 0.55, g))
            tt += 0.42 + 0.06 * math.sin(k * 0.7)
            k += 1
    return buf * 0.16


def build_train():
    """Rumble + rail clacks + brake squeal, panned by position."""
    rum = np.zeros(N, dtype=np.float32)
    clack = np.zeros(N, dtype=np.float32)
    nz = rng.normal(0, 1, N).astype(np.float32)
    rumble_src = fft_filter(nz, hi=150, order=3)
    hum = np.sin(2 * np.pi * 58 * tvec(N)).astype(np.float32)
    passes = [(3.2, 9.0, 0.0)]
    t = tvec(N)
    for a, b, side in passes:
        # proximity envelope: rises fast, holds, falls
        e = np.clip(np.minimum((t - a) / 0.9, (b - t) / 0.9), 0, 1) ** 0.8
        e = e * (0.75 + 0.25 * np.sin(2 * np.pi * t * 3.1))
        rum += (rumble_src * 0.9 + hum * 0.25) * e
        # clacks every ~0.27 s while the train is in frame
        tt = a
        while tt < b:
            jitter = rng.normal(0, 0.012)
            m = int((tt + jitter) * SR)
            if 0 <= m < N - 2000:
                n = 2200
                tt2 = tvec(n)
                c = fft_filter(rng.normal(0, 1, n).astype(np.float32), lo=700, hi=3600)
                c = c * np.exp(-34 * tt2)
                c += 0.5 * np.sin(2 * np.pi * 132 * tt2) * np.exp(-40 * tt2)
                amp = float(np.clip((np.minimum((tt - a) / 0.9, (b - tt) / 0.9)), 0, 1))
                clack[m:m + n] += c * amp
            tt += 0.27 + rng.normal(0, 0.008)
    return rum * 0.16, clack * 0.10


def build_horn():
    """Two-tone crossing horn as each train reaches the crossing."""
    buf = np.zeros(N, dtype=np.float32)
    for start in (4.0,):
        for off, dur, f1, f2 in ((0.0, 0.55, 311.0, 415.0), (0.62, 0.42, 311.0, 415.0)):
            n = int(dur * SR)
            t = tvec(n)
            s = (np.sin(2 * np.pi * f1 * t) + 0.8 * np.sin(2 * np.pi * f2 * t)
                 + 0.35 * np.sin(2 * np.pi * f1 * 2 * t))
            s = s * adsr(n, 0.03, 0.1, 0.85, 0.18)
            add(buf, start + off, s.astype(np.float32), 0.09)
    return buf


def build_chime():
    """Soft sakura chime on the light transitions."""
    buf = np.zeros(N, dtype=np.float32)
    for start, m in ((0.3, 86), (5.2, 81), (10.1, 78), (15.2, 85), (18.8, 90)):
        add(buf, start, pluck(midi(m), 2.6, bright=0.9), 0.16)
    return buf


# ---------------------------------------------------------------- mix


def reverb(x, mix=0.22, decay=1.6):
    n_ir = int(1.2 * SR)
    ir = rng.normal(0, 1, n_ir).astype(np.float32) * np.exp(-decay * tvec(n_ir) * 4.0)
    ir = fft_filter(ir, lo=220, hi=4200)
    ir /= np.abs(ir).sum() ** 0.5
    size = 1
    while size < len(x) + n_ir:
        size *= 2
    wet = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), n=size)[: len(x)]
    return x * (1.0 - mix) + wet.astype(np.float32) * mix * 3.0


def duck_curve(amount=0.24, attack=0.35, release=0.75):
    """Dip the music bed while a train is passing so the sfx cut through."""
    t = tvec(N)
    env = np.zeros(N, dtype=np.float32)
    for a, b in ((3.2, 9.0),):
        e = np.clip(np.minimum((t - a) / attack, (b - t) / release), 0, 1)
        env = np.maximum(env, e.astype(np.float32))
    return (1.0 - amount * env)[:, None]


def load_bed(path):
    """Read an external music bed (44.1 kHz stereo wav) and fit it to the timeline."""
    with wave.open(path) as w:
        assert w.getframerate() == SR, f"bed must be {SR} Hz"
        n = w.getnframes()
        ch = w.getnchannels()
        x = np.frombuffer(w.readframes(n), "<i2").astype(np.float32) / 32768.0
    x = x.reshape(-1, ch)
    if ch == 1:
        x = np.repeat(x, 2, axis=1)
    left, right = x[:, 0].copy(), x[:, 1].copy()
    if len(left) < N:
        pad = N - len(left)
        left = np.concatenate([left, np.zeros(pad, dtype=np.float32)])
        right = np.concatenate([right, np.zeros(pad, dtype=np.float32)])
    return left[:N], right[:N]



def seam_xfade(x, xf):
    """Blend the tail into the head so a looped buffer has no seam click."""
    y = x.copy()
    n = len(y)
    if xf <= 0 or n < 4 * xf:
        return y
    w = np.sin(np.linspace(0.0, np.pi / 2, xf, dtype=np.float32)) ** 2
    y[:xf] = y[:xf] * w + y[n - xf:] * (1.0 - w)
    return y


def load_song(path):
    """Read a whole song (any sample rate / channel count) as 44.1 kHz stereo float32."""
    with wave.open(path) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        x = np.frombuffer(w.readframes(n), "<i2").astype(np.float32) / 32768.0
    x = x.reshape(-1, ch)
    if ch == 1:
        x = np.repeat(x, 2, axis=1)
    if sr != SR:
        m = int(round(len(x) * SR / sr))
        idx = np.linspace(0.0, len(x) - 1.0, m)
        i0 = np.floor(idx).astype(np.int64)
        i1 = np.minimum(i0 + 1, len(x) - 1)
        f = (idx - i0).astype(np.float32)[:, None]
        x = x[i0] * (1.0 - f) + x[i1] * f
    return x.astype(np.float32)


def build_layer():
    """20 s ambience + crossing sfx + rail rumble, ready to loop under the visuals."""
    amb = build_sea() + build_cicada() + build_wind()
    rum, clack = build_train()
    sfx = build_crossing_bells() + build_horn() + clack + build_chime()
    layer = amb * 1.7 + sfx * 1.35 + rum * 0.60
    layer = seam_xfade(layer, int(0.25 * SR))
    fi = int(0.02 * SR)
    layer[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    layer[-fi:] *= np.linspace(1, 0, fi, dtype=np.float32)
    layer = np.tanh(layer * 1.15) / 1.15
    layer *= 0.60 / max(1e-9, float(np.abs(layer).max()))
    return layer.astype(np.float32)


def write_wav(path, st):
    pcm = (np.clip(st, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def duck_curve_at(t):
    """Same dip as duck_curve(), evaluated at arbitrary times (for full-length mixes)."""
    env = np.zeros(len(t), dtype=np.float32)
    for a, b in ((3.2, 9.0),):
        e = np.clip(np.minimum((t - a) / 0.35, (b - t) / 0.75), 0, 1)
        env = np.maximum(env, e.astype(np.float32))
    return 1.0 - 0.24 * env


def main():
    args = sys.argv[1:]
    bed_path = args[args.index("--bed") + 1] if "--bed" in args else None

    amb = build_sea() + build_cicada() + build_wind()
    rum, clack = build_train()
    sfx = build_crossing_bells() + build_horn() + clack + build_chime()

    # --- 20 s loop layer only (played on a second channel under the full song) ---
    if "--sfx" in args:
        layer = build_layer()
        write_wav("sfx.wav", np.stack([layer, layer], axis=1))
        print(f"wrote sfx.wav   {len(layer) / SR:.2f}s  peak {np.abs(layer).max():.3f}"
              f"  rms {np.sqrt((layer ** 2).mean()):.4f}  [loop layer]")
        return

    # --- full song, untouched length, sfx tiled every 20 s ---
    if "--full" in args:
        k = args.index("--full")
        song = load_song(args[k + 1])
        layer = build_layer()
        n_song = len(song)
        n = int(np.ceil(n_song / N)) * N              # whole 20 s cycles, so sfx stays in sync
        st = np.zeros((n, 2), dtype=np.float32)
        st[:n_song] = song
        st[:n_song] *= 0.060 / max(1e-9, float(np.sqrt((song ** 2).mean())))
        t = np.arange(n, dtype=np.float32) / SR
        st *= duck_curve_at(t)[:, None]
        st += np.tile(layer, n // N)[:, None]
        st = np.tanh(st * 1.15) / 1.15
        st *= 0.92 / max(1e-9, float(np.abs(st).max()))
        out = args[k + 2] if len(args) > k + 2 else "audio_full.wav"
        write_wav(out, st)
        print(f"wrote {out}  {n / SR:.2f}s ({n_song / SR:.2f}s lagu + ekor)  peak {np.abs(st).max():.3f}"
              f"  rms {np.sqrt((st ** 2).mean()):.4f}  [full song]")
        return

    # --- level-matched song for live playback (loops on its own, independent of the 20 s scene) ---
    if "--song" in args:
        k = args.index("--song")
        song = load_song(args[k + 1])
        song *= 0.060 / max(1e-9, float(np.sqrt((song ** 2).mean())))
        song *= min(1.0, 0.45 / max(1e-9, float(np.abs(song).max())))
        out = args[k + 2] if len(args) > k + 2 else "music/song_44k.wav"
        write_wav(out, song)
        print(f"wrote {out}  {len(song) / SR:.2f}s  peak {np.abs(song).max():.3f}"
              f"  rms {np.sqrt((song ** 2).mean()):.4f}  [live song]")
        return

    if bed_path:
        bl, br = load_bed(bed_path)
        bed = np.stack([bl, br], axis=1)
        bed *= 0.060 / max(1e-9, float(np.sqrt((bed ** 2).mean())))   # music ~6 dB under the SFX
        bed *= duck_curve()
        st = bed.copy()
        # ambience + crossing sfx sit under the bed, in both channels
        st[:, 0] += amb * 1.7 + sfx * 1.35
        st[:, 1] += amb * 1.7 + sfx * 1.35
        st += rum[:, None] * 0.60
        label = f"bed {bed_path}"
    else:
        music = reverb(build_music(), 0.30)
        mono = music * 0.62 + amb + sfx + rum * 0.55
        d = int(0.011 * SR)
        left = mono.copy()
        right = np.concatenate([np.zeros(d, dtype=np.float32), mono[:-d]]) * 0.97
        st = np.stack([left, right], axis=1)
        label = "generated score"

    # air, slightly decorrelated per channel
    st[:, 0] += fft_filter(rng.normal(0, 1, N).astype(np.float32), lo=400, hi=2400) * 0.003
    st[:, 1] += fft_filter(rng.normal(0, 1, N).astype(np.float32), lo=400, hi=2400) * 0.003

    st = np.tanh(st * 1.15) / 1.15          # soft clip
    st *= 0.92 / max(1e-9, float(np.abs(st).max()))

    # loop-safe: the bed is already seam-continuous, so only de-click, no musical fade
    fi, fo = int(0.06 * SR), int(0.12 * SR)
    st[:fi] *= np.linspace(0, 1, fi)[:, None] ** 1.2
    st[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.2

    pcm = (np.clip(st, -1, 1) * 32767).astype("<i2")
    with wave.open("audio.wav", "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())

    peak = float(np.abs(st).max())
    rms = float(np.sqrt((st ** 2).mean()))
    print(f"wrote audio.wav  {DUR:.2f}s  {SR} Hz stereo  peak {peak:.3f}  rms {rms:.4f}  [{label}]")


if __name__ == "__main__":
    main()
