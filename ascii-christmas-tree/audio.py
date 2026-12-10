"""Musik + efek suara untuk ASCII Christmas Tree (pygame.mixer).

Musik: aransemen sintesis "Last Christmas" (Wham!) - progresi D-Bm-Em-A,
107 BPM, 4/4, melodi chorus + verse, bass, pad, dan drum mesin.
Bukan rekaman asli; semua nada dibangkitkan numpy, di-cache ke WAV.
Kalau ada assets/music.mp3 (.ogg/.wav), file itu yang dipakai sebagai musik latar.
"""
from __future__ import annotations

import math
import os
import wave

import numpy as np
import pygame

TAU = math.tau
SR = 44100
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "assets", "cache")
ASSETS = os.path.join(HERE, "assets")

SEMI = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
        "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


def nf(name: str) -> float:
    """Nama nada ('A3', 'F#4') -> frekuensi Hz."""
    name = name.strip()
    octv = int(name[-1])
    return 440.0 * 2 ** ((12 * (octv + 1) + SEMI[name[:-1]] - 69) / 12)


# ---------------------------------------------------------------- lagu
BPM = 107
BEAT = 60.0 / BPM                     # 0.5607 s
BAR = 4 * BEAT

CHORDS = {
    "D":  (["D3", "F#3", "A3", "C#4"], "D2"),
    "Bm": (["B3", "D4", "F#4", "A4"], "B2"),
    "Em": (["E3", "G3", "B3", "D4"], "E2"),
    "A":  (["A3", "C#4", "E4", "G4"], "A2"),
}
PROG = ["D", "Bm", "Em", "A"] * 8     # 32 birama

# Chorus "Last Christmas" - 8 birama (32 ketukan), satu baris lirik = 2 birama.
# (ketukan_mulai, durasi, nada)
CHORUS = [
    # "Last Christ-mas, I gave you my heart"  (D, 0-8)
    (0.0, .5, "A3"), (0.5, .5, "A3"), (1.0, 1.0, "B3"), (2.0, .5, "A3"),
    (2.5, .5, "F#3"), (3.0, .5, "E3"), (3.5, .5, "D3"), (4.0, 2.5, "D3"),
    # "But the ver-y next day, you gave it a-way"  (Bm, 8-16)
    (8.0, .5, "B3"), (8.5, .5, "A3"), (9.0, .5, "F#3"), (9.5, .5, "F#3"),
    (10.0, .5, "A3"), (10.5, 1.0, "B3"), (11.5, .5, "D4"), (12.0, .5, "B3"),
    (12.5, .5, "A3"), (13.0, .5, "F#3"), (13.5, 1.5, "F#3"),
    # "This year, to save me from tears"  (Em, 16-24)
    (16.0, .5, "E4"), (16.5, 1.0, "D4"), (17.5, .5, "B3"), (18.0, .5, "A3"),
    (18.5, .5, "G3"), (19.0, .5, "F#3"), (19.5, 2.0, "E3"),
    # "I'll give it to some-one spe-cial"  (A, 24-32)
    (24.0, .5, "A3"), (24.5, .5, "B3"), (25.0, .5, "C#4"), (25.5, .5, "B3"),
    (26.0, .5, "A3"), (26.5, .5, "G3"), (27.0, .5, "F#3"), (27.5, 2.0, "E3"),
]

# Echo penyanyi latar: "(you gave it away)", "(spe-cial)"
ECHO = [
    (14.0, .5, "A3"), (14.5, .5, "F#3"), (15.0, .5, "E3"), (15.5, .5, "F#3"),
    (30.0, .5, "A3"), (30.5, .5, "G3"), (31.0, 1.0, "E3"),
]


def _write(path: str, mono: np.ndarray, stereo: bool = True) -> str:
    a = np.clip(mono, -1, 1)
    if stereo:
        a = np.stack([a, a], 1)
    pcm = (a * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2 if stereo else 1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


def _put(buf: np.ndarray, start: float, sig: np.ndarray) -> None:
    i = int(SR * start)
    if i >= len(buf) or i < 0:
        return
    seg = sig[:len(buf) - i]
    buf[i:i + len(seg)] += seg


def _lead(freq: float, dur: float, amp: float = 1.0) -> np.ndarray:
    """Lead synth: gelombang persegi lembut + vibrato, serangan cepat."""
    n = max(1, int(SR * dur))
    t = np.arange(n) / SR
    vib = 1 + 0.004 * np.sin(TAU * 5.5 * t) * np.minimum(t * 6, 1)
    ph = TAU * freq * np.cumsum(vib) / SR
    x = (np.sin(ph) + 0.28 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)
         + 0.06 * np.sin(5 * ph))
    env = (np.minimum(t * 110, 1) * (0.55 + 0.45 * np.exp(-t * 2.2))
           * np.minimum((dur - t) * 45, 1))
    return (amp * 0.34 * np.clip(env, 0, 1) * x).astype(np.float32)


def _pad(notes: list, dur: float, amp: float = 1.0) -> np.ndarray:
    """Akor synth brass: sawtooth aditif, attack lambat, release halus."""
    n = max(1, int(SR * dur))
    t = np.arange(n) / SR
    x = np.zeros(n, np.float64)
    for nm in notes:
        f = nf(nm)
        for h in range(1, 7):
            x += np.sin(TAU * f * h * t + 0.4 * h) / h
    env = np.minimum(t / 0.09, 1) * np.minimum((dur - t) / 0.25, 1)
    return (amp * 0.055 * np.clip(env, 0, 1) * x / len(notes)).astype(np.float32)


def _bass(freq: float, dur: float, amp: float = 1.0) -> np.ndarray:
    n = max(1, int(SR * dur))
    t = np.arange(n) / SR
    x = np.sin(TAU * freq * t) + 0.30 * np.sin(TAU * 2 * freq * t)
    env = np.minimum(t * 160, 1) * np.exp(-t * 3.0) * np.minimum((dur - t) * 50, 1)
    return (amp * 0.30 * np.clip(env, 0, 1) * x).astype(np.float32)


def _kick(amp: float = 1.0) -> np.ndarray:
    n = int(SR * 0.22)
    t = np.arange(n) / SR
    f = 130 * np.exp(-t * 26) + 48
    env = np.exp(-t * 14)
    return (amp * 0.55 * env * np.sin(TAU * np.cumsum(f) / SR)).astype(np.float32)


def _snare(amp: float = 1.0) -> np.ndarray:
    """Snare bergerbang khas 80-an: burst pendek + ekor tipis."""
    rng = np.random.default_rng(21)
    n = int(SR * 0.26)
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n)
    noise = np.diff(noise, prepend=0) * 0.5 + noise * 0.5
    env = np.exp(-t * 26) + 0.28 * np.exp(-t * 7)
    body = 0.35 * np.sin(TAU * 185 * t) * np.exp(-t * 30)
    return (amp * 0.30 * (noise * env + body)).astype(np.float32)


def _hat(amp: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(5)
    n = int(SR * 0.055)
    t = np.arange(n) / SR
    x = np.diff(rng.normal(0, 1, n), prepend=0)
    return (amp * 0.10 * np.exp(-t * 90) * x).astype(np.float32)


def last_christmas() -> np.ndarray:
    """32 birama (71,8 s) loop: chorus, verse, chorus, chorus."""
    total = len(PROG) * BAR
    buf = np.zeros(int(SR * total) + SR, np.float32)

    for bi, ch in enumerate(PROG):
        t0 = bi * BAR
        notes, root = CHORDS[ch]
        _put(buf, t0, _pad(notes, BAR * 0.98))
        for b in (0.0, 1.5, 2.0, 3.5):
            _put(buf, t0 + b * BEAT, _bass(nf(root) * (1.5 if b % 2 else 1.0), BEAT * 0.85))
        for b in (0.0, 2.0):
            _put(buf, t0 + b * BEAT, _kick())
        _put(buf, t0 + 2.5 * BEAT, _kick(0.7))
        for b in (1.0, 3.0):
            _put(buf, t0 + b * BEAT, _snare())
        for b in range(8):
            _put(buf, t0 + b * 0.5 * BEAT, _hat(0.9 if b % 2 == 0 else 0.55))

    def add_mel(block, bar0: int, amp: float = 1.0) -> None:
        for st, du, nm in block:
            _put(buf, bar0 * BAR + st * BEAT,
                 _lead(nf(nm), du * BEAT * 0.94, amp))

    # 4 blok 8 birama = chorus penuh dua kali; blok 3-4 pakai echo penyanyi latar
    for i in range(4):
        add_mel(CHORUS, i * 8)
    for i in (2, 3):
        add_mel(ECHO, i * 8, amp=0.55)

    for bar in range(0, len(PROG), 4):
        _put(buf, bar * BAR, sfx_bell(nf("D5"), 1.2, 0.16))

    buf = np.tanh(buf * 1.15)
    peak = float(np.max(np.abs(buf))) or 1.0
    buf *= 0.90 / peak
    f = int(SR * 0.02)
    buf[:f] *= np.linspace(0, 1, f)
    buf[-f:] *= np.linspace(1, 0, f)
    return buf.astype(np.float32)


# ---------------------------------------------------------------- efek suara
def _env(n: int, attack: float, decay: float) -> np.ndarray:
    t = np.arange(n) / SR
    return (np.minimum(t / max(attack, 1e-4), 1) * np.exp(-t * decay)).astype(np.float32)


def sfx_bell(freq: float = 1318.5, dur: float = 1.1, amp: float = 0.5) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    e = _env(n, 0.004, 3.2)
    x = (np.sin(TAU * freq * t) + 0.45 * np.sin(TAU * freq * 2.76 * t)
         + 0.22 * np.sin(TAU * freq * 5.4 * t))
    return (amp * e * x).astype(np.float32)


def sfx_pop(dur: float = 0.16, amp: float = 0.5) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    f = 700 * np.exp(-t * 18) + 120
    e = np.exp(-t * 26).astype(np.float32)
    return (amp * e * np.sin(TAU * np.cumsum(f) / SR)).astype(np.float32)


def sfx_whoosh(dur: float = 0.7, amp: float = 0.35) -> np.ndarray:
    n = int(SR * dur)
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 1, n).astype(np.float32)
    k = 24
    noise = np.convolve(noise, np.ones(k) / k, mode="same").astype(np.float32)
    t = np.arange(n) / SR
    e = (np.sin(np.pi * t / dur) ** 2).astype(np.float32)
    return (amp * e * noise * 3.2).astype(np.float32)


def sfx_sparkle(dur: float = 1.5, amp: float = 0.45) -> np.ndarray:
    n = int(SR * dur)
    out = np.zeros(n, np.float32)
    for i, f in enumerate((1046.5, 1318.5, 1568.0, 2093.0, 2637.0)):
        st = int(SR * 0.055 * i)
        seg = sfx_bell(f, 0.9, 0.32)
        seg = seg[:max(0, min(int(SR * 0.9), n - st))]
        out[st:st + len(seg)] += seg
    return (out * amp).astype(np.float32)


class Audio:
    """Musik latar + efek suara. Semua gagal-aman kalau tidak ada perangkat audio."""

    def __init__(self) -> None:
        self.ok = False
        self.muted = False
        self.music_vol = 0.5
        self.sfx = {}
        self.channel = None
        try:
            if pygame.mixer.get_init() is None:
                pygame.mixer.init(frequency=SR, size=-16, channels=2, buffer=512)
            self.ok = True
        except pygame.error:
            return
        os.makedirs(CACHE, exist_ok=True)
        try:
            self._build()
        except Exception as exc:  # audio tidak boleh mematikan program
            print("[audio] gagal:", exc)
            self.ok = False

    def _build(self) -> None:
        for name, fn in (("bell", sfx_bell), ("pop", sfx_pop),
                         ("whoosh", sfx_whoosh), ("sparkle", sfx_sparkle)):
            arr = fn()
            self.sfx[name] = pygame.mixer.Sound(buffer=np.repeat(
                (np.clip(arr, -1, 1) * 32767).astype("<i2")[:, None], 2, 1).tobytes())
        path = self._music_path()
        pygame.mixer.music.load(path)
        pygame.mixer.music.set_volume(self.music_vol)

    def _music_path(self) -> str:
        for ext in (".mp3", ".ogg", ".wav"):
            p = os.path.join(ASSETS, "music" + ext)
            if os.path.exists(p):
                return p
        out = os.path.join(CACHE, "last_christmas.wav")
        if not os.path.exists(out):
            _write(out, last_christmas())
        return out

    def start(self) -> None:
        if not self.ok:
            return
        try:
            pygame.mixer.music.play(-1)
        except pygame.error:
            pass

    def stop(self) -> None:
        if self.ok:
            pygame.mixer.music.stop()

    def play(self, name: str, volume: float = 1.0) -> None:
        if not self.ok or self.muted:
            return
        s = self.sfx.get(name)
        if s is None:
            return
        s.set_volume(volume)
        self.channel = s.play()

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.ok:
            pygame.mixer.music.set_volume(0.0 if self.muted else self.music_vol)
        return self.muted
