"""ASCII Christmas Tree — pohon Natal 3D dari karakter berwarna, di jendela pygame.

Build-up seperti reel: jarum tumbuh dari bawah ke atas -> garland melilit -> kado
muncul -> hiasan bola menggantung -> lampu partikel berkedip warna -> bintang
meledak -> tulisan "Merry Christmas" menyala di bawah pohon.

Jalankan:  py -3.10 tree.py
Kontrol :  Space pause · R restart · S screenshot · M mute · Esc keluar
"""
from __future__ import annotations

import math
import os
import random
import re
import sys
import time

import numpy as np
import pygame

from audio import Audio

TAU = math.tau
rng = np.random.default_rng(7)

# ------------------------------------------------------------------ konfigurasi
COLS, ROWS = 108, 100         # grid karakter (lebih rapat -> detail lebih halus)
FONT_PX = 10                  # Consolas 10 -> cell 6x10
CW, CH = 6, 10
FPS = 30

TREE_H = 66                   # baris untuk adegan 3D (pohon + kado + tanah)
GAP = 1                       # baris kosong pemisah
TITLE_H = 15                  # baris untuk tulisan "Merry Christmas"
HUD_ROWS = 3
CODE_ROWS = 12
HINT_ROWS = 3

TITLE_Y = TREE_H + GAP
HUD_Y = TITLE_Y + TITLE_H
CODE_Y = HUD_Y + HUD_ROWS
HINT_Y = CODE_Y + CODE_ROWS
assert HINT_Y + HINT_ROWS == ROWS, (HINT_Y, ROWS)

TITLE = "tree.py"

BG = (7, 8, 12)
DIM = (98, 104, 122)
SIGN = (176, 168, 196)
ACCENT = (255, 196, 90)
CODE_COLS = [(110, 110, 125), (150, 200, 120), (200, 130, 220), (230, 165, 80)]
CODE_FG = (190, 190, 205)

# ------------------------------------------------------------------ geometri
Y0 = -1.0                     # tanah
YB, YT = Y0 + 0.30, 1.10      # whorl terbawah / puncak
SC_Y = YT + 0.2173            # pusat bintang puncak


def radius(h):
    return 0.78 * (1 - h) ** 0.74


def sphere(n, r):
    """Titik di permukaan bola (fibonacci) + arah normalnya."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    d = np.stack([np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)], -1)
    return d * r, d


NEEDLE, ORNAMENT, PRESENT, STATIC, GROUND, STAR = range(6)
P, N, C, AO, BORN, CH_, KIND = [], [], [], [], [], [], []


def add(p, n, c, ao, born, ch, kind=STATIC):
    p = np.asarray(p, float)
    k = len(p)
    P.append(p)
    N.append(np.broadcast_to(np.asarray(n, float), (k, 3)).copy())
    C.append(np.broadcast_to(np.asarray(c, float), (k, 3)).copy())
    AO.append(np.broadcast_to(ao, k).astype(float))
    BORN.append(np.broadcast_to(born, k).astype(float))
    if isinstance(ch, str):
        CH_.append(np.full(k, ch) if len(ch) == 1 else np.array(list(ch)))
    else:
        ch = np.asarray(ch)
        CH_.append(np.full(k, ch[0]) if ch.size == 1 else ch)
    KIND.append(np.full(k, kind))


def build_scene():
    """Point cloud + waktu lahir tiap titik (detik)."""
    P.clear(); N.clear(); C.clear(); AO.clear(); BORN.clear(); CH_.clear(); KIND.clear()

    # ---------------------------------------------------------- jarum / cabang
    tips = []
    for y in np.linspace(YB, YT - 0.05, 30):
        h = (y - YB) / (YT - YB)
        R = radius(h)
        k = max(9, int(R * 68))
        a0 = rng.random() * TAU
        for a in np.linspace(0, TAU, k, endpoint=False) + a0:
            L = R * (0.90 + 0.20 * rng.random())
            n = max(12, int(L * 100))
            s = 1 - rng.random(n) ** 1.4
            d = np.array([math.cos(a), 0, math.sin(a)])
            side = np.array([-d[2], 0, d[0]])
            p = (d * (L * s)[:, None] + np.array([0, y, 0])
                 - np.array([0, 1, 0]) * (0.11 * L * s * s)[:, None]
                 + side * rng.normal(0, 0.012, n)[:, None]
                 + rng.normal(0, 0.005, (n, 3)))
            nrm = d * 0.7 + np.array([0, 0.7, 0]) + rng.normal(0, 0.10, (n, 3))
            snow = (s > 0.5) & (rng.random(n) < 0.05 * s)
            gl = rng.choice(list("*%+=-:.~"), (~snow).sum(),
                            p=[.30, .12, .12, .11, .11, .10, .10, .04])
            t0 = 1.3 + 5.0 * (y - YB) / (YT - YB) + 0.45 * s
            add(p[~snow], nrm[~snow], [0, 0, 0], 0.75 + 0.25 * s[~snow], t0[~snow], gl, NEEDLE)
            add(p[snow], [0, 1, 0], [0.92, 0.95, 1.0], 1.0, t0[snow],
                np.full(snow.sum(), "*"))
            tips.append(d * L * 0.95 + np.array([0, y - 0.1 * L, 0]))
    tips = np.array(tips)
    rng.shuffle(tips)

    # ---------------------------------------------------------------- batang
    hh, a = np.meshgrid(np.linspace(Y0 - 0.02, YB + 0.15, 52), np.linspace(0, TAU, 52))
    hh, a = hh.ravel(), a.ravel()
    add(np.stack([0.085 * np.cos(a), hh, 0.085 * np.sin(a)], -1),
        np.stack([np.cos(a), 0 * a, np.sin(a)], -1),
        np.array([0.42, 0.26, 0.14])[None] * (0.75 + 0.25 * np.sin(hh * 90 + a * 3))[:, None],
        1.0, 0, rng.choice(list("|#%"), len(hh)))

    # ------------------------------------------------------- garland tinsel
    n = 2300
    u = np.linspace(0, 1, n)
    turns = 3.6
    hg = 0.03 + 0.90 * u
    ag = TAU * turns * u + 0.9
    zig = np.sign(np.sin(ag * 45))
    swag = 0.06 * np.abs(np.sin(ag * 2.5)) - 0.022 * zig
    rg = radius(hg) * 1.14
    p = np.stack([rg * np.cos(ag), YB + (YT - YB) * hg - swag, rg * np.sin(ag)], -1)
    p = p + rng.normal(0, 0.007, (n, 3))
    g0 = sum(len(x) for x in P)
    gch = np.where(rng.random(n) < 0.5, np.where(zig > 0, "^", "v"),
                   rng.choice(list("*x+"), n, p=[.5, .3, .2]))
    add(p, 0, [1.0, 0.88, 0.10], 1.0, 3 + 3.5 * u, gch)
    g1 = sum(len(x) for x in P)

    # ------------------------------------------------------------- batang
    ta = rng.random(1300) * TAU
    tr = np.sqrt(rng.random(1300)) * 0.055
    ty_ = rng.random(1300) * 0.26
    add(np.stack([np.cos(ta) * tr, Y0 - 0.06 + ty_, np.sin(ta) * tr], -1),
        np.stack([np.cos(ta), np.zeros(1300), np.sin(ta)], -1),
        [.55, .34, .20], 1.0, 1.05, "|" * 1300)

    # ------------------------------------------------------------- hiasan
    # Bola hiasan = sphere 3D (46 titik), jadi punya shading + kilau + tangkai,
    # bukan cuma satu sel '@' yang menempel di cabang.
    ORN = [[1.0, .10, .10], [1.0, .10, .10], [1.0, .82, .18], [1.0, .40, .34],
           [.95, .95, 1.0], [.28, .52, 1.0], [.22, .82, .38]]
    ORN_N = 22
    for i, tp in enumerate(tips[np.linspace(0, len(tips) - 1, ORN_N).astype(int)]):
        r = 0.072 + 0.030 * rng.random()
        d, nrm = sphere(52, r)
        base = tp * [1.10, 1, 1.10] + np.array([0, -0.045, 0])
        add(base + d, nrm, np.array(ORN[i % len(ORN)]), 1.0, 6 + 0.13 * i,
            "@" * len(d), ORNAMENT)
        add(np.array([base + [0, 0.030, 0], base + [0, 0.060, 0]]), 0,
            [0.62, 0.64, 0.72], 1.0, 6 + 0.13 * i, "|", ORNAMENT)

    # -------------------------------------------------------------- lampu
    # Tiap lampu = bola kecil (22 titik) + inti terang, berkedip dan berganti
    # warna seperti partikel. Bukan satu sel 'o' yang menyala-mati.
    NL = 84
    lsel = tips[np.linspace(0, len(tips) - 1, NL).astype(int)] * [1.05, 1, 1.05] \
        + np.array([0, -0.02, 0])
    HUES = [0.00, 0.00, 0.11, 0.11, 0.33, 0.50, 0.62, 0.85, 0.09]
    bulb_hue = np.array([HUES[rng.integers(len(HUES))] for _ in range(NL)])
    bulb_ph = rng.random(NL) * TAU
    bulb_sp = 1.0 + 2.8 * rng.random(NL)
    bulb_mix = rng.random(NL) < 0.45
    bulb_r = 0.024 + 0.012 * rng.random(NL)
    bulb_born = 9.0 + np.arange(NL) * (4.0 / NL)
    li0 = sum(len(x) for x in P)
    LPB, LPR = [], []
    for i in range(NL):
        d, nrm = sphere(18, bulb_r[i])
        add(lsel[i] + d, nrm, [1, 1, 1], 1.0, bulb_born[i], "o" * len(d))
        LPB += [i] * len(d)
        LPR += list(np.linalg.norm(d, axis=1) / bulb_r[i])
        add(lsel[i][None, :], [0, 0, 1], [1, 1, 1], 1.0, bulb_born[i], "@")
        LPB.append(i)
        LPR.append(0.0)
    li1 = sum(len(x) for x in P)
    LPB = np.array(LPB)
    LPR = np.array(LPR, np.float32)

    # --------------------------------------------------------------- kado
    def box(cx, cz, w, hgt, d, col, ribbon, rot, born, y=0.0):
        m = int(7000 * (w * hgt + hgt * d + w * d) / 0.3)
        q = rng.random((m, 3)) * [w, hgt, d] - [w / 2, 0, d / 2]
        ext = np.array([w / 2, hgt, d / 2])
        face = np.argmax(np.abs(q) / ext, axis=1)
        sgn = np.where(face == 1, 1.0, np.sign(q[np.arange(m), face]))
        q[np.arange(m), face] = sgn * ext[face]
        nrm = np.zeros((m, 3))
        nrm[np.arange(m), face] = sgn
        rib = (np.abs(q[:, 0]) < w * .10) | (np.abs(q[:, 2]) < d * .10)
        cs, sn = math.cos(rot), math.sin(rot)
        rp = np.stack([q[:, 0] * cs - q[:, 2] * sn, q[:, 1], q[:, 0] * sn + q[:, 2] * cs], -1)
        rp = rp + [cx, Y0 + y, cz]
        rn = np.stack([nrm[:, 0] * cs - nrm[:, 2] * sn, nrm[:, 1],
                       nrm[:, 0] * sn + nrm[:, 2] * cs], -1)
        top = face == 1
        front = face == 2
        edge = (np.abs(q) / ext > 0.96).sum(1) >= 2
        side = ~rib & ~top & ~edge
        gch2 = np.where(front[side], "#", "%")
        add(rp[side], rn[side], col, 1.0, born, "".join(gch2), PRESENT)
        add(rp[top & ~rib], rn[top & ~rib], np.asarray(col) * 1.25, 1.0, born,
            "=" * int((top & ~rib).sum()), PRESENT)
        add(rp[rib], rn[rib], ribbon, 1.0, born, "|" * int(rib.sum()), PRESENT)
        add(rp[edge], rn[edge], [.95, .95, 1.0], 1.0, born, "+" * int(edge.sum()), PRESENT)

    RED, GOLD, WHITE = [1.0, .10, .08], [1.0, .80, .22], [.95, .95, 1.0]
    PINK, GREEN, BLUE = [1.0, .72, .82], [.12, .60, .25], [.25, .45, .95]
    GIFT_TIMES = []
    # Kado mengelilingi pohon penuh 360 derajat (12 kotak di lingkar + 3 kotak
    # kecil bertumpuk), jadi dari sudut rotasi mana pun selalu ada kado di semua
    # sisi. Muka kado diarahkan ke luar lingkar.
    GIFT_N = 12
    pal = [(RED, GOLD), (PINK, RED), (GOLD, WHITE), (BLUE, WHITE),
           (GREEN, GOLD), (WHITE, RED)]
    gifts = []
    for i in range(GIFT_N):
        a = 2.0 * math.pi * (i + 0.5) / GIFT_N + rng.uniform(-0.05, 0.05)
        r = 1.00 + 0.22 * rng.random()
        w = 0.16 + 0.10 * rng.random()
        d = 0.16 + 0.10 * rng.random()
        hgt = 0.12 + 0.11 * rng.random()
        col, rib = pal[i % len(pal)]
        gifts.append((r * math.sin(a), r * math.cos(a), w, hgt, d, col, rib,
                      -a + rng.uniform(-0.45, 0.45), 0.0))
    for i in (1, 5, 9):
        cx, cz, w, hgt, d, col, rib, rot, _ = gifts[i]
        gifts.append((cx, cz, w * .60, .095, d * .60,
                      pal[(i + 3) % len(pal)][0], pal[(i + 3) % len(pal)][1],
                      rot, hgt))
    nb = len(gifts)
    for i, (cx, cz, w, hgt, d, col, rib, rot, yy) in enumerate(gifts):
        born = 7.0 + 1.85 * i / (nb - 1) if yy == 0.0 else 9.35
        GIFT_TIMES.append(born)
        box(cx, cz, w, hgt, d, col, rib, rot, born, y=yy)

    # ------------------------------------------------------ tanah bersalju
    gx, gz = np.meshgrid(np.arange(-3.6, 3.6, 0.026), np.arange(-2.6, 2.6, 0.072))
    gx, gz = gx.ravel(), gz.ravel()
    r = np.hypot(gx, gz)
    keep = (r > 0.85) & (rng.random(len(gx)) < 0.75 * np.clip(1.90 - 0.72 * r, 0.02, 1.0))
    gx, gz, r = gx[keep], gz[keep], r[keep]
    gch = np.where(r < 1.6, rng.choice(list(".-:."), len(gx)),
                   rng.choice(list("..:-"), len(gx)))
    add(np.stack([gx, np.full(len(gx), Y0 - 0.02), gz], -1), 0, [.34, .38, .48],
        np.clip(0.95 - 0.30 * r, .12, 0.55) * (0.7 + 0.3 * rng.random(len(gx))), 0,
        gch, GROUND)

    # ------------------------------------------------------- bintang puncak
    # Bintang 3D: inti terang + 6 lengan (atas/bawah, kiri/kanan, depan/belakang)
    # + 4 lengan diagonal di bidang x-y. Semua titik nyata di ruang 3D pada sumbu
    # x=0, z=0, jadi bintang selalu tepat di tengah dan ikut berputar bersama
    # pohon; panjang lengan depan-belakang berubah saat berputar (foreshortening)
    # sehingga putarannya terlihat.
    SC = np.array([0.0, SC_Y, 0.0])
    RV, RH = 0.188, 0.136

    def arm(dv, length, glyph, n=34, thick=0.018):
        dv = np.asarray(dv, float)
        dv /= np.linalg.norm(dv)
        ts = np.linspace(0.05, 1.0, n) * length
        perp = np.cross(dv, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(perp) < 1e-6:
            perp = np.array([1.0, 0.0, 0.0])
        perp /= np.linalg.norm(perp)
        off = (1.0 - ts / length) ** 1.6 * thick
        base = SC + dv * ts[:, None]
        for s in (1.0, -1.0):
            add(base + s * perp * off[:, None], np.array([0.0, 0.0, 1.0]),
                [1.0, 0.86, 0.30], 1.0, 13.0 + 0.45 * ts / length, glyph, STAR)
        # ujung lengan: satu titik terang, biar terbaca sebagai pucuk bintang
        add((SC + dv * (length * 1.02))[None, :], np.array([0.0, 0.0, 1.0]),
            [1.0, 0.96, 0.66], 1.0, 13.45, "*", STAR)

    arm((0, 1, 0), RV, "*")
    arm((0, -1, 0), RV, "*")
    arm((1, 0, 0), RH, "*")
    arm((-1, 0, 0), RH, "*")
    arm((0, 0, 1), RH * 0.95, "*")
    arm((0, 0, -1), RH * 0.95, "*")
    # inti bintang
    gs = np.stack(np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9),
                              np.linspace(-1, 1, 5)), -1).reshape(-1, 3) \
        * np.array([0.034, 0.034, 0.030])
    gs = gs[np.linalg.norm(gs / np.array([1.0, 1.0, 0.7]), axis=1) < 0.034]
    add(SC + gs, np.array([0.0, 0.0, 1.0]), [1.0, 0.95, 0.68], 1.0, 13.0,
        "*", STAR)

    return {
        "P": np.concatenate(P).astype(np.float32), "N": np.concatenate(N).astype(np.float32),
        "C": np.concatenate(C).astype(np.float32),
        "AO": np.concatenate(AO).astype(np.float32), "BORN": np.concatenate(BORN),
        "CH": np.concatenate(CH_), "KIND": np.concatenate(KIND),
        "g0": g0, "g1": g1, "li0": li0, "li1": li1, "NL": NL,
        "lpb": LPB, "lpr": LPR, "bhue": bulb_hue, "bph": bulb_ph,
        "bsp": bulb_sp, "bmix": bulb_mix, "gifts": GIFT_TIMES,
    }


print("[tree] building point cloud ...", flush=True)
_t = time.time()
S = build_scene()
print(f"[tree] {len(S['P']):,} points in {time.time() - _t:.1f}s", flush=True)

P_, N_, C_, AO_, BORN_, CHH, KIND_ = (S["P"], S["N"], S["C"], S["AO"], S["BORN"],
                                      S["CH"], S["KIND"])
G0, G1, LI0, LI1, NL = S["g0"], S["g1"], S["li0"], S["li1"], S["NL"]
LPB, LPR = S["lpb"], S["lpr"]
BULB_HUE, BULB_PH, BULB_SP, BULB_MIX = S["bhue"], S["bph"], S["bsp"], S["bmix"]

LIGHT = np.array([-0.75, 0.35, -0.55])
LIGHT /= np.linalg.norm(LIGHT)
NEEDLE_DARK, NEEDLE_LIGHT = np.array([0.07, 0.30, 0.11]), np.array([0.50, 0.95, 0.50])
RAMP = np.array(list(" .,:-=+*x%#"))
rng2 = np.random.default_rng(11)
GLYPH_LEVEL = {"%": 1.0, "*": .85, "+": .75, "=": .6, "~": .58, "-": .5, ":": .45, ".": .4}
LEVEL = np.array([GLYPH_LEVEL.get(c, .5) for c in CHH])
ORN_GLYPH = np.array(list(" .ooOOO@"))


def lambert(nx, ny, nz):
    return np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1)


def hsv(h, s, v):
    """HSV -> RGB vektor (h, s, v array 1-D)."""
    h = np.mod(h, 1.0)
    x = h * 6.0
    i = np.floor(x).astype(int) % 6
    f = x - np.floor(x)
    p = v * (1 - s)
    q = v * (1 - s * f)
    u = v * (1 - s * (1 - f))
    r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [v, q, p, p, u, v])
    g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [u, v, v, q, p, p])
    b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [p, p, u, v, v, q])
    return np.stack([r, g, b], -1)


def _calibrate():
    m = KIND_ == NEEDLE
    p, n = P_[m], N_[m]
    front = p[:, 2] < 0
    b = (0.35 + 0.95 * lambert(n[:, 0], n[:, 1], n[:, 2])) * AO_[m] \
        * np.clip(0.95 - 0.15 * p[:, 2], .75, 1.1)
    return np.quantile(b[front], [0.05, 0.95])


B_LO, B_HI = _calibrate()
PITCH = math.radians(15.0)
CAM = 4.2


def tilt(y, z):
    cp, sp = math.cos(PITCH), math.sin(PITCH)
    return y * cp + z * sp, z * cp - y * sp


def _fit():
    m = KIND_ != GROUND
    p = P_[m]
    lo, hi = 9, -9
    for ang in np.linspace(0, TAU, 12, endpoint=False):
        c, s = math.cos(ang), math.sin(ang)
        z = p[:, 0] * s + p[:, 2] * c
        y2, z2 = tilt(p[:, 1], z)
        v = y2 / (z2 + CAM)
        lo, hi = min(lo, v.min()), max(hi, v.max())
    return lo, hi


V_LO, V_HI = _fit()
STARS = [(random.randrange(COLS), random.randrange(int(TREE_H * .72)), random.random())
         for _ in range(COLS * TREE_H // 45)]
_k = COLS * TREE_H // 14
SNOW = dict(x=rng.random(_k) * COLS, y=rng.random(_k) * TREE_H,
            b=rng.random(_k) ** 2, ph=rng.random(_k) * TAU)

# ------------------------------------------------------------------- tulisan
TRAMP = np.array(list(" .,:-=+*#%@"))


def title_block():
    """Raster 'Merry Christmas' jadi grid glyph (coverage per sel) + warna emas.

    Teks dirender font asli (Georgia bold) ke permukaan seukuran blok, lalu tiap
    sel grid mengambil rata-rata alpha-nya. Jadi tepi huruf halus dan glyph
    dipilih sesuai kepadatan - jauh lebih detail daripada font bitmap karakter.
    """
    pygame.font.init()
    surf = pygame.Surface((COLS * CW, TITLE_H * CH), pygame.SRCALPHA)
    lines = [("MERRY", 46, 30), ("CHRISTMAS", 74, 3)]
    surfs = []
    for txt, size, track in lines:
        f = pygame.font.SysFont("georgia", size, bold=True)
        gs = [f.render(c, True, (255, 255, 255)) for c in txt]
        w = sum(g.get_width() for g in gs) + track * (len(gs) - 1)
        h = max(g.get_height() for g in gs)
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        x = 0
        for g in gs:
            s.blit(g, (x, (h - g.get_height()) // 2))
            x += g.get_width() + track
        surfs.append(s)
    gap = 1
    total = sum(s.get_height() for s in surfs) + gap * (len(surfs) - 1)
    y = (surf.get_height() - total) // 2
    for s in surfs:
        surf.blit(s, ((surf.get_width() - s.get_width()) // 2, y))
        y += s.get_height() + gap

    a = pygame.surfarray.array_alpha(surf).astype(np.float32) / 255.0
    cov = a.reshape(COLS, CW, TITLE_H, CH).mean(axis=(1, 3)).T
    cov = np.clip(cov * 2.30, 0, 1) ** 0.75

    yy = np.linspace(0.0, 1.0, TITLE_H)[:, None]
    top = np.array([1.0, 0.94, 0.66])
    bot = np.array([1.0, 0.60, 0.13])
    col = np.broadcast_to(top * (1 - yy[..., None]) + bot * yy[..., None],
                          (TITLE_H, COLS, 3)).copy()
    col *= (0.52 + 0.62 * cov)[..., None]
    return cov, col


def bloom(e):
    """Glow murah: sebar lapisan emissive ke 5x3 sel tetangga."""
    out = np.zeros_like(e)
    for ddx, ddy, w in ((1, 0, .45), (-1, 0, .45), (2, 0, .22), (-2, 0, .22),
                        (0, 1, .25), (0, -1, .25), (1, 1, .15), (-1, 1, .15),
                        (1, -1, .15), (-1, -1, .15), (3, 0, .08), (-3, 0, .08)):
        out[max(0, ddy):e.shape[0] + min(0, ddy), max(0, ddx):e.shape[1] + min(0, ddx)] += \
            w * e[max(0, -ddy):e.shape[0] + min(0, -ddy), max(0, -ddx):e.shape[1] + min(0, -ddx)]
    return out * 0.6


def frame(t, ang, W, H):
    """Raster satu frame adegan 3D.

    Semua titik diproyeksikan, lalu hanya titik terdekat per sel yang diberi warna
    (z-buffer per sel). Overdraw ~50x turun, jadi 30 fps aman.
    """
    c, s = math.cos(ang), math.sin(ang)
    idx = np.flatnonzero(BORN_ <= t)
    p = P_[idx]
    px, pz = p[:, 0], p[:, 2]
    x = px * c + pz * s
    y, z = tilt(p[:, 1], pz * c - px * s)
    d = z + CAM
    f = min(0.94 * H / (V_HI - V_LO), W * 0.86)
    cy = 0.045 * H + f * V_HI
    sx = (W / 2 + 2.0 * f * x / d).astype(np.int32)
    sy = (cy - f * y / d).astype(np.int32)
    ok = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H) & (d > 0.2)
    jj, sx, sy, d = idx[ok], sx[ok], sy[ok], d[ok]

    kind_all = KIND_[jj]
    bias = np.zeros(len(jj), np.float32)
    bias[kind_all == ORNAMENT] = 0.22
    bias[(jj >= G0) & (jj < G1)] = 0.34
    bias[(jj >= LI0) & (jj < LI1)] = 0.28
    bias[kind_all == STAR] = 0.30
    key = (sy * W + sx).astype(np.int64) * 1024 + ((d - bias) * 48).astype(np.int64)
    order = np.argsort(key, kind="quicksort")
    ks = key[order]
    cellk = ks >> 10
    keep = np.empty(len(ks), bool)
    keep[0] = True
    np.not_equal(cellk[1:], cellk[:-1], out=keep[1:])
    sel = order[keep]
    jj, sx, sy, d = jj[sel], sx[sel], sy[sel], d[sel]

    n = N_[jj]
    col = C_[jj].copy()
    ao = AO_[jj]
    ch = CHH[jj].copy()
    kind = KIND_[jj]
    nx = n[:, 0] * c - n[:, 2] * s
    nz = n[:, 0] * s + n[:, 2] * c
    ndl = lambert(nx, n[:, 1], nz)
    lit = np.any(n != 0, axis=1)
    bright = np.where(lit, 0.35 + 0.95 * ndl, 1.0) * ao \
        * np.clip(0.95 - 0.15 * (d - CAM), .75, 1.1)

    q = np.clip((bright - B_LO) / (B_HI - B_LO), 0, 1)
    m = kind == NEEDLE
    lv = np.clip(0.22 + 0.92 * q[m] ** 1.45, 0, 1)
    jit = (rng2.random(len(lv)) - 0.5) * 0.10
    idxr = np.clip(((lv + jit) * 9.0).astype(int), 0, 9)
    ch[m] = RAMP[idxr]
    col[m] = NEEDLE_DARK + (NEEDLE_LIGHT - NEEDLE_DARK) * (lv ** 1.9)[:, None]

    m = kind == ORNAMENT
    if m.any():
        lv = np.clip(ndl[m], 0, 1)
        spec = np.clip(lv - 0.74, 0, 1) * 3.4
        ch[m] = ORN_GLYPH[np.clip((lv * 6.0).astype(int), 0, 6)]
        col[m] = np.clip(col[m] * (0.40 + 0.74 * lv)[:, None] + spec[:, None] * 0.95, 0, 1)

    m = kind == PRESENT
    col[m] *= bright[m][:, None]
    m = (kind == STATIC) & lit
    col[m] *= bright[m][:, None]
    m = kind == GROUND
    col[m] *= (ao[m] * (0.60 + 0.40 * np.clip(((d[m] - CAM) + 0.3) / 2.0, 0, 1)))[:, None]
    m = kind == STAR
    if m.any():
        col[m] *= (0.80 + 0.45 * ndl[m])[:, None]
        col[m, 1] += 0.05 * np.sin(t * 3.4)
        col[m] = np.clip(col[m], 0, 1)

    # -------------------------------------------------- lampu: kedip + warna
    lmask = (jj >= LI0) & (jj < LI1)
    if lmask.any():
        k = jj[lmask] - LI0
        bid = LPB[k]
        tw = 0.5 + 0.5 * np.sin(t * BULB_SP[bid] + BULB_PH[bid])
        flare = tw ** 2.6
        drift = np.where(BULB_MIX[bid], 0.085 * t, 0.012 * t)
        hue = (BULB_HUE[bid] + drift) % 1.0
        sat = np.where(BULB_MIX[bid], 0.62, 0.40)
        lcol = hsv(hue, sat, np.ones_like(hue)) * (0.28 + 1.05 * flare)[:, None]
        core = LPR[k] < 0.34
        lcol[core] = np.clip(lcol[core] * 0.80 + 0.62, 0, 1)
        col[lmask] = np.clip(lcol, 0, 1)
        ch[lmask] = np.where(core, "@", np.where(flare > 0.55, "o", "."))

    grid = np.full((H, W), " ", dtype="<U1")
    rgb = np.zeros((H, W, 3))
    grid[sy, sx] = ch
    rgb[sy, sx] = col
    emis = np.zeros((H, W, 3))
    if lmask.any():
        emis[sy[lmask], sx[lmask]] = col[lmask] * 0.90
    gm = (jj >= G0) & (jj < G1)
    if gm.any():
        emis[sy[gm], sx[gm]] += [.12, .09, .02]

    for i, (bx, by, b) in enumerate(STARS):
        if bx < W and by < H and grid[by, bx] == " ":
            tw = 0.5 + 0.5 * math.sin(t * (1.5 + b * 2) + i)
            grid[by, bx] = "+" if b > .93 and tw > .8 else "."
            rgb[by, bx] = 0.35 + 0.65 * b * tw

    b = SNOW["b"]
    fy = ((SNOW["y"] + t * (2.0 + 7.0 * b)) % H).astype(int)
    fx = SNOW["x"].astype(int)
    near = b > .55
    far = ~near & (grid[fy, fx] == " ")
    grid[fy[far], fx[far]] = "."
    rgb[fy[far], fx[far]] = (0.35 + 0.5 * b[far])[:, None]
    grid[fy[near], fx[near]] = np.where(b[near] > .8, "*", ".")
    rgb[fy[near], fx[near]] = 0.75 + 0.25 * b[near][:, None]

    sm = kind == STAR
    if sm.any():
        flash = math.exp(-max(0.0, t - 13.0) * 2.4)
        emis[sy[sm], sx[sm]] = np.array([.90, .66, .12]) * (1.0 + 2.4 * flash)

    if 13.0 <= t < 14.6:
        # kilatan singkat saat bintang menyala: cincin simetris di sekitar puncak
        g = 1.0 - (t - 13.0) / 1.6
        sy2, sz2 = tilt(SC_Y, 0.0)
        tx, ty = int(W / 2), int(cy - f * sy2 / (sz2 + CAM))
        for ddx, ddy, chr_ in ((0, -1, "|"), (0, 1, "|"), (1, 0, "-"), (-1, 0, "-"),
                               (1, -1, "/"), (-1, -1, "\\"), (1, 1, "\\"), (-1, 1, "/")):
            k0 = 4
            for k in range(k0, k0 + int(3 * g) + 1):
                yy, xx = ty + k * ddy, tx + k * ddx
                if 0 <= yy < H and 0 <= xx < W and grid[yy, xx] == " ":
                    grid[yy, xx] = chr_
                    rgb[yy, xx] = np.array([1.0, .78, .12]) * (0.85 * g)
                    emis[yy, xx] = [.12 * g, .09 * g, 0.0]

    rgb = np.clip(rgb + bloom(emis), 0, 1) * 255
    nlit = int(np.clip((t - 9.0) / (4.0 / NL) + 1, 0, NL)) if t >= 9 else 0
    return grid, rgb.astype(int), nlit


# ------------------------------------------------------------------ renderer
class Painter:
    """Atlas glyph opaque + cache per (karakter, warna terkuantisasi).

    Glyph dirender dengan background BG lalu dipotong tepat satu sel (CW x CH).
    Blit opaque ~7x lebih cepat daripada blit alpha, dan karena latar seragam
    hasilnya sama saja.
    """

    def __init__(self, font: pygame.font.Font, cw: int, ch: int, bg) -> None:
        self.font, self.cw, self.ch, self.bg = font, cw, ch, tuple(bg)
        self.cache: dict = {}

    def get(self, ch: str, r: int, g: int, b: int):
        key = (ch, r // 24, g // 24, b // 24)
        s = self.cache.get(key)
        if s is None:
            s = self.font.render(ch, True, (key[1] * 24, key[2] * 24, key[3] * 24),
                                 self.bg)
            s = s.subsurface((0, 0, self.cw, self.ch)).copy()
            self.cache[key] = s
        return s


TOK = re.compile(r'(#.*$)|("[^"]*"|\'[^\']*\')|'
                 r'(\b(?:def|for|in|if|else|elif|return|import|while|try|except|'
                 r'finally|not|and|or|as|with|lambda|None|True|False)\b)|(\b\d+\.?\d*\b)')


class App:
    def __init__(self) -> None:
        pygame.init()
        self.audio = Audio()
        self.w, self.h = COLS * CW, ROWS * CH
        self.screen = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption(f"{TITLE} — ASCII Christmas Tree")
        self.font = pygame.font.SysFont("consolas", FONT_PX)
        self.small = pygame.font.SysFont("consolas", 9)
        self.paint = Painter(self.font, CW, CH, BG)
        self.src = open(os.path.abspath(__file__), encoding="utf-8").read().splitlines()
        self.code_cache: dict = {}
        self.clock = pygame.time.Clock()
        self.t0 = time.time()
        self.paused = False
        self.pause_at = 0.0
        self.prev_t = 0.0
        self.audio.start()
        self.events = [(3.0, "whoosh", .8), (6.0, "whoosh", .6), (13.0, "sparkle", 1.0),
                       (14.2, "sparkle", .9)]
        self.events += [(bt, "pop", .5) for bt in S["gifts"]]
        self.events.sort()
        self.ev_i = 0
        self.tcov, self.tcol = title_block()
        self.tspark = [(int(rng.integers(TITLE_H)), int(rng.integers(COLS)),
                        float(rng.random() * TAU), float(rng.random()))
                       for _ in range(46)]

    # ------------------------------------------------------------- bagian layar
    def draw_tree(self, t: float, ang: float) -> tuple:
        grid, rgb, nlit = frame(t, ang, COLS, TREE_H)
        blits = []
        get = self.paint.get
        rows, cols = grid.tolist(), rgb.tolist()
        for yy in range(TREE_H):
            row, crow = rows[yy], cols[yy]
            for xx in range(COLS):
                ch = row[xx]
                if ch == " ":
                    continue
                r, g, b = crow[xx]
                blits.append((get(ch, int(r), int(g), int(b)), (xx * CW, yy * CH)))
        self.screen.blits(blits, doreturn=0)
        return int((grid != " ").sum()), nlit

    def draw_title(self, t: float) -> int:
        """Tulisan 'Merry Christmas' muncul 14,2 s: fade-in + kilau + glow."""
        a = (t - 14.2) / 1.15
        if a <= 0.0:
            return 0
        a = 1.0 if a >= 1.0 else a * a * (3 - 2 * a)
        cov = self.tcov * a
        chars = TRAMP[np.clip(np.rint(cov * 9.0).astype(int), 0, 9)]
        sweep = 0.86 + 0.14 * np.sin(t * 1.9 - np.arange(COLS)[None, :] * 0.19)
        rgb = np.clip(self.tcol * sweep[..., None] * (0.40 + 0.60 * a), 0, 1)
        emis = np.zeros((TITLE_H, COLS, 3))
        nz = chars != " "
        emis[nz] = rgb[nz] * 0.55
        rgb = np.clip(rgb + bloom(emis), 0, 1)
        for (sy_, sx_, ph, b) in self.tspark:
            if cov[sy_, sx_] > 0.06 or a < 0.5:
                continue
            tw = math.sin(t * (1.6 + 2.2 * b) + ph)
            if tw > 0.45:
                chars[sy_, sx_] = "+" if tw > 0.9 else "."
                rgb[sy_, sx_] = np.array([1.0, .86, .44]) * (0.30 + 0.62 * tw) * a
        y0 = TITLE_Y * CH
        blits = []
        get = self.paint.get
        rows, cols = chars.tolist(), (rgb * 255).tolist()
        for yy in range(TITLE_H):
            row, crow = rows[yy], cols[yy]
            for xx in range(COLS):
                ch = row[xx]
                if ch == " ":
                    continue
                r, g, b = crow[xx]
                blits.append((get(ch, int(r), int(g), int(b)), (xx * CW, y0 + yy * CH)))
        self.screen.blits(blits, doreturn=0)
        return len(blits)

    def code_pane(self, t: float) -> None:
        start = int(t * 2.5) % len(self.src)
        key = start
        surf = self.code_cache.get(key)
        if surf is None:
            surf = pygame.Surface((self.w, CODE_ROWS * CH), pygame.SRCALPHA)
            for i in range(CODE_ROWS):
                n = (start + i) % len(self.src)
                y = i * CH
                num = self.small.render(f"{n + 1:4d}", True, (90, 90, 105))
                surf.blit(num, (6, y + 2))
                x = 34
                line = self.src[n][: COLS - 10]
                pos = 0
                for m in TOK.finditer(line):
                    if m.start() > pos:
                        seg = self.font.render(line[pos:m.start()], True, CODE_FG)
                        surf.blit(seg, (x, y))
                        x += seg.get_width()
                    seg = self.font.render(m.group(0), True, CODE_COLS[m.lastindex - 1])
                    surf.blit(seg, (x, y))
                    x += seg.get_width()
                    pos = m.end()
                    if x > self.w - 20:
                        break
                if pos < len(line) and x < self.w - 20:
                    surf.blit(self.font.render(line[pos:], True, CODE_FG), (x, y))
            if len(self.code_cache) > 8:
                self.code_cache.clear()
            self.code_cache[key] = surf
        self.screen.blit(surf, (0, CODE_Y * CH))

    def hud(self, t: float, ang: float, nlit: int, letters: int, fps: float) -> None:
        y = HUD_Y * CH
        pygame.draw.line(self.screen, (26, 28, 36), (0, y + 1), (self.w, y + 1))
        state = "paused" if self.paused else f"running · {fps:4.1f} fps"
        self.screen.blit(self.font.render(TITLE, True, DIM), (8, y + 2))
        st = self.font.render(state, True, ACCENT if not self.paused else SIGN)
        self.screen.blit(st, (self.w - st.get_width() - 10, y + 2))
        info = (f"rotation {math.degrees(ang) % 360:7.2f}°    lights {nlit:3d}    "
                f"letters {letters:,}")
        self.screen.blit(self.font.render(info, True, DIM), (8, y + CH + 2))

    def status_keys(self) -> None:
        hint = "Space pause · R restart · S screenshot · M mute · Esc quit"
        self.screen.blit(self.small.render(hint, True, (74, 78, 92)),
                         (8, self.h - 16))

    # -------------------------------------------------------------- main loop
    def run(self) -> None:
        running = True
        while running:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    if e.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif e.key == pygame.K_SPACE:
                        self.paused = not self.paused
                        if self.paused:
                            self.pause_at = time.time()
                        else:
                            self.t0 += time.time() - self.pause_at
                    elif e.key == pygame.K_r:
                        self.t0 = time.time()
                        self.prev_t = 0.0
                        self.ev_i = 0
                        self.audio.play("whoosh", .9)
                    elif e.key == pygame.K_m:
                        self.audio.toggle_mute()
                    elif e.key == pygame.K_s:
                        os.makedirs("screenshots", exist_ok=True)
                        p = os.path.join("screenshots",
                                         time.strftime("tree_%Y%m%d_%H%M%S.png"))
                        pygame.image.save(self.screen, p)
                        print("[tree] screenshot:", p)

            t = time.time() - self.t0
            ang = (t * 0.15) % TAU
            self.screen.fill(BG)
            letters, nlit = self.draw_tree(t, ang)
            self.draw_title(t)
            self.hud(t, ang, nlit, letters, self.clock.get_fps())
            self.code_pane(t)
            self.status_keys()

            while self.ev_i < len(self.events) and self.events[self.ev_i][0] <= t:
                _, name, vol = self.events[self.ev_i]
                self.audio.play(name, vol)
                self.ev_i += 1
            self.prev_t = t

            pygame.display.flip()
            self.clock.tick(FPS)
        self.audio.stop()
        pygame.quit()


def headless_frames(times=(2.0, 5.0, 8.0, 11.0, 14.0, 15.2, 17.0)) -> None:
    """Render beberapa frame ke PNG tanpa membuka jendela (buat cek cepat)."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    app = App()
    app.audio.stop()
    os.makedirs("screenshots", exist_ok=True)
    for tt in times:
        app.screen.fill(BG)
        t0 = time.time()
        letters, nlit = app.draw_tree(tt, (tt * 0.15) % TAU)
        nt = app.draw_title(tt)
        app.hud(tt, (tt * 0.15) % TAU, nlit, letters, 30.0)
        app.code_pane(tt)
        app.status_keys()
        pygame.display.flip()
        ms = (time.time() - t0) * 1000
        p = f"screenshots/build_{tt:05.2f}s.png"
        pygame.image.save(app.screen, p)
        print(f"t={tt:5.2f}s letters={letters:5d} lights={nlit:3d} title={nt:4d} "
              f"{ms:5.1f} ms -> {p}")
    pygame.quit()


def record(path: str, seconds: float = 18.0, fps: int = 30) -> None:
    """Render build-up ke MP4 (butuh ffmpeg di PATH)."""
    import subprocess
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    app = App()
    app.audio.stop()
    w, h = app.w, app.h
    ff = os.environ.get("FFMPEG", "ffmpeg")
    cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
           "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = int(seconds * fps)
    t0 = time.time()
    for i in range(total):
        tt = i / fps
        app.screen.fill(BG)
        letters, nlit = app.draw_tree(tt, (tt * 0.15) % TAU)
        app.draw_title(tt)
        app.hud(tt, (tt * 0.15) % TAU, nlit, letters, float(fps))
        app.code_pane(tt)
        app.status_keys()
        pygame.display.flip()
        proc.stdin.write(pygame.image.tostring(app.screen, "RGB"))
        if i % 60 == 0:
            print(f"  frame {i}/{total} ({time.time() - t0:.0f}s)", flush=True)
    proc.stdin.close()
    proc.wait()
    pygame.quit()
    print("[tree] video:", path)


def bench(seconds: float = 6.0) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    app = App()
    app.audio.stop()
    t0 = time.time()
    n = 0
    while time.time() - t0 < seconds:
        tt = time.time() - t0 + 12.0
        app.screen.fill(BG)
        letters, nlit = app.draw_tree(tt, (tt * 0.15) % TAU)
        app.draw_title(tt)
        app.hud(tt, (tt * 0.15) % TAU, nlit, letters, 0.0)
        app.code_pane(tt)
        app.status_keys()
        pygame.display.flip()
        n += 1
    print(f"[bench] {n / (time.time() - t0):.1f} fps  ({n} frames)")
    pygame.quit()


if __name__ == "__main__":
    if "--frames" in sys.argv:
        headless_frames()
    elif "--record" in sys.argv:
        i = sys.argv.index("--record")
        secs = float(sys.argv[i + 1]) if len(sys.argv) > i + 1 else 18.0
        record(sys.argv[i + 2] if len(sys.argv) > i + 2 else "preview.mp4", secs)
    elif "--bench" in sys.argv:
        bench()
    else:
        App().run()
