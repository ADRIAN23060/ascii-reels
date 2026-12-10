#!/usr/bin/env python3
"""
dot_scene.py -- "sakura crossing": a 216x228 dot-matrix scene rendered with numpy,
framed like a code-editor screenshot (art / source / terminal) at 720x1280.

Scene: a seaside railway crossing at the end of a road, cherry blossom canopy
overhead, power pole with sagging wires, a train that passes twice per loop,
falling petals, and a sky that runs day -> golden hour -> dusk -> night.

Controls: Space pause | R restart | S screenshot | Esc quit
CLI:      --frames 3,9,15   --record 30 out.mp4   --bench
"""
import os
import sys
import math
import time

import numpy as np

# ----------------------------------------------------------------------------- layout
ART_W, ART_H = 216, 228          # dot resolution (what the HUD claims)
DOT = 3                          # screen px per dot
ART_PX_W, ART_PX_H = ART_W * DOT, ART_H * DOT      # 648 x 684
FRAME_W, FRAME_H = 720, 1280
ART_X = (FRAME_W - ART_PX_W) // 2                  # 36
CODE_Y = ART_PX_H
CODE_H = 462
TERM_Y = CODE_Y + CODE_H
TERM_H = FRAME_H - TERM_Y

HORIZON = 96.0
SEA_BOT = 118.0
BANK_BOT = 126.0
TRACK_TOP, TRACK_BOT = 126.0, 146.0
ROAD_TOP = 144.0
CX = 108.0                       # road centre
HW_TOP, HW_BOT = 30.0, 106.0     # road half-width at ROAD_TOP / bottom
Y_BOT = 228.0

POLE_L, POLE_R = 64.0, 152.0     # crossing signal poles
POLE_TOP, POLE_BASE = 54.0, 172.0
LAMP_Y = (84.0, 94.0, 104.0)
ARM_Y = 156.0                    # barrier pivot height (on the road, below the track)
ARM_LEN = 41.0

PWR_X = 197.0
PWR_TOP, PWR_BASE = 6.0, 196.0

CYCLE = 20.0                     # seconds per full day cycle
TRAINS = (3.0,)                  # one train per cycle = every 20 s
TRAIN_DUR = 6.0

# ----------------------------------------------------------------------------- helpers
yy, xx = np.mgrid[0:ART_H, 0:ART_W].astype(np.float32)
RNG = np.random.default_rng(7)
NZ = RNG.random((ART_H, ART_W)).astype(np.float32)          # texture field
NZ2 = RNG.random((ART_H, ART_W)).astype(np.float32)
NZ3 = RNG.random((ART_H, ART_W)).astype(np.float32)

# soft dot mask: 1 px core, dimmer ring, like the reel's 3x3 dot cells
_dc = np.array([[0.62, 0.84, 0.62],
                [0.84, 1.00, 0.84],
                [0.62, 0.84, 0.62]], np.float32)
DOT_MASK = np.tile(_dc[:, :, None], (ART_H, ART_W, 1))


def clamp01(a):
    return np.clip(a, 0.0, 1.0)


def mask_disc(cx, cy, r, soft=1.0):
    x0 = int(max(0, math.floor(cx - r - soft)))
    x1 = int(min(ART_W, math.ceil(cx + r + soft) + 1))
    y0 = int(max(0, math.floor(cy - r - soft)))
    y1 = int(min(ART_H, math.ceil(cy + r + soft) + 1))
    if x1 <= x0 or y1 <= y0:
        return None
    gx = xx[y0:y1, x0:x1] - cx
    gy = yy[y0:y1, x0:x1] - cy
    d = np.sqrt(gx * gx + gy * gy)
    if soft <= 0.0:
        m = (d <= r).astype(np.float32)
    else:
        m = clamp01((r - d) / soft + 0.5)
    return m, x0, y0


def mask_rect(x0, y0, x1, y1, soft=0.8):
    X0 = int(max(0, math.floor(x0 - soft)))
    X1 = int(min(ART_W, math.ceil(x1 + soft) + 1))
    Y0 = int(max(0, math.floor(y0 - soft)))
    Y1 = int(min(ART_H, math.ceil(y1 + soft) + 1))
    if X1 <= X0 or Y1 <= Y0:
        return None
    gx = np.minimum(xx[Y0:Y1, X0:X1] - x0 + 0.5, x1 - xx[Y0:Y1, X0:X1] - 0.5)
    gy = np.minimum(yy[Y0:Y1, X0:X1] - y0 + 0.5, y1 - yy[Y0:Y1, X0:X1] - 0.5)
    m = clamp01(np.minimum(gx, gy) / soft + 0.5)
    return m, X0, Y0


def mask_line(p0, p1, w, soft=0.9):
    ax, ay = p0
    bx, by = p1
    x0 = int(max(0, math.floor(min(ax, bx) - w - soft)))
    x1 = int(min(ART_W, math.ceil(max(ax, bx) + w + soft) + 1))
    y0 = int(max(0, math.floor(min(ay, by) - w - soft)))
    y1 = int(min(ART_H, math.ceil(max(ay, by) + w + soft) + 1))
    if x1 <= x0 or y1 <= y0:
        return None
    px = xx[y0:y1, x0:x1] - ax
    py = yy[y0:y1, x0:x1] - ay
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-6:
        d = np.sqrt(px * px + py * py)
    else:
        t = clamp01((px * dx + py * dy) / L2)
        d = np.sqrt((px - t * dx) ** 2 + (py - t * dy) ** 2)
    return clamp01((w - d) / soft + 0.5), x0, y0


def blend(dst, m, color, alpha=1.0, x0=0, y0=0):
    if m is None:
        return
    h, w = m.shape
    sub = dst[y0:y0 + h, x0:x0 + w]
    a = (m * alpha)[..., None]
    sub *= (1.0 - a)
    sub += a * np.asarray(color, np.float32)


def add_glow(dst, m, color, k=1.0, x0=0, y0=0, steps=3):
    """Additive light snapped to a few levels so halos stay pixel-art, not gradient."""
    if m is None:
        return
    h, w = m.shape
    q = np.floor(m * steps + 0.999) / steps if steps else m
    dst[y0:y0 + h, x0:x0 + w] += (q * k)[..., None] * np.asarray(color, np.float32)


def paint(dst, m, color, alpha=1.0):
    if m is not None:
        blend(dst, m[0], color, alpha, m[1], m[2])


def road_halfwidth(y):
    u = (y - ROAD_TOP) / (Y_BOT - ROAD_TOP)
    return HW_TOP + (HW_BOT - HW_TOP) * np.clip(u, 0.0, 1.4)


# ----------------------------------------------------------------------------- palette
# (t, sky_top, sky_mid, sky_low, sun_col, sun_i, light_tint, ambient, stars,
#  sea_deep, sea_lit, haze)
# sun height through the loop: high at noon, sinking at dusk, rising again
_SUNY_T = np.array([0.0, 5.4, 9.2, 12.9, 16.3, 18.3, CYCLE], np.float32)
_SUNY_Y = np.array([30.0, 60.0, 88.0, 104.0, 110.0, 62.0, 30.0], np.float32)

_KEYS = [
    (0.0,  (0.26, 0.64, 0.90), (0.55, 0.80, 0.95), (0.82, 0.92, 0.97),
     (1.00, 0.99, 0.90), 0.45, (1.00, 1.00, 1.00), (0.00, 0.00, 0.00), 0.00,
     (0.06, 0.38, 0.62), (0.55, 0.80, 0.92), 0.55),
    (5.4,  (0.30, 0.54, 0.88), (0.80, 0.66, 0.80), (1.00, 0.82, 0.60),
     (1.00, 0.88, 0.55), 1.05, (1.00, 0.95, 0.87), (0.02, 0.01, 0.00), 0.00,
     (0.10, 0.28, 0.50), (0.92, 0.62, 0.44), 0.45),
    (9.2,  (0.16, 0.22, 0.52), (0.56, 0.30, 0.50), (1.00, 0.56, 0.30),
     (1.00, 0.72, 0.36), 1.50, (0.86, 0.72, 0.78), (0.06, 0.01, 0.02), 0.12,
     (0.06, 0.12, 0.32), (1.00, 0.54, 0.30), 0.30),
    (12.9, (0.06, 0.09, 0.26), (0.20, 0.15, 0.36), (0.62, 0.30, 0.34),
     (1.00, 0.54, 0.30), 0.75, (0.50, 0.50, 0.70), (0.02, 0.02, 0.05), 0.70,
     (0.03, 0.06, 0.18), (0.70, 0.34, 0.28), 0.16),
    (16.3, (0.10, 0.18, 0.42), (0.24, 0.36, 0.60), (0.70, 0.62, 0.62),
     (1.00, 0.80, 0.62), 0.60, (0.72, 0.74, 0.86), (0.01, 0.01, 0.03), 0.25,
     (0.04, 0.12, 0.28), (0.62, 0.50, 0.50), 0.35),
    (CYCLE, (0.26, 0.64, 0.90), (0.55, 0.80, 0.95), (0.82, 0.92, 0.97),
     (1.00, 0.99, 0.90), 0.45, (1.00, 1.00, 1.00), (0.00, 0.00, 0.00), 0.00,
     (0.06, 0.38, 0.62), (0.55, 0.80, 0.92), 0.55),
]
def _flat(k):
    out = []
    for v in k[1:]:
        out.extend(np.asarray(v, np.float32).ravel().tolist())
    return np.array(out, np.float32)


_KP = [_flat(k) for k in _KEYS]
_KT = [k[0] for k in _KEYS]


def palette(t):
    t = t % CYCLE
    i = 0
    while i < len(_KT) - 2 and t >= _KT[i + 1]:
        i += 1
    t0, t1 = _KT[i], _KT[i + 1]
    u = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
    u = u * u * (3 - 2 * u)                     # smoothstep between keyframes
    v = _KP[i] * (1 - u) + _KP[i + 1] * u
    return dict(sky_top=v[0:3], sky_mid=v[3:6], sky_low=v[6:9], sun=v[9:12],
                sun_i=float(v[12]), tint=v[13:16], amb=v[16:19], stars=float(v[19]),
                sea_deep=v[20:23], sea_lit=v[23:26], haze=float(v[26]))


# ----------------------------------------------------------------------------- static scene
def build_static():
    rgb = np.zeros((ART_H, ART_W, 3), np.float32)
    al = np.zeros((ART_H, ART_W), np.float32)

    def P(m, color, a=1.0):
        if m is None:
            return
        mm, x0, y0 = m
        blend(rgb, mm, color, a, x0, y0)
        sub = al[y0:y0 + mm.shape[0], x0:x0 + mm.shape[1]]
        np.maximum(sub, mm * a, out=sub)

    # --- far bank / seawall behind the track
    P(mask_rect(0, SEA_BOT - 1.5, ART_W, BANK_BOT + 1.0, 1.0), (0.16, 0.19, 0.26))
    P(mask_rect(0, BANK_BOT - 1.2, ART_W, BANK_BOT + 0.6, 0.7), (0.34, 0.36, 0.42), 0.9)

    # --- track bed
    P(mask_rect(0, TRACK_TOP, ART_W, TRACK_BOT, 1.0), (0.20, 0.19, 0.19))
    for sx in range(-4, 260, 7):                      # sleepers
        P(mask_rect(sx, TRACK_TOP + 3.0, sx + 4.0, TRACK_BOT - 2.0, 0.6),
          (0.29, 0.25, 0.22), 0.85)
    for ry in (TRACK_TOP + 5.0, TRACK_BOT - 5.0):     # rails
        P(mask_rect(0, ry, ART_W, ry + 1.6, 0.6), (0.62, 0.62, 0.66), 0.95)
        P(mask_rect(0, ry - 0.6, ART_W, ry + 0.4, 0.5), (0.86, 0.87, 0.90), 0.55)

    # --- road (trapezoid) with shoulder
    hw = road_halfwidth(yy)
    road = clamp01(hw - np.abs(xx - CX) + 0.5) * clamp01(yy - ROAD_TOP + 1.0)
    blend(rgb, road, (0.30, 0.30, 0.32))
    np.maximum(al, road * 0.999, out=al)
    # crossing deck where road meets the track
    deck = road * clamp01(np.minimum(yy - (TRACK_TOP - 2), TRACK_BOT - 1 - yy) + 0.5)
    blend(rgb, deck, (0.42, 0.38, 0.34), 0.95)
    # asphalt texture + faint sheen down the middle
    tex = (NZ - 0.5) * 0.10
    rgb += (tex * road)[..., None] * np.array([1.0, 1.0, 1.0], np.float32)
    sheen = road * clamp01(1.0 - np.abs(xx - CX) / 26.0) * clamp01((yy - 150) / 78.0)
    rgb += (sheen * 0.05)[..., None]
    # value gradient: asphalt brightens toward the bright horizon
    rg = clamp01((yy - ROAD_TOP) / (Y_BOT - ROAD_TOP))
    rgb += (road * (1.0 - rg) * 0.09)[..., None] * np.array([1.0, 0.93, 0.84], np.float32)
    sheen2 = road * clamp01(1.0 - np.abs(xx - CX) / 34.0) * clamp01(1.0 - (yy - ROAD_TOP) / 44.0)
    rgb += (sheen2 * 0.11)[..., None] * np.array([1.0, 0.85, 0.68], np.float32)
    # white edge lines
    for sgn in (-1, 1):
        P(mask_line((CX + sgn * HW_TOP * 0.92, ROAD_TOP + 1), (CX + sgn * HW_BOT * 0.94, Y_BOT), 0.75, 0.8),
          (0.78, 0.78, 0.76), 0.55)
    # stop line before the crossing
    P(mask_rect(CX - HW_TOP * 0.86, ROAD_TOP + 7, CX + HW_TOP * 0.86, ROAD_TOP + 10.5, 0.7),
      (0.86, 0.86, 0.84), 0.70)
    # tyre-worn bands following the perspective
    for sgn in (-1, 1):
        tb = clamp01(1.3 - np.abs(np.abs(xx - CX) - (7.0 + 9.0 * rg)) / 3.2) * road
        rgb -= (tb * 0.045)[..., None]
    # soft cast shadows: tree at left, poles at the verge
    sh = clamp01(1.0 - np.sqrt(((xx - 20) / 34.0) ** 2 + ((yy - 196) / 16.0) ** 2)) * road
    rgb -= (sh * 0.13)[..., None]
    for sx in (POLE_L, POLE_R):
        ss = clamp01(1.0 - np.abs(xx - (sx + 3.0)) / 5.5) * clamp01((yy - ROAD_TOP) / 8.0) * \
             clamp01(1.0 - (yy - ROAD_TOP) / 34.0) * road
        rgb -= (ss * 0.10)[..., None]

    # kerb / grass verge
    verge = clamp01(np.abs(xx - CX) - (hw + 0.5)) * clamp01(6.0 - (np.abs(xx - CX) - hw))
    verge *= (yy > ROAD_TOP)
    grass_c = np.stack([0.20 + 0.10 * NZ, 0.34 + 0.14 * NZ2, 0.16 + 0.07 * NZ3], -1)
    m = clamp01(verge)
    blend(rgb, m, (0, 0, 0), 0.0)
    rgb += (m[..., None] * (grass_c - rgb)) * 0.9
    np.maximum(al, m * 0.95, out=al)

    # --- guardrail following the road edge (near plane)
    for sgn in (-1, 1):
        prev = None
        for gy in range(168, 232, 8):
            xe = CX + sgn * (road_halfwidth(gy) - 3.0)
            P(mask_rect(xe - 0.9, gy, xe + 0.9, min(gy + 9, ART_H), 0.6), (0.30, 0.31, 0.33))
            P(mask_rect(xe - 0.9, gy, xe + 0.9, gy + 1.2, 0.5), (0.46, 0.47, 0.49), 0.8)
            if prev is not None:
                P(mask_line(prev, (xe, gy + 1.4), 0.8, 0.7), (0.58, 0.59, 0.61), 0.95)
                P(mask_line(prev, (xe, gy + 1.4), 0.35, 0.6), (0.76, 0.77, 0.78), 0.6)
            prev = (xe, gy + 1.4)

    # --- low stone wall, bottom left
    for wy in range(196, 229, 7):
        for wx in range(-6, 40, 13):
            P(mask_rect(wx, wy, wx + 11, wy + 5.4, 0.7), (0.42, 0.40, 0.37), 0.95)
            P(mask_rect(wx, wy, wx + 11, wy + 1.4, 0.6), (0.56, 0.54, 0.50), 0.7)
    # grass tufts at the near corners
    grng = np.random.default_rng(33)
    for _ in range(70):
        gx = float(grng.random() * ART_W)
        gy = float(198 + grng.random() * 30)
        if abs(gx - CX) < road_halfwidth(gy) - 3:
            continue
        P(mask_line((gx, gy), (gx + grng.random() * 2 - 1, gy - 3 - grng.random() * 3), 0.45, 0.6),
          (0.18, 0.36, 0.18), 0.8)

    # --- fence (left, along the road shoulder)
    for fx in range(2, 44, 5):
        P(mask_line((fx, 150.0 - fx * 0.15), (fx - 1.0, 182.0), 0.7, 0.8), (0.30, 0.31, 0.34))
    P(mask_line((0, 156), (44, 150), 0.6, 0.8), (0.34, 0.35, 0.38))
    P(mask_line((0, 170), (44, 165), 0.6, 0.8), (0.34, 0.35, 0.38))

    # --- bushes / shrubs
    def bush(cx, cy, r, n, seed, base, hi):
        rng = np.random.default_rng(seed)
        for i in range(n):
            a = rng.random() * 6.2832
            d = rng.random() ** 0.7 * r
            bx = cx + math.cos(a) * d
            by = cy + math.sin(a) * d * 0.55
            rr = r * (0.30 + 0.26 * rng.random())
            P(mask_disc(bx, by, rr, 0.9), base, 0.95)
            if rng.random() < 0.5:
                P(mask_disc(bx - rr * 0.25, by - rr * 0.35, rr * 0.55, 0.9), hi, 0.6)

    bush(18, 172, 17, 16, 3, (0.14, 0.30, 0.16), (0.36, 0.52, 0.24))
    bush(44, 180, 13, 12, 4, (0.13, 0.27, 0.15), (0.32, 0.48, 0.22))
    bush(196, 186, 16, 14, 5, (0.13, 0.28, 0.15), (0.33, 0.50, 0.23))
    bush(170, 176, 11, 10, 6, (0.12, 0.26, 0.14), (0.30, 0.46, 0.21))

    # --- sakura tree
    def branch(p0, p1, w0, w1, col, steps=14):
        for i in range(steps):
            u = i / (steps - 1.0)
            x = p0[0] + (p1[0] - p0[0]) * u
            y = p0[1] + (p1[1] - p0[1]) * u
            P(mask_disc(x, y, w0 + (w1 - w0) * u, 0.7), col, 0.98)

    trunk = (0.055, 0.045, 0.050)
    trunk2 = (0.16, 0.12, 0.12)
    branch((6, 176), (10, 140), 2.6, 2.0, trunk)
    branch((10, 140), (14, 112), 2.0, 1.6, trunk)
    branch((14, 112), (26, 88), 1.6, 1.2, trunk)
    branch((26, 88), (48, 74), 1.2, 0.9, trunk)
    branch((26, 88), (30, 60), 1.0, 0.8, trunk)
    branch((30, 60), (56, 44), 0.8, 0.6, trunk)
    branch((30, 60), (18, 34), 0.8, 0.6, trunk)
    branch((14, 112), (-4, 96), 1.3, 1.0, trunk)
    branch((48, 74), (74, 62), 0.9, 0.7, trunk)
    branch((56, 44), (86, 40), 0.6, 0.5, trunk)
    branch((18, 34), (34, 20), 0.6, 0.5, trunk)
    branch((34, 20), (66, 16), 0.5, 0.4, trunk)
    # trunk highlight
    branch((8, 174), (12, 142), 0.7, 0.6, trunk2)

    rng = np.random.default_rng(11)
    pinks = [(0.98, 0.72, 0.80), (0.94, 0.60, 0.72), (0.86, 0.48, 0.62),
             (1.00, 0.86, 0.88), (0.78, 0.42, 0.58)]
    clusters = [(20, 30, 15), (40, 24, 16), (62, 20, 14), (84, 30, 12),
                (34, 52, 15), (56, 46, 14), (76, 52, 12), (12, 60, 13),
                (24, 74, 12), (46, 68, 13), (66, 66, 11), (92, 44, 10),
                (4, 40, 11), (100, 60, 9), (14, 96, 10), (2, 84, 9)]
    # deep shadow mass behind the canopy
    for cx, cy, cr in clusters:
        P(mask_disc(cx + 1.0, cy + cr * 0.30, cr * 1.06, 1.4), (0.52, 0.26, 0.34), 0.75)
    for ci, (cx, cy, cr) in enumerate(clusters):
        for _ in range(int(cr * 2.6)):
            a = rng.random() * 6.2832
            d = rng.random() ** 0.62 * cr
            bx = cx + math.cos(a) * d * 1.15
            by = cy + math.sin(a) * d * 0.72
            rr = cr * (0.16 + 0.20 * rng.random())
            col = pinks[int(rng.random() * len(pinks))] if rng.random() > 0.22 else (1.0, 0.93, 0.94)
            dep = 0.66 + 0.34 * min(1.0, by / 88.0)          # far blossoms sit deeper in shadow
            col = (col[0] * dep, col[1] * dep, col[2] * dep)
            P(mask_disc(bx, by, rr, 0.9), col, 0.80)
        # light catching the top of each cluster
        for _ in range(int(cr * 0.9)):
            a = rng.random() * 6.2832
            d = rng.random() ** 0.7 * cr
            bx = cx + math.cos(a) * d * 1.1
            by = cy - abs(math.sin(a)) * d * 0.6
            P(mask_disc(bx, by, cr * (0.10 + 0.10 * rng.random()), 0.9),
              (1.0, 0.95, 0.96), 0.55)

    # loose blossoms around the silhouette so the edge is ragged
    for _ in range(260):
        a = rng.random() * 6.2832
        d = 0.80 + 0.45 * rng.random()
        bx = 46 + math.cos(a) * 56 * d
        by = 56 + math.sin(a) * 44 * d
        if by > 104:
            continue
        P(mask_disc(bx, by, 0.8 + 1.6 * rng.random(), 0.8),
          pinks[int(rng.random() * len(pinks))], 0.65)

    # --- crossing signal poles (static bodies)
    def signal_pole(px, flip):
        # striped mast
        y = POLE_TOP + 12
        i = 0
        while y < POLE_BASE:
            c = (0.92, 0.74, 0.10) if i % 2 == 0 else (0.09, 0.08, 0.08)
            P(mask_rect(px - 1.6, y, px + 1.6, y + 5.0, 0.6), c, 0.98)
            y += 5.0
            i += 1
        # X crossbuck
        for s in (-1, 1):
            P(mask_line((px - 8 * s, POLE_TOP + 6), (px + 8 * s, POLE_TOP + 22), 2.1, 0.8),
              (0.95, 0.78, 0.14), 0.97)
            P(mask_line((px - 8 * s, POLE_TOP + 6), (px + 8 * s, POLE_TOP + 22), 1.1, 0.7),
              (0.13, 0.12, 0.10), 0.55)
        P(mask_rect(px - 2.2, POLE_TOP + 12, px + 2.2, POLE_TOP + 16, 0.6), (0.10, 0.09, 0.09))
        # lamp housing
        P(mask_rect(px - 4.4, LAMP_Y[0] - 5.0, px + 4.4, LAMP_Y[2] + 5.0, 0.7),
          (0.10, 0.10, 0.11), 0.96)
        P(mask_rect(px - 4.0, LAMP_Y[0] - 4.4, px + 4.0, LAMP_Y[0] - 3.4, 0.6),
          (0.28, 0.28, 0.30), 0.8)
        # barrier housing
        P(mask_rect(px - 3.0, ARM_Y - 4.0, px + 3.0, ARM_Y + 4.0, 0.7), (0.12, 0.12, 0.13))
        # control box + sign
        bx = px - 9 * flip
        P(mask_rect(bx - 5, POLE_BASE - 26, bx + 5, POLE_BASE - 10, 0.7), (0.62, 0.62, 0.64), 0.95)
        P(mask_rect(bx - 5, POLE_BASE - 26, bx + 5, POLE_BASE - 23, 0.6), (0.40, 0.40, 0.42), 0.9)
        P(mask_rect(px + 2.6 * flip - 2, POLE_TOP + 26, px + 2.6 * flip + 2, POLE_TOP + 36, 0.6),
          (0.72, 0.16, 0.14), 0.9)

    signal_pole(POLE_L, -1)
    signal_pole(POLE_R, 1)

    # --- power pole (right)
    P(mask_rect(PWR_X - 2.0, PWR_TOP + 8, PWR_X + 2.0, PWR_BASE, 0.7), (0.24, 0.23, 0.24))
    P(mask_rect(PWR_X - 1.2, PWR_TOP + 8, PWR_X - 0.2, PWR_BASE, 0.6), (0.36, 0.35, 0.36), 0.7)
    for ay in (30.0, 42.0):
        P(mask_rect(PWR_X - 12, ay, PWR_X + 12, ay + 1.8, 0.6), (0.26, 0.25, 0.26))
        for ax in (PWR_X - 11, PWR_X - 4, PWR_X + 4, PWR_X + 11):
            P(mask_rect(ax - 0.8, ay - 1.8, ax + 0.8, ay + 0.2, 0.5), (0.42, 0.41, 0.42), 0.9)
    # transformer
    P(mask_rect(PWR_X + 1.5, 50, PWR_X + 8.5, 62, 0.8), (0.34, 0.33, 0.34), 0.95)
    P(mask_rect(PWR_X + 2.0, 51, PWR_X + 8.0, 53, 0.6), (0.46, 0.45, 0.46), 0.7)
    # street lamp on the pole
    P(mask_line((PWR_X, 74), (PWR_X - 9, 70), 0.8, 0.7), (0.30, 0.29, 0.30))
    P(mask_disc(PWR_X - 9.5, 70.5, 2.0, 0.8), (0.85, 0.78, 0.60), 0.9)

    # --- distant houses on the left horizon
    for hx, hw_, hh in ((-2, 16, 9), (12, 12, 7), (150, 14, 8), (166, 10, 6)):
        P(mask_rect(hx, BANK_BOT - hh, hx + hw_, BANK_BOT - 1, 0.7), (0.20, 0.21, 0.26), 0.85)
        P(mask_rect(hx, BANK_BOT - hh, hx + hw_, BANK_BOT - hh + 1.2, 0.6), (0.28, 0.29, 0.34), 0.8)

    return rgb, al


def build_front():
    """Things the train passes behind: signal masts, lamp housings, power pole."""
    rgb = np.zeros((ART_H, ART_W, 3), np.float32)
    al = np.zeros((ART_H, ART_W), np.float32)

    def P(m, color, a=1.0):
        if m is None:
            return
        mm, x0, y0 = m
        blend(rgb, mm, color, a, x0, y0)
        sub = al[y0:y0 + mm.shape[0], x0:x0 + mm.shape[1]]
        np.maximum(sub, mm * a, out=sub)

    for px, flip in ((POLE_L, -1), (POLE_R, 1)):
        y = POLE_TOP + 12
        i = 0
        while y < POLE_BASE:
            c = (0.92, 0.74, 0.10) if i % 2 == 0 else (0.09, 0.08, 0.08)
            P(mask_rect(px - 1.7, y, px + 1.7, y + 5.0, 0.55), c, 0.99)
            P(mask_rect(px - 1.7, y, px - 1.0, y + 5.0, 0.5), (1.0, 0.90, 0.45), 0.35)
            y += 5.0
            i += 1
        P(mask_rect(px - 4.6, LAMP_Y[0] - 5.2, px + 4.6, LAMP_Y[2] + 5.2, 0.7),
          (0.09, 0.09, 0.10), 0.98)
        P(mask_rect(px - 4.2, LAMP_Y[0] - 4.6, px + 4.2, LAMP_Y[0] - 3.4, 0.6),
          (0.30, 0.30, 0.32), 0.8)
        P(mask_rect(px - 3.2, ARM_Y - 4.2, px + 3.2, ARM_Y + 4.2, 0.7), (0.11, 0.11, 0.12))
        bx = px - 9 * flip
        P(mask_rect(bx - 5, POLE_BASE - 26, bx + 5, POLE_BASE - 10, 0.7), (0.64, 0.64, 0.66), 0.96)
        P(mask_rect(bx - 5, POLE_BASE - 26, bx + 5, POLE_BASE - 23, 0.6), (0.42, 0.42, 0.44), 0.9)
    P(mask_rect(PWR_X - 2.1, PWR_TOP + 8, PWR_X + 2.1, PWR_BASE, 0.7), (0.24, 0.23, 0.24))
    P(mask_rect(PWR_X - 1.3, PWR_TOP + 8, PWR_X - 0.2, PWR_BASE, 0.6), (0.38, 0.37, 0.38), 0.7)
    return rgb, al


STATIC_RGB, STATIC_A = build_static()
FRONT_RGB, FRONT_A = build_front()


# ----------------------------------------------------------------------------- dynamic layers
def draw_sky(img, pal, t):
    rows = np.arange(ART_H, dtype=np.float32)
    stops_y = np.array([0.0, HORIZON * 0.55, HORIZON], np.float32)
    cols = np.stack([pal["sky_top"], pal["sky_mid"], pal["sky_low"]])
    for c in range(3):
        img[:, :, c] = np.interp(rows, stops_y, cols[:, c])[:, None]

    # sun / moon glow
    sun_x = CX + 6.0 * math.sin(t * 0.05)
    sun_y = float(np.interp(t % CYCLE, _SUNY_T, _SUNY_Y))
    d2 = (xx - sun_x) ** 2 + (yy - sun_y) ** 2
    glow = np.exp(-d2 / (2.0 * 24.0 ** 2)) * 0.42 + np.exp(-d2 / (2.0 * 8.0 ** 2)) * 0.85
    glow = np.floor(glow * 4.0 + 0.999) / 4.0
    g = np.clip((glow * pal["sun_i"])[..., None] * pal["sun"], 0.0, 3.0)
    # screen blend keeps the sun from blowing out to flat white
    img[:] = 1.0 - (1.0 - np.clip(img, 0.0, 1.0)) * np.exp(-g)
    core = mask_disc(sun_x, sun_y, 5.4, 1.4)
    if core is not None:
        mm, x0, y0 = core
        k = np.clip((mm * 0.85 * pal["sun_i"])[..., None] * pal["sun"], 0.0, 3.0)
        sub = img[y0:y0 + mm.shape[0], x0:x0 + mm.shape[1]]
        sub[:] = 1.0 - (1.0 - np.clip(sub, 0.0, 1.0)) * np.exp(-k)

    # cloud streaks
    cl = np.sin(yy * 0.62 + 2.8 * np.sin(xx * 0.030 + 0.7) + NZ * 0.9 + t * 0.09) * 0.5 + 0.5
    cl = np.clip(cl - 0.70, 0, 1) * 3.2
    cl *= clamp01((HORIZON - 12 - yy) / 22.0) * clamp01((yy - 6) / 14.0)
    img += (cl * pal["haze"] * 0.62)[..., None] * (pal["sky_low"] * 0.45 + 0.55)

    # stars
    if pal["stars"] > 0.02:
        thr = 1.0 - 0.985 * pal["stars"]
        st = (NZ2 > thr).astype(np.float32) * clamp01((HORIZON - 18 - yy) / 40.0)
        tw = 0.55 + 0.45 * np.sin(t * 3.1 + NZ3 * 40.0)
        img += (st * tw * pal["stars"])[..., None] * np.array([0.95, 0.96, 1.0], np.float32)

    # birds, daylight only
    if pal["stars"] < 0.05 and pal["sun_i"] > 0.6:
        for i in range(3):
            bx = 150 + 26 * i + 12 * math.sin(t * 0.35 + i)
            by = 40 + 8 * math.sin(t * 0.5 + i * 2.0) + i * 7
            m = mask_line((bx - 2, by), (bx, by - 1.2), 0.45, 0.6)
            if m is not None:
                blend(img, m[0], (0.10, 0.10, 0.12), 0.75, m[1], m[2])
            m = mask_line((bx, by - 1.2), (bx + 2, by), 0.45, 0.6)
            if m is not None:
                blend(img, m[0], (0.10, 0.10, 0.12), 0.75, m[1], m[2])


def draw_sea(img, pal, t):
    top = int(HORIZON)
    bot = int(SEA_BOT)
    if bot <= top:
        return
    u = np.clip((np.arange(top, bot, dtype=np.float32) - HORIZON) / max(SEA_BOT - HORIZON, 1), 0, 1)
    band = pal["sea_deep"][None, :] * (1 - u[:, None]) + pal["sea_lit"][None, :] * u[:, None]
    img[top:bot, :, :] = band[:, None, :]
    xs = xx[top:bot]
    ys = yy[top:bot]
    nz = NZ[top:bot]
    # horizon haze line
    img[top:top + 1, :, :] = img[top:top + 1, :, :] * 0.4 + np.array([0.95, 0.95, 0.96], np.float32) * 0.6
    # wave ripples
    rip = np.sin(xs * 0.6 + nz * 9.0 + t * 1.6) * 0.5 + 0.5
    rip = np.clip(rip - 0.72, 0, 1) * 1.6
    img[top:bot] += (rip * 0.10 * pal["sun_i"])[..., None] * pal["sun"]
    # sun glitter path
    gx = np.exp(-((xs - CX - 6.0 * math.sin(t * 0.05)) / 16.0) ** 2)
    glit = gx * (0.25 + 0.75 * (np.sin(ys * 2.4 + nz * 20 + t * 4.0) * 0.5 + 0.5) ** 3)
    img[top:bot] += (glit * 0.9 * pal["sun_i"])[..., None] * pal["sun"]
    # surf line
    surf = mask_rect(0, SEA_BOT - 1.4, ART_W, SEA_BOT, 0.8)
    if surf is not None:
        add_glow(img, surf[0], (0.85, 0.88, 0.90), 0.35, surf[1], surf[2])


def draw_train(img, t, pal):
    """Green JR-style EMU: one continuous body, cars detailed on top."""
    sun_y = float(np.interp(t % CYCLE, _SUNY_T, _SUNY_Y))
    night = clamp01((sun_y - 82.0) / 24.0)          # interior lights matter after dusk
    for start in TRAINS:
        tl = (t - start) % CYCLE
        if tl > TRAIN_DUR:
            continue
        u = tl / TRAIN_DUR
        y0, y1 = TRACK_TOP - 2.0, TRACK_BOT + 1.0
        car_w, gap, n = 62.0, 2.2, 4
        # travel so the tail clears the right edge exactly at u = 1 (no pop-out)
        span = ART_W + 30.0 + n * (car_w + gap) + 2.0
        front = -30.0 + u * span
        x_tail = front - n * (car_w + gap)
        if front < -10 or x_tail > ART_W + 10:
            continue

        # --- continuous body so car seams never show a hole
        m = mask_rect(x_tail, y0, front, y1, 0.7)
        if m is None:
            continue
        blend(img, m[0], (0.21, 0.49, 0.37), 1.0, m[1], m[2])
        paint(img, mask_rect(x_tail, y0, front, y0 + 2.4, 0.6), (0.58, 0.64, 0.60))       # roof
        paint(img, mask_rect(x_tail, y0 + 2.4, front, y0 + 3.2, 0.5), (0.34, 0.44, 0.40))  # roof lip
        paint(img, mask_rect(x_tail, y1 - 3.0, front, y1, 0.6), (0.13, 0.30, 0.23))        # skirt
        paint(img, mask_rect(x_tail, y0 + 4.2, front, y0 + 11.2, 0.6), (0.07, 0.09, 0.10))  # window band
        paint(img, mask_rect(x_tail, y0 + 12.4, front, y0 + 13.6, 0.5), (0.96, 0.82, 0.30))  # yellow stripe

        for c in range(n):
            x0 = front - (c + 1) * (car_w + gap)
            x1 = x0 + car_w
            if x1 < -20 or x0 > ART_W + 20:
                continue
            # car seam
            paint(img, mask_rect(x1, y0 + 2.0, x1 + gap, y1 - 1.0, 0.5), (0.09, 0.20, 0.16))
            # windows
            for wx in np.arange(x0 + 4.0, x1 - 8.0, 7.6):
                wm = mask_rect(wx, y0 + 4.8, wx + 5.4, y0 + 10.6, 0.5)
                if wm is None:
                    continue
                lit = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 1.3 + wx * 0.21 + c))
                paint(img, wm, (0.42 + 0.42 * night, 0.40 + 0.36 * night, 0.30 + 0.28 * night))
                add_glow(img, wm[0], (1.0, 0.88, 0.62), (0.30 + 1.05 * night) * lit, wm[1], wm[2])
            # door: two leaves, full body height, window in each
            dx0, dx1 = x1 - 12.0, x1 - 3.0
            paint(img, mask_rect(dx0, y0 + 3.2, dx1, y1 - 3.0, 0.5), (0.34, 0.63, 0.48))
            paint(img, mask_rect(dx0 - 0.8, y0 + 3.2, dx0, y1 - 3.0, 0.4), (0.10, 0.26, 0.20))
            paint(img, mask_rect(dx1, y0 + 3.2, dx1 + 0.8, y1 - 3.0, 0.4), (0.10, 0.26, 0.20))
            paint(img, mask_rect(dx0, y0 + 3.2, dx1, y0 + 4.2, 0.4), (0.18, 0.42, 0.32))
            paint(img, mask_rect(dx0 + 4.2, y0 + 3.4, dx0 + 5.2, y1 - 3.0, 0.4), (0.08, 0.22, 0.17))
            for lx in (dx0 + 1.0, dx0 + 5.8):
                paint(img, mask_rect(lx, y0 + 5.4, lx + 3.0, y0 + 9.8, 0.4), (0.10, 0.17, 0.21))
            # bogies: frame, two wheels, hub
            for bx in (x0 + 7.0, x1 - 17.0):
                paint(img, mask_rect(bx, y1 - 3.6, bx + 9.4, y1 - 0.2, 0.5), (0.12, 0.13, 0.14))
                for wx in (bx + 2.2, bx + 6.4):
                    paint(img, mask_disc(wx, y1 - 0.8, 1.8, 0.7), (0.21, 0.22, 0.23))
                    paint(img, mask_disc(wx, y1 - 0.8, 0.7, 0.5), (0.44, 0.45, 0.46))
            # roof kit: AC box, pantograph on the second car
            paint(img, mask_rect(x0 + 20.0, y0 - 0.8, x0 + 30.0, y0 + 2.2, 0.5), (0.46, 0.52, 0.50))
            if c == 1:
                for k in range(2):
                    yy0 = y0 - 2.2 - k * 1.6
                    paint(img, mask_line((x0 + 33.0, yy0), (x0 + 45.0, yy0 + 1.4), 0.45, 0.6),
                          (0.26, 0.28, 0.30))
                paint(img, mask_line((x0 + 33.0, y0 - 1.4), (x0 + 45.0, y0 - 4.2), 0.45, 0.6),
                      (0.26, 0.28, 0.30))

        # --- cab at the leading end
        cm = mask_rect(front - 13.0, y0, front, y1, 0.7)
        if cm is not None:
            blend(img, cm[0], (0.26, 0.55, 0.42), 1.0, cm[1], cm[2])
            paint(img, mask_rect(front - 13.0, y0, front, y0 + 2.4, 0.6), (0.58, 0.64, 0.60))
            paint(img, mask_rect(front - 12.0, y0 + 4.0, front - 3.0, y0 + 10.8, 0.5), (0.06, 0.08, 0.11))
            paint(img, mask_rect(front - 13.0, y0 + 12.4, front, y0 + 13.6, 0.5), (0.96, 0.82, 0.30))
            paint(img, mask_rect(front - 13.0, y1 - 3.0, front, y1, 0.5), (0.13, 0.30, 0.23))
            hl = mask_disc(front - 2.2, y0 + 9.4, 1.6, 1.0)
            if hl is not None:
                add_glow(img, hl[0], (1.0, 0.96, 0.80), 1.5, hl[1], hl[2])


BAR_UP = -1.42                  # arm fully raised (radians, 0 = horizontal/closed)
CLOSE_LEAD = 1.2                # starts lowering this long before the train reaches the frame
CLOSE_T = 1.0                   # time for the arm to reach horizontal
HOLD_PAD = 0.15                 # stays down this long after the train has cleared
OPEN_T = 1.0                    # time to lift back up


def train_offset(t, start):
    """Signed time since `start`, wrapped into [-CYCLE/2, CYCLE/2)."""
    return (t - start + CYCLE * 0.5) % CYCLE - CYCLE * 0.5


def barrier_state(t):
    """(angle, active): angle 0 = closed across the road, BAR_UP = raised."""
    for start in TRAINS:
        tl = train_offset(t, start)
        if tl < -CLOSE_LEAD:
            continue
        if tl < -CLOSE_LEAD + CLOSE_T:
            u = (tl + CLOSE_LEAD) / CLOSE_T
            ang = BAR_UP * (1.0 - u ** 1.75)          # accelerate down, like gravity
            if u > 0.82:                              # small settle bounce on touchdown
                b = (u - 0.82) / 0.18
                ang -= 0.05 * math.sin(math.pi * b) * (1.0 - b)
            return ang, 1.0
        if tl < TRAIN_DUR + HOLD_PAD:
            return 0.0, 1.0                           # held down while the train passes
        if tl < TRAIN_DUR + HOLD_PAD + OPEN_T:
            u = (tl - TRAIN_DUR - HOLD_PAD) / OPEN_T
            return BAR_UP * (1.0 - (1.0 - u) ** 2.4), 1.0
    return BAR_UP, 0.0


def barrier_angle(t):
    return barrier_state(t)[0]


def draw_signals(img, t, pal):
    ang, act = barrier_state(t)
    blink = math.sin(2.0 * math.pi * 1.35 * t) > 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    for px, dirn in ((POLE_L, 1), (POLE_R, -1)):
        # --- lamps: alternate, only while the crossing is active
        for i, ly in enumerate(LAMP_Y):
            on = act > 0.5 and ((i % 2 == 0) == blink)
            lens = mask_disc(px, ly, 2.4, 0.9)
            if lens is None:
                continue
            if on:
                bez = mask_disc(px, ly, 3.0, 0.9)
                if bez is not None:
                    blend(img, bez[0], (0.05, 0.03, 0.03), 0.9, bez[1], bez[2])
                blend(img, lens[0], (0.96, 0.10, 0.06), 1.0, lens[1], lens[2])
                hot = mask_disc(px, ly, 1.2, 0.8)
                if hot is not None:
                    blend(img, hot[0], (1.0, 0.80, 0.60), 1.0, hot[1], hot[2])
                for r, s, k in ((6.0, 3.0, 0.42), (10.0, 5.5, 0.10)):
                    g = mask_disc(px, ly, r, s)
                    if g is not None:
                        add_glow(img, g[0], (1.0, 0.20, 0.10), k, g[1], g[2])
            else:
                blend(img, lens[0], (0.10, 0.055, 0.05), 1.0, lens[1], lens[2])
                rim = mask_disc(px - 0.7, ly - 0.9, 0.9, 0.7)
                if rim is not None:
                    blend(img, rim[0], (0.20, 0.11, 0.10), 0.55, rim[1], rim[2])

        # --- barrier mechanism: housing, counterweight, pivot bolt
        paint(img, mask_rect(px - 3.6, ARM_Y - 3.4, px + 3.6, ARM_Y + 4.4, 0.9), (0.25, 0.26, 0.28))
        paint(img, mask_rect(px - 3.6, ARM_Y - 3.4, px + 3.6, ARM_Y - 2.2, 0.7), (0.45, 0.46, 0.48))
        paint(img, mask_rect(px - 3.6, ARM_Y + 3.2, px + 3.6, ARM_Y + 4.4, 0.7), (0.15, 0.16, 0.18))
        cwx = px - dirn * 9.0 * ca
        cwy = ARM_Y - 9.0 * sa
        paint(img, mask_line((px, ARM_Y), (cwx, cwy), 2.5, 0.9), (0.23, 0.24, 0.26))
        paint(img, mask_disc(cwx, cwy, 2.5, 0.9), (0.17, 0.18, 0.20))
        paint(img, mask_disc(cwx - 0.7, cwy - 0.8, 0.9, 0.7), (0.30, 0.31, 0.33))

        # --- arm: contact shadow, white body, red stripes, end cap
        ex = px + dirn * ARM_LEN * ca
        ey = ARM_Y + ARM_LEN * sa
        if ang > -0.45:
            sh = mask_line((px + dirn * 2.0, ARM_Y + 4.6), (ex + dirn * 2.0, ey + 4.6), 1.3, 1.0)
            blend(img, sh[0], (0.04, 0.05, 0.07), 0.28, sh[1], sh[2])
        base = mask_line((px, ARM_Y), (ex, ey), 2.5, 0.9)
        blend(img, base[0], (0.90, 0.90, 0.88), 1.0, base[1], base[2])
        steps = 10
        for i in range(0, steps, 2):
            u0, u1 = i / steps, (i + 1) / steps
            mm = mask_line((px + (ex - px) * u0, ARM_Y + (ey - ARM_Y) * u0),
                           (px + (ex - px) * u1, ARM_Y + (ey - ARM_Y) * u1), 2.7, 0.85)
            if mm is not None:
                blend(img, mm[0], (0.88, 0.15, 0.13), 1.0, mm[1], mm[2])
        hi = mask_line((px, ARM_Y - 1.0), (ex, ey - 1.0), 0.7, 0.8)
        if hi is not None:
            blend(img, hi[0], (1.0, 0.96, 0.92), 0.34, hi[1], hi[2])
        paint(img, mask_disc(ex, ey, 1.9, 0.9), (0.87, 0.88, 0.86))
        paint(img, mask_disc(ex, ey, 1.1, 0.8), (0.86, 0.18, 0.15))
        paint(img, mask_disc(px, ARM_Y, 1.6, 0.8), (0.50, 0.51, 0.53))
        paint(img, mask_disc(px, ARM_Y, 0.8, 0.7), (0.74, 0.75, 0.77))


def draw_wires(img, t, pal):
    sag = 5.0 + 1.6 * math.sin(t * 0.7)
    for k, (y0, y1, off) in enumerate(((31.0, 22.0, 0.0), (43.0, 30.0, 1.4), (43.0, 44.0, -1.2))):
        prev = None
        for i in range(25):
            u = i / 24.0
            x = PWR_X - 11 + (off - 210.0) * u
            y = y0 + (y1 - y0) * u - sag * math.sin(math.pi * u) + 0.8 * math.sin(t * 1.3 + u * 5 + k)
            p = (x, y)
            if prev is not None:
                m = mask_line(prev, p, 0.42, 0.55)
                if m is not None:
                    blend(img, m[0], (0.10, 0.10, 0.13), 0.62, m[1], m[2])
            prev = p


PET_N = 110
_prng = np.random.default_rng(21)
PET_X0 = _prng.random(PET_N).astype(np.float32) * (ART_W + 40) - 20
PET_Y0 = _prng.random(PET_N).astype(np.float32) * ART_H
PET_SP = 7.0 + _prng.random(PET_N).astype(np.float32) * 13.0
PET_PH = _prng.random(PET_N).astype(np.float32) * 6.28
PET_SZ = _prng.random(PET_N).astype(np.float32)
PET_COL = np.array([[1.0, 0.74, 0.82], [0.96, 0.62, 0.74], [1.0, 0.86, 0.88],
                    [0.90, 0.52, 0.66]], np.float32)


def draw_petals(img, t):
    for i in range(PET_N):
        x = (PET_X0[i] + 5.0 * math.sin(t * 0.8 + PET_PH[i]) - t * 3.2) % (ART_W + 40) - 20
        y = (PET_Y0[i] + t * PET_SP[i]) % (ART_H + 12) - 6
        r = 0.7 + 1.1 * PET_SZ[i]
        m = mask_disc(x, y, r, 0.8)
        if m is None:
            continue
        c = PET_COL[i % len(PET_COL)]
        blend(img, m[0], c, 0.62 + 0.3 * PET_SZ[i], m[1], m[2])


def bloom(img, thr=0.72, amt=0.42):
    bright = np.clip(img - thr, 0.0, None)
    small = bright[::3, ::3]
    b = small
    for _ in range(2):
        b = (b + np.roll(b, 1, 0) + np.roll(b, -1, 0) + np.roll(b, 1, 1) + np.roll(b, -1, 1)) / 5.0
    up = np.repeat(np.repeat(b, 3, 0), 3, 1)[:ART_H, :ART_W]
    if up.shape[0] < ART_H or up.shape[1] < ART_W:
        pad = np.zeros((ART_H, ART_W, 3), np.float32)
        pad[:up.shape[0], :up.shape[1]] = up
        up = pad
    img += up * amt


def render(t):
    pal = palette(t)
    img = np.empty((ART_H, ART_W, 3), np.float32)
    draw_sky(img, pal, t)
    draw_sea(img, pal, t)
    # static art, tinted by the time of day
    tint = pal["tint"][None, None, :]
    amb = pal["amb"][None, None, :]
    a = STATIC_A[..., None]
    img *= (1.0 - a)
    img += STATIC_RGB * tint * a + amb * a
    draw_train(img, t, pal)
    af = FRONT_A[..., None]
    img *= (1.0 - af)
    img += FRONT_RGB * tint * af + amb * af
    draw_wires(img, t, pal)
    draw_signals(img, t, pal)
    draw_petals(img, t)
    bloom(img)
    # vignette + grain
    vig = 1.0 - 0.34 * clamp01(((xx - ART_W * 0.5) ** 2 / (ART_W * 0.62) ** 2 +
                                (yy - ART_H * 0.52) ** 2 / (ART_H * 0.66) ** 2) - 0.35)
    img *= vig[..., None]
    img += ((NZ - 0.5) * 0.018)[..., None]
    return np.clip(img, 0.0, 1.0)


def to_rgb8(img):
    up = np.repeat(np.repeat(img, DOT, 0), DOT, 1) * DOT_MASK
    return (np.clip(up, 0, 1) * 255.0 + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------- framing UI
CODE_LINES = [
    (1276, [("def ", "kw"), ("sakura_crossing", "fn"), ("(img, t, gold):", "punct")]),
    (1277, [('    """sea, train, sakura & dusk"""', "doc")]),
    (1278, [("    img = ", "punct"), ("sky_and_sunset", "fn"), ("(img, t, gold)", "punct")]),
    (1279, [("    img = ", "punct"), ("ocean_and_surf", "fn"), ("(img, t, gold)", "punct")]),
    (1280, [("    img = ", "punct"), ("pass_train", "fn"), ("(img, t, gold)", "punct")]),
    (1281, [("    return ", "kw"), ("sakura_and_glow", "fn"), ("(img, t, gold)", "punct")]),
]

SYNTAX = {
    "kw": (86, 156, 214),
    "fn": (220, 220, 170),
    "punct": (212, 212, 212),
    "doc": (106, 153, 85),
    "num": (90, 90, 90),
}

ROBOT = [
    "..####....",
    ".#....#...",
    ".#.##.#...",
    ".#....#...",
    "..####....",
    ".######...",
    "##.##.##..",
    "##.##.##..",
    ".######...",
    "..####....",
    ".######...",
    ".#.##.#...",
    "..####....",
    ".######...",
    ".#.##.#...",
]


class Panels:
    def __init__(self, pygame):
        self.pg = pygame
        f = pygame.font.SysFont("consolas", 15)
        fb = pygame.font.SysFont("consolas", 15, bold=True)
        fs = pygame.font.SysFont("consolas", 12)
        self.f, self.fb, self.fs = f, fb, fs
        self.surf = pygame.Surface((FRAME_W, FRAME_H), pygame.SRCALPHA)
        self.hud = pygame.Surface((ART_PX_W, ART_PX_H), pygame.SRCALPHA)
        self.band = pygame.Surface((FRAME_W, 22), pygame.SRCALPHA)
        self.band.fill((255, 255, 255, 14))
        pygame.draw.rect(self.band, (86, 156, 214, 210), pygame.Rect(0, 0, 3, 22))
        self.glow = pygame.Surface((22, 22), pygame.SRCALPHA)
        pygame.draw.circle(self.glow, (110, 222, 244, 110), (11, 11), 9)
        pygame.draw.circle(self.glow, (190, 246, 255, 160), (11, 11), 4)
        self._build_code()
        self._build_term()
        self._build_hud()

    def _build_code(self):
        pg = self.pg
        s = self.surf
        s.fill((13, 16, 22, 255), pg.Rect(0, CODE_Y, FRAME_W, CODE_H))
        # tab bar
        s.fill((22, 26, 33, 255), pg.Rect(0, CODE_Y, FRAME_W, 36))
        s.fill((46, 52, 62, 255), pg.Rect(0, CODE_Y, FRAME_W, 1))
        tw = self.f.render("sakura_crossing.py", True, (0, 0, 0)).get_width() + 34
        s.fill((15, 19, 26, 255), pg.Rect(0, CODE_Y + 1, tw, 35))
        s.fill((86, 156, 214, 255), pg.Rect(0, CODE_Y + 1, tw, 2))
        s.blit(self.f.render("sakura_crossing.py", True, (168, 205, 240)), (17, CODE_Y + 10))
        lbl = self.f.render("running", True, (138, 146, 158))
        dot = self.f.render("\u00b7", True, (86, 92, 102))
        fps = self.f.render("30 fps", True, (116, 124, 136))
        x = FRAME_W - 18 - fps.get_width()
        s.blit(fps, (x, CODE_Y + 10))
        x -= 8 + dot.get_width()
        s.blit(dot, (x, CODE_Y + 10))
        x -= 8 + lbl.get_width()
        s.blit(lbl, (x, CODE_Y + 10))
        pg.draw.circle(s, (88, 200, 126), (x - 11, CODE_Y + 19), 4)
        s.fill((46, 52, 62, 255), pg.Rect(0, CODE_Y + 36, FRAME_W, 1))

        # code with left gutter; active-line band + caret are drawn per frame
        y = CODE_Y + 54
        gutter_r = 44
        self.line_y, self.line_end = {}, {}
        for num, toks in CODE_LINES:
            ns = self.f.render(str(num), True, (88, 95, 106))
            s.blit(ns, (gutter_r - ns.get_width(), y))
            x = gutter_r + 16
            for text, kind in toks:
                ts = self.f.render(text, True, SYNTAX[kind])
                s.blit(ts, (x, y))
                x += ts.get_width()
            self.line_y[num] = y
            self.line_end[num] = x
            y += 22
        s.fill((28, 33, 41, 255), pg.Rect(gutter_r + 6, CODE_Y + 40, 1, CODE_H - 46))

        # mascot: coral robot on a keyboard bar, bottom right
        bx, by = FRAME_W - 138, CODE_Y + CODE_H - 176
        self.bx, self.by = bx, by
        pg.draw.ellipse(s, (8, 10, 14, 160), pg.Rect(bx + 6, by + 150, 116, 16))
        kb = pg.Rect(bx + 4, by + 132, 120, 16)
        pg.draw.rect(s, (78, 122, 170), kb, border_radius=4)
        pg.draw.rect(s, (140, 190, 230), pg.Rect(kb.x + 3, kb.y + 3, kb.w - 6, 4), border_radius=2)
        for kx in range(kb.x + 6, kb.x + kb.w - 6, 9):
            pg.draw.rect(s, (58, 96, 138), pg.Rect(kx, kb.y + 9, 5, 4))
        # legs + body
        pg.draw.rect(s, (232, 236, 242), pg.Rect(bx + 40, by + 112, 14, 22), border_radius=4)
        pg.draw.rect(s, (232, 236, 242), pg.Rect(bx + 70, by + 112, 14, 22), border_radius=4)
        pg.draw.rect(s, (244, 246, 250), pg.Rect(bx + 32, by + 62, 60, 54), border_radius=10)
        pg.draw.rect(s, (196, 204, 216), pg.Rect(bx + 32, by + 96, 60, 20), border_radius=8)
        pg.draw.rect(s, (250, 250, 252), pg.Rect(bx + 44, by + 72, 36, 18), border_radius=5)
        pg.draw.circle(s, (96, 206, 232), (bx + 55, by + 81), 4)
        # arms
        pg.draw.rect(s, (240, 148, 128), pg.Rect(bx + 20, by + 70, 14, 26), border_radius=6)
        pg.draw.rect(s, (240, 148, 128), pg.Rect(bx + 90, by + 70, 14, 26), border_radius=6)
        # head
        pg.draw.rect(s, (242, 150, 130), pg.Rect(bx + 26, by + 12, 72, 54), border_radius=14)
        pg.draw.rect(s, (255, 186, 168), pg.Rect(bx + 30, by + 16, 64, 12), border_radius=6)
        pg.draw.rect(s, (34, 44, 58), pg.Rect(bx + 34, by + 30, 56, 26), border_radius=8)
        for ex in (bx + 46, bx + 72):
            pg.draw.circle(s, (120, 226, 250), (ex, by + 43), 7)
            pg.draw.circle(s, (226, 250, 255), (ex - 2, by + 41), 2)
        # antenna
        pg.draw.rect(s, (196, 204, 216), pg.Rect(bx + 60, by - 8, 4, 22), border_radius=2)
        pg.draw.circle(s, (110, 222, 244), (bx + 62, by - 10), 6)

    def _build_term(self):
        s = self.surf
        s.fill((10, 12, 17, 255), (0, TERM_Y, FRAME_W, TERM_H))
        s.fill((44, 49, 58, 255), (0, TERM_Y, FRAME_W, 1))
        s.blit(self.fs.render("TERMINAL", True, (120, 128, 140)), (16, TERM_Y + 8))
        s.blit(self.f.render("$ python sakura_crossing.py", True, (206, 212, 220)), (16, TERM_Y + 30))
        s.blit(self.f.render("drawing 216x228 dots at 30 fps", True, (140, 200, 150)), (16, TERM_Y + 52))

    def _build_hud(self):
        txt = "216x228 dots    30 fps"
        sh = self.fs.render(txt, True, (0, 0, 0))
        fg = self.fs.render(txt, True, (238, 240, 244))
        self.hud.blit(sh, (11, ART_PX_H - 27))
        self.hud.blit(fg, (10, ART_PX_H - 28))

    def active_line(self, phase):
        """Highlight the call that matches what the dot grid is drawing."""
        if phase < 2.6:
            return 1278                       # sky + sun
        if phase < 3.2:
            return 1279                       # sea + surf
        if phase < 9.0:
            return 1280                       # the train is crossing
        return 1281                           # petals + bloom

    def draw_dynamic(self, surf, t):
        pg = self.pg
        phase = t % CYCLE
        num = self.active_line(phase)
        y = self.line_y[num]
        surf.blit(self.band, (0, y - 4))
        if (t % 1.06) < 0.58:                 # caret blink
            surf.fill((228, 233, 242), pg.Rect(self.line_end[num] + 2, y + 1, 2, 17))

        # terminal: live frame counter + gate state + blinking prompt
        nfps = int(CYCLE * 30)
        fr = int(phase * 30) % nfps
        ang, act = barrier_state(phase)
        gate = "gate closed" if (act > 0.5 and abs(ang) < abs(BAR_UP) * 0.25) else "gate open"
        txt = "frame %04d/%04d  %05.2f s  %s" % (fr, nfps, phase, gate)
        surf.blit(self.fs.render(txt, True, (108, 152, 118)), (16, TERM_Y + 74))
        surf.blit(self.f.render("$", True, (206, 212, 220)), (16, TERM_Y + 94))
        if (t % 1.06) < 0.53:
            surf.fill((200, 206, 216), pg.Rect(30, TERM_Y + 96, 8, 15))

        # mascot: antenna pulse + eye blink
        self.glow.set_alpha(int(70 + 110 * (0.5 + 0.5 * math.sin(t * 3.4))))
        surf.blit(self.glow, (self.bx + 51, self.by - 21))
        if (t % 4.6) < 0.11:
            pg.draw.rect(surf, (34, 44, 58), pg.Rect(self.bx + 34, self.by + 30, 56, 26), border_radius=8)
            for ex in (self.bx + 46, self.bx + 72):
                surf.fill((120, 226, 250), pg.Rect(ex - 5, self.by + 42, 10, 2))


# ----------------------------------------------------------------------------- app
def fit_window(pg):
    info = pg.display.Info()
    sc = min(1.0, (info.current_h - 90) / FRAME_H, (info.current_w - 40) / FRAME_W)
    return max(0.3, sc)


def compose_frame(pg, panels, rgb8, t=0.0):
    art = pg.image.frombuffer(rgb8.tobytes(), (ART_PX_W, ART_PX_H), "RGB")
    frame = pg.Surface((FRAME_W, FRAME_H))
    frame.fill((8, 9, 12))
    frame.blit(art, (ART_X, 0))
    frame.blit(panels.hud, (ART_X, 0))
    frame.blit(panels.surf, (0, 0))
    panels.draw_dynamic(frame, t)
    return frame


def headless_frames(times, outdir="screenshots"):
    import pygame
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    pygame.display.set_mode((1, 1))
    panels = Panels(pygame)
    os.makedirs(outdir, exist_ok=True)
    for t in times:
        t0 = time.perf_counter()
        rgb8 = to_rgb8(render(float(t)))
        fr = compose_frame(pygame, panels, rgb8, float(t))
        path = os.path.join(outdir, "frame_%05.2fs.png" % float(t))
        pygame.image.save(fr, path)
        print("wrote %s  (%.1f ms)" % (path, (time.perf_counter() - t0) * 1000))
    pygame.quit()


def record(secs, path, fps=30):
    import subprocess
    import pygame
    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    panels = Panels(pygame)
    ff = os.environ.get("FFMPEG", "ffmpeg")
    cmd = [ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (FRAME_W, FRAME_H),
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    n = int(secs * fps)
    for i in range(n):
        t = i / fps
        fr = compose_frame(pygame, panels, to_rgb8(render(t)), t)
        proc.stdin.write(pygame.image.tostring(fr, "RGB"))
        if i % 60 == 0:
            print("  %d/%d" % (i, n), flush=True)
    proc.stdin.close()
    proc.wait()
    pygame.quit()
    print("wrote %s (%d frames, %.2fs)" % (path, n, secs))


def bench(frames=180):
    t0 = time.perf_counter()
    for i in range(frames):
        render(i / 30.0)
    dt = time.perf_counter() - t0
    print("[bench] %.1f fps (%d frames)" % (frames / dt, frames))


def main():
    args = sys.argv[1:]
    if "--bench" in args:
        bench()
        return
    if "--frames" in args:
        i = args.index("--frames")
        spec = args[i + 1] if len(args) > i + 1 else "2,8,14,20,26"
        headless_frames([float(x) for x in spec.split(",")])
        return
    if "--record" in args:
        i = args.index("--record")
        secs = float(args[i + 1]) if len(args) > i + 1 else 20.0
        path = args[i + 2] if len(args) > i + 2 else "dot_scene.mp4"
        record(secs, path)
        return

    music_path = "music/song_buche.wav"
    if "--music" in args:
        k = args.index("--music")
        if len(args) > k + 1:
            music_path = args[k + 1]
    sfx_path = "sfx.wav"
    if "--sfx" in args:
        k = args.index("--sfx")
        if len(args) > k + 1:
            sfx_path = args[k + 1]
    mute = "--mute" in args

    def duck_gain(phase):
        """Music dips under the crossing sounds, same curve as audio.py's duck_curve()."""
        e = min((phase - 3.2) / 0.35, (9.0 - phase) / 0.75)
        e = 0.0 if e < 0.0 else (1.0 if e > 1.0 else e)
        return 1.0 - 0.24 * e

    music_vol = 0.9

    import pygame
    pygame.mixer.pre_init(44100, -16, 2, 512)
    pygame.init()
    sc = fit_window(pygame)
    win = pygame.display.set_mode((int(FRAME_W * sc), int(FRAME_H * sc)))
    pygame.display.set_caption("sakura crossing -- 216x228 dots")
    panels = Panels(pygame)
    clock = pygame.time.Clock()

    have_audio = False
    sfx_ch = None
    muted = False
    if not mute:
        try:
            pygame.mixer.init()
            pygame.mixer.music.load(music_path)          # whole song, streamed
            pygame.mixer.music.set_volume(music_vol)
            pygame.mixer.music.play(loops=-1)            # restarts only when the song ends
            sfx_ch = pygame.mixer.Channel(0)
            sfx_ch.play(pygame.mixer.Sound(sfx_path), loops=-1)   # 20 s layer, loops with the scene
            sfx_ch.set_volume(1.0)
            have_audio = True
            print("[audio] %s + %s  (lagu penuh, animasi loop %g s, M mute)"
                  % (music_path, sfx_path, CYCLE))
        except Exception as exc:
            print("[audio] gagal memuat %s / %s: %s" % (music_path, sfx_path, exc))
            print("[audio] bikin dulu: py -3.10 audio.py --song music/buche.wav music/song_buche.wav")
            print("[audio]             py -3.10 audio.py --sfx")

    t = 0.0
    paused = False
    running = True
    while running:
        dt = clock.tick(30) / 1000.0
        if not paused:
            t += dt
        if have_audio:
            if paused:
                pygame.mixer.music.pause()
                sfx_ch.pause()
            else:
                pygame.mixer.music.unpause()
                sfx_ch.unpause()
                if not muted:
                    pygame.mixer.music.set_volume(music_vol * duck_gain(t % CYCLE))
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
                    if have_audio:
                        pygame.mixer.music.play(loops=-1, start=0.0)
                        sfx_ch.play(pygame.mixer.Sound(sfx_path), loops=-1)
                elif e.key == pygame.K_m:
                    if have_audio:
                        muted = not muted
                        pygame.mixer.music.set_volume(0.0 if muted else music_vol)
                        sfx_ch.set_volume(0.0 if muted else 1.0)
                elif e.key == pygame.K_s:
                    os.makedirs("screenshots", exist_ok=True)
                    pygame.image.save(win, "screenshots/shot_%05.2fs.png" % t)
        fr = compose_frame(pygame, panels, to_rgb8(render(t)), t)
        if sc != 1.0:
            fr = pygame.transform.smoothscale(fr, win.get_size())
        win.blit(fr, (0, 0))
        pygame.display.flip()
    if have_audio:
        pygame.mixer.music.stop()
        sfx_ch.stop()
    pygame.quit()


if __name__ == "__main__":
    main()
