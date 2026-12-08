#!/usr/bin/env python3
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from bokeh_tree import add_ring
from splat_helpers import Splat, gauss
from particle_tree import H, W, composite, glint, save_video, script_text, smooth

SECONDS = 12.0
TAU = 2 * math.pi
CX = W * 0.5
BASE = 1270.0
TH = 860.0
HW = 400.0
T_DONE = 7.6
FW_T0, FW_SCALE = 6.2, 0.7
ORN_DUR = 0.45
DUST_SIGMA, DUST_COUNT = 5.5, 6500
STAR_Y, STAR_R, STAR_FLARE = 816.0, 38, 0.2
STAR_T = 5.2
N_RUN, RUN_SPEED = 6, 1 / 9.0


def col(r, g, b):
    return np.array([r, g, b], np.float32)


AURORA = (col(20, 170, 150), col(240, 130, 40))
SKY = col(2, 8, 10)
POOL = col(40, 200, 170)
TINT = col(120, 255, 225)
STAR_COL = col(255, 150, 50)

TIERS = [
    dict(top=806.0, bot=650.0, hw=108.0, n=4, c0=2.00, c1=2.90),
    dict(top=700.0, bot=490.0, hw=198.0, n=5, c0=2.50, c1=3.60),
    dict(top=550.0, bot=298.0, hw=268.0, n=6, c0=3.10, c1=4.30),
    dict(top=368.0, bot=92.0, hw=348.0, n=8, c0=3.70, c1=5.20),
]


def hw(y):
    return HW * np.clip(1.0 - np.asarray(y, np.float32) / TH, 0.0, 1.0)


def ease(t, a, b):
    return float(smooth((t - a) / (b - a)))


def chaikin(p, n=3):
    for _ in range(n):
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        out = np.empty((2 * len(q), 2), np.float64)
        out[0::2], out[1::2] = q, r
        p = np.vstack([p[:1], out, p[-1:]])
    return p


def resample(p, step=1.4):
    d = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    s = np.r_[0.0, np.cumsum(d)]
    n = max(2, int(s[-1] / step))
    si = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(si, s, p[:, 0]), np.interp(si, s, p[:, 1])])


def smooth_path(ctrl, n=3, step=1.4):
    return resample(chaikin(np.asarray(ctrl, np.float64), n), step)


def star_local(radius, n_fill=520, rng=None):
    rng = rng or np.random.default_rng(2)
    ang = -math.pi / 2 + np.arange(10) * math.pi / 5
    rad = np.where(np.arange(10) % 2 == 0, radius, radius * 0.46)
    v = np.column_stack([np.cos(ang) * rad, np.sin(ang) * rad])
    outline = []
    for k in range(10):
        a, b = v[k], v[(k + 1) % 10]
        m = max(2, int(np.hypot(*(b - a)) / 1.4))
        tt = np.linspace(0, 1, m, endpoint=False)[:, None]
        outline.append(a + (b - a) * tt)
    outline = np.vstack(outline)
    th = rng.uniform(0, TAU, n_fill * 2)
    d = np.column_stack([np.cos(th), np.sin(th)])
    pos = ((th + math.pi / 2) % TAU) / (math.pi / 5)
    k = np.floor(pos).astype(int) % 10
    v1, v2 = v[k], v[(k + 1) % 10]
    e = v2 - v1
    cr = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    r = cr(v1, v2) / np.where(np.abs(cr(d, e)) < 1e-6, 1e-6, cr(d, e))
    r = np.abs(r)
    fill = d * (r * np.sqrt(rng.random(len(th))) * 0.94)[:, None]
    return np.vstack([outline, fill[:n_fill * 2]])


def star_path(cx, cy, radius, rot=0.0):
    ang = math.pi / 2 + rot + np.arange(11) * math.pi / 5
    rad = np.where(np.arange(11) % 2 == 0, radius, radius * 0.5)
    pts = np.column_stack([cx + np.cos(ang) * rad, cy + np.sin(ang) * rad])
    return smooth_path(pts, 2, 1.3)


def flare_sprite(size, color):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) - size / 2
    d = np.hypot(xx, yy)
    core = np.exp(-(d / (size * 0.012)) ** 2)
    halo = np.exp(-d / (size * 0.05)) * 0.18
    streak = np.exp(-np.abs(yy) / 3.0) * np.exp(-np.abs(xx) / (size * 0.12)) * 0.7
    spike = np.exp(-np.abs(xx) / 2.6) * np.exp(-np.abs(yy) / (size * 0.08)) * 0.25
    a = np.clip(core + halo + streak + spike, 0, 1.4) * 255
    rgb = np.broadcast_to(np.minimum(color * 0.6 + 120, 255), (size, size, 3))
    return np.dstack([rgb, a])


def pool_sprite(color, w=1100, h=220):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx, yy = xx - w / 2, yy - h / 2
    wide = np.exp(-((xx / 330) ** 2 + (yy / 46) ** 2))
    line = np.exp(-np.abs(yy) / 4.0) * np.exp(-(xx / 190) ** 2)
    a = np.clip(wide * 0.5 + line * 1.0, 0, 1.3) * 255
    return np.dstack([np.broadcast_to(color, (h, w, 3)), a])


def inside_points(rng, n, y0, y1, margin=0.88, gap=58.0):
    out = []
    tries = 0
    while len(out) < n and tries < 20000:
        tries += 1
        y = rng.uniform(y0, y1)
        x = rng.uniform(-1, 1) * hw(y) * margin
        if all((x - a) ** 2 + (y - b) ** 2 > gap ** 2 for a, b in out):
            out.append((float(x), float(y)))
    return out


def tier_zig(rng, tr, flip, dx=0.0, dy=0.0, jit=5.0, shear=0.16):
    h = tr["top"] - tr["bot"]
    hw_ = tr["hw"] * (1.0 + 0.012 * dx)
    m = 2 * tr["n"]
    pitch = 2 * hw_ / m
    pts = []
    for k in range(m + 1):
        x = -hw_ + 2 * hw_ * k / m
        a = min(abs(x) / hw_, 1.0)
        if k % 2 == 0:
            y = tr["bot"] + 0.10 * h * (1 - a) ** 0.8
            xx = x
        else:
            y = tr["bot"] + h * (1 - a ** 3.2)
            xx = x + shear * pitch
        pts.append((xx + dx + rng.normal(0, jit), y + dy + rng.normal(0, jit)))
    pts = np.array(pts)
    if flip:
        pts = pts[::-1]
    return smooth_path(pts, 1, 1.4)


class Tree:
    def __init__(self):
        self.paths = []
        self.orn = []
        self.runner = None

    def add_tube(self, xy, grad, t, width, lines, shade, taper=False, taper_start=False):
        xy = resample(np.asarray(xy, np.float64), 1.4)
        d = np.gradient(xy, axis=0)
        nrm = np.column_stack([-d[:, 1], d[:, 0]])
        nrm /= np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-6)[:, None]
        sg = np.linspace(0, 1, len(xy))[:, None]
        ids = []
        base = np.asarray(grad[0], np.float32) * (1 - sg) + np.asarray(grad[1], np.float32) * sg
        for o in np.linspace(-width / 2, width / 2, lines):
            core = 1 - abs(o) / (width / 2 + 1e-6)
            c = base * (1 - shade + shade * core * 1.6)
            if taper:
                c = c * np.clip((1 - sg) / 0.07, 0, 1) ** 1.3
            if taper_start:
                c = c * np.clip(sg / 0.18, 0, 1) ** 1.2
            self.add_path(xy + nrm * o, np.minimum(c, 255).astype(np.float32), t)
            ids.append(len(self.paths) - 1)
        return ids

    def add_path(self, xy, colors, t):
        xy = np.asarray(xy, np.float64)
        n = len(xy)
        s = np.linspace(0, 1, n)
        self.paths.append(dict(x=xy[:, 0], y=xy[:, 1], col=np.broadcast_to(colors, (n, 3)).astype(np.float32),
                               tt=t[0] + (t[1] - t[0]) * (0.75 * s + 0.25 * smooth(s))))

    def add_orn(self, x, y, color, kind, size, t_on):
        self.orn.append((x, y, np.asarray(color, np.float32), kind, size, t_on))

    def finish(self, rng):
        cat = lambda k: np.concatenate([p[k] for p in self.paths])
        self.X, self.Y = cat("x").astype(np.float32), cat("y").astype(np.float32)
        self.COL = cat("col").astype(np.float32)
        tt_all = cat("tt")
        pid = np.concatenate([np.full(len(p["x"]), i) for i, p in enumerate(self.paths)])
        n = len(self.X)
        self.run_idx = np.flatnonzero(pid == self.runner)
        self.run_u = np.linspace(0, 1, len(self.run_idx)).astype(np.float32)
        m = min(DUST_COUNT, n * 2)
        self.d_parent = rng.integers(0, n, m)
        self.d_off = rng.normal(0, DUST_SIGMA, (m, 2)).astype(np.float32)
        self.d_ph = rng.uniform(0, TAU, m)
        self.d_sp = rng.uniform(1.5, 5.5, m)
        self.d_sw = rng.uniform(0.5, 1.0, m)

        g = np.random.default_rng(77)
        arr = np.empty(n)
        flying = np.zeros(n, bool)
        for i in range(len(self.paths)):
            idx = np.flatnonzero(pid == i)
            lo, hi = tt_all[idx].min(), tt_all[idx].max()
            if lo >= 4.9:
                arr[idx] = lo + (hi - lo) * g.random(len(idx))
            else:
                fr = np.clip((806.0 - self.Y[idx]) / 820.0, 0, 1)
                arr[idx] = -0.8 + 3.8 * (0.8 * g.random(len(idx)) + 0.2 * fr)
                flying[idx] = True
        dur = g.uniform(1.5, 2.6, n)
        self.TT = np.where(flying, arr + dur, arr).astype(np.float32)
        self.g_dur = dur.astype(np.float32)
        self.g_D = (9.8 + 0.4 * g.random(n)).astype(np.float32)
        self.g_do = (0.7 + 0.3 * g.random(n)).astype(np.float32)
        ang = g.uniform(0, TAU, n)
        rad = g.uniform(250, 900, n)
        self.g_v = np.column_stack([np.cos(ang) * rad, np.sin(ang) * rad]).astype(np.float32)
        self.g_sw = (g.choice([-1.0, 1.0], n) * g.uniform(0.6, 2.2, n)).astype(np.float32)
        self.g_ph = g.uniform(0, TAU, n).astype(np.float32)

        o = self.orn
        self.o_pos = np.array([[a[0], a[1]] for a in o], np.float32)
        self.o_col = np.array([a[2] for a in o], np.float32)
        self.o_kind = np.array([a[3] for a in o])
        self.o_size = np.array([a[4] for a in o], np.float32)
        self.o_on = np.array([a[5] for a in o], np.float64)
        self.o_ph = rng.uniform(0, TAU, len(o))
        rng.integers(0, 56, 240)
        rng.random(240)
        self.star_pts = star_local(1.0, 70, np.random.default_rng(5)).astype(np.float32)
        self.star_nout = len(star_local(1.0, 0, np.random.default_rng(5)))
        self.t_pts = star_local(STAR_R, rng=rng).astype(np.float32)
        self.t_ph = rng.uniform(0, TAU, len(self.t_pts))


def add_trunk(tree, t0, cold_a, cold_b, y0):
    s = np.linspace(0, 1, 260)
    ys = y0 - 108 * s
    amp = 10 + 9 * s ** 1.4
    for k, (c0, c1) in enumerate(((cold_a, col(255, 214, 140)), (cold_b, col(255, 176, 104)))):
        xs = amp * np.cos(TAU * 1.0 * s + k * math.pi)
        tree.add_tube(np.column_stack([xs, ys]), (c0, c1), (t0, t0 + 0.65), 10, 4, 0.3, taper_start=True)
    for side in (-1, 1):
        for reach, drop, t1 in ((112, y0 - 114, t0 + 0.65), (60, y0 - 122, t0 + 0.9)):
            r = np.linspace(0, 1, 60)
            rx = side * reach * r
            ry = drop - 4 * np.sin(r * math.pi * 0.5) - 2 * r
            ids = tree.add_tube(np.column_stack([rx, ry]), (col(255, 214, 140), col(255, 176, 104)), (t1, t1 + 0.4),
                                6, 3, 0.3, taper=True)
            if tree.runner is None:
                tree.runner = ids[len(ids) // 2]


def build_tree(rng):
    tree = Tree()
    add_trunk(tree, 1.6, col(70, 225, 190), col(30, 185, 160), y0=150.0)
    for i, tr in enumerate(TIERS):
        flip = bool(i % 2)
        deep = tier_zig(rng, tr, flip)
        light = tier_zig(rng, tr, flip, dx=9.0, dy=-7.0, jit=4.0)
        tree.add_tube(deep, (col(20, 175, 150), col(30, 195, 165)), (tr["c0"], tr["c1"]), 6.0, 3, 0.35)
        tree.add_tube(light, (col(120, 245, 215), col(160, 255, 230)), (tr["c0"] + 0.04, tr["c1"] + 0.04),
                      6.0, 3, 0.35)
    tree.add_path(star_path(0.0, STAR_Y, 40.0), col(255, 160, 60), (5.0, 5.6))
    for k in range(8):
        a = math.pi / 8 + k * math.pi / 4
        tree.add_orn(math.cos(a) * 88, STAR_Y + math.sin(a) * 88, col(255, 175, 80), "dot", 3, 5.6 + k * 0.035)
    for rank, (px, py) in enumerate(inside_points(rng, 24, 110, 690, margin=0.95, gap=44)):
        c = col(255, 150, 60) if rank % 3 else col(255, 225, 170)
        tree.add_orn(px, py, c, "dot", 3.0, 5.9 + rank * 0.04)
    for rank, (px, py) in enumerate(inside_points(rng, 11, 150, 680, margin=0.8, gap=90)):
        tree.add_orn(px, py, col(255, 150, 55) if rank % 4 else col(255, 200, 110), "star",
                     float(rng.uniform(19.0, 28.0)), 5.9 + float(rng.uniform(0, 1.6)))
    return tree


TEALS = [col(60, 230, 200), col(110, 245, 220), col(190, 255, 240)]
ORANGES = [col(255, 160, 70), col(255, 195, 110), col(255, 120, 50)]
MIX = [col(60, 230, 200), col(255, 170, 80), col(200, 255, 240)]
FIREWORKS = [
    dict(kind="round", t=0.0, x=230, y=650, r=270, pal=TEALS),
    dict(kind="crown", t=0.85, x=860, y=520, r=300, pal=ORANGES),
    dict(kind="wander", t=1.7, x=250, y=380, r=430, pal=MIX),
    dict(kind="round", t=2.5, x=905, y=800, r=240, pal=ORANGES),
    dict(kind="crown", t=3.2, x=540, y=215, r=400, pal=TEALS),
    dict(kind="wander", t=3.8, x=330, y=600, r=400, pal=MIX),
    dict(kind="round", t=4.4, x=790, y=340, r=230, pal=MIX),
]


def make_burst(rng, item):
    kind, x, y, r = item["kind"], item["x"], item["y"], item["r"]
    pal = np.array(item["pal"], np.float32)
    extra = {}
    if kind == "crown":
        n = 420
        ang = rng.uniform(0, TAU, n)
        spd = np.where(rng.random(n) < 0.75, rng.uniform(0.7, 1.0, n), rng.uniform(0.2, 0.7, n))
        extra = dict(js=0.012, jn=36, gain=0.85, grav=110.0, dur=3.4, k=2.2)
    elif kind == "wander":
        n = 28
        ang = np.arange(n) / n * TAU + rng.normal(0, 0.2, n)
        spd = rng.uniform(0.5, 1.0, n)
        wob = np.column_stack([rng.uniform(0.10, 0.20, n) * rng.choice([-1.0, 1.0], n),
                               rng.uniform(0.5, 0.9, n), np.zeros(n)])
        extra = dict(js=0.006, jn=160, gain=2.0, grav=15.0, dur=3.6, hs=4, wob=wob, k=0.8, core=True, lp=0.7)
    else:
        ang = rng.uniform(0, TAU, 230)
        spd = np.where(rng.random(len(ang)) < 0.55, rng.uniform(0.9, 1.0, len(ang)), rng.uniform(0.25, 0.85, len(ang)))
    tx, ty = np.cos(ang) * spd, np.sin(ang) * spd
    n = len(tx)
    pick = rng.integers(0, len(pal), n)
    colors = pal[pick] * 0.8 + 255 * 0.2 * (rng.random(n) < 0.3)[:, None]
    burst = dict(t0=FW_T0 + item["t"] * FW_SCALE, x=x, y=y, r=r, tx=tx, ty=ty, col=colors.astype(np.float32),
                 bright=rng.uniform(0.65, 1.0, n), dur=2.4, glint=True, grav=55.0)
    burst.update(extra)
    return burst


class Scene:
    def __init__(self, text="Merry Christmas"):
        rng = np.random.default_rng(302)
        self.d = build_tree(rng)
        self.d.finish(rng)
        self.text = script_text(text, 128) if text else None
        self.flare = flare_sprite(520, TINT)
        self.head_flare = flare_sprite(180, TINT)
        self.pool = pool_sprite(POOL)
        self.glint_big = glint(60)
        self.au_noise = [np.interp(np.linspace(0, 1, 1024), np.linspace(0, 1, k), rng.random(k)) for k in (14, 90, 230)]
        self.stars = (rng.uniform(0, W, 320), rng.uniform(0, 1250, 320), rng.uniform(0, TAU, 320), rng.uniform(0.5, 2.5, 320))
        self.sparks = (rng.uniform(0, W, 420), rng.uniform(0, H, 420), rng.uniform(0, TAU, 420),
                       rng.uniform(40, 110, 420), rng.integers(0, 2, 420).astype(np.int8))
        self.bursts = [make_burst(rng, item) for item in FIREWORKS]

    def _aurora(self, t):
        w, h = 270, 480
        x = np.linspace(0, 1, w)
        y = np.arange(h, dtype=np.float32)[:, None] * 4
        out = np.zeros((h, w, 3), np.float32)
        broad, fine, hair = self.au_noise
        c1, c2 = AURORA
        for base, amp, phase, gain in ((690, 110, 0.0, 1.0), (500, 80, 2.4, 0.6)):
            edge = base + amp * np.sin(x * 5.1 + phase + t * 0.35) + 55 * np.sin(x * 11.3 - t * 0.5 + phase)
            shift = ((x * 520 + t * 14 + phase * 97).astype(int)) % 1024
            rays = 0.30 + 0.45 * broad[shift] + 0.42 * fine[(shift * 2) % 1024] + 0.22 * hair[(shift * 3) % 1024]
            above = edge[None, :] - y
            main = np.where(above > 0, np.exp(-above / 150), np.exp(above / 70))
            second = np.exp(-((above - 260) / 160) ** 2)
            out += gain * rays[None, :, None] * (main[..., None] * c1 * 0.17 + second[..., None] * c2 * 0.15)
        small = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
        return np.asarray(small.resize((W, H), Image.BILINEAR), np.float32)

    def _gather(self, amb, sx, sy, t, vis):
        d = self.d
        T = SECONDS
        wr = TAU / T
        drx = 14.0 * np.sin(2 * wr * t + d.g_ph)
        dry = 14.0 * np.cos(3 * wr * t + d.g_ph * 1.7)
        tau_all = ((t - (d.TT - d.g_dur)) % T) / d.g_dur
        in_f = tau_all < 1.0
        out_f = (t >= d.g_D) & (t < d.g_D + d.g_do)
        parked = np.flatnonzero(~(in_f | out_f | vis))
        if len(parked):
            cs, sn = np.cos(d.g_sw[parked]), np.sin(d.g_sw[parked])
            vx, vy = d.g_v[parked, 0], d.g_v[parked, 1]
            tw = 0.7 + 0.3 * np.sin(d.g_ph[parked] * 2 + 3 * wr * t * 2)
            cg = (d.COL[parked] * 0.7 + 255 * 0.3) * (0.34 * tw)[:, None]
            amb.add(sx[parked] + vx * cs - vy * sn + drx[parked], sy[parked] + vx * sn + vy * cs + dry[parked],
                    cg.astype(np.float32), np.where(tw > 0.93, 2, 1))
        for idx, inbound in ((np.flatnonzero(in_f), True), (np.flatnonzero(out_f), False)):
            if not len(idx):
                continue
            prog = tau_all[idx] if inbound else (t - d.g_D[idx]) / d.g_do[idx]
            for k, dtau in enumerate(np.linspace(0.0, 0.18, 14)):
                w = (1.0 - dtau / 0.22) ** 2.2 * (1.0 if k == 0 else 0.55)
                ta = np.clip(prog - dtau, 0.0, 1.0)
                if inbound:
                    s = ta ** 2.2
                    phi = d.g_sw[idx] * (1 - s)
                    far = 1 - s
                    al = (0.2 + 0.8 * prog ** 1.7) * w * 1.25
                else:
                    s = ta ** 1.8
                    phi = d.g_sw[idx] * s
                    far = s
                    al = (0.2 + 0.8 * (1.0 - prog) ** 1.1) * w * 1.25
                cs, sn = np.cos(phi), np.sin(phi)
                vx, vy = d.g_v[idx, 0], d.g_v[idx, 1]
                gx = sx[idx] + (vx * cs - vy * sn + drx[idx]) * far
                gy = sy[idx] + (vx * sn + vy * cs + dry[idx]) * far
                cg = (d.COL[idx] * 0.7 + 255 * 0.3) * al[:, None]
                amb.add(gx, gy, cg.astype(np.float32), np.full(len(idx), 2 if k == 0 else 1))

    def _ornaments(self, splat, t):
        d = self.d
        rings = []
        ox, oy = CX + d.o_pos[:, 0], BASE - d.o_pos[:, 1]
        one = np.float64(1.0)
        for i in range(len(ox)):
            a = ease(t, d.o_on[i], d.o_on[i] + ORN_DUR)
            if a <= 0.002:
                continue
            tw = 0.78 + 0.22 * math.sin(d.o_ph[i] + t * 3.1)
            c = d.o_col[i]
            sz = d.o_size[i]
            if d.o_kind[i] == "star":
                pts = d.star_pts * sz * (0.9 + 0.12 * math.sin(t * 2.4 + d.o_ph[i]))
                nout = d.star_nout
                gain = np.r_[np.full(nout, 1.7), np.full(len(pts) - nout, 0.9)]
                size = np.r_[np.full(nout, 2), np.full(len(pts) - nout, 1)]
                splat.add(ox[i] + pts[:, 0], oy[i] + pts[:, 1], np.outer(gain * (a * tw * one), c).astype(np.float32), size)
            else:
                cl = int(min(4, max(1, round(sz))))
                px9 = np.array([-2, 2, 0, 0, -1.4, 1.4, -1.4, 1.4, 0], np.float32)
                py9 = np.array([0, 0, -2, 2, -1.4, 1.4, 1.4, -1.4, 0], np.float32)
                splat.add(ox[i] + px9, oy[i] + py9, np.broadcast_to(c * (a * tw * one * 0.85), (9, 3)).copy(),
                          np.full(9, cl))
                splat.add(np.array([ox[i] - 1.2]), np.array([oy[i] - 1.2]),
                          np.array([[200, 200, 200]], np.float32) * (a * one), np.array([1]))
            if a < 0.999:
                rings.append((ox[i], oy[i], (4 + 18 * (1 - a)) * (0.7 + 0.3 * ((i * 7) % 5) / 4), c * (1 - a) * 1.0 * one))
        return rings

    def _bursts(self, splat, t):
        for b in self.bursts:
            tau = t - b["t0"]
            if tau < 0 or tau > b["dur"]:
                continue
            life = np.clip(1 - tau / b["dur"], 0, 1) ** b.get("lp", 1.3)
            n = len(b["tx"])
            jn, js, bg, hs = b.get("jn", 7), b.get("js", 0.016), b.get("gain", 1.0), b.get("hs", 3)
            kk = b.get("k", 3.0)
            wob = b.get("wob")
            if wob is not None:
                nr = np.hypot(b["tx"], b["ty"]) + 1e-6
                ddx, ddy = b["tx"] / nr, b["ty"] / nr
            for j in range(jn):
                u = max(tau - j * js, 0.0)
                reach = b["r"] * (1 - np.exp(-kk * u))
                fx = b["x"] + b["tx"] * reach
                fy = b["y"] + b["ty"] * reach + b["grav"] * u * u
                if wob is not None:
                    off = wob[:, 0] * reach * np.sin(wob[:, 1] * u + wob[:, 2])
                    fx = fx - ddy * off
                    fy = fy + ddx * off
                fj = (1 - j / jn) ** 1.4
                tw = 0.7 + 0.3 * np.sin(b["tx"] * 17 + b["ty"] * 11 + t * 14)
                splat.add(fx, fy, b["col"] * (life * fj * b["bright"] * tw * bg * (4.0 if j == 0 else 2.6))[:, None],
                          np.full(n, hs if j == 0 else (2 if fj > 0.5 else 1)))
                if j == 0 and b.get("core"):
                    splat.add(fx, fy, np.outer(life * b["bright"] * 1.1, np.array([255, 250, 240], np.float32)),
                              np.full(n, 2))
                    for ox, oy in ((3.5, 0), (-3.5, 0), (0, 3.5), (0, -3.5), (2.5, 2.5), (-2.5, 2.5), (2.5, -2.5), (-2.5, -2.5)):
                        splat.add(fx + ox, fy + oy, b["col"] * (life * b["bright"] * 2.4)[:, None], np.full(n, 3))

    def render(self, t):
        d = self.d
        T = SECONDS
        t %= T
        kp = 1.0 - ease(t, T - 1.4, T - 0.1)
        snap = lambda w: max(1, round(w * T / TAU)) * TAU / T
        splat = Splat()
        amb = Splat()
        splat.add(np.zeros(1), np.zeros(1), np.zeros((1, 3), np.float32), np.zeros(1, int))

        sx, sy = CX + d.X, BASE - d.Y
        vis = (d.TT <= t) & (t < d.g_D)
        if vis.any():
            age = t - d.TT[vis]
            flash = 2.4 * np.exp(-age / 0.22)
            tw = 0.5 + 0.5 * np.sin(d.g_ph[vis] + t * 2.6)
            bright = (0.62 + 0.22 * tw) * (0.28 + 0.72 * ease(t, 1.8, 5.6) ** 1.3) + flash * (0.55 + 0.45 * ease(t, 1.8, 5.0))
            amb.add(sx[vis], sy[vis], (d.COL[vis] * bright[:, None]).astype(np.float32), np.where(flash > 0.9, 2, 1))

            par = d.d_parent
            alive = (d.TT[par] <= t) & (t < d.g_D[par])
            born = np.clip((t - d.TT[par]) / 0.25, 0, 1)
            px = sx[par] + d.d_off[:, 0] + 3.5 * np.sin(d.d_ph + t * d.d_sw * 1.7)
            py = sy[par] + d.d_off[:, 1] + 3.5 * np.cos(d.d_ph + t * d.d_sw * 1.3) - 6 * np.abs(np.sin(t * 0.6 + d.d_ph))
            tw = np.clip(np.sin(d.d_ph * 3 + t * d.d_sp), -0.25, 1) * 0.6 + 0.5
            c = d.COL[par] * 0.78 + 255 * 0.22
            szi = np.where(tw > 1.02, 4, np.where(tw > 0.95, 3, np.where(tw > 0.8, 2, np.where(tw > 0.55, 1, 0))))
            splat.add(px[alive], py[alive], c[alive] * (tw * born * 0.7)[alive][:, None], szi[alive])

        self._gather(amb, sx, sy, t, vis)
        rings = self._ornaments(splat, t)
        self._bursts(splat, t)

        star_a = ease(t, STAR_T, STAR_T + 0.7)
        tpx, tpy = CX, BASE - STAR_Y
        if star_a > 0.002:
            sway = 1 + 0.03 * math.sin(t * 2.0)
            px = tpx + d.t_pts[:, 0] * sway
            py = tpy + d.t_pts[:, 1] * sway
            tw = np.clip(np.sin(d.t_ph * 4 + t * 4.0), -0.3, 1) * 0.35 + 0.8
            edge = np.hypot(d.t_pts[:, 0], d.t_pts[:, 1]) / STAR_R
            c = np.minimum(STAR_COL * (0.7 + 0.5 * (1 - np.clip(edge, 0, 1))[:, None]) + 40, 255)
            scale = 1 - 0.35 * (1 - star_a) ** 2
            splat.add(CX + (px - CX) * scale, tpy + (py - tpy) * scale, c * (star_a * tw * 1.15)[:, None],
                      np.where(tw > 1.0, 3, 2))

        x, y, ph, sp = self.stars
        tws = np.clip(np.sin(ph + t * np.vectorize(snap)(sp)), 0, 1)
        amb.add(x, y, np.outer(0.10 + 0.55 * tws, np.array([210, 220, 255], np.float32)), np.where(tws > 0.9, 1, 0))
        fx, fy, fph, fsp, fk = self.sparks
        band = np.floor(fy / 660.0)
        rise = band * 660.0 + (fy - band * 660.0 - t * 55.0) % 660.0
        stw = np.clip(np.sin(fph + t * np.vectorize(snap)(fsp / 18.0)), 0, 1)
        sc = np.where(fk[:, None] == 0, np.array([235, 240, 255], np.float32), TINT)
        amb.add(fx + 16 * np.sin(fph + t * snap(0.7)), rise, sc * (0.12 + 0.55 * stw)[:, None], np.where(stw > 0.8, 1, 0))

        light = splat.image()
        for rx, ry, rr, rc in rings:
            add_ring(light, rx, ry, rr, rc)
        light *= kp
        light += amb.image()
        light += gauss(light, 4, 12) * 0.55
        light += gauss(light, 4, 46) * 0.32

        au = self._aurora(t)
        wl = ease(t, T - 2.0, T)
        if wl > 0:
            au = au * (1 - wl) + self._aurora(t - T) * wl
        aur = au * (0.65 + 0.35 * ease(t, T_DONE - 1, T_DONE + 1) * kp)
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        frame = np.zeros((H, W, 3), np.float32) + SKY
        frame *= 1 + 0.9 * np.exp(-((yy - 0.55) / 0.32) ** 2)
        frame += aur
        knee = 175.0
        over = np.maximum(light - knee, 0)
        light = np.minimum(light, knee) + (255 - knee) * (1 - np.exp(-over / (255 - knee)))
        frame = frame + light * (1 - frame / 255.0)

        pool_a = ease(t, T_DONE - 1.0, T_DONE + 1.0) * kp
        if pool_a > 0:
            composite(frame, self.pool, CX, BASE + 16, alpha=pool_a * (0.85 + 0.1 * math.sin(t * 3)), additive=True)
        if t > T_DONE:
            ha = 0.5 * ease(t, T_DONE, T_DONE + 1.0)
            for k in range(N_RUN):
                pos = (t * RUN_SPEED + k / N_RUN) % 1.0
                i = d.run_idx[int(np.clip(np.searchsorted(d.run_u, pos), 0, len(d.run_idx) - 1))]
                sprite = self.head_flare.copy()
                sprite[..., :3] = np.minimum(d.COL[i] * 0.55 + 140, 255)
                composite(frame, sprite, float(sx[i]), float(sy[i]), alpha=min(1.0, ha * kp), additive=True)
        if star_a > 0.002:
            pulse = 1 + 0.08 * math.sin(t * 5.5)
            flash = 1 + 1.2 * math.exp(-((t - STAR_T - 0.3) / 0.35) ** 2)
            composite(frame, self.flare, tpx, tpy, alpha=min(1.0, star_a * STAR_FLARE * pulse * flash * kp), additive=True)
        if self.text is not None:
            composite(frame, self.text, CX, 1470, alpha=ease(t, T_DONE + 0.2, T_DONE + 1.4) * kp)
        for b in self.bursts:
            tau = t - b["t0"]
            if 0 <= tau < 0.25 and b["glint"]:
                composite(frame, self.glint_big, b["x"], b["y"], alpha=(1 - tau / 0.25) ** 0.7, additive=True)

        np.clip(frame, 0, 255, out=frame)
        return frame.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="粒子聚拢圣诞树（竖屏，12 秒循环）")
    parser.add_argument("--shot", help="只导出一张 PNG")
    parser.add_argument("--time", type=float, default=9.0)
    parser.add_argument("--text", default="Merry Christmas", help="树下的祝福语，--text \"\" 则不加")
    parser.add_argument("--out", default=str(Path(__file__).with_name("teal_tree.mp4")))
    args = parser.parse_args()
    scene = Scene(text=args.text)
    if args.shot:
        Image.fromarray(scene.render(args.time)).save(args.shot)
    else:
        save_video(scene, args.out, SECONDS)


if __name__ == "__main__":
    main()
