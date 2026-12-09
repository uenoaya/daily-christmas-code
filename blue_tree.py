#!/usr/bin/env python3
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from bokeh_tree import Splat, add_ring, box, gauss
from particle_tree import H, W, composite, glint, save_video, script_text, smooth

SECONDS = 15.0
TAU = 2 * math.pi
CX = W * 0.5
BASE = 1270.0
T_DONE = 7.0
STAR_T = 4.8
STAR_Y, STAR_R, STAR_FLARE = 850.0, 46, 0.2
ORN_DUR = 0.45
PEN_TAIL = 0.15
DUST_SIGMA, DUST_COUNT = 5.0, 6500
N_RUN, RUN_SPEED = 6, 1 / 9.0
U_LEN = 3000.0
BURST_T0, BURST_SCALE = 7.5, 0.72
FADE_START, GHOST_SPAN = 12.2, 2.0
CROP = (40, 1040, 230, 1440)


def col(r, g, b):
    return np.array([r, g, b], np.float32)


AURORA = (col(30, 90, 200), col(20, 170, 190))
SKY = col(2, 5, 14)
POOL = col(70, 120, 255)
TINT = col(150, 200, 255)
STAR_COL = col(255, 205, 70)
FIREWORKS = [col(120, 170, 255), col(180, 225, 255), col(255, 215, 120)]
BURST_PLAN = [(7.7, 230, 650, 270), (8.6, 860, 520, 300), (9.6, 190, 330, 240), (10.4, 905, 800, 250),
              (11.3, 540, 210, 430), (11.9, 300, 560, 210), (12.5, 790, 340, 230)]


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


class Lines:
    def __init__(self):
        self.index, self.weight = [], []

    def add(self, x, y, w, color):
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - x0, y - y0
        sw = w[:, None] * (color / 255.0)
        for dx, dy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                          (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            px, py = x0 + dx, y0 + dy
            keep = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            self.index.append(py[keep] * W + px[keep])
            self.weight.append(sw[keep] * k[keep, None])

    def image(self):
        out = np.zeros((H, W, 3), np.float32)
        if not self.index:
            return out
        index = np.concatenate(self.index)
        weight = np.concatenate(self.weight)
        x0, x1, y0, y1 = CROP
        for k in range(3):
            full = np.bincount(index, weights=weight[:, k], minlength=W * H).reshape(H, W).astype(np.float32)
            part = full[y0:y1, x0:x1]
            for _ in range(2):
                part = box(box(part, 1, 0), 1, 1)
            out[y0:y1, x0:x1, k] = part
        return out


def coil(n_loops, y_top, y_bot, a_max, lead, wob_seed, shift=0.0, extra=0.0, tail=()):
    u = np.linspace(0, 1, 6000)
    phi = -math.pi / 2 + TAU * n_loops * u
    a = a_max * (0.05 + 0.95 * u ** 0.95) + extra
    b = 0.21 * a + 8
    pitch = (y_top - y_bot) / n_loops
    yc = y_top - (y_top - y_bot) * u - shift * pitch
    r = np.random.default_rng(wob_seed)
    k = r.uniform(0, TAU, 4)
    x = a * np.cos(phi) + 8 * np.sin(TAU * 5.3 * u + k[0]) * u
    y = yc - b * np.sin(phi) + 5 * np.sin(TAU * 6.1 * u + k[1]) * u + 0.07 * a * np.cos(phi)
    head = np.array(lead, np.float64)
    head[:, 1] += y_top - shift * pitch
    parts = [head, np.column_stack([x, y])[::40]]
    if len(tail):
        parts.append(np.array(tail, np.float64))
    pts = np.vstack(parts)
    return smooth_path(pts, 2, 1.4)


class Tree:
    def __init__(self):
        self.paths = []
        self.orn = []

    def add_tube(self, xy, grad, gain, t, width, lines=7, run=True, shade=0.45, head=True, taper=False,
                 taper_start=False):
        xy = resample(np.asarray(xy, np.float64), 1.4)
        d = np.gradient(xy, axis=0)
        nrm = np.column_stack([-d[:, 1], d[:, 0]])
        nrm /= np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-6)[:, None]
        for o in np.linspace(-width / 2, width / 2, lines):
            core = 1 - abs(o) / (width / 2 + 1e-6)
            sg = np.linspace(0, 1, len(xy))[:, None]
            base = np.asarray(grad[0], np.float32) * (1 - sg) + np.asarray(grad[1], np.float32) * sg
            c = base * (1 - shade + shade * core * 1.6)
            if taper:
                c = c * np.clip((1 - sg) / 0.07, 0, 1) ** 1.3
            if taper_start:
                c = c * np.clip(sg / 0.18, 0, 1) ** 1.2
            pp = np.minimum(np.broadcast_to(c, (len(xy), 3)), 255).astype(np.float32)
            self.add_path(xy + nrm * o, pp, gain / lines * 2.4, t, head=(abs(o) < 1e-6 and head), run=run)

    def add_path(self, xy, colors, gain, t, head, run):
        xy = np.asarray(xy, np.float64)
        n = len(xy)
        s = np.linspace(0, 1, n)
        self.paths.append(dict(x=xy[:, 0], y=xy[:, 1], u=np.linspace(0, 1, n), col=colors, gain=gain, head=head,
                               run=run, tt=t[0] + (t[1] - t[0]) * (0.75 * s + 0.25 * smooth(s))))

    def add_orn(self, x, y, color, size, t_on):
        self.orn.append((x, y, np.asarray(color, np.float32), size, t_on))

    def finish(self, rng):
        cat = lambda k: np.concatenate([p[k] for p in self.paths])
        self.X, self.Y = cat("x").astype(np.float32), cat("y").astype(np.float32)
        self.U = cat("u").astype(np.float32)
        self.COL = np.concatenate([p["col"] for p in self.paths]).astype(np.float32)
        self.TT = cat("tt").astype(np.float32)
        self.RUN = np.concatenate([np.full(len(p["x"]), 1.0 if p["run"] else 0.0, np.float32) for p in self.paths])
        self.GAIN = np.concatenate([np.full(len(p["x"]), p["gain"], np.float32) for p in self.paths])
        pid = np.concatenate([np.full(len(p["x"]), i) for i, p in enumerate(self.paths)])
        self.NEWSEG = np.r_[True, pid[1:] != pid[:-1]]
        self.HEADIDX = [np.flatnonzero(pid == i) for i, p in enumerate(self.paths) if p["head"]]
        n = len(self.X)
        m = min(DUST_COUNT, n * 2)
        self.d_parent = rng.integers(0, n, m)
        self.d_off = rng.normal(0, DUST_SIGMA, (m, 2)).astype(np.float32)
        self.d_ph = rng.uniform(0, TAU, m)
        self.d_sp = rng.uniform(1.5, 5.5, m)
        self.d_sw = rng.uniform(0.5, 1.0, m)
        o = self.orn
        self.o_pos = np.array([[a[0], a[1]] for a in o], np.float32)
        self.o_col = np.array([a[2] for a in o], np.float32)
        self.o_size = np.array([a[3] for a in o], np.float32)
        self.o_on = np.array([a[4] for a in o], np.float64)
        self.o_ph = rng.uniform(0, TAU, len(o))
        rng.integers(0, 56, 240)
        rng.random(240)
        self.t_pts = star_local(STAR_R, rng=rng).astype(np.float32)
        self.t_ph = rng.uniform(0, TAU, len(self.t_pts))


def build_tree(rng):
    tree = Tree()
    lead = [(-4, 118), (18, 82), (6, 46), (-10, 22)]
    dark = coil(5.0, 700, 95, 352, lead, 3, tail=[(197, 169), (328, 111), (353, 46), (328, 5), (205, -44)])
    light = coil(5.0, 700, 95, 352, [(2, 96), (16, 60), (4, 28)], 4, shift=0.5, extra=8,
                 tail=[(98, 128), (172, 92), (194, 46), (148, 10), (66, -13)])
    tree.add_tube(dark, (col(36, 92, 255), col(66, 72, 255)), 2.6, (0.8, 4.5), 17, taper=True)
    tree.add_tube(light, (col(110, 210, 255), col(86, 168, 255)), 2.6, (1.05, 4.75), 17, taper=True, head=False)
    tree.add_path(star_path(0, 850, 54), np.broadcast_to(col(255, 225, 120), (len(star_path(0, 850, 54)), 3)).copy(),
                  1.4, (4.7, 5.15), head=True, run=False)
    for k in range(8):
        a = math.pi / 8 + k * math.pi / 4
        tree.add_orn(math.cos(a) * 92, 850 + math.sin(a) * 92, col(255, 205, 70), 3, 5.3 + k * 0.035)
    order = rng.permutation(18)
    for rank, k in enumerate(order):
        idx = int(len(dark) * (0.04 + 0.94 * k / 17))
        x, y = dark[idx]
        if k % 2:
            n = np.array([rng.normal(), rng.normal()])
            n = n / np.hypot(*n) * rng.uniform(22, 50)
            x, y = x + n[0], y + n[1]
        size = 10 if k % 3 == 0 else 6
        tree.add_orn(float(x), float(y), col(255, 198, 64), size, 5.5 + rank * 0.085)
    s = np.linspace(0, 1, 260)
    ys = 30 - 108 * s
    amp = 10 + 9 * s ** 1.4
    for k, (c0, c1) in enumerate(((col(160, 220, 255), col(255, 214, 140)), (col(110, 170, 255), col(255, 176, 104)))):
        xs = amp * np.cos(TAU * 1.0 * s + k * math.pi)
        tree.add_tube(np.column_stack([xs, ys]), (c0, c1), 2.2, (5.2, 5.85), 10, lines=4, run=False, shade=0.3,
                      head=(k == 0), taper_start=True)
    for side in (-1, 1):
        for reach, drop, lift, t0 in ((112, -84, 22, 5.85), (60, -92, 6, 6.1)):
            r = np.linspace(0, 1, 60)
            rx = side * reach * r
            ry = drop - 4 * np.sin(r * math.pi * 0.5) - 2 * r
            tree.add_tube(np.column_stack([rx, ry]), (col(255, 214, 140), col(255, 176, 104)), 1.8, (t0, t0 + 0.4), 6,
                          lines=3, run=False, shade=0.3, taper=True)
    return tree


def make_bursts(rng):
    bursts = []
    for t0, x, y, r in BURST_PLAN:
        t0 = BURST_T0 + (t0 - 7.7) * BURST_SCALE
        n = 230
        ang = rng.uniform(0, TAU, n)
        spd = np.where(rng.random(n) < 0.55, rng.uniform(0.9, 1.0, n), rng.uniform(0.25, 0.85, n))
        a = rng.integers(0, len(FIREWORKS), 2)
        pick = np.where(rng.random(n) < 0.55, a[0], a[1])
        colors = np.array([FIREWORKS[k] for k in pick], np.float32)
        colors = colors * 0.75 + 255 * 0.25 * (rng.random(n) < 0.3)[:, None]
        bursts.append(dict(t0=t0, x=x, y=y, r=r, tx=np.cos(ang) * spd, ty=np.sin(ang) * spd, col=colors,
                           bright=rng.uniform(0.6, 1.0, n), dur=2.4, glint=True, grav=55.0))
    return bursts


class Scene:
    def __init__(self, text="Merry Christmas"):
        rng = np.random.default_rng(11)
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
        self.bursts = make_bursts(rng)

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
            cl = int(min(4, max(1, round(sz))))
            if sz > 4:
                g1 = np.arange(6) * TAU / 6
                g2 = np.arange(12) * TAU / 12 + 0.26
                px9 = np.r_[0, np.cos(g1) * 0.30 * sz, np.cos(g2) * 0.58 * sz].astype(np.float32)
                py9 = np.r_[0, np.sin(g1) * 0.30 * sz, np.sin(g2) * 0.58 * sz].astype(np.float32)
                cl = 4
            else:
                px9 = np.array([-2, 2, 0, 0, -1.4, 1.4, -1.4, 1.4, 0], np.float32)
                py9 = np.array([0, 0, -2, 2, -1.4, 1.4, 1.4, -1.4, 0], np.float32)
            splat.add(ox[i] + px9, oy[i] + py9, np.broadcast_to(c * (a * tw * one * 0.85), (len(px9), 3)).copy(),
                      np.full(len(px9), min(cl, 4)))
            splat.add(np.array([ox[i] - 1.2]), np.array([oy[i] - 1.2]),
                      np.array([[200, 200, 200]], np.float32) * (a * one), np.array([1]))
            if a < 0.999:
                rings.append((ox[i], oy[i], (4 + 18 * (1 - a)) * (0.7 + 0.3 * ((i * 7) % 5) / 4), c * (1 - a) * a * 1.0 * one))
        return rings

    def _bursts(self, splat, t):
        for b in self.bursts:
            tau = t - b["t0"]
            if tau < 0 or tau > b["dur"]:
                continue
            life = np.clip(1 - tau / b["dur"], 0, 1) ** 1.3
            n = len(b["tx"])
            for j in range(7):
                u = max(tau - j * 0.016, 0.0)
                reach = b["r"] * (1 - np.exp(-3.0 * u))
                fx = b["x"] + b["tx"] * reach
                fy = b["y"] + b["ty"] * reach + b["grav"] * u * u
                fj = (1 - j / 7) ** 1.4
                tw = 0.7 + 0.3 * np.sin(b["tx"] * 17 + b["ty"] * 11 + t * 14)
                splat.add(fx, fy, b["col"] * (life * fj * b["bright"] * tw * 1.0 * (4.0 if j == 0 else 2.6))[:, None],
                          np.full(n, 3 if j == 0 else (2 if fj > 0.5 else 1)))

    def render(self, t):
        t %= SECONDS
        frame = self._frame(t, False)
        if t < GHOST_SPAN:
            ghost = self._frame(t, True)
            frame = frame + ghost * (1 - frame / 255.0)
        return np.clip(frame, 0, 255).astype(np.uint8)

    def _frame(self, t, ghost):
        d = self.d
        T = SECONDS
        if ghost:
            t = t + T
        kp = 1.0 - ease(t, FADE_START, T + GHOST_SPAN)
        snap = lambda w: max(1, round(w * T / TAU)) * TAU / T
        splat = Splat()
        amb = Splat()
        splat.add(np.zeros(1), np.zeros(1), np.zeros((1, 3), np.float32), np.zeros(1, int))
        lines = Lines()

        sx, sy = CX + d.X, BASE - d.Y
        depth = np.ones_like(sx)
        vis = d.TT <= t
        if vis.any():
            glow = 1.9 * np.exp(-np.clip(t - d.TT, 0, None) / PEN_TAIL)
            wave = 0.10 * np.sin(d.U * U_LEN * 0.02 - t * 2.6)
            bright = 0.52 + wave + glow
            if t > T_DONE:
                run = np.zeros_like(bright)
                for k in range(N_RUN):
                    pos = (t * RUN_SPEED + k / N_RUN) % 1.0
                    dd = ((pos - d.U + 0.5) % 1.0 - 0.5) * U_LEN
                    run += 1.0 * np.where(dd >= 0, np.exp(-np.minimum(dd, 900) / 160.0), np.exp(np.maximum(dd, -900) / 60.0))
                bright = bright + run * d.RUN * ease(t, T_DONE, T_DONE + 1.0)
            dl = np.hypot(np.diff(sx, prepend=sx[0]), np.diff(sy, prepend=sy[0]))
            dl = np.minimum(dl, 4.0)
            dl[d.NEWSEG] = 0.0
            wt = dl * bright * d.GAIN * depth * 760.0
            lines.add(sx[vis], sy[vis], wt[vis], d.COL[vis])

            par = d.d_parent
            alive = d.TT[par] <= t
            born = np.clip((t - d.TT[par]) / 0.25, 0, 1)
            px = sx[par] + d.d_off[:, 0] + 3.5 * np.sin(d.d_ph + t * d.d_sw * 1.7)
            py = sy[par] + d.d_off[:, 1] + 3.5 * np.cos(d.d_ph + t * d.d_sw * 1.3) - 6 * np.abs(np.sin(t * 0.6 + d.d_ph))
            tw = np.clip(np.sin(d.d_ph * 3 + t * d.d_sp), -0.25, 1) * 0.6 + 0.5
            c = d.COL[par] * 0.78 + 255 * 0.22
            szi = np.where(tw > 1.02, 4, np.where(tw > 0.95, 3, np.where(tw > 0.8, 2, np.where(tw > 0.55, 1, 0))))
            splat.add(px[alive], py[alive], c[alive] * (tw * born * depth[par] * 0.7)[alive][:, None], szi[alive])

        heads = []
        if t < T_DONE + 0.8:
            for idx in d.HEADIDX:
                tt = d.TT[idx]
                if tt[0] <= t <= tt[-1] + 0.05:
                    i = idx[int(np.clip(np.searchsorted(tt, t), 0, len(idx) - 1))]
                    heads.append((float(sx[i]), float(sy[i]), 0.95, d.COL[i]))
        if t > T_DONE:
            for k in range(N_RUN):
                pos = (t * RUN_SPEED + k / N_RUN) % 1.0
                idx = d.HEADIDX[0]
                i = idx[int(np.clip(np.searchsorted(d.U[idx], pos), 0, len(idx) - 1))]
                heads.append((float(sx[i]), float(sy[i]), 0.5 * ease(t, T_DONE, T_DONE + 1.0), d.COL[i]))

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
        light += lines.image()
        for rx, ry, rr, rc in rings:
            add_ring(light, rx, ry, rr, rc)
        light *= kp
        if not ghost:
            light += amb.image()
        light += gauss(light, 4, 12) * 0.55
        light += gauss(light, 4, 46) * 0.32

        if ghost:
            aur = 0.0
        else:
            au = self._aurora(t)
            wl = ease(t, T - 2.0, T)
            if wl > 0:
                au = au * (1 - wl) + self._aurora(t - T) * wl
            tail = 1.0 - ease(t + T, FADE_START, T + GHOST_SPAN)
            aur = au * (0.65 + 0.35 * (ease(t, T_DONE - 1, T_DONE + 1) * kp + tail))
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        frame = np.zeros((H, W, 3), np.float32) + (0.0 if ghost else SKY)
        frame *= 1 + 0.9 * np.exp(-((yy - 0.55) / 0.32) ** 2)
        frame += aur
        knee = 175.0
        over = np.maximum(light - knee, 0)
        light = np.minimum(light, knee) + (255 - knee) * (1 - np.exp(-over / (255 - knee)))
        frame = frame + light * (1 - frame / 255.0)

        pool_a = ease(t, T_DONE - 1.0, T_DONE + 1.0) * kp
        if pool_a > 0:
            composite(frame, self.pool, CX, BASE + 16, alpha=pool_a * (0.85 + 0.1 * math.sin(t * 3)), additive=True)
        for hx, hy, ha, hc in heads:
            sprite = self.head_flare.copy()
            sprite[..., :3] = np.minimum(hc * 0.55 + 140, 255)
            composite(frame, sprite, hx, hy, alpha=min(1.0, ha * kp), additive=True)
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
        return frame


def main():
    parser = argparse.ArgumentParser(description="Spiral light tree (portrait, seamless 15 second loop)")
    parser.add_argument("--shot", help="export a single PNG frame")
    parser.add_argument("--time", type=float, default=9.0)
    parser.add_argument("--text", default="Merry Christmas", help="greeting under the tree; --text \"\" for none")
    parser.add_argument("--out", default=str(Path(__file__).with_name("blue_tree.mp4")))
    args = parser.parse_args()
    scene = Scene(text=args.text)
    if args.shot:
        Image.fromarray(scene.render(args.time)).save(args.shot)
    else:
        save_video(scene, args.out, SECONDS)


if __name__ == "__main__":
    main()
