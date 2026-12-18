"""Sand-art DEMO (48 s): close-up portrait drawn with real sand-animation techniques on a back-lit glass table.
铺沙 (canvas pour) -> 抹 (palm sweep) -> 漏沙勾线 (skinny pour lines) -> 撒 (sprinkle darks) -> 擦 (finger rub)
-> 划 (fingertip carve highlights).  Light only from below: sand = grains, the hand = its shadow.
usage: sand_draw.py preview WORKDIR f1 f2 ...   (writes WORKDIR/prev_XXXX.png)
       sand_draw.py render  WORKDIR out.mp4      (video only; writes WORKDIR/log.json for sand_audio.py)
WORKDIR must contain T.npy / M.npy / LINES.npy from sand_target.py.
Optional strokes.json maps phase names to lists of strokes, each an array of [x, y] points."""
import sys, json, math, subprocess
import cv2, numpy as np
from skimage.morphology import skeletonize

import os
WORK = sys.argv[2] if len(sys.argv) > 2 else '.'
W, H, FPS = 1920, 1080, 30
rng = np.random.default_rng(11)
T = np.load(os.path.join(WORK, 'T.npy')); M = np.load(os.path.join(WORK, 'M.npy')); LINES = np.load(os.path.join(WORK, 'LINES.npy'))
T2 = cv2.GaussianBlur(T, (0, 0), 2.0)
T10 = cv2.GaussianBlur(T, (0, 0), 10.0)
PERS = M > 0.5

def smooth_noise(scale, seed):
    r = np.random.default_rng(seed)
    a = r.uniform(0, 1, (H // scale + 3, W // scale + 3)).astype(np.float32)
    return cv2.resize(a, ((W // scale + 3) * scale, (H // scale + 3) * scale), interpolation=cv2.INTER_CUBIC)[:H, :W]

BASE = (0.52 + 0.14 * (smooth_noise(90, 4) - 0.5) + 0.07 * (smooth_noise(20, 5) - 0.5)).astype(np.float32)
# lighter overall values (sand art keeps lots of glowing mid-tones); background = the laid sand except where smeared
T = T * 0.86
_near = cv2.dilate((M > 0.3).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
T = np.where(M < 0.5, np.minimum(T, BASE), T).astype(np.float32)
T2 = cv2.GaussianBlur(T, (0, 0), 2.0); T10 = cv2.GaussianBlur(T, (0, 0), 10.0)

# ---------------- brush ----------------
_kc = {}
def kern(r, flat):
    key = (round(r, 1), flat)
    if key not in _kc:
        R = int(math.ceil(r * 1.6)) + 1
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
        d = np.sqrt(xx ** 2 + yy ** 2)
        w = np.clip(1 - (d / r) ** 4, 0, 1) if flat else np.clip(1 - (d / r) ** 2, 0, 1) ** 1.5
        ring = np.exp(-((d - 1.2 * r) ** 2) / (2 * (0.25 * r + 0.6) ** 2)); ring /= ring.sum()
        _kc[key] = (R, w.astype(np.float32), ring.astype(np.float32))
    return _kc[key]

def brush(D, tgt, x, y, r, s, dep=0.0, mode='both', flat=False, speck=0.0):
    R, w, ring = kern(r, flat)
    xi, yi = int(round(x)), int(round(y))
    x0, x1, y0, y1 = xi - R, xi + R + 1, yi - R, yi + R + 1
    kx0, ky0 = max(0, -x0), max(0, -y0)
    kx1, ky1 = 2 * R + 1 - max(0, x1 - W), 2 * R + 1 - max(0, y1 - H)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x0 >= x1 or y0 >= y1: return 0.0
    Dp = D[y0:y1, x0:x1]; wk = w[ky0:ky1, kx0:kx1] * s
    delta = (tgt[y0:y1, x0:x1] - Dp) * wk
    if mode == 'add': np.maximum(delta, 0, out=delta)
    elif mode == 'remove': np.minimum(delta, 0, out=delta)
    Dp += delta
    if dep > 0:
        rem = float(-delta[delta < 0].sum())
        Dp += rem * dep * ring[ky0:ky1, kx0:kx1]
    if speck > 0:   # loose grains bouncing off a falling stream
        m = rng.uniform(0, 1, Dp.shape) < speck * wk.clip(0.05, 1) ** 0.3
        Dp[m] += rng.uniform(0.05, 0.3, int(m.sum())).astype(np.float32)
    np.maximum(Dp, 0, out=Dp)
    return float(np.abs(delta).sum())

# ---------------- stroke planning ----------------
def trace_skeleton(mask, minlen=18):
    sk = skeletonize(mask)
    ys, xs = np.nonzero(sk)
    pix = set(zip(ys.tolist(), xs.tolist()))
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    deg = {p: sum((p[0] + a, p[1] + b) in pix for a, b in nb) for p in pix}
    seen = set(); lines = []
    starts = [p for p in pix if deg[p] == 1] + [p for p in pix if deg[p] != 1]
    for s0 in starts:
        if s0 in seen: continue
        path = [s0]; seen.add(s0); cur = s0; dirv = None
        while True:
            cand = [(cur[0] + a, cur[1] + b) for a, b in nb if (cur[0] + a, cur[1] + b) in pix and (cur[0] + a, cur[1] + b) not in seen]
            if not cand: break
            if dirv is not None:
                cand.sort(key=lambda q: -((q[0] - cur[0]) * dirv[0] + (q[1] - cur[1]) * dirv[1]))
            nxt = cand[0]; dirv = (nxt[0] - cur[0], nxt[1] - cur[1])
            seen.add(nxt); path.append(nxt); cur = nxt
        if len(path) >= minlen:
            p = np.array([(x, y) for y, x in path], np.float32)[::3]
            if len(p) > 4:
                p = cv2.GaussianBlur(p.reshape(-1, 1, 2), (1, 0), sigmaX=0, sigmaY=1.2).reshape(-1, 2)
            lines.append(p)
    return lines

def order_strokes(strokes, start, budget=None):
    if budget is not None:
        strokes = sorted(strokes, key=lambda s: -np.linalg.norm(np.diff(s, axis=0), axis=1).sum())
        out, tot = [], 0.0
        for s in strokes:
            L = np.linalg.norm(np.diff(s, axis=0), axis=1).sum()
            if tot + L > budget: continue
            out.append(s); tot += L
        strokes = out
    res = []; cur = np.array(start, np.float32); left = list(strokes)
    while left:
        best, bi, rev = 1e18, 0, False
        for i, s in enumerate(left):
            d0 = np.sum((s[0] - cur) ** 2); d1 = np.sum((s[-1] - cur) ** 2)
            if d0 < best: best, bi, rev = d0, i, False
            if d1 < best: best, bi, rev = d1, i, True
        s = left.pop(bi); s = s[::-1] if rev else s
        res.append(s); cur = s[-1]
    return res

def raster_strokes(mask, spacing, angle_deg, minrun=3):
    """back-and-forth sweeps covering a mask (how a palm / finger pad smears an area)."""
    a = math.radians(angle_deg); ca, sa = math.cos(a), math.sin(a)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0: return []
    u = xs * ca + ys * sa; v = -xs * sa + ys * ca
    strokes = []; flip = False
    for v0 in np.arange(v.min(), v.max() + 1, spacing):
        us = np.arange(u.min(), u.max() + 1, spacing * 0.5)
        px = us * ca - v0 * sa; py = us * sa + v0 * ca
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        inside = np.zeros(len(us), bool)
        inside[ok] = mask[py[ok].astype(int), px[ok].astype(int)]
        runs = []; i = 0
        while i < len(us):
            if inside[i]:
                j = i
                while j < len(us) and inside[j]: j += 1
                if j - i >= minrun: runs.append((i, j - 1))
                i = j
            else: i += 1
        for i0, i1 in runs:
            s = np.stack([px[i0:i1 + 1], py[i0:i1 + 1]], 1).astype(np.float32)
            strokes.append(s[::-1] if flip else s)
        flip = not flip
    return strokes

def tour_points(err_mask, spacing, start, maxpts):
    ys = np.arange(spacing / 2, H, spacing); xs = np.arange(spacing / 2, W, spacing)
    gx, gy = np.meshgrid(xs, ys)
    gx = np.clip(gx + rng.uniform(-.35, .35, gx.shape) * spacing, 0, W - 1).ravel()
    gy = np.clip(gy + rng.uniform(-.35, .35, gy.shape) * spacing, 0, H - 1).ravel()
    k = max(3, int(spacing) | 1)
    em = cv2.dilate(err_mask.astype(np.float32), np.ones((k, k), np.uint8))
    e = em[gy.astype(int), gx.astype(int)]
    pts = np.stack([gx[e > 0.5], gy[e > 0.5]], 1)
    if len(pts) > maxpts: pts = pts[rng.choice(len(pts), maxpts, replace=False)]
    order = []; cur = np.array(start, float); used = np.zeros(len(pts), bool)
    for _ in range(len(pts)):
        d = np.sum((pts - cur) ** 2, 1); d[used] = 1e18; j = int(np.argmin(d))
        used[j] = True; order.append(pts[j]); cur = pts[j]
    # split into strokes where the hand has to jump
    strokes, curs = [], []
    for p in order:
        if curs and np.linalg.norm(p - curs[-1]) > spacing * 3:
            strokes.append(np.array(curs, np.float32)); curs = []
        curs.append(p)
    if curs: strokes.append(np.array(curs, np.float32))
    return strokes

def schedule(strokes, start, nframes, change_pose=False):
    """按笔分配时间。换笔走悬空弧线，起落笔减速，笔画间不做跨段平滑。"""
    if not strokes:
        return [(*start, False, 0.55)] * nframes, 0
    # Keep the longest marks when there isn't time for every short fragment.
    lengths = np.array([np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in strokes])
    keep = np.sort(np.argsort(-lengths, kind='stable')[:max(1, nframes // 9)])
    paths = [strokes[i] for i in keep]
    gaps = [np.linalg.norm(s[0] - p) for s, p in zip(paths, [start] + [s[-1] for s in paths])]
    costs = np.column_stack((np.array(gaps) / 2.1 + 14, lengths[keep] + 18)).ravel()
    transition = 6 if change_pose else 0
    spare = nframes - 4 * len(paths) - transition
    counts = 2 + np.diff(np.rint(np.r_[0, np.cumsum(costs)] * spare / costs.sum()).astype(int))
    counts[0] += transition
    out = []
    cur = np.asarray(start)
    for i, s in enumerate(paths):
        travel, draw = counts[2*i:2*i+2]
        delta = s[0] - cur
        normal = np.array([-delta[1], delta[0]]) / max(1, gaps[i])
        height = 1 if i == 0 and change_pose else min(1, 0.3 + gaps[i] / 420)
        for u in np.arange(1, travel + 1) / (travel + 1):
            arc = math.sin(math.pi * u)
            p = cur + delta * (u*u*(3-2*u)) + normal * min(48, gaps[i]*0.115) * arc**2
            out.append((*p, False, height * arc))
        # Round corners inside the stroke only. Preserve the actual landing and release points.
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
        samples = np.linspace(0, d[-1], max(2, int(d[-1] / 7)))
        pts = np.column_stack([np.interp(samples, d, axis) for axis in s.T])
        if len(pts) > 4:
            pts = cv2.GaussianBlur(pts[:, None, :], (1, 0), 0, sigmaY=1.7, borderType=cv2.BORDER_REPLICATE)[:, 0]
            pts[0], pts[-1] = s[0], s[-1]
        u = np.linspace(0, 1, draw)
        u += (0.76 + 0.12 * math.sin(i * 2.3)) * u*(1-u)*(2*u-1)
        xy = np.column_stack([np.interp(u * d[-1], samples, axis) for axis in pts.T])
        out.extend((x, y, True, 0.0) for x, y in xy)
        cur = s[-1]
    return out, costs.sum() / nframes

# ---------------- timeline ----------------
SEC = lambda s: int(round(s * FPS))
PH = [('pour', 0.0, 4.0), ('sweep', 4.0, 12.5), ('skinny', 12.5, 18.0), ('hair', 18.0, 22.5), ('sprinkle', 22.5, 25.5),
      ('rub', 25.5, 30.5), ('detail', 30.5, 39.5), ('carve', 39.5, 42.5), ('finish', 42.5, 44.0), ('hold', 44.0, 48.0)]
T_FIN = 42.5
OFF = np.array([2250.0, 1350.0])
SHOULDER = np.array([2050.0, 2030.0])
TOOL = dict(detail='finger', hair='pour', pour='pour', sweep='palm', skinny='pour', sprinkle='pour', rub='finger', carve='finger', finish='none', hold='none')
POSE = dict(detail='point', hair='fist', pour='fist', sweep='flat', skinny='pinch', sprinkle='pinch', rub='pair', carve='point', finish='point', hold='point')

def initial_D():
    # the artist has already laid sand on the left part of the glass; the rest is still bare light
    edge = 760 + 90 * (smooth_noise(120, 8)[:, :1].repeat(W, 1) - 0.5) * 2
    xx = np.arange(W)[None, :].astype(np.float32)
    cov = np.clip((edge - xx) / 60, 0, 1)
    D = BASE * cov
    sp = (rng.uniform(0, 1, (H, W)) < 0.01 * np.clip((edge + 260 - xx) / 260, 0, 1)) * rng.uniform(0.1, 0.4, (H, W))
    return (D + sp).astype(np.float32)

def simulate(cb, hand):
    D = initial_D(); hxy = np.array([820.0, 115.0]); h = 0.6
    # Optional hand-directed strokes for a specific composition, in canvas pixels.
    path = os.path.join(WORK, 'strokes.json')
    directed = {}
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as stream:
            directed = json.load(stream)
    pose, prev, mix = 'fist', 'fist', 1.0; log = []; f = 0
    for name, t0, t1 in PH:
        n = SEC(t1) - SEC(t0)
        prm = {}
        if name == 'pour':
            strokes = []
            for i, y in enumerate([115, 390, 667, 945]):
                xs = np.linspace(662, 1915, 11)
                s = np.stack([xs, y + 39 * np.sin(xs / 337 + i)], 1).astype(np.float32)
                strokes.append(s if i % 2 == 0 else s[::-1])
            # join into one continuous pour
            strokes = [np.vstack(strokes)]
            prm = dict(tgt=BASE, r=202, s=0.56, mode='add', flat=True, speck=0.002)
        elif name == 'sweep':
            sw = np.minimum(T10 + 0.04, BASE)
            mk = (BASE - T10) > 0.12
            mk = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN, np.ones((25, 25), np.uint8)) > 0
            strokes = raster_strokes(mk, 99, 28)
            strokes = order_strokes(strokes, hxy)
            prm = dict(tgt=sw, r=118, s=0.60, dep=0.12, mode='remove', flat=True, halo=(1.55, 0.32, T10))
        elif name == 'skinny':
            dark = (LINES > 0.3) & PERS & (T - D > 0.12)
            strokes = order_strokes(trace_skeleton(dark, 14), hxy, budget=n * 17)
            prm = dict(tgt=T, r=6, s=0.62, mode='add', speck=0.004, halo=(11.0, 0.25, T2))
        elif name == 'hair':   # 漏沙: fill the dark masses (hair, shadows) with a stream from the fist
            mk = ((T10 - D) > 0.10) & (M > 0.3)
            mk = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)) > 0
            strokes = order_strokes(raster_strokes(mk, 40, -35), hxy)
            prm = dict(tgt=cv2.GaussianBlur(T, (0, 0), 4.0), r=38, s=0.60, mode='add', speck=0.003, halo=(3.1, 0.37, T2))
        elif name == 'sprinkle':
            em = ((T2 - D) > 0.09) & (M > 0.3)
            em = cv2.morphologyEx(em.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
            strokes = tour_points(em, 16, hxy, int(n * 20 / 16))
            prm = dict(tgt=T2, r=19, s=0.54, mode='add', speck=0.003, halo=(5.5, 0.39, T2))
        elif name == 'rub':
            em = ((D - T2) > 0.09) & _near
            em = cv2.morphologyEx(em.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
            strokes = tour_points(em, 13, hxy, int(n * 20 / 13))
            prm = dict(tgt=T2, r=19, s=0.6, dep=0.28, mode='remove', halo=(6.5, 0.40, T2))
        elif name == 'detail':   # 点/擦: fingertip works over every spot still off, pushing and pulling grains
            em = (np.abs(cv2.GaussianBlur(T, (0, 0), 1.5) - D) > 0.06) & (M > 0.2)
            em = cv2.morphologyEx(em.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            strokes = tour_points(em, 55, hxy, 120)
            prm = dict(tgt=cv2.GaussianBlur(T, (0, 0), 1.0), r=10, s=0.6, dep=0.05, mode='both', halo=(10.5, 0.52, T))
        elif name == 'carve':
            highlights = (cv2.GaussianBlur(T, (0, 0), 4) - T) * PERS
            bright = (highlights > 0.10) & (D - T > 0.08)
            strokes = order_strokes(trace_skeleton(bright, 12), hxy, budget=n * 16)
            if not strokes and name not in directed:
                strokes = order_strokes(trace_skeleton(highlights > 0.05, 10), hxy, budget=n * 12)
            prm = dict(tgt=T, r=5, s=0.68, dep=0.45, mode='remove', halo=(10.0, 0.40, T))
        elif name == 'finish':
            res = np.abs(T - D); print(f'residual before settle: mean {res.mean():.4f} p95 {np.percentile(res, 95):.3f}', file=sys.stderr)
            plan = []
            for i in range(n):
                u = min(1, i / (n * 0.8)); u = u * u * (3 - 2 * u); p = hxy + (OFF - hxy) * u
                plan.append((p[0], p[1], False, min(1.0, i / 9)))
            v = 0; prm = dict(settle=0.022)
        else:
            plan = [(OFF[0], OFF[1], False, 1.0)] * n; v = 0; prm = dict(settle=0.01)
        if 'tgt' in prm:
            if name in directed:
                strokes = [np.array(s, np.float32) for s in directed[name]]
            plan, v = schedule(strokes, hxy, n, POSE[name] != pose)
        if v: print(f'{name}: {n} frames, {v:.1f} px/frame', file=sys.stderr)

        for i in range(n):
            x, y, c, h = plan[i]
            if POSE[name] != pose: prev, pose, mix = pose, POSE[name], 0.0
            mix = min(1.0, mix + 1 / 7)
            nxy = np.array([x, y], np.float32); moved = 0.0
            hand.update(nxy, h, pose, f / FPS)
            if c:
                # Touch down at the new mark, never drag sand across the gap.
                last = hxy if i and plan[i - 1][2] else nxy
                seg = nxy - last; L = float(np.linalg.norm(seg))
                steps = max(1, int(math.ceil(L / max(1.0, prm['r'] / 3))))
                offsets = hand.pad_offsets() if pose == 'pair' else [np.zeros(2)]
                pressure = .65 + .35 * hand.press
                for k in range(1, steps + 1):
                    for offset in offsets:
                        q = last + seg * (k / steps) + offset
                        moved += brush(D, prm['tgt'], q[0], q[1], prm['r'], prm['s'] * pressure, prm.get('dep', 0),
                                       prm.get('mode', 'both'), prm.get('flat', False), prm.get('speck', 0))
                if 'halo' in prm:   # the hand also tidies the sand right around where it works
                    hr, hs, ht = prm['halo']
                    brush(D, ht, nxy[0], nxy[1], prm['r'] * hr, hs, 0.0, 'both')
            if 'settle' in prm:
                D += (T - D) * prm['settle']
            spd = float(np.linalg.norm(nxy - hxy)); hxy = nxy
            log.append(dict(f=f, phase=name, tool=TOOL[name], contact=c, speed=spd, x=float(x), y=float(y)))
            cb(f, D, hxy, h, pose, prev, mix, name)
            f += 1
    return log

# ---------------- renderer (sand look of the first film + articulated hand shadow) ----------------
import shadowhand

class Renderer:
    def __init__(self):
        r = np.random.default_rng(9)
        g = cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.65); self.G = g / g.std()
        g2 = cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.2); self.G2 = g2 / g2.std()
        dots = (r.uniform(0, 1, (H, W)) < 0.025).astype(np.float32) * r.uniform(0.3, 1.0, (H, W)).astype(np.float32)
        self.DOT = cv2.GaussianBlur(dots, (0, 0), 0.6) * 2.0
        glint = (r.uniform(0, 1, (H, W)) < 0.0012).astype(np.float32)
        self.GL = cv2.GaussianBlur(glint, (0, 0), 0.55) * 3
        self.GLph = r.uniform(0, 2 * np.pi, (H, W)).astype(np.float32)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.yy, self.xx = yy, xx
        rc = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
        self.Lbase = (1.0 - 0.22 * rc ** 2).astype(np.float32)
        self.vign = (1.0 - 0.28 * np.clip(rc - 0.35, 0, 1) ** 1.5).astype(np.float32)
        self.light = np.array([196, 232, 255], np.float32)
        self.absorb = np.array([2.9, 2.05, 1.45], np.float32) * 1.32
        self.sandc = np.array([48, 78, 118], np.float32)
        self.hand = shadowhand.ShadowHand(W, H, SHOULDER)

    def frame(self, f, D, xy, h, pose, prev, mix, phase):
        t = f / FPS
        Dn = np.maximum(D, 0)
        thin = np.clip(Dn * 6, 0, 1)
        Deff = Dn * (1 + 0.245 * self.G + 0.10 * self.G2) + 0.22 * self.DOT * thin * np.clip(1 - Dn * 2, 0, 1)
        np.maximum(Deff, 0, out=Deff)
        trans = np.exp(-Deff[..., None] * self.absorb[None, None, :])
        hx = W * (0.55 + 0.18 * math.sin(t * 0.21)); hy = H * (0.45 + 0.12 * math.cos(t * 0.17))
        hot = np.exp(-(((self.xx - hx) / 700) ** 2 + ((self.yy - hy) / 520) ** 2))
        Lm = self.Lbase * (0.93 + 0.10 * hot) * (1 + 0.015 * math.sin(t * 1.3))
        img = trans * (self.light[None, None, :] * Lm[..., None])
        # ridges and furrows of the sand catching a little room light
        Dh = cv2.resize(Dn, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        Db = cv2.GaussianBlur(Dh, (0, 0), 1.2)
        gx = cv2.Sobel(Db, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(Db, cv2.CV_32F, 0, 1, ksize=3) / 8
        rel = cv2.resize(0.6 * gx + 0.8 * gy, (W, H), interpolation=cv2.INTER_LINEAR) * 9.0
        opac = 1 - np.exp(-1.6 * Dn)
        refl = (0.55 + np.clip(rel, -0.5, 1.6)) * opac * (1 + 0.22 * self.G)
        img += refl[..., None] * self.sandc[None, None, :]
        hm_ = self.hand.render()
        a = None
        if hm_ is not None:
            a, c = hm_
            img = img * (1 - a[..., None]) + c * a[..., None]
        small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        br = cv2.GaussianBlur(np.clip(small - 190, 0, None), (0, 0), 9)
        img += 0.45 * cv2.resize(br, (W, H), interpolation=cv2.INTER_LINEAR)
        tw = np.clip(np.sin(self.GLph + t * 3.0), 0, 1) ** 8
        gl = self.GL * tw * opac * 110
        if a is not None: gl *= (1 - a)
        img += gl[..., None] * np.array([0.75, 0.9, 1.0], np.float32)
        img *= self.vign[..., None]
        if phase in ('finish', 'hold'):
            u = min(1.0, max(0.0, (t - T_FIN) / 5.5)); u = u * u * (3 - 2 * u); s = 1 + 0.035 * u
            Mz = np.float32([[s, 0, (1 - s) * W * 0.55], [0, s, (1 - s) * H * 0.42]])
            img = cv2.warpAffine(img, Mz, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return np.clip(img, 0, 255).astype(np.uint8)

if __name__ == '__main__':
    R = Renderer()
    if sys.argv[1] == 'preview':
        want = set(int(a) for a in sys.argv[3:])
        def cb(f, D, xy, h, pose, prev, mix, phase):
            if f in want: cv2.imwrite(os.path.join(WORK, f'prev_{f:04d}.png'), R.frame(f, D, xy, h, pose, prev, mix, phase))
        simulate(cb, R.hand)
    else:
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS),
                              '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', sys.argv[3]], stdin=subprocess.PIPE)
        def cb(f, D, xy, h, pose, prev, mix, phase):
            p.stdin.write(R.frame(f, D, xy, h, pose, prev, mix, phase).tobytes())
        log = simulate(cb, R.hand); p.stdin.close()
        if p.wait():
            raise subprocess.CalledProcessError(p.returncode, p.args)
        json.dump(log, open(os.path.join(WORK, 'log.json'), 'w'))
