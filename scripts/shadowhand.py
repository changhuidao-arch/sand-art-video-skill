"""Articulated back-lit hand shadow for the light-table demo.
The hand is a skeleton (same slender female anatomy as handmesh.py) whose joint angles are animated every frame:
poses blend smoothly (fingers visibly curl / extend), fingers breathe, the index finger flexes as it presses,
the thumb rubs grains out of the fist while pouring, and the wrist trails the motion.
It is drawn as a silhouette with height-dependent softness (parts higher above the glass are blurrier),
a warm translucent rim where skin is thin, and motion blur."""
import math
import cv2, numpy as np
import handmesh as hm

FINGERS = ['index', 'middle', 'ring', 'pinky']
POSES = {
    'point': (np.array([(-9, 16, 12, 2, -1), (1, 21, 86, 47, 0), (3, 29, 89, 51, 0), (7, 37, 88, 50, 0)], float),
              np.array([(-53, -24, 9), (6, 10, 18)], float)),
    'pair': (np.array([(-1, 16, 12, 1, 0), (-1, 16, 20, 5, 0), (5, 12, 78, 45, 1), (11, 22, 80, 46, 1)], float),
             np.array([(-49, -20, 12), (4, 11, 19)], float)),
    'flat': (np.array([(-5, 9, 6, 1, -1), (0, 7, 8, 2, 0), (4, 8, 8, 2, 0.5), (11, 10, 9, 3, 1)], float),
             np.array([(-48, -25, -4), (5, 6, 6)], float)),
    'pinch': (np.array([(-16, 32, 58, 45, 0), (1, 39, 85, 55, 0), (3, 46, 90, 55, 0), (8, 53, 92, 50, 0)], float),
              np.array([(-39, -9, 20), (6, 15, 24)], float)),
    'fist': (np.array([(-3, 62, 88, 45, 0), (0, 66, 96, 50, 0), (4, 68, 98, 50, 0), (9, 70, 98, 50, 0)], float),
             np.array([(-30, 8, 38), (10, 14, 10)], float)),
}
PPC = 29.0          # screen px per cm at full res (hand ~ 17 cm long -> ~490 px)
ARM_SHOW = 5.5      # cm of forearm past the wrist that stays fully dark
ARM_FADE = 10.5     # raised forearm dissolves into the light
HS = 0.5            # hand is rasterised at half res (it is soft anyway)
SHIFT = 4           # sub-pixel bits for cv2 drawing
ZL = np.array([0.0, 1.2, 3.0, 6.0])          # height above glass (cm)
SL = np.array([0.6, 1.5, 3.0, 5.5])          # blur sigma at half res for those heights


def joints(Fa, Th):
    J = {}
    for i, n in enumerate(FINGERS):
        yaw, f1, f2, f3, dr = Fa[i]
        J[n] = [np.asarray(p, float) for p in hm.finger(hm.MCP[n], yaw, (f1, f2, f3), hm.LEN[n], dr)]
    J['thumb'] = [np.asarray(p, float) for p in hm.chain((6.8, -1.6, 1.7), Th[0], Th[1], (4.1, 2.95, 2.35))]
    return J


def anchors(J):
    return {'point': J['index'][3],
            'pair': (J['index'][3] + J['middle'][3]) * 0.5,
            'flat': J['middle'][2],
            'pinch': (J['thumb'][3] + J['index'][1]) * 0.5,
            'fist': J['index'][1] + np.array([-0.7, -0.4, 0.0])}


class ShadowHand:
    def __init__(self, W, H, shoulder):
        self.W, self.H = W, H
        self.w, self.h = int(W * HS), int(H * HS)
        self.SH = np.array(shoulder, float)
        self.wt = {k: float(k == 'fist') for k in POSES}
        self.relax = np.ones(4)
        self.roll = 0.0
        self.xy = None; self.vel = np.zeros(2); self.bend = 0.0; self.press = 0.0; self.lift = 1.0; self.t = 0.0
        self.pose = 'fist'
        self.change_time = -1.0
        self.initial_weights = self.wt.copy()

    # ---------- per-frame dynamics (call every frame, even when not rendering) ----------
    def update(self, xy, h, pose, t):
        xy = np.asarray(xy, float)
        if pose != self.pose:
            self.initial_weights = self.wt.copy()
            self.change_time = t
        u = min(1, (t - self.change_time) / 0.27)
        u = u*u*(3-2*u)
        for k in self.wt:
            self.wt[k] = self.initial_weights[k] * (1 - u) + float(k == pose) * u
        if self.xy is not None:
            self.vel += ((xy - self.xy) - self.vel) * 0.45
        self.xy = xy; self.lift = h; self.t = t; self.pose = pose
        # 指尖先着地、掌根跟进。无名指和小指比食指稍迟收拢。
        speed = min(1.0, np.linalg.norm(self.vel) / 44)
        self.press += ((1 - h)**2 * (1 - 0.32 * speed) - self.press) * 0.44
        self.relax += (h - self.relax) * np.array([0.65, 0.45, 0.33, 0.26])
        arm = self.SH - xy; arm /= np.linalg.norm(arm) + 1e-9
        perp = self.vel[0] * (-arm[1]) + self.vel[1] * arm[0]      # sideways speed
        tgt = -13 * math.tanh(perp / 28)
        self.bend += (tgt - self.bend) * 0.21
        roll = 8 * self.wt['point'] + 6 * self.wt['pair'] + 10 * self.wt['pinch']
        self.roll += (roll + 0.43 * self.bend + 5 * h - self.roll) * 0.25

    # ---------- current skeleton ----------
    def params(self):
        t, w, pr, lf = self.t, self.wt, self.press, self.lift
        Fa = sum(w[k] * POSES[k][0] for k in w); Th = sum(w[k] * POSES[k][1] for k in w)
        for i, relax in enumerate(self.relax):
            pad = w['flat'] + (i < 2) * w['pair'] + (i == 0) * w['point']
            curled = (i > 0) * w['point'] + (i > 1) * w['pair']
            Fa[i, 0] += (i - 1.35) * (2.4 * pr - 2 * relax) * w['flat'] - self.bend * .15
            Fa[i, 1] += 1.5 * math.sin(2.1 * t + i) + (3 * pr - 5 * relax) * pad
            Fa[i, 2] += 11 * relax * pad - (17 * relax + self.bend * .35) * curled
            Fa[i, 3] += (9 * relax - 12 * pr) * pad - 8 * relax * curled
        Th[0, 0] += (9 * lf - 4 * pr + self.bend * .3) * (1 - w['fist'])
        Th[0, 2] += (1 - w['fist']) * (6 * lf - self.bend * .55)
        # 拇指搓沙与食指错相，移笔时合拢虎口。
        flow = (w['fist'] + w['pinch']) * pr
        phase = 13 * t + 0.75 * math.sin(4.2 * t)
        Th[0, 2] += flow * (12 * math.sin(phase) - 8)
        Th[1, 1] += flow * 6 * math.sin(phase + 0.8)
        Fa[0, 1] += flow * 5 * math.sin(phase + 1.6)
        J = joints(Fa, Th)
        # Roll the hand around its long axis before locking the working pad to the stroke.
        cr, sr = math.cos(math.radians(self.roll)), math.sin(math.radians(self.roll))
        for pts in J.values():
            for p in pts:
                y, z = p[1], p[2] - 2.35
                p[1], p[2] = cr * y - sr * z, 2.35 + sr * y + cr * z
        A = anchors(J)
        anc = sum(w[k] * A[k] for k in w)
        return J, anc

    def angle(self):
        dx, dy = self.SH - self.xy
        return (math.atan2(dy, dx) + math.radians(self.bend)
                + 0.03 * math.sin(self.t * 1.4) + 0.015 * math.sin(self.t * 3.3))

    def pad_offsets(self):
        """双指擦沙时，让两道沙痕分别跟住两根手指。"""
        J, anc = self.params()
        ang = self.angle()
        ca, sa = math.cos(ang), math.sin(ang)
        project = PPC * (1 + 0.035 * self.lift) * np.array([[ca, sa], [sa, -ca]])
        return [project @ (J[n][3] - anc)[:2] for n in ('index', 'middle')]

    # ---------- raster ----------
    def render(self):
        W, H, w, h = self.W, self.H, self.w, self.h
        xy = self.xy
        if xy is None or xy[0] > W + 220 or xy[1] > H + 220:
            return None
        J, anc = self.params()
        lf = self.lift
        s = PPC * HS * (1.0 + 0.035 * lf)
        ang = self.angle()
        ca, sa = math.cos(ang), math.sin(ang)
        o = xy * HS

        def P(p):  # hand-local (x toward the arm, y toward the pinky side) -> half-res screen
            qx, qy = p[0] - anc[0], -(p[1] - anc[1])
            return np.array([o[0] + s * (ca * qx - sa * qy), o[1] + s * (sa * qx + ca * qy)])

        prims = []   # (kind, geom, z_bottom, skin)
        palm_z = max(0.5, 1.65 - anc[2])
        prims.append(('cap', (P((1.95, -0.1)), P((5.5, 0.05)), 3.45*s, 3.28*s), palm_z, 1))
        prims.append(('cap', (P((6.1, -1.7)), P(J['thumb'][1]), 1.89*s, 1.02*s), palm_z, 1))
        prims.append(('cap', (P((5.4, 0.05)), P((10.4, 0.05)), 3.31*s, 2.18*s), palm_z + .5, 1))
        for n in FINGERS:
            m = J[n][0]
            prims.append(('cap', (P((4.6, 0.85 * m[1])), P(m), 1.3 * s, .91 * s), palm_z, 1))
        for n, pts in J.items():
            R = [r * scale for r, scale in zip(hm.RAD[n], (1.14, 1.09, 1.05, 1.09))]
            for i in range(3):
                a, b = pts[i], pts[i + 1]
                z = min(a[2], b[2]) - anc[2] + 0.65 - R[i + 1]
                z += 1.1 * (self.wt['pinch'] + self.wt['fist'])
                prims.append(('cap', (P(a), P(b), R[i] * s, R[i + 1] * s), max(z, 0.0), 1))
        # forearm + sleeve run from the wrist toward the (off-screen) shoulder
        wr = P((10.6, 0.05))
        u = self.SH * HS - wr; dist = np.linalg.norm(u); u /= dist
        cuff = wr + u * 2.1 * s
        prims.append(('cap', (wr, cuff, 2.16 * s, 2.25 * s), palm_z + .55, 1))
        L = (ARM_SHOW + ARM_FADE + 6.0) * s       # no need to draw the arm further: it is faded out
        nseg = 14
        for k in range(nseg):
            d0, d1 = L * k / nseg, L * (k + 1) / nseg
            cm0, cm1 = d0 / s, d1 / s
            r0 = min(3.5, 2.25 + 0.105 * cm0)
            r1 = min(3.5, 2.25 + 0.105 * cm1)
            prims.append(('cap', (cuff + u * d0, cuff + u * d1, r0 * s, r1 * s), palm_z + .7 + .23 * cm0, 0))

        # Only blur the visible shadow, with space for the soft penumbra and motion.
        tips = [p for pr in prims for p in pr[1][:2]]
        margin = int(3.6 * s + 44)
        x0, y0 = np.maximum(0, np.floor(np.min(tips, axis=0)).astype(int) - margin)
        x1, y1 = np.minimum([w, h], np.ceil(np.max(tips, axis=0)).astype(int) + margin)
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            return None
        offset = np.array([x0, y0])
        U = np.zeros((h, w), np.uint8); S = np.zeros((h, w), np.uint8); Z = np.zeros((h, w), np.float32)
        f = 1 << SHIFT

        def draw(img, pr, val, aa=True):
            kind, g = pr[0], pr[1]
            lt = cv2.LINE_AA if aa else cv2.LINE_8
            if kind == 'ell':
                c, ax = g
                cv2.ellipse(img, (int(c[0] * f), int(c[1] * f)), (int(ax[0] * f), int(ax[1] * f)),
                            math.degrees(ang), 0, 360, val, -1, lt, SHIFT)
            else:
                p0, p1, r0, r1 = g
                p0, p1 = p0 - offset, p1 - offset
                for p, r in ((p0, r0), (p1, r1)):
                    cv2.circle(img, (int(p[0] * f), int(p[1] * f)), int(r * f), val, -1, lt, SHIFT)
                d = p1 - p0; Ld = np.linalg.norm(d)
                if Ld > 1e-3:
                    nrm = np.array([-d[1], d[0]]) / Ld
                    q = np.array([p0 + nrm * r0, p1 + nrm * r1, p1 - nrm * r1, p0 - nrm * r0])
                    cv2.fillConvexPoly(img, (q * f).astype(np.int32), val, lt, SHIFT)

        for pr in sorted(prims, key=lambda p: -p[2]):        # lowest part wins the height map
            draw(U, pr, 255)
            draw(Z, pr, float(pr[2]), aa=False)
            if pr[3]: draw(S, pr, 255)
            else: draw(S, pr, 0)
        Uf = U.astype(np.float32) / 255
        # smooth union -> soft fillets between fingers and palm
        Ub = cv2.GaussianBlur(Uf, (0, 0), 2.2)
        Uf = np.clip((Ub - 0.32) / 0.36, 0, 1); Uf = Uf * Uf * (3 - 2 * Uf)
        Um = (Uf > 0.5).astype(np.float32)
        Zs = cv2.GaussianBlur(Z * Um, (0, 0), 10) / (cv2.GaussianBlur(Um, (0, 0), 10) + 1e-4)
        Zs = np.where(Um > 0, Z, Zs) + 3.0 * lf
        Zs = cv2.GaussianBlur(Zs, (0, 0), 3)
        # height-dependent defocus
        alpha = np.zeros_like(Uf); wsum = np.zeros_like(Uf)
        for k in range(len(ZL)):
            if k == 0: wk = np.clip(1 - (Zs - ZL[0]) / (ZL[1] - ZL[0]), 0, 1)
            elif k == len(ZL) - 1: wk = np.clip((Zs - ZL[k - 1]) / (ZL[k] - ZL[k - 1]), 0, 1)
            else:
                wk = np.clip(np.minimum((Zs - ZL[k - 1]) / (ZL[k] - ZL[k - 1]), (ZL[k + 1] - Zs) / (ZL[k + 1] - ZL[k])), 0, 1)
            alpha += wk * cv2.GaussianBlur(Uf, (0, 0), SL[k]); wsum += wk
        alpha /= wsum + 1e-6
        # warm light leaking through thin skin at the edges (fingers glow, the sleeve does not)
        skin = cv2.GaussianBlur(S.astype(np.float32) / 255, (0, 0), 1.5)
        dist_in = cv2.distanceTransform(Um.astype(np.uint8), cv2.DIST_L2, 5)
        rim = (np.exp(-dist_in / 2.0) * 0.8 + np.exp(-dist_in / 6.5) * 0.32) * skin
        col = np.zeros((h, w, 3), np.float32) + np.array([5, 8, 14], np.float32)
        col += rim[..., None] * np.array([28, 92, 212], np.float32)
        col = cv2.GaussianBlur(col, (0, 0), 1.2)
        alpha = alpha * (0.985 - 0.03 * (1 - skin) - 0.13 * lf)
        # forearm: fully dark just past the wrist, then lifts away from the glass -> fades and softens to nothing
        gx = np.arange(x0, x1, dtype=np.float32)
        gy = np.arange(y0, y1, dtype=np.float32)[:, None]
        tcm = ((gx - wr[0]) * u[0] + (gy - wr[1]) * u[1]) / s
        fade = np.clip(1 - (tcm - ARM_SHOW) / ARM_FADE, 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        soft = cv2.GaussianBlur(alpha, (0, 0), 9.0)
        mixw = np.clip((tcm - 2.0) / ARM_SHOW, 0, 1)
        alpha = (alpha * (1 - mixw) + soft * mixw) * fade
        # motion blur along the hand's velocity
        v = self.vel * HS * 0.35
        n = float(np.linalg.norm(v))
        if n > 1.2:
            k = int(min(25, math.ceil(n))) | 1
            ker = np.zeros((k, k), np.float32)
            c = k // 2; d = v / n
            cv2.line(ker, (int(round(c - d[0] * c)), int(round(c - d[1] * c))), (int(round(c + d[0] * c)), int(round(c + d[1] * c))), 1.0, 1, cv2.LINE_AA)
            ker /= ker.sum()
            alpha = cv2.filter2D(alpha, -1, ker); col = cv2.filter2D(col, -1, ker)
        A = np.zeros((H, W), np.float32)
        C = np.zeros((H, W, 3), np.float32)
        A[2*y0:2*y1, 2*x0:2*x1] = cv2.resize(alpha, (2*w, 2*h))
        C[2*y0:2*y1, 2*x0:2*x1] = cv2.resize(col, (2*w, 2*h))
        return A, C
