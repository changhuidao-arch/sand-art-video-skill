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
    'point': (np.array([(0, 10, 6, 4, 0), (1, 32, 88, 55, 0), (5, 36, 88, 55, 0), (10, 40, 86, 50, 0)], float),
              np.array([(-34, 6, 38), (8, 16, 22)], float)),
    'flat': (np.array([(-2.5, 8, 10, 6, -0.5), (0, 8, 10, 6, 0), (2.5, 8, 10, 6, 0.5), (6, 9, 10, 6, 1)], float),
             np.array([(-46, -30, -20), (6, 8, 8)], float)),
    'fist': (np.array([(-3, 62, 88, 45, 0), (0, 66, 96, 50, 0), (4, 68, 98, 50, 0), (9, 70, 98, 50, 0)], float),
             np.array([(-30, 8, 38), (10, 14, 10)], float)),
}
PPC = 29.0          # screen px per cm at full res (hand ~ 17 cm long -> ~490 px)
ARM_SHOW = 7.0      # cm of forearm past the wrist that stays fully dark
ARM_FADE = 9.0      # cm over which the rest of the forearm dissolves into the light (raised arm = faint, soft)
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
    return {'point': J['index'][3][:2] + np.array([-0.15, 0.0]),
            'flat': J['middle'][2][:2] + np.array([-0.3, 0.2]),
            'fist': J['index'][1][:2] + np.array([-0.9, -0.4])}


class ShadowHand:
    def __init__(self, W, H, shoulder):
        self.W, self.H = W, H
        self.w, self.h = int(W * HS), int(H * HS)
        self.SH = np.array(shoulder, float)
        self.wt = {'point': 0.0, 'flat': 0.0, 'fist': 1.0}
        self.xy = None; self.vel = np.zeros(2); self.bend = 0.0; self.press = 0.0; self.lift = 1.0; self.t = 0.0
        self.pose = 'fist'

    # ---------- per-frame dynamics (call every frame, even when not rendering) ----------
    def update(self, xy, h, pose, t):
        xy = np.asarray(xy, float)
        for k in self.wt:
            self.wt[k] += ((1.0 if k == pose else 0.0) - self.wt[k]) * 0.14
        s = sum(self.wt.values()); self.wt = {k: v / s for k, v in self.wt.items()}
        if self.xy is not None:
            self.vel += ((xy - self.xy) - self.vel) * 0.45
        self.xy = xy; self.lift = h; self.t = t; self.pose = pose
        self.press += ((1.0 if h < 0.5 else 0.0) - self.press) * 0.2
        arm = self.SH - xy; arm /= np.linalg.norm(arm) + 1e-9
        perp = self.vel[0] * (-arm[1]) + self.vel[1] * arm[0]      # sideways speed
        tgt = float(np.clip(-perp * 0.35, -16, 16))                # the hand trails its motion
        self.bend += (tgt - self.bend) * 0.12

    # ---------- current skeleton ----------
    def params(self):
        t, w, pr, lf = self.t, self.wt, self.press, self.lift
        Fa = sum(w[k] * POSES[k][0] for k in w); Th = sum(w[k] * POSES[k][1] for k in w)
        Fa = Fa.copy(); Th = Th.copy()
        for i in range(4):          # breathing: fingers never hold perfectly still
            Fa[i, 1] += 4.0 * math.sin(0.9 * t + i * 1.7)
            Fa[i, 2] += 3.0 * math.sin(1.3 * t + i * 1.1)
            Fa[i, 0] += 1.2 * math.sin(0.7 * t + i * 2.3)
        wp = w['point']             # pointing: fingertip presses (DIP bends back), relaxes when lifted
        Fa[0, 1] += wp * (4 * pr - 4 * (1 - pr))
        Fa[0, 2] += wp * (6 * (1 - pr))
        Fa[0, 3] += wp * (-12 * pr + 8 * (1 - pr))
        for i in (1, 2, 3):
            Fa[i, 2] -= wp * 14 * lf
        wf = w['flat']              # flat: fingers fan a little, soften when lifted
        spread = 0.6 + 1.0 * math.sin(0.7 * t) + 2.0 * (1 - pr)
        for i in range(4):
            Fa[i, 0] += wf * (i - 1.5) * spread
            Fa[i, 1:4] += wf * 9 * (1 - pr) * np.array([1.0, 1.2, 0.8])
        wq = w['fist']              # pouring: thumb rubs grains out, index ticks along with it
        rub = math.sin(2 * math.pi * 2.3 * t)
        Th[0, 2] += wq * 11 * rub * pr
        Th[1, 1] += wq * 5 * math.sin(2 * math.pi * 2.3 * t + 0.8) * pr
        Fa[0, 1] += wq * 5 * math.sin(2 * math.pi * 2.3 * t + 1.6) * pr
        J = joints(Fa, Th)
        A = anchors(J)
        anc = sum(w[k] * A[k] for k in w)
        return J, anc

    # ---------- raster ----------
    def render(self):
        W, H, w, h = self.W, self.H, self.w, self.h
        xy = self.xy
        if xy is None or xy[0] > W + 220 or xy[1] > H + 220:
            return None
        J, anc = self.params()
        lf = self.lift
        s = PPC * HS * (1.0 + 0.07 * lf)
        ang = math.atan2(self.SH[1] - xy[1], self.SH[0] - xy[0]) + math.radians(self.bend) \
            + 0.03 * math.sin(self.t * 1.4) + 0.015 * math.sin(self.t * 3.3)
        ca, sa = math.cos(ang), math.sin(ang)
        o = xy * HS

        def P(p):  # hand-local (x toward the arm, y toward the pinky side) -> half-res screen
            qx, qy = p[0] - anc[0], -(p[1] - anc[1])
            return np.array([o[0] + s * (ca * qx - sa * qy), o[1] + s * (sa * qx + ca * qy)])

        prims = []   # (kind, geom, z_bottom, skin)
        prims.append(('ell', (P((4.6, -0.1)), (4.9 * s, 3.7 * s)), 1.3, 1))
        prims.append(('ell', (P((10.1, 0.05)), (2.4 * s, 2.3 * s)), 1.1, 1))
        for n in FINGERS:
            m = hm.MCP[n]
            prims.append(('cap', (P((8.2, 0.5 * m[1])), P(m), 0.5 * s, 0.62 * s), 1.6, 1))
        for n, pts in J.items():
            R = [r * (1.25 if n != 'thumb' else 1.1) for r in hm.RAD[n]]
            for i in range(3):
                a, b = pts[i], pts[i + 1]
                z = 0.5 * (a[2] + b[2]) - 0.5 * (R[i] + R[i + 1])
                prims.append(('cap', (P(a), P(b), R[i] * s, R[i + 1] * s), max(z, 0.0), 1))
        # forearm + sleeve run from the wrist toward the (off-screen) shoulder
        wr = P((10.6, 0.05))
        u = self.SH * HS - wr; dist = np.linalg.norm(u); u /= dist
        cuff = wr + u * 1.8 * s
        prims.append(('cap', (wr, cuff, 1.65 * s, 1.8 * s), 1.2, 1))
        L = (ARM_SHOW + ARM_FADE + 6.0) * s       # no need to draw the arm further: it is faded out
        nseg = 14
        for k in range(nseg):
            d0, d1 = L * k / nseg, L * (k + 1) / nseg
            cm0, cm1 = d0 / s, d1 / s
            r0 = min(3.6, 2.75 + 0.035 * cm0) * (1 + 0.05 * math.sin(cm0 * 1.3 + 0.4 * self.t))
            r1 = min(3.6, 2.75 + 0.035 * cm1) * (1 + 0.05 * math.sin(cm1 * 1.3 + 0.4 * self.t))
            prims.append(('cap', (cuff + u * d0, cuff + u * d1, r0 * s, r1 * s), 1.2 + 0.25 * cm0, 0))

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
        alpha = alpha * (0.985 - 0.03 * (1 - skin))
        # forearm: fully dark just past the wrist, then lifts away from the glass -> fades and softens to nothing
        if not hasattr(self, '_gx'):
            self._gy, self._gx = np.mgrid[0:h, 0:w].astype(np.float32)
        tcm = ((self._gx - wr[0]) * u[0] + (self._gy - wr[1]) * u[1]) / s
        fade = np.clip(1 - (tcm - ARM_SHOW) / ARM_FADE, 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        soft = cv2.GaussianBlur(alpha, (0, 0), 9.0)
        mixw = np.clip((tcm - 2.0) / ARM_SHOW, 0, 1)
        alpha = (alpha * (1 - mixw) + soft * mixw) * fade
        # motion blur along the hand's velocity
        v = self.vel * HS * 0.55
        n = float(np.linalg.norm(v))
        if n > 1.2:
            k = int(min(25, math.ceil(n))) | 1
            ker = np.zeros((k, k), np.float32)
            c = k // 2; d = v / n
            cv2.line(ker, (int(round(c - d[0] * c)), int(round(c - d[1] * c))), (int(round(c + d[0] * c)), int(round(c + d[1] * c))), 1.0, 1, cv2.LINE_AA)
            ker /= ker.sum()
            alpha = cv2.filter2D(alpha, -1, ker); col = cv2.filter2D(col, -1, ker)
        A = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_LINEAR)
        C = cv2.resize(col, (W, H), interpolation=cv2.INTER_LINEAR)
        return A, C
