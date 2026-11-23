"""Slender female right hand (palm down, fingers toward -X, thumb toward -Y), built as a smooth-union SDF
and polygonised with marching cubes. Writes hand_<pose>.ply (vertex colours: rgb = skin albedo,
alpha = glossiness / nail mask) and hand_anchors.json.   Units: cm."""
import json, struct, math, sys
import numpy as np
from skimage.measure import marching_cubes

OUT = '/Users/zhangfan/sandart/'
VOX = 0.045
X0, X1, Y0, Y1, Z0, Z1 = -11.5, 17.0, -6.2, 5.2, -0.4, 4.0
xs = np.arange(X0, X1, VOX, dtype=np.float32)
ys = np.arange(Y0, Y1, VOX, dtype=np.float32)
zs = np.arange(Z0, Z1, VOX, dtype=np.float32)
NX, NY, NZ = len(xs), len(ys), len(zs)

def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)

def box_idx(lo, hi):
    i0 = max(0, int((lo[0] - X0) / VOX)); i1 = min(NX, int((hi[0] - X0) / VOX) + 2)
    j0 = max(0, int((lo[1] - Y0) / VOX)); j1 = min(NY, int((hi[1] - Y0) / VOX) + 2)
    k0 = max(0, int((lo[2] - Z0) / VOX)); k1 = min(NZ, int((hi[2] - Z0) / VOX) + 2)
    return slice(i0, i1), slice(j0, j1), slice(k0, k1)

def coords(sl):
    return (xs[sl[0]][:, None, None], ys[sl[1]][None, :, None], zs[sl[2]][None, None, :])

def add_seg(F, a, b, ra, rb, k):
    a = np.array(a, np.float32); b = np.array(b, np.float32)
    m = max(ra, rb) + k + 0.1
    sl = box_idx(np.minimum(a, b) - m, np.maximum(a, b) + m)
    X, Y, Z = coords(sl)
    ba = b - a; bb = float(ba @ ba) + 1e-9
    px, py, pz = X - a[0], Y - a[1], Z - a[2]
    h = np.clip((px * ba[0] + py * ba[1] + pz * ba[2]) / bb, 0, 1)
    d = np.sqrt((px - ba[0] * h) ** 2 + (py - ba[1] * h) ** 2 + (pz - ba[2] * h) ** 2) - (ra + (rb - ra) * h)
    F[sl] = smin(F[sl], d, k)

def add_ell(F, c, r, k):
    c = np.array(c, np.float32); r = np.array(r, np.float32)
    m = r + k + 0.1
    sl = box_idx(c - m, c + m)
    X, Y, Z = coords(sl)
    qx, qy, qz = (X - c[0]) / r[0], (Y - c[1]) / r[1], (Z - c[2]) / r[2]
    k0 = np.sqrt(qx ** 2 + qy ** 2 + qz ** 2)
    k1 = np.sqrt((qx / r[0]) ** 2 + (qy / r[1]) ** 2 + (qz / r[2]) ** 2) + 1e-6
    d = k0 * (k0 - 1) / k1
    F[sl] = smin(F[sl], d, k)

def chain(base, yaws, pitches, lengths):
    """absolute yaw/pitch per segment (deg). yaw 0 = -X, +yaw toward +Y. pitch + = downward."""
    pts = [np.array(base, float)]
    for yw, pt, L in zip(yaws, pitches, lengths):
        yw, pt = math.radians(yw), math.radians(pt)
        d = np.array([-math.cos(yw) * math.cos(pt), math.sin(yw) * math.cos(pt), -math.sin(pt)])
        pts.append(pts[-1] + d * L)
    return pts

def finger(mcp, yaw, flex, lengths, yaw_drift=0.0):
    p = np.cumsum(flex)
    return chain(mcp, [yaw, yaw + yaw_drift, yaw + 2 * yaw_drift], p, lengths)

# ---- anatomy (slender female) ----
MCP = dict(index=(0.0, -2.15, 2.35), middle=(-0.25, -0.48, 2.45), ring=(0.15, 1.12, 2.35), pinky=(0.95, 2.58, 2.15))
LEN = dict(index=(4.0, 2.35, 1.95), middle=(4.45, 2.8, 2.05), ring=(4.15, 2.6, 1.95), pinky=(3.3, 1.95, 1.75))
RAD = dict(index=(0.80, 0.72, 0.63, 0.55), middle=(0.82, 0.74, 0.64, 0.56), ring=(0.76, 0.69, 0.61, 0.53),
           pinky=(0.67, 0.60, 0.53, 0.47), thumb=(1.12, 0.92, 0.82, 0.66))

def pose_def(pose):
    F = {}
    if pose == 'point':
        F['index'] = finger(MCP['index'], 0, (10, 6, 4), LEN['index'])
        F['middle'] = finger(MCP['middle'], 1, (32, 88, 55), LEN['middle'])
        F['ring'] = finger(MCP['ring'], 5, (36, 88, 55), LEN['ring'])
        F['pinky'] = finger(MCP['pinky'], 10, (40, 86, 50), LEN['pinky'])
        F['thumb'] = chain((6.8, -1.5, 1.7), (-34, 6, 38), (8, 16, 22), (4.0, 2.9, 2.3))
        tip = F['index'][-1]; anchor = (tip[0] - 0.15, tip[1])
    elif pose == 'flat':
        F['index'] = finger(MCP['index'], -4, (8, 10, 6), LEN['index'], -1)
        F['middle'] = finger(MCP['middle'], 0, (8, 10, 6), LEN['middle'])
        F['ring'] = finger(MCP['ring'], 3.5, (8, 10, 6), LEN['ring'], 1)
        F['pinky'] = finger(MCP['pinky'], 8, (9, 10, 6), LEN['pinky'], 1.5)
        F['thumb'] = chain((6.8, -1.7, 1.7), (-24, -8, 2), (6, 8, 8), (4.2, 3.0, 2.4))
        mid = F['middle']; anchor = (float(mid[2][0]) - 0.3, float(mid[2][1]) + 0.2)
    else:  # pour: loose fist, sand trickles out between thumb and curled index
        F['index'] = finger(MCP['index'], -3, (62, 88, 45), LEN['index'])
        F['middle'] = finger(MCP['middle'], 0, (66, 96, 50), LEN['middle'])
        F['ring'] = finger(MCP['ring'], 4, (68, 98, 50), LEN['ring'])
        F['pinky'] = finger(MCP['pinky'], 9, (70, 98, 50), LEN['pinky'])
        F['thumb'] = chain((6.6, -1.7, 1.7), (-30, 8, 38), (10, 14, 10), (4.2, 3.0, 2.3))
        p = F['index'][1]; anchor = (float(p[0]) - 0.9, float(p[1]) - 0.4)
    return F, anchor

def build(pose):
    F, anchor = pose_def(pose)
    D = np.full((NX, NY, NZ), 10.0, np.float32)
    # back of hand / palm mass
    add_ell(D, (4.6, -0.1, 1.82), (4.9, 3.7, 1.05), 0)
    add_ell(D, (4.9, 0.0, 1.35), (4.6, 3.5, 1.1), 0.6)
    for n in ['index', 'middle', 'ring', 'pinky']:
        m = MCP[n]
        add_seg(D, (8.2, 0.5 * m[1], 1.95), m, 0.45, 0.6, 0.9)   # metacarpal / extensor tendon ridges
    # wrist + forearm
    add_ell(D, (10.1, 0.05, 1.72), (2.4, 2.4, 1.42), 1.5)
    add_seg(D, (11.0, 0.1, 1.55), (17.5, 0.25, 1.6), 1.6, 1.75, 1.6)
    add_ell(D, (14.0, 0.15, 1.75), (4.0, 2.5, 1.55), 1.6)
    # fingers
    for n, pts in F.items():
        G = np.full((NX, NY, NZ), 10.0, np.float32)
        R = RAD[n]
        for i in range(3):
            add_seg(G, pts[i], pts[i + 1], R[i], R[i + 1], 0.12)
        for i in (1, 2):  # slight joint bulges
            add_seg(G, pts[i], pts[i], R[i] * 1.02, R[i] * 1.02, 0.2)
        # fingertip pad: slightly flattened, longer tip
        d3 = pts[3] - pts[2]; d3 = d3 / np.linalg.norm(d3)
        add_seg(G, pts[3] - d3 * 0.2, pts[3] + d3 * 0.08, R[3], R[3] * 0.96, 0.15)
        D = smin(D, G, 0.55 if n != 'thumb' else 0.8)
        del G
    verts, faces, normals, _ = marching_cubes(D, 0.0, spacing=(VOX, VOX, VOX))
    verts = verts + np.array([X0, Y0, Z0], np.float32)
    return verts.astype(np.float32), faces.astype(np.int32), normals, F, anchor

def colours(V, N, F):
    V = V.astype(np.float64); N = N.astype(np.float64)
    rng = np.random.default_rng(1)
    base = np.array([236, 197, 176], np.float32)
    col = np.tile(base, (len(V), 1))
    # low-frequency blotchiness
    ph = rng.uniform(0, 6.28, 6)
    blot = (np.sin(V[:, 0] * 1.7 + ph[0]) * np.sin(V[:, 1] * 2.1 + ph[1]) + np.sin(V[:, 0] * 3.9 + V[:, 1] * 2.3 + ph[2]) * 0.5)
    col += blot[:, None] * np.array([3, -3, -4], np.float32)
    gloss = np.full(len(V), 0.0, np.float32)
    up = np.array([0, 0, 1.0])
    for n, pts in F.items():
        R = RAD[n]
        # redness at knuckles + fingertip
        for i, w in [(0, 0.35), (1, 0.55), (2, 0.45)]:
            d = np.linalg.norm(V - pts[i], axis=1)
            k = np.exp(-(d / (R[i] * 1.25)) ** 2) * w * np.clip(N[:, 2] + 0.3, 0, 1)
            col += k[:, None] * np.array([-4, -32, -28], np.float32)
        dt = np.linalg.norm(V - pts[3], axis=1)
        col += (np.exp(-(dt / (R[3] * 1.4)) ** 2) * 0.6)[:, None] * np.array([-3, -26, -22], np.float32)
        # knuckle wrinkles (PIP/DIP), dorsal side
        for i in (1, 2):
            ax = pts[i + 1] - pts[i - 1]; ax = ax / np.linalg.norm(ax)
            s = (V - pts[i]) @ ax
            rad = np.linalg.norm(V - pts[i], axis=1)
            near = (np.abs(s) < R[i] * 0.55) & (rad < R[i] * 1.45) & (N[:, 2] > 0.25)
            wr = (np.sin(s / 0.075 * 2 * np.pi) > 0.55) * np.exp(-(s / (R[i] * 0.4)) ** 2)
            col[near] *= (1 - 0.10 * wr[near])[:, None]
        # nail on the distal phalanx
        a, b = pts[2], pts[3]
        ax = b - a; L = np.linalg.norm(ax); ax = ax / L
        dors = up - ax * (up @ ax); dors /= np.linalg.norm(dors)
        if n == 'thumb':  # thumb nail rolled outward (toward -Y)
            side = np.cross(ax, dors); side /= np.linalg.norm(side)
            if side[1] > 0: side = -side
            dors = dors * math.cos(0.75) + side * math.sin(0.75)
        rel = V - a
        t = (rel @ ax) / L
        radial = rel - np.outer(rel @ ax, ax)
        rn = np.linalg.norm(radial, axis=1) + 1e-6
        cosang = (radial @ dors) / rn
        lat = np.sqrt(np.clip(1 - cosang ** 2, 0, 1))
        tip_ext = (R[3] * 0.55) / L
        inside = (t > 0.38) & (t < 1.0 + tip_ext) & (cosang > 0.45) & (rn < R[3] * 1.45)
        # soft edge: lateral and proximal (cuticle) falloff
        e_lat = np.clip((cosang - 0.45) / 0.18, 0, 1)
        e_prox = np.clip((t - 0.38) / 0.08, 0, 1)
        w = np.where(inside, e_lat * e_prox, 0)
        nail = np.array([232, 188, 182], np.float32)
        free = np.clip((t - (1.0 + tip_ext * 0.15)) / (tip_ext * 0.5), 0, 1)
        nailc = nail * (1 - free[:, None]) + np.array([246, 236, 226], np.float32) * free[:, None]
        lun = np.clip(1 - (t - 0.40) / 0.12, 0, 1) * 0.6
        nailc = nailc * (1 - lun[:, None]) + np.array([242, 222, 214], np.float32) * lun[:, None]
        col = col * (1 - w[:, None]) + nailc * w[:, None]
        cut = np.where((t > 0.3) & (t < 0.42) & (cosang > 0.4) & (rn < R[3] * 1.45), np.exp(-((t - 0.375) / 0.025) ** 2), 0) * 0.18
        col *= (1 - cut)[:, None]
        gloss = np.maximum(gloss, w)
    # faint veins on the back of the hand
    vy = np.sin(V[:, 0] * 0.9 + 0.6) * 0.5
    for y0 in (-0.9, 0.7):
        dv = np.abs(V[:, 1] - (y0 + vy))
        k = np.exp(-(dv / 0.09) ** 2) * (V[:, 0] > 3.2) * (V[:, 0] < 9.5) * (N[:, 2] > 0.6) * 0.22
        col += k[:, None] * np.array([-14, -10, 6], np.float32)
    return np.clip(col, 0, 255), gloss

def write_ply(path, V, Fc, col, alpha):
    n, m = len(V), len(Fc)
    hdr = (f'ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty float x\nproperty float y\nproperty float z\n'
           f'property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n'
           f'element face {m}\nproperty list uchar int vertex_indices\nend_header\n').encode()
    vd = np.zeros(n, dtype=[('p', '<f4', 3), ('c', 'u1', 4)])
    vd['p'] = V
    vd['c'][:, :3] = col.astype(np.uint8); vd['c'][:, 3] = (alpha * 255).astype(np.uint8)
    fd = np.zeros(m, dtype=[('n', 'u1'), ('i', '<i4', 3)])
    fd['n'] = 3; fd['i'] = Fc[:, ::-1]  # flip winding -> outward normals
    with open(path, 'wb') as f:
        f.write(hdr); f.write(vd.tobytes()); f.write(fd.tobytes())

if __name__ == '__main__':
    anchors = {}
    for pose in (sys.argv[1:] or ['point', 'flat', 'pour']):
        V, Fc, Nrm, F, anchor = build(pose)
        col, gloss = colours(V, -Nrm, F)
        write_ply(OUT + f'hand_{pose}.ply', V, Fc, col, gloss)
        anchors[pose] = anchor
        print(pose, len(V), 'verts', 'anchor', anchor, flush=True)
    old = {}
    try: old = json.load(open(OUT + 'hand_anchors.json'))
    except Exception: pass
    old.update({k: [float(v[0]), float(v[1])] for k, v in anchors.items()})
    json.dump(old, open(OUT + 'hand_anchors.json', 'w'))
