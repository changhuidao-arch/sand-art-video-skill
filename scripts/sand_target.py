"""Turn any picture (photo or cartoon) into the sand-density target for sand_draw.py.
Writes <work>/T.npy (density 0 = bare glowing glass .. ~1.1 = thick sand), M.npy (figure mask),
LINES.npy (line work), target_preview.jpg.

usage: sand_target.py SRC WORKDIR [--fit 0.92] [--cx 0.5] [--cy 0.5] [--size S --x0 X --y0 Y]
                                  [--glow gx,gy,r] [--levels 4] [--seg auto|bgcolor|grabcut|rembg]
                                  [--rembg-model isnet-anime] [--tone auto] [--gamma 1.0] [--mask mask.png]
  --fit      figure bounding-box height as a fraction of the 1080 frame (ignored when --size given)
  --cx/--cy  where the figure's bbox centre goes (fractions of the frame)
  --size/--x0/--y0  explicit placement of the (square-resized) source, e.g. a close-up that crops the frame
  --glow     cleared light behind the subject (fractions of W/H, radius px). default: behind the head
  --seg rembg  AI matting (pip rembg[cpu]); use --rembg-model isnet-anime for anime/illustrations whose
             subject has the same colours as a busy background (first run downloads ~176 MB)
  --clahe    local-contrast strength (default 2.0; 0 = off, good for already high-contrast sketches)
  --mask     use a ready-made figure mask (white = figure, same aspect as SRC); overrides --seg
  --tone auto  stretch the figure's own brightness range (pastel / high-key pictures would otherwise
             come out as almost bare glass); --gamma > 1 makes the sand heavier
"""
import argparse, os
import cv2, numpy as np

W, H = 1920, 1080
ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('work')
ap.add_argument('--fit', type=float, default=0.92)
ap.add_argument('--cx', type=float, default=0.5); ap.add_argument('--cy', type=float, default=0.5)
ap.add_argument('--size', type=int); ap.add_argument('--x0', type=int); ap.add_argument('--y0', type=int)
ap.add_argument('--glow', type=str)
ap.add_argument('--levels', type=float, default=4.0)
ap.add_argument('--seg', default='auto')
ap.add_argument('--rembg-model', default='isnet-anime')
ap.add_argument('--tone', default='none')
ap.add_argument('--gamma', type=float, default=1.0)
ap.add_argument('--mask', type=str)
ap.add_argument('--clahe', type=float, default=2.0)
a = ap.parse_args()
os.makedirs(a.work, exist_ok=True)
src = cv2.imread(a.src, cv2.IMREAD_COLOR)
h0, w0 = src.shape[:2]

# ---------------- figure mask ----------------
border = np.concatenate([src[0], src[-1], src[:, 0], src[:, -1]]).astype(np.float32)
flat_bg = border.std(axis=0).mean() < 18
seg = a.seg if a.seg != 'auto' else ('bgcolor' if flat_bg else 'grabcut')
if a.mask:
    seg = 'mask-file'
    pm = (cv2.resize(cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE), (w0, h0)) > 127).astype(np.uint8)
elif seg == 'rembg':
    from rembg import remove, new_session
    from PIL import Image
    mk_ = np.asarray(remove(Image.fromarray(cv2.cvtColor(src, cv2.COLOR_BGR2RGB)), session=new_session(a.rembg_model), only_mask=True))
    pm = (mk_ > 128).astype(np.uint8)
elif seg == 'bgcolor':     # flat illustration background: distance from the border colour
    lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    bl = cv2.cvtColor(border[None].astype(np.uint8), cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    dist = np.linalg.norm(lab - np.median(bl, axis=0), axis=2)
    pm = (dist > 22).astype(np.uint8)
    pm = cv2.morphologyEx(pm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
else:
    mask = np.zeros((h0, w0), np.uint8); bgd = np.zeros((1, 65)); fgd = np.zeros((1, 65))
    mx, my = int(w0 * 0.14), int(h0 * 0.05)
    cv2.grabCut(src, mask, (mx, my, w0 - 2 * mx, h0 - my), bgd, fgd, 8, cv2.GC_INIT_WITH_RECT)
    pm = np.where((mask == 1) | (mask == 3), 1, 0).astype(np.uint8)
n, lab_, st, _ = cv2.connectedComponentsWithStats(pm)
pm = (lab_ == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
pm = cv2.morphologyEx(pm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
cn, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
pm = np.zeros_like(pm); cv2.drawContours(pm, cn, -1, 1, -1)
bx, by, bw, bh = cv2.boundingRect(pm)

# ---------------- placement ----------------
if a.size:
    S = a.size; X0 = a.x0 if a.x0 is not None else (W - S) // 2; Y0 = a.y0 if a.y0 is not None else (H - S) // 2
    sc = S / max(w0, h0)
else:
    sc = a.fit * H / bh
    X0 = int(round(a.cx * W - (bx + bw / 2) * sc)); Y0 = int(round(a.cy * H - (by + bh / 2) * sc))
SW, SH = int(round(w0 * sc)), int(round(h0 * sc))

big = cv2.resize(src, (SW, SH), interpolation=cv2.INTER_CUBIC)
for _ in range(3):
    big = cv2.bilateralFilter(big, 9, 35, 7)
L = cv2.cvtColor(big, cv2.COLOR_BGR2LAB)[..., 0]
L = (cv2.createCLAHE(a.clahe, (6, 6)).apply(L) if a.clahe > 0 else L).astype(np.float32) / 255
if a.tone == 'auto':     # stretch the figure's own range: darkest 2% -> thick sand, brightest 3% -> bare glass
    inside = cv2.resize(pm, (SW, SH), interpolation=cv2.INTER_NEAREST) > 0
    lo, hi = np.percentile(L[inside], [2, 97])
    L = np.clip((L - lo) / max(1e-3, hi - lo), 0, 1) * 0.98 + 0.01
d = np.clip((1 - L - 0.10) / 0.78, 0, 1) ** (1.2 / a.gamma)
lv = a.levels; q = np.floor(d * lv); fr = d * lv - q          # a few soft tonal steps, like a sand artist works
d = (q + np.clip((fr - 0.5) * 3 + 0.5, 0, 1)) / lv
d = cv2.GaussianBlur(d, (0, 0), 1.6)
g = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
k = max(1.0, sc * 0.75)
dog = cv2.GaussianBlur(g, (0, 0), 2.0 * k / 1.5) - 0.985 * cv2.GaussianBlur(g, (0, 0), 3.4 * k / 1.5)
lines = np.clip(-dog * 20, 0, 1)
d = np.clip(d + 0.6 * lines, 0, 1.15)
mk = cv2.GaussianBlur(cv2.resize(pm.astype(np.float32), (SW, SH)), (0, 0), 4)

def place(arr):
    out = np.zeros((H, W), np.float32)
    ys = slice(max(0, Y0), min(H, Y0 + SH)); xs = slice(max(0, X0), min(W, X0 + SW))
    out[ys, xs] = arr[ys.start - Y0:ys.stop - Y0, xs.start - X0:xs.stop - X0]
    return out

# where the figure runs off the source's left/right/top edge, dissolve it into the sand instead of a straight cut
yy_, xx_ = np.mgrid[0:SH, 0:SW].astype(np.float32)
fw = 0.13 * SW
wob = cv2.resize(np.random.default_rng(5).uniform(0.6, 1.4, (8, 8)).astype(np.float32), (SW, SH), interpolation=cv2.INTER_CUBIC)
ef = np.clip(np.minimum.reduce([xx_, SW - 1 - xx_, yy_]) / (fw * wob), 0, 1)
ef = ef * ef * (3 - 2 * ef)
touch = cv2.resize(pm, (SW, SH), interpolation=cv2.INTER_NEAREST)
if touch[:, :3].any() or touch[:, -3:].any() or touch[:3].any():
    mk = mk * ef
P, M, LINES = place(d), place(mk), place(lines)
EF = place(ef) if (touch[:, :3].any() or touch[:, -3:].any() or touch[:3].any()) else np.ones((H, W), np.float32)

# ---------------- background: laid sand with a cleared glow ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
if a.glow:
    gx, gy, gr = [float(v) for v in a.glow.split(',')]; gx *= W; gy *= H
else:
    ys_, xs_ = np.nonzero(M > 0.5)
    gx = float(xs_.mean()) if len(xs_) else W / 2
    gy = float(np.percentile(ys_, 20)) if len(ys_) else H / 2
    gr = 0.42 * H
r = np.hypot(xx - gx, yy - gy)
bg = 0.70 - 0.55 * np.exp(-(r / gr) ** 2)
bg += 0.08 * (cv2.resize(np.random.default_rng(3).uniform(0, 1, (12, 20)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) - 0.5)
ex = np.minimum(xx, W - 1 - xx) / 160; ey = np.minimum(yy, H - 1 - yy) / 160
bg += 0.35 * np.clip(1 - np.minimum(ex, ey), 0, 1) ** 2
halo = np.clip(cv2.GaussianBlur((M > 0.5).astype(np.float32), (0, 0), 12) - (M > 0.5), 0, 1)
bg *= 1 - 0.7 * np.clip(halo * 3, 0, 1) * EF
T = np.clip(bg * (1 - M) + P * M, 0.02, 1.2).astype(np.float32)
np.save(os.path.join(a.work, 'T.npy'), T); np.save(os.path.join(a.work, 'M.npy'), M); np.save(os.path.join(a.work, 'LINES.npy'), LINES)

absorb = np.array([2.9, 2.05, 1.45]) * 1.32
img = np.array([196, 232, 255]) * np.exp(-T[..., None] * 0.86 * absorb)
cv2.imwrite(os.path.join(a.work, 'target_preview.jpg'), np.clip(img, 0, 255).astype(np.uint8))
print(f'seg={seg} scale={sc:.2f} place=({X0},{Y0}) {SW}x{SH} glow=({gx:.0f},{gy:.0f},{gr:.0f})')
