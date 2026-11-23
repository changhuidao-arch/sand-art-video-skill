"""Demo soundtrack: per-technique sand hiss (pour thin & high, palm broad & low, fingertip quiet & mid)
driven by WORKDIR/log.json.  usage: sand_audio.py WORKDIR  -> WORKDIR/audio.wav, plus a slow pentatonic piano that rests while the hand is still."""
import json, wave, os, sys, numpy as np
WORK = sys.argv[1]
SR, FPS = 48000, 30
log = json.load(open(os.path.join(WORK, 'log.json')))
N = int(len(log) / FPS * SR); t = np.arange(N) / SR
rng = np.random.default_rng(2)

def band(x, fc, q):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    g = np.exp(-0.5 * (np.log2(np.maximum(f, 1) / fc) / q) ** 2)
    return np.fft.irfft(X * g, len(x))

def env(vals, k=5):
    v = np.convolve(np.asarray(vals, float), np.ones(k) / k, 'same')
    return np.interp(t, np.arange(len(v)) / FPS, v)

tools = {'pour': (5200, 0.9, 0.55), 'palm': (1800, 1.3, 0.75), 'finger': (3600, 0.8, 0.40)}
sand = np.zeros(N)
for tool, (fc, q, gain) in tools.items():
    a = [(1.0 if e['tool'] == tool and e['contact'] else 0.0) * (0.35 + 0.65 * min(1.3, e['speed'] / 50.0)) for e in log]
    if tool == 'pour':   # a stream keeps hissing even between strokes while the fist is over the glass
        a = [max(v, 0.35 if e['tool'] == 'pour' and e['phase'] != 'finish' else 0) for v, e in zip(a, log)]
    nz = band(rng.normal(0, 1, N), fc, q); nz /= np.abs(nz).max()
    grit = band((rng.uniform(0, 1, N) < 0.003) * rng.uniform(0.3, 1, N), fc * 1.3, 0.8); grit /= np.abs(grit).max() + 1e-9
    sand += gain * (nz + 0.5 * grit) * env(a)
pan = np.clip(env([e['x'] / 1920 for e in log], 9), 0, 1) * 0.7 + 0.15
sL, sR = sand * np.sqrt(1 - pan), sand * np.sqrt(pan)

def midi(n): return 440 * 2 ** ((n - 69) / 12)
pent = [57, 60, 62, 64, 67, 69, 72, 74, 76]
pL = np.zeros(N); pR = np.zeros(N); tp = 0.4; i = 0
while tp < N / SR - 3:
    n = pent[(i * 3 + rng.integers(0, 3)) % len(pent)]; i += 1
    s0 = int(tp * SR); s1 = min(N, s0 + int(4 * SR)); tt = t[s0:s1] - tp; f = midi(n)
    w = (np.sin(2 * np.pi * f * tt) + 0.35 * np.sin(4 * np.pi * f * tt) * np.exp(-tt * 4) + 0.12 * np.sin(6 * np.pi * f * tt) * np.exp(-tt * 6))
    w *= np.exp(-tt * 1.3) * np.clip(tt / 0.006, 0, 1)
    p = rng.uniform(0.3, 0.7); pL[s0:s1] += 0.11 * w * np.sqrt(1 - p); pR[s0:s1] += 0.11 * w * np.sqrt(p)
    if rng.uniform() < 0.3:   # occasional low fifth underneath
        s2 = min(N, s0 + int(5 * SR)); t2 = t[s0:s2] - tp; b = midi(n - 24)
        lw = np.sin(2 * np.pi * b * t2) * np.exp(-t2 * 0.8) * np.clip(t2 / 0.01, 0, 1) * 0.07
        pL[s0:s2] += lw; pR[s0:s2] += lw
    tp += rng.choice([1.2, 1.2, 1.8, 2.4])

def reverb(x, seed):
    r = np.random.default_rng(seed); L = int(2.6 * SR)
    ir = r.normal(0, 1, L) * np.exp(-np.arange(L) / SR * 2.6); ir[0] = 0
    nf = 1 << (len(x) + L - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(ir, nf), nf)[:len(x)]
    return y / np.sqrt((ir ** 2).sum()) * 0.35

pL = pL * 0.75 + reverb(pL, 3); pR = pR * 0.75 + reverb(pR, 4)
L = 0.6 * pL + 0.30 * sL; R = 0.6 * pR + 0.30 * sR
fade = np.clip(t / 0.05, 0, 1) * np.clip((N / SR - t) / 3.0, 0, 1)
L *= fade; R *= fade
pk = max(np.abs(L).max(), np.abs(R).max()); L *= 0.89 / pk; R *= 0.89 / pk
with wave.open(os.path.join(WORK, 'audio.wav'), 'wb') as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR)
    wf.writeframes((np.stack([L, R], 1) * 32767).astype(np.int16).tobytes())
print('audio ok', N / SR)
