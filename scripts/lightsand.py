"""Backlit sand table. Each stroke moves sand only inside its own swept footprint."""
import math
from dataclasses import dataclass

import cv2 as cv
import numpy as np

W, H, FPS = 1920, 1080, 30
S = W / 512
ORIGIN = np.float32([90, 0])
cv.setNumThreads(4)


@dataclass
class Mark:
    chapter: str
    gesture: str
    density: float | np.ndarray
    remove: bool | None
    feather: float
    path: np.ndarray
    distance: np.ndarray


def mark(chapter, gesture, density, remove, feather, widths, coords):
    # The knots are the artist's finger positions and pressure, in drawing order.
    xy = np.asarray(coords, np.float32).reshape(-1, 2)
    knots = np.column_stack(((xy + ORIGIN) * S, np.broadcast_to(widths, len(xy)) * S / 2))
    if len(xy) == 1:
        return Mark(chapter, gesture, density, remove, feather, knots, np.zeros(1))
    padded = np.vstack([knots[0], knots, knots[-1]])
    pieces = []
    for i in range(len(knots) - 1):
        a,b,c,d = padded[i:i+4]
        n = max(4, int(np.linalg.norm(b[:2]-c[:2]) / 1.5))
        t = np.arange(n)[:, None] / n
        q = b + 0.5*t*((c-a) + t*((2*a-5*b+4*c-d) + t*(3*b-3*c+d-a)))
        q[:, 2] = b[2] + t[:,0]*(c[2] - b[2])
        pieces.append(q)
    path = np.vstack(pieces + [knots[-1]]).astype(np.float32)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:,:2], axis=0), axis=1))]
    return Mark(chapter, gesture, density, remove, feather, path, distance)


def noise(rng, scale):
    small = rng.standard_normal((H//scale + 1, W//scale + 1), dtype=np.float32)
    return cv.resize(small, (W,H), interpolation=cv.INTER_CUBIC)


class Table:
    def __init__(self, guide=None):
        rng = np.random.default_rng(54)
        y,x = np.ogrid[:H,:W]
        dist = ((x-W*.54)/(W*.63))**2 + ((y-H*.44)/(H*.79))**2
        self.edge = np.float32(dist)
        self.grain = (0.72*noise(rng,1) + .51*noise(rng,2) + .24*noise(rng,5))
        self.grain += rng.standard_normal((H,W), dtype=np.float32)*.59
        self.grain += (rng.random((H,W)) < .031) * rng.uniform(-2.2,3.6,(H,W))
        self.rough = .55*self.grain + .48*noise(rng,4) + .42*noise(rng,15)
        self.clumps = .56*noise(rng,18) + .44*noise(rng,47)
        self.D = np.clip(.058 + .10*dist + .012*noise(rng,120) + .006*noise(rng,26),0,1).astype(np.float32)
        self.light = .052*self.edge + .005*noise(rng,95)
        # Transmitted light changes from pale gold through burnt umber to near-black.
        colors = np.array([[255,250,216],[255,234,171],[255,203,118],[239,163,72],
                           [200,112,39],[148,70,23],[97,42,15],[59,24,11],[34,13,8],[21,9,7],[13,7,5]])
        lut = np.column_stack([np.interp(np.linspace(0,10,256),np.arange(11),ch) for ch in colors.T])
        self.lut = np.uint8(lut[:,::-1].copy()).reshape(256,1,3)
        if guide is not None:
            # Only the overall sand colour scale is used at this stage, no spatial information.
            grey = cv.cvtColor(guide, cv.COLOR_BGR2GRAY).ravel()
            n = np.bincount(grey, minlength=256)
            valid = n > 15
            colors = []
            for channel in cv.split(guide):
                sums = np.bincount(grey, weights=channel.ravel(), minlength=256)
                colors.append(np.interp(np.arange(256), np.nonzero(valid)[0], sums[valid]/n[valid]))
            self.lut = np.uint8(np.column_stack(colors)[::-1].copy()).reshape(256,1,3)
            self.D = np.float32(.089 + .114*dist + .012*noise(rng,120))
            self.light *= .16
            self.grain *= .58
        self.pixels = np.empty((H,W,3), np.uint8)
        self.paint(0,0,W,H)
        self.cover = np.zeros_like(self.D)

    def paint(self,x0,y0,x1,y1):
        roi = np.s_[y0:y1,x0:x1]
        d = self.D[roi]
        # The speckles never move when the hand is elsewhere.
        dust = self.grain[roi] * (.012 + .055*np.minimum(1, d*3.1))
        value = d + dust + self.light[roi]
        self.pixels[roi] = cv.applyColorMap(np.uint8(np.clip(value*255,0,255)), self.lut)

    def begin(self, m):
        self.base = self.D.copy()
        self.cover.fill(0)
        # Dabs are laid down in arc-length order, including both endpoints and isolated dots.
        ids = [0]
        while ids[-1] < len(m.path)-1:
            i = ids[-1]
            step = max(1.0, min(14, float(m.path[i,2])*.18))
            j = int(np.searchsorted(m.distance, m.distance[i]+step))
            ids.append(min(len(m.path)-1,max(j,i+1)))
        self.ids = np.array(ids)
        self.next = 0

    def draw(self,m,end,refresh=True):
        """Commit only the dabs reached by this frame. No target image or global correction."""
        stop = np.searchsorted(self.ids,end,side='right')
        if self.next == stop:
            return
        dabs = m.path[self.ids[self.next:stop]]
        self.next = stop
        left,top,right,bottom = W,H,0,0
        for x,y,r in dabs:
            extent = int(r*(1 + .5*m.feather) + 6)
            x0,x1 = max(0,int(x)-extent),min(W,int(x)+extent+1)
            y0,y1 = max(0,int(y)-extent),min(H,int(y)+extent+1)
            if x1<=x0 or y1<=y0:
                continue
            left,top,right,bottom = min(left,x0),min(top,y0),max(right,x1),max(bottom,y1)
            roi = np.s_[y0:y1,x0:x1]
            dx = np.arange(x0,x1,dtype=np.float32)-x
            dy = np.arange(y0,y1,dtype=np.float32)[:,None]-y
            radius = r + min(1.7, .32+.10*r)*self.rough[roi]
            if r > 38:
                radius += (r-38) * (.11*self.rough[roi]+.095*self.clumps[roi])
            fade = max(1.2, m.feather*r)
            t = np.clip(.5 + (radius - np.sqrt(dx*dx+dy*dy))/fade,0,1)
            np.maximum(self.cover[roi], t*t*(3-2*t), out=self.cover[roi])
        if right<=left or bottom<=top:
            return
        roi = np.s_[top:bottom,left:right]
        weight = self.cover[roi]
        old = self.base[roi]
        target = m.density[roi] if isinstance(m.density, np.ndarray) else m.density
        delta = target-old
        if m.gesture == 'fist' and not isinstance(m.density, np.ndarray):
            delta += .022*self.clumps[roi]+.014*self.rough[roi]
        if m.remove:
            delta = np.minimum(delta,0)
            # A small ridge of displaced grains along the sides of a finger groove.
            ridge = -delta*.30*np.maximum(0,1-abs(weight-.16)*6.25)
            self.D[roi] = old + delta*weight + ridge
        elif m.remove is False:
            self.D[roi] = old + np.maximum(delta,0)*weight
        else:
            self.D[roi] = old + delta*weight
        if refresh:
            self.paint(left,top,right,bottom)
        return left,top,right,bottom
