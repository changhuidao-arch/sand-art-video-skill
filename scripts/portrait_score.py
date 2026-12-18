"""Interpret hand-written strokes in coordinates of the portrait. Every pass is local."""
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from lightsand import Table, mark, W, H, ORIGIN

# Brush, motion, contact edge softness. The long throws have no access to the portrait.
TOOLS = {
    'throw': ('fist',False,1.55),
    'wipe': ('flat',True,1.59),
    'sweep': ('flat',None,1.6),
    'wash': ('fist',False,1.05),
    'pad': ('pair',True,.78),
    'fill': ('pinch',False,.61),
    'rub': ('pair', True,.64),
    'draw': ('pinch',False,.44),
    'carve': ('point',True,.47),
    'dust': ('pinch',None,.60),
    'shape': ('point',None,.53),
}


def prepare(folder):
    source = folder / 'portrait.png'
    if not source.is_file():
        raise FileNotFoundError(f'请先参考 {folder / "prompt.txt"} 生成肖像底稿，并保存至 {source}')
    ref = cv.imread(str(source))
    if ref is None:
        raise ValueError(f'无法读取肖像底稿 {source}')
    height,width = ref.shape[:2]
    guide = cv.resize(ref, (W,H), interpolation=cv.INTER_CUBIC)
    table = Table(guide)
    grain = 1 - cv.cvtColor(guide,cv.COLOR_BGR2GRAY).astype(np.float32) / 255
    def tone(sigma):
        small = cv.resize(grain,(W//4,H//4),interpolation=cv.INTER_AREA)
        return cv.resize(cv.GaussianBlur(small,(0,0),sigma/4), (W,H),interpolation=cv.INTER_CUBIC)
    # Restrict broad modelling to the big planes of the face. No eyes or glasses are in this pass.
    tones = {'planes': tone(38), 'soft': tone(12), 'fine': grain}
    skin = tones['soft'].copy()
    # Hold back the dark details while building the underlying skin planes.
    yy,xx = np.ogrid[0:H,0:W]
    for x,y,rx,ry in [(882,450,116,81), (851,298,120,99), (952,332,74,90)]:
        d = ((xx*width/W-x)/rx)**2 + ((yy*height/H-y)/ry)**2
        a = np.clip((1.2-d)/.5,0,1)
        skin += (np.clip(tones['planes'],.21,.32) - skin)*a
    tones['skin'] = skin
    strokes = []
    for row in (folder / 'score.txt').read_text(encoding='utf-8').splitlines():
        if not row or row.startswith('#'):
            continue
        if row.startswith('['):
            section = row[1:-1]
            continue
        name,level,diameter,*pts = row.split()
        pose,remove,feather = TOOLS[name]
        target = tones[level] if level in tones else float(level)
        widths = np.fromstring(diameter,sep=',') * (512/width)
        points = np.array([p.split(',') for p in pts],np.float32)
        xy = points * [512/width,288/height] - ORIGIN
        strokes.append(mark(section,pose,target,remove,feather,widths,xy))
    return table,strokes


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    out = folder / sys.argv[2]
    out.mkdir(exist_ok=True)
    table,strokes = prepare(folder)
    for i,m in enumerate(strokes):
        table.begin(m)
        bounds = table.draw(m,len(m.path)-1,False)
        if bounds:
            x0,y0,x1,y1 = bounds
            region = np.s_[y0:y1,x0:x1]
            diff = np.abs(table.D[region]-table.base[region])
            if diff.sum()<18:
                print('low impact',i+1,int(diff.sum()),m.chapter)
        if i+1 == len(strokes) or strokes[i+1].chapter!=m.chapter:
            table.paint(0,0,W,H)
            cv.imwrite(str(out / f'stage_{i+1:03}.png'), table.pixels)
            print(i+1,m.chapter,flush=True)
