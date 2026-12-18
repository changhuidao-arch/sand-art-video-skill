"""Run from the repository with Python, NumPy, OpenCV, scikit-image and ffmpeg.
python scripts/draw_portrait.py portrait [--preview]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import cv2 as cv
import numpy as np

from lightsand import W,H,FPS
from portrait_score import prepare
from portrait_motion import Artist, motion


def film(folder,preview):
    table,marks=prepare(folder)
    frames=list(motion(marks))
    sample=folder/'checks'
    sample.mkdir(exist_ok=True)
    hand=Artist()
    print(f'{len(marks)} strokes, {len(frames)} frames, {len(frames)/FPS:.1f}s',flush=True)
    silent = folder/'process.mp4'
    if not preview:
        cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s','1920x1080','-r',str(FPS),
             '-pix_fmt','bgr24','-i','-','-c:v','libx264','-preset','veryfast','-crf','17',
             '-threads','6','-pix_fmt','yuv420p',str(silent)]
        writer=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    log=[]
    prev=-1
    chapter=None
    started=time.perf_counter()
    xy0=frames[0][1]
    footprint=0
    try:
        for f,(i,xy,h,j) in enumerate(frames):
            active=j>=0
            m=marks[i] if i<len(marks) else None
            pose=m.gesture if m else marks[-1].gesture
            name=m.chapter if m else '收手'
            if i!=prev:
                prev=i
                if m:
                    table.begin(m)
            if name!=chapter:
                chapter=name
                print(f'{f:04}  {f/FPS:5.1f}s  {name}  elapsed {time.perf_counter()-started:.1f}s',flush=True)
            hand.update(xy,h,pose,f/FPS)
            if active:
                bounds=table.draw(m,j)
                if bounds: footprint+=1
            # There is no sand update on travel or hold frames.
            speed=float(np.linalg.norm(xy-xy0))
            xy0=xy.copy()
            tool={'fist':'pour','pinch':'pour','flat':'palm','point':'finger','pair':'finger'}[pose] if m else 'none'
            log.append(dict(f=f,phase=name,tool=tool,contact=active,speed=speed,
                            x=float(xy[0]),y=float(xy[1]),stroke=int(i+1) if m else None,
                            pose=pose,lift=round(float(h),4)))
            hand_visible=m is not None or xy[0]<W+110 and xy[1]<H+110
            capture=f%120==35 or f==len(frames)-1
            if not preview or capture:
                frame=table.pixels.copy()
                if hand_visible:
                    hand.grains(frame,m,active)
                    hand.composite(frame)
                if capture:
                    cv.imwrite(str(sample/f'frame_{f:04}.jpg'),cv.resize(frame,(864,486),interpolation=cv.INTER_AREA))
                if not preview:
                    writer.stdin.write(frame.data)
    finally:
        if not preview:
            writer.stdin.close()
            if writer.wait():
                raise subprocess.CalledProcessError(writer.returncode,writer.args)
    # Independently verify that the incremental render equals the per-stroke simulation.
    other,check_marks=prepare(folder)
    for m in check_marks:
        other.begin(m)
        other.draw(m,len(m.path)-1,False)
    assert np.array_equal(other.D,table.D)
    other.paint(0,0,W,H)
    assert np.array_equal(other.pixels,table.pixels)
    assert np.array_equal(frame,table.pixels)
    print('Verified final sand against single-pass strokes.',footprint,'contact updates',flush=True)
    cv.imwrite(str(folder/'finished.png'),table.pixels)
    (folder/'log.json').write_text(json.dumps(log,ensure_ascii=False),encoding='utf-8')
    if preview:
        return
    subprocess.run([sys.executable,str(Path(__file__).with_name('sand_audio.py')),str(folder)],
                   check=True,env=dict(os.environ,PYTHONUTF8='1'))
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(silent),'-i',str(folder/'audio.wav'),
                    '-c:v','copy','-c:a','aac','-b:a','160k','-movflags','+faststart','-shortest',
                    str(folder/'portrait.mp4')],check=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    film(args.folder,args.preview)
