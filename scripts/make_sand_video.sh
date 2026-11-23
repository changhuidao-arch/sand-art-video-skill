#!/bin/zsh
# One-shot: picture -> back-lit sand-art drawing video (<NAME>_沙画_share.mp4, 1920x1080, ~45 s)
# usage: make_sand_video.sh SRC_IMAGE NAME [sand_target.py options, e.g. --fit 0.9 --cx 0.5]
# work dir: ~/sandart/<NAME>/   python venv: ~/sandart/.venv (opencv-python-headless numpy scikit-image pillow)
set -e
SRC=$1; NAME=$2; shift 2
P=${0:A:h}
PY=~/sandart/.venv/bin/python
if [[ ! -x $PY ]]; then
  python3 -m venv ~/sandart/.venv && ~/sandart/.venv/bin/pip install -q opencv-python-headless numpy scikit-image pillow
fi
WD=~/sandart/$NAME; mkdir -p $WD
$PY $P/sand_target.py "$SRC" $WD "$@"
$PY $P/sand_draw.py render $WD $WD/seg.mp4
$PY $P/sand_audio.py $WD
OUT=$WD/${NAME}_沙画_share.mp4
ffmpeg -y -loglevel error -i $WD/seg.mp4 -i $WD/audio.wav -c:v libx264 -preset slow -crf 24 -pix_fmt yuv420p \
  -c:a aac -b:a 160k -movflags +faststart -shortest "$OUT"
ffmpeg -loglevel error -y -i "$OUT" -vframes 1 -vf "scale=64:36,format=gray" -f rawvideo - | \
  $PY -c "import sys,numpy as np; v=np.frombuffer(sys.stdin.buffer.read(),np.uint8).mean(); print('frame0 mean luma', v); sys.exit(int(v<30))"
rm -f $WD/seg.mp4
echo "$OUT"
