#!/bin/bash
# render_one.sh <name> <w> <h>: layout check, cropped 3x PNG and vector PDF of one diagram into export/
cd "$(dirname "$0")"; n=$1; w=$2; h=$3
echo "$n: $(timeout 90 google-chrome --headless=new --disable-gpu --no-sandbox --window-size=$((w+40)),$((h+40)) --virtual-time-budget=20000 --dump-dom file://$PWD/${n}_view.html 2>/dev/null | grep -oE '<title>[^<]*' | cut -c8-)"
timeout 90 google-chrome --headless=new --disable-gpu --no-sandbox --hide-scrollbars --force-device-scale-factor=3 --window-size=$((w+40)),$((h+40)) --virtual-time-budget=20000 --screenshot=${n}_raw.png file://$PWD/${n}_view.html 2>/dev/null
../venv/bin/python -c "
from PIL import Image, ImageChops
im = Image.open('${n}_raw.png').convert('RGB'); bg = Image.new('RGB', im.size, (255,255,255))
bb = ImageChops.difference(im, bg).getbbox(); p = 12
im.crop((max(bb[0]-p,0), max(bb[1]-p,0), min(bb[2]+p,im.width), min(bb[3]+p,im.height))).save('export/${n}.png')
print('  png', Image.open('export/${n}.png').size)"
