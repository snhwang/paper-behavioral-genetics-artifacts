"""Crop the manuscript's viewer figure from the captured frame.

Usage: python crop.py FRAME OUT
FRAME is frame_010_004828_full.jpg (7680 by 4320 pixels, taken by capture2.py
at four times the pixel density during the live run, job 1959). OUT is the
figure, sim_viewer_world.jpg.
The box keeps the whole field and drops the empty sky and the viewer's edges.
See README.md, Figures.
"""
import sys

from PIL import Image

frame, out = sys.argv[1], sys.argv[2]
s = 4                # pixel density of the capture
x0 = 270 * s         # left edge of the field, in viewer pixels times s
box = (x0, 90 * s, x0 + 1370 * s, 960 * s)
Image.open(frame).crop(box).save(out, quality=95)
print(box)
