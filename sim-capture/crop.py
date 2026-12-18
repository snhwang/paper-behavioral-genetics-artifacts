"""Crop the manuscript's viewer figure from the captured frame.

Usage: python crop.py FRAME OUT
FRAME is a still of 7680 by 4320 pixels, taken at four times the pixel density.
The current figure, sim_viewer_world.jpg, was cut from
frame_418_215704_thin.jpg, which capture3.py took during the live run of job
2248 (15 Dec 2026). The same box cut the earlier figure from
frame_010_004828_full.jpg (capture2.py, job 1959).
The box keeps the whole field and drops the empty sky and the viewer's edges.
Its bottom edge was 960 until 18 Dec 2026. At 940 it drops the strip of
background below the field's near edge.
Records: design/sim-capture-2026-12-09.md and design/results-register.md
("Figure 2 and the Zenodo video from job 2248").
"""
import sys

from PIL import Image

frame, out = sys.argv[1], sys.argv[2]
s = 4                # pixel density of the capture
x0 = 270 * s         # left edge of the field, in viewer pixels times s
box = (x0, 90 * s, x0 + 1370 * s, 940 * s)
Image.open(frame).crop(box).save(out, quality=95)
print(box)
