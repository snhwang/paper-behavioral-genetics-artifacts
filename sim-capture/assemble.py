"""Put the per-tick frames of record_ticks.py together at the runs' 10 ticks a second
(README.md, Figures).

Usage: python assemble.py FRAME_DIR OUT.mp4
Each frame is shown for (next tick - its tick) / 10 seconds, so the video's clock
is the simulation's clock at 10 ticks a second, whatever the speed of the machine
that ran it. Encoded as H.264 at 25 frames a second with ffmpeg.
"""
import csv
import subprocess
import sys
from pathlib import Path

src = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
rows = [(float(r["wall_time"]), int(r["tick"])) for r in csv.DictReader(open(src / "ticks.csv"))]
rows.sort(key=lambda r: r[1])
lines = []
for (w, t), nxt in zip(rows, rows[1:] + [None]):
    dur = (nxt[1] - t) / 10 if nxt else 0.1
    lines.append(f"file '{(src / f'tick_{t:06d}.jpg').as_posix()}'\nduration {dur:.3f}")
lines.append(f"file '{(src / f'tick_{rows[-1][1]:06d}.jpg').as_posix()}'")
lst = src / "concat.txt"
lst.write_text("\n".join(lines) + "\n")
subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                "-i", str(lst), "-fps_mode", "cfr", "-r", "25", "-c:v", "libx264", "-preset", "slow",
                "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
print("ticks", rows[0][1], "to", rows[-1][1], "->", out.name, round((rows[-1][1] - rows[0][1]) / 10 + 0.1, 1), "s")
