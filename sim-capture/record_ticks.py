"""Record the live viewer one frame per simulation tick (README.md, Figures).

Usage: python record_ticks.py OUT_DIR TICKS MAX_SECONDS
Takes a 1920 by 1080 screenshot of the viewer each time the server sends a new
tick, until TICKS ticks are saved or MAX_SECONDS pass. Frames are named by tick
(tick_000123.jpg). ticks.csv gives, for each saved frame, the wall time and the
tick, and wall_ticks.csv every tick the page received.

Why: the workstation runs the simulation at about 4 ticks a second, not the
10 of the reported runs, and it stalls for seconds while the creatures'
decisions are computed. The viewer does not interpolate, so a plain recording
shows creatures that hardly move. One frame per tick, played at 10 frames a
second (assemble.py), shows the world at the runs' pace.
"""
import csv
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path(sys.argv[1])
want = int(sys.argv[2])
max_s = float(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

# Note each new tick as the page receives it, before the viewer's own handler
# moves the creatures (listeners run in the order they were added).
HOOK = """
(() => {
  const W = window.WebSocket;
  window.__lastTick = -1;
  window.__tickLog = [];
  function Hooked(...a) {
    const ws = new W(...a);
    ws.addEventListener('message', ev => {
      try {
        const d = JSON.parse(ev.data);
        if (d && typeof d.tick === 'number' && d.tick !== window.__lastTick) {
          window.__lastTick = d.tick;
          window.__tickLog.push([Date.now(), d.tick]);
        }
      } catch (e) {}
    });
    return ws;
  }
  Hooked.prototype = W.prototype;
  Object.assign(Hooked, {CONNECTING: 0, OPEN: 1, CLOSING: 2, CLOSED: 3});
  window.WebSocket = Hooked;
})();
"""

rows = []
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True,
                                args=["--use-angle=d3d11", "--ignore-gpu-blocklist"])
    ctx = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    page = ctx.new_page()
    page.add_init_script(HOOK)
    page.goto("http://127.0.0.1:8003/", wait_until="load")
    page.wait_for_timeout(3000)
    t0 = time.time()
    last = None
    while len(rows) < want and time.time() - t0 < max_s:
        tick = page.evaluate("window.__lastTick")
        if tick >= 0 and tick != last:
            page.screenshot(path=str(out / f"tick_{tick:06d}.jpg"), type="jpeg", quality=92)
            rows.append((round(time.time(), 3), tick))
            last = tick
            if len(rows) % 250 == 0:
                print(len(rows), "frames, tick", tick, round(time.time() - t0), "s", flush=True)
        else:
            page.wait_for_timeout(15)
    log = page.evaluate("window.__tickLog")
    ctx.close()
    browser.close()

with open(out / "ticks.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["wall_time", "tick"])
    w.writerows(rows)
with open(out / "wall_ticks.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["wall_time_ms", "tick"])
    w.writerows(log)
span = rows[-1][1] - rows[0][1] if rows else 0
secs = rows[-1][0] - rows[0][0] if rows else 0
print("done", len(rows), "frames, ticks", rows[0][1] if rows else None, "to",
      rows[-1][1] if rows else None, "in", round(secs), "s,",
      round(span / secs, 2) if secs else 0, "ticks a second", flush=True)
