"""Still frames of the live viewer at high pixel density (README.md, Figures).

Usage: python capture2.py OUT_DIR SECONDS EVERY SCALE
Frames: 1920x1080 CSS pixels at device scale SCALE, JPEG quality 95. No video.
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path(sys.argv[1])
seconds, every, scale = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True,
                                args=["--enable-webgl", "--ignore-gpu-blocklist"])
    ctx = browser.new_context(viewport={"width": 1920, "height": 1080},
                              device_scale_factor=scale)
    page = ctx.new_page()
    page.goto("http://127.0.0.1:8003/", wait_until="load")
    time.sleep(5)
    t0 = time.time()
    n = 0
    while time.time() - t0 < seconds:
        n += 1
        f = out / f"frame_{n:03d}_{time.strftime('%H%M%S')}.jpg"
        page.screenshot(path=str(f), type="jpeg", quality=95)
        time.sleep(every)
    ctx.close()
    browser.close()
print("done", n, "frames", flush=True)
