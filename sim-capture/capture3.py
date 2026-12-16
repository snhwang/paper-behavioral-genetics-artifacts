"""Still frames of the live viewer, each moment saved three ways (design/live-capture-plan-2026-12-15-amendment-1.md).

Usage: python capture3.py OUT_DIR SECONDS EVERY SCALE [MAX_KEPT] [URL]

At each moment the script saves:
  *_thin.jpg  only bubbles that do not overlap one another, at most MAX_KEPT (default 6),
              chosen nearest the camera first (lowest on the screen)
  *_full.jpg  every bubble, as the viewer shows it
  *_none.jpg  no bubbles
The viewer itself is not changed. The script only adds a style rule to the captured page
that hides bubbles, and removes it after each moment. Frames are 1920x1080 CSS pixels at
device scale SCALE, JPEG quality 95. No video. kept.tsv lists, per moment, how many
bubbles were on screen and how many were kept.
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path(sys.argv[1])
seconds, every, scale = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
max_kept = int(sys.argv[5]) if len(sys.argv) > 5 else 6
url = sys.argv[6] if len(sys.argv) > 6 else "http://127.0.0.1:8003/"
out.mkdir(parents=True, exist_ok=True)

STYLE = """
#thought-overlay.cap-thin .thought-bubble:not(.cap-keep) { visibility: hidden !important; }
#thought-overlay.cap-none { visibility: hidden !important; }
"""

# Keep bubbles nearest the camera first. A bubble is kept only if it lies wholly on
# screen and its box, with a small margin, overlaps no bubble already kept.
THIN = """
(maxKept) => {
  const ov = document.getElementById('thought-overlay');
  const W = window.innerWidth, H = window.innerHeight, pad = 6;
  const all = Array.from(ov.querySelectorAll('.thought-bubble'));
  const boxes = all.map(el => ({el, r: el.getBoundingClientRect()}))
                   .sort((a, b) => b.r.bottom - a.r.bottom);
  const kept = [];
  for (const b of boxes) {
    if (kept.length >= maxKept) break;
    const r = b.r;
    if (r.width === 0 || r.left < 0 || r.top < 0 || r.right > W || r.bottom > H) continue;
    const hit = kept.some(k => !(r.right + pad < k.left || r.left - pad > k.right ||
                                 r.bottom + pad < k.top || r.top - pad > k.bottom));
    if (!hit) { b.el.classList.add('cap-keep'); kept.push(r); }
  }
  ov.classList.add('cap-thin');
  return [all.length, kept.length];
}
"""
CLEAR = """
() => {
  const ov = document.getElementById('thought-overlay');
  ov.classList.remove('cap-thin', 'cap-none');
  ov.querySelectorAll('.cap-keep').forEach(el => el.classList.remove('cap-keep'));
}
"""
NONE = "() => document.getElementById('thought-overlay').classList.add('cap-none')"

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True,
                                args=["--enable-webgl", "--ignore-gpu-blocklist"])
    ctx = browser.new_context(viewport={"width": 1920, "height": 1080},
                              device_scale_factor=scale)
    page = ctx.new_page()
    page.goto(url, wait_until="load")
    page.add_style_tag(content=STYLE)
    time.sleep(5)
    t0 = time.time()
    n = 0
    log = open(out / "kept.tsv", "a", encoding="utf-8")
    while time.time() - t0 < seconds:
        n += 1
        stem = f"frame_{n:03d}_{time.strftime('%H%M%S')}"
        total, kept = page.evaluate(THIN, max_kept)
        page.screenshot(path=str(out / f"{stem}_thin.jpg"), type="jpeg", quality=95)
        page.evaluate(CLEAR)
        page.screenshot(path=str(out / f"{stem}_full.jpg"), type="jpeg", quality=95)
        page.evaluate(NONE)
        page.screenshot(path=str(out / f"{stem}_none.jpg"), type="jpeg", quality=95)
        page.evaluate(CLEAR)
        log.write(f"{stem}\t{total}\t{kept}\n")
        log.flush()
        time.sleep(every)
    log.close()
    ctx.close()
    browser.close()
print("done", n, "moments", flush=True)
