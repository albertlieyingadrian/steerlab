"""Render the cover from the figure at the top of report/index.html.

hero.jpg (1620x1080) and og.jpg (1200x630) are its last frame;
../shared/thumbs/jailbreak-interp-ep4.{jpg,mp4,webm}
are the
3:2 still and loop. Run: python make_cover.py (needs playwright, ffmpeg).
"""

import io
import subprocess
import tempfile
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
PAGE = HERE / "report/index.html"
FIGS = HERE / "report/figures"
THUMB = HERE.parent / "shared/thumbs/jailbreak-interp-ep4"
FPS, SECONDS = 24, 8
BARE = """() => { const c = document.querySelector('.fw'); document.body.replaceChildren(c);
  document.body.style.cssText = 'margin:0;padding:0;background:#f6f2ee';
  const st = document.createElement('style'); st.textContent = `
    .fw{width:100vw;height:100vh;aspect-ratio:auto;border-radius:0}
    .fw .in{top:-1cqw}
    .fw .in>.bx{font-size:1.85cqw}
    .fw .in>.cp{font-size:1.7cqw}`; document.head.append(st); }"""
SEEK = "t => document.getAnimations().forEach(a => { a.pause(); a.currentTime = t })"


def shots(browser, scale, times):
    page = browser.new_page(viewport={"width": 720, "height": 480}, device_scale_factor=scale)
    page.goto(PAGE.as_uri())
    page.evaluate(BARE)
    page.wait_for_timeout(500)
    for t in times:
        page.evaluate(SEEK, t * 1000)
        yield Image.open(io.BytesIO(page.screenshot())).convert("RGB")
    page.close()


with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
    b = p.chromium.launch()
    hero = next(shots(b, 2.25, [99]))
    hero.save(FIGS / "hero.jpg", quality=90)
    og = Image.new("RGB", (1200, 630), "#f6f2ee")
    og.paste(hero.resize((945, 630)), (127, 0))
    og.save(FIGS / "og.jpg", quality=90)
    for i, im in enumerate(shots(b, 1, [f / FPS for f in range(FPS * SECONDS)])):
        im.save(f"{tmp}/{i:04d}.png")
    im.save(f"{THUMB}.jpg", quality=90)
    src = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%04d.png", "-an"]
    mp4 = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart"]
    subprocess.run([*src, *mp4, f"{THUMB}.mp4"], check=True)
    subprocess.run([*src, "-c:v", "libvpx-vp9", "-crf", "36", "-b:v", "0", f"{THUMB}.webm"], check=True)
