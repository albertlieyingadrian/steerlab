"""Render the cover from the figure at the top of report/index.html.

hero.jpg (1600x900) is its last frame; ../shared/thumbs/jailbreak-interp-ep3.{jpg,mp4,webm} are the 3:2 still and loop.
Run: python make_cover.py (needs playwright, ffmpeg).
"""

import io
import subprocess
import tempfile
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
PAGE = HERE / "report/index.html"
THUMB = HERE.parent / "shared/thumbs/jailbreak-interp-ep3"
FPS, SECONDS = 24, 8
BARE = """small => { const c = document.querySelector('.ins'); document.body.replaceChildren(c);
  document.body.style.cssText = 'margin:0;padding:0;background:#f5f0ec';
  c.style.cssText = 'width:100vw;border-radius:0' + (small ? ';height:100vh;aspect-ratio:auto' : '');
  if (small) { const w = document.createElement('div'); w.style.cssText = 'position:absolute;inset:0';
    const st = document.createElement('style'); st.textContent = `
      .ins .scene{top:9%;height:84.4%}.ins .lit{top:45.4%;height:14.2%}.ins .logo{top:30.3%}
      .ins .say{top:12%;font-size:2.4cqw}.ins .say.att{top:19%}.ins .who{top:71%;font-size:3.2cqw}
      .ins .sig{top:80%;font-size:2.1cqw;line-height:1.5}`; document.head.append(st); } }"""
SEEK = "t => document.getAnimations().forEach(a => { a.pause(); a.currentTime = t })"


def shots(browser, size, small, times):
    page = browser.new_page(viewport={"width": size[0], "height": size[1]})
    page.goto(PAGE.as_uri())
    page.evaluate(BARE, small)
    page.wait_for_timeout(500)
    for t in times:
        page.evaluate(SEEK, t * 1000)
        yield Image.open(io.BytesIO(page.screenshot())).convert("RGB")
    page.close()


with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
    b = p.chromium.launch()
    next(shots(b, (1600, 900), False, [99])).save(HERE / "report/figures/hero.jpg", quality=90)
    for i, im in enumerate(shots(b, (720, 480), True, [f / FPS for f in range(FPS * SECONDS)])):
        im.save(f"{tmp}/{i:04d}.png")
    im.save(f"{THUMB}.jpg", quality=90)
    src = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%04d.png", "-an"]
    mp4 = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart"]
    subprocess.run([*src, *mp4, f"{THUMB}.mp4"], check=True)
    subprocess.run([*src, "-c:v", "libvpx-vp9", "-crf", "36", "-b:v", "0", f"{THUMB}.webm"], check=True)
