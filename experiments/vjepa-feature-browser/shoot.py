"""Screenshots of the browser at 1440 and 390 px, light and dark, for every layout (DESIGN.md process step 2).

    .venv/bin/python experiments/vjepa-feature-browser/shoot.py <base url> <out dir> [hash ...]

Prints console errors; exits non-zero if any page logged one.
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

base, out = sys.argv[1], Path(sys.argv[2])
hashes = sys.argv[3:] or ["#/evidence/ep5/", "#/tracks/ep5/", "#/map/ep5/"]
out.mkdir(parents=True, exist_ok=True)
errors = []
with sync_playwright() as p:
    br = p.chromium.launch()
    for width, height in ((1440, 900), (390, 844)):
        for theme in ("light", "dark"):
            ctx = br.new_context(
                viewport={"width": width, "height": height}, device_scale_factor=2 if width < 500 else 1
            )
            ctx.add_init_script(f"localStorage.setItem('steerlab-theme', '{theme}')")
            page = ctx.new_page()
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.emulate_media(reduced_motion="reduce")
            for h in hashes:
                page.goto(base + h)
                page.wait_for_timeout(1500)
                name = h.strip("#/").replace("/", "_").replace("?", "_").replace("=", "-") or "home"
                page.screenshot(path=str(out / f"{name}_{width}_{theme}.png"), full_page=width < 500)
            ctx.close()
    br.close()
print("\n".join(errors) or "no console errors")
sys.exit(1 if errors else 0)
