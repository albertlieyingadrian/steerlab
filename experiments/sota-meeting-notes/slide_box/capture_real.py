"""Screenshot real public web pages and label the slide box from the DOM.

Positives are open-source HTML slide decks (framework demo pages); the label
is the getBoundingClientRect() of the slide element named by a CSS selector.
Negatives are ordinary pages with no slide. Output: real/images/*.jpg (448x448
letterboxed, like the renders) and real/labels.jsonl.

    .venv/bin/python capture_real.py
"""

import asyncio
import json
from pathlib import Path

from render import letterbox, rect_to_edges, window_edges

# (name, url, slide selector or None, viewport sizes)
PAGES = [
    # Full-window decks. reveal.js paints the slide background across the whole
    # window, so the visible slide is the .reveal viewport.
    ("revealjs_demo_a", "https://revealjs.com/demo/#/2", ".reveal", [(1440, 900), (1024, 768)]),
    ("revealjs_demo_b", "https://revealjs.com/demo/#/4", ".reveal", [(1920, 1080)]),
    ("revealjs_demo_c", "https://revealjs.com/demo/#/6", ".reveal", [(1280, 720)]),
    ("remark_demo", "https://remarkjs.com/#3", ".remark-visible .remark-slide-scaler", [(1440, 900), (1280, 1024)]),
    ("remark_demo_b", "https://remarkjs.com/#8", ".remark-visible .remark-slide-scaler", [(1920, 1080)]),
    ("impress_demo", "https://impress.js.org/", ".step.active", [(1440, 900), (1920, 1200)]),
    # Small decks embedded in documentation pages (scrolled into view).
    ("revealjs_docs_markdown", "https://revealjs.com/markdown/", ".reveal-example", [(1440, 900), (1920, 1080)]),
    ("revealjs_docs_backgrounds", "https://revealjs.com/backgrounds/", ".reveal-example", [(1440, 900)]),
    ("revealjs_docs_code", "https://revealjs.com/code/", ".reveal-example", [(1600, 1000)]),
    ("revealjs_docs_fragments", "https://revealjs.com/fragments/", ".reveal-example", [(1280, 800)]),
    ("revealjs_docs_layout", "https://revealjs.com/layout/", ".reveal-example", [(1440, 900)]),
    # negatives
    ("wiki_spreadsheet", "https://en.wikipedia.org/wiki/Spreadsheet", None, [(1440, 900)]),
    ("wiki_table", "https://en.wikipedia.org/wiki/List_of_largest_lakes_of_Europe", None, [(1920, 1080)]),
    ("python_docs", "https://docs.python.org/3/tutorial/controlflow.html", None, [(1280, 800)]),
    ("python_home", "https://www.python.org/", None, [(1440, 900)]),
    ("mdn", "https://developer.mozilla.org/en-US/docs/Web/CSS/transform", None, [(1600, 1000)]),
    ("github_org", "https://github.com/python/cpython", None, [(1440, 900)]),
    ("w3c_spec", "https://www.w3.org/TR/css-transforms-1/", None, [(1920, 1080)]),
    ("example", "https://example.com/", None, [(1280, 720)]),
    ("pypi", "https://pypi.org/project/requests/", None, [(1440, 900)]),
    ("revealjs_docs_install", "https://revealjs.com/installation/", None, [(1440, 900)]),
]

OUT = Path(__file__).parent / "real"
RECT_JS = (
    "(s)=>{const e=document.querySelector(s);if(!e)return null;e.scrollIntoView({block:'center'});"
    "const b=e.getBoundingClientRect();"
    "return {x:b.x,y:b.y,width:b.width,height:b.height}}"
)


async def main():
    from playwright.async_api import async_playwright

    (OUT / "images").mkdir(parents=True, exist_ok=True)
    recs = []
    async with async_playwright() as p:
        b = await p.chromium.launch()
        for name, url, sel, sizes in PAGES:
            for W, H in sizes:
                ctx = await b.new_context(viewport={"width": W, "height": H})
                page = await ctx.new_page()
                try:
                    await page.goto(url, wait_until="networkidle", timeout=45000)
                    await page.wait_for_timeout(2500)
                    rect = await page.evaluate(RECT_JS, sel) if sel else None
                    if rect:  # let scrolling settle, then measure again
                        await page.wait_for_timeout(800)
                        rect = await page.evaluate(RECT_JS, sel)
                    if sel and rect is None:
                        print("selector missing", name, W, H)
                        continue
                    shot = await page.screenshot(type="jpeg", quality=92)
                except Exception as e:  # noqa: BLE001
                    print("fail", name, W, H, type(e).__name__, str(e)[:120])
                    continue
                finally:
                    await ctx.close()
                im, geo = letterbox(shot)
                fname = f"{name}_{W}x{H}.jpg"
                im.save(OUT / "images" / fname, quality=90)
                recs.append(
                    {
                        "file": fname,
                        "url": url,
                        "W": W,
                        "H": H,
                        "slide": int(sel is not None),
                        "box": rect_to_edges(rect, W, H, geo) if rect else None,
                        "window": window_edges(geo),
                        "label_source": "dom" if sel else "none",
                    }
                )
                print("ok", fname, rect)
        await b.close()
    with open(OUT / "labels.jsonl", "w") as f:  # noqa: ASYNC230
        f.writelines(json.dumps(r) + "\n" for r in recs)
    print(len(recs), "real screenshots,", sum(r["slide"] for r in recs), "with a slide")


if __name__ == "__main__":
    asyncio.run(main())
