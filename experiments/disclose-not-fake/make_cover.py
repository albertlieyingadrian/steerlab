"""
Hero (1600x900) and link-preview (1200x630) images, from the cover figure (fig0_cover.png) (make_figures.py), on the page's light ground.

    python experiments/disclose-not-fake/make_cover.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

FIG = Path(__file__).resolve().parent / "report" / "figures"


def fit(src, w, h):
    canvas = Image.new("RGB", (w, h), "white")
    im = src.copy()
    im.thumbnail((int(w * 0.94), int(h * 0.94)), Image.LANCZOS)
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return canvas


def main():
    src = Image.open(FIG / "fig0_cover.png").convert("RGB")
    fit(src, 1600, 900).save(FIG / "hero.jpg", quality=88)
    fit(src, 1200, 630).save(FIG / "og.jpg", quality=85)
    print("wrote hero.jpg and og.jpg")


if __name__ == "__main__":
    main()
