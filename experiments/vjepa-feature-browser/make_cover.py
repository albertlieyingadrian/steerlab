"""Cover (hero, og image, research-page thumbnail) for the vjepa-feature-browser note. COSTS MONEY once: one
gpt-image-2 call (1536x1024, quality high, about $0.25), skipped when data/cover/plate.png exists.

    .venv/bin/python experiments/vjepa-feature-browser/make_cover.py [--steerlab <steerlab clone>]

Reads OPENAI_API_KEY from the repo's .env (or $ENV_FILE, or the environment; never printed). Writes report/figures/hero.jpg, og.jpg and the
720x480 thumbnail.
"""

import argparse
import base64
import json
import os
import urllib.request
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PLATE = HERE / "data" / "cover" / "plate.png"
ENV = Path(os.environ.get("ENV_FILE", HERE.parents[1] / ".env"))  # the repo .env, or ENV_FILE
PROMPT = (
    "A refined editorial illustration in the style of a hand-coloured scientific specimen plate, on warm off-white "
    "paper. A long horizontal film strip of eight frames runs across the plate; each frame shows the same small "
    "sphere rolling across a chequered floor toward a low wall and disappearing behind it. Every frame is ruled with "
    "a fine 16 by 16 grid in thin warm grey ink, and in each frame a few grid cells are washed in vermilion orange "
    "(#C9561C): on the ball while it is visible and on the wall where it hides. Below the strip, eight small "
    "engraved bars of varying darkness line up under the frames like a timeline. A brass magnifying loupe rests on "
    "the right side of the strip, enlarging one frame's grid. Fine etched line work, cross-hatching, generous "
    "margins, calm and precise, no text, no letters, no numbers, no faces."
)


def key():
    for line in ENV.read_text().splitlines() if ENV.exists() else []:
        if line.startswith("OPENAI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    return os.environ["OPENAI_API_KEY"]


def generate():
    body = json.dumps(
        {"model": "gpt-image-2", "prompt": PROMPT, "size": "1536x1024", "quality": "high", "n": 1}
    ).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/images/generations",
        data=body,
        headers={"Authorization": f"Bearer {key()}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    PLATE.parent.mkdir(parents=True, exist_ok=True)
    PLATE.write_bytes(base64.b64decode(out["data"][0]["b64_json"]))
    (PLATE.parent / "usage.json").write_text(json.dumps(out.get("usage", {}), indent=1))
    print("generated; usage:", out.get("usage"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steerlab", default=None)
    a = ap.parse_args()
    if not PLATE.exists():
        generate()
    im = Image.open(PLATE).convert("RGB")
    fig = HERE / "report" / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    w, h = im.size
    hero = im.crop((0, (h - w * 9 // 16) // 2, w, (h - w * 9 // 16) // 2 + w * 9 // 16)).resize(
        (1600, 900), Image.LANCZOS
    )
    hero.save(fig / "hero.jpg", quality=86, optimize=True, progressive=True)
    og = im.crop((0, (h - w * 630 // 1200) // 2, w, (h - w * 630 // 1200) // 2 + w * 630 // 1200)).resize(
        (1200, 630), Image.LANCZOS
    )
    og.save(fig / "og.jpg", quality=84, optimize=True)
    thumbs = Path(a.steerlab) / "experiments" / "shared" / "thumbs" if a.steerlab else HERE / "data" / "cover"
    thumbs.mkdir(parents=True, exist_ok=True)
    im.resize((720, 480), Image.LANCZOS).save(thumbs / "vjepa-feature-browser.jpg", quality=86, optimize=True)
    print("wrote hero, og and thumbnail")


if __name__ == "__main__":
    main()
