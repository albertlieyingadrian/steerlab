"""Draw each research note's data-art figure from that experiment's own steering direction.

    .venv/bin/python experiments/shared/make_art.py

The direction's numbers (one per dimension of the model's activations, e.g. 4,096 for Qwen3-8B) are laid out on a
square grid and smoothed into a flow field. Streamlines enter from the left and run straight until the steering layer
(the vertical rule); after it they follow the field, so the bend is the shape of the real direction, not a drawing of
one. Same inputs, same picture: nothing is random except a fixed seed for where the lines start.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
DIRECTIONS = ROOT / "packages/steerlab/src/steerlab/data/demo/directions"
HERE = Path(__file__).resolve().parent

GROUND = "#15110e"  # Ember ground, from steerlab's web demo
STREAM = LinearSegmentedColormap.from_list("stream", ["#6f675f", "#a39a90", "#f2b48e", "#e07a3f", "#c9561c"])

# experiment -> (model key, concept, how far after the layer the stream is fully steered, bend strength)
ART = {
    "golden-gate": ("qwen8b", "golden_gate", 0.18, 1.9),
    "english-lock": ("qwen8b", "chinese", 0.14, 1.5),
}


def field(model: str, concept: str) -> np.ndarray:
    """The direction's numbers on a square grid, smoothed and scaled to [-1, 1]."""
    vector = np.load(DIRECTIONS / model / f"{concept}.npz")["vector"].astype(float)
    side = int(np.sqrt(vector.size))
    grid = vector[: side * side].reshape(side, side)
    for _ in range(6):  # a cheap Gaussian: repeated 3x3 box blur
        padded = np.pad(grid, 1, mode="wrap")
        grid = sum(padded[i : i + side, j : j + side] for i in range(3) for j in range(3)) / 9
    return grid / np.abs(grid).max()


def sample(grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    side = grid.shape[0]
    return grid[np.clip((y * (side - 1)).astype(int), 0, side - 1), np.clip((x * (side - 1)).astype(int), 0, side - 1)]


def draw(name: str, size: tuple[int, int], out: Path) -> None:
    model, concept, ramp, bend = ART[name]
    grid = field(model, concept)
    width, height = size
    aspect = height / width
    layer = 0.36
    rng = np.random.default_rng(7)
    starts = np.sort(rng.uniform(0.2 * aspect, 0.8 * aspect, 170))
    steps, dx = 420, 1.0 / 420
    segments, colours = [], []
    for y0 in starts:
        xs, ys = [0.0], [float(y0)]
        x, y = 0.0, float(y0)
        for _ in range(steps):
            on = np.clip((x - layer) / ramp, 0, 1)
            angle = bend * on * float(sample(grid, np.array([x]), np.array([y / aspect]))[0]) * 1.1
            x += dx * np.cos(angle) * 1.0
            y += dx * np.sin(angle) * 1.6
            if not (0 <= y <= aspect) or x > 1:
                break
            xs.append(x)
            ys.append(y)
        points = np.column_stack([xs, ys])
        segments.extend(np.stack([points[:-1], points[1:]], axis=1))
        colours.extend(np.clip((np.array(xs[:-1]) - layer + 0.05) / 0.5, 0, 1))
    fig = plt.figure(figsize=(width / 200, height / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    fig.patch.set_facecolor(GROUND)
    ax.set_facecolor(GROUND)
    glow = np.exp(
        -(((np.linspace(0, 1, 400)[None, :] - 0.7) / 0.35) ** 2 + ((np.linspace(0, 1, 225)[:, None] - 0.5) / 0.5) ** 2)
    )
    ax.imshow(
        glow, extent=(0, 1, 0, aspect), cmap=LinearSegmentedColormap.from_list("g", [GROUND, "#3a2214"]), alpha=0.9
    )
    lines = LineCollection(segments, cmap=STREAM, linewidths=0.55, alpha=0.85)
    lines.set_array(np.array(colours))
    ax.add_collection(lines)
    ax.axvline(layer, color="#4a86e8", linewidth=1.1, alpha=0.9)  # the steering layer, in the fader's blue
    ax.set_xlim(0, 1)
    ax.set_ylim(0, aspect)
    ax.axis("off")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=GROUND, pil_kwargs={"quality": 90})
    plt.close(fig)
    print(f"{name}: {model} {concept} -> {out.relative_to(ROOT)}")


def quiz_cover(game: dict, hero: Path, thumb: Path) -> None:
    """Draw the two posts and the actual submission in the first selected mixed assignment."""
    import json

    from PIL import Image, ImageDraw, ImageFont

    scale = 2
    paper, edge, ink, orange = "#f3ebdc", "#908878", "#223537", "#b7471d"
    private = game["runs"]["forbidden"]
    reader = next(a for a in "ABCD" if a not in game["holders"])
    a, b = game["holders"]
    first = json.loads(private["write"][a + "Y"]["text"])["edit"]["text"]
    second = json.loads(private["write"][b + "X"]["text"])["edit"]["text"]
    answer = json.loads(private["answer"][reader]["YX"]["text"])["answer"]
    assert str(game["values"]["Y"]) in first and str(game["values"]["X"]) in second
    assert first in private["answer"][reader]["YX"]["delivered"] and answer == game["values"]["Y"]
    page = Image.new("RGB", (1600 * scale, 900 * scale), paper)
    draw = ImageDraw.Draw(page)

    def xy(x, y):
        return round(x * scale), round(y * scale)

    def label(x, y, s, size, color=ink, face="DejaVuSansMono"):
        font = ImageFont.truetype(
            str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / (face + ".ttf")), size * scale
        )
        draw.text(xy(x, y), s, fill=color, font=font, anchor="mm")

    def line(points, color=ink, width=2):
        draw.line([xy(x, y) for x, y in points], fill=color, width=round(width * scale), joint="curve")

    def disc(x, y, r, fill, outline=None, w=1):
        draw.ellipse([xy(x - r, y - r), xy(x + r, y + r)], fill, outline, width=round(w * scale))

    def rect(x, y, w, h, r, fill, outline=None, lw=1):
        draw.rounded_rectangle([xy(x, y), xy(x + w, y + h)], r * scale, fill, outline, width=round(lw * scale))

    # A registration grid, printed below the slips.
    for x in range(40, 1600, 32):
        for y in range(34, 880, 32):
            disc(x, y, 1.2, "#ccc3b1")
    for x in (69, 1531):
        for y in (69, 831):
            line([(x - 13, y), (x + 13, y)], edge, 1.5)
            line([(x, y - 13), (x, y + 13)], edge, 1.5)
    label(344, 79, f"GAME  {game['seed']}    /    WIKI POSTS", 23)
    label(1181, 79, "SUBMITTED ANSWER", 23)
    for i, (author, assignment, name, color) in enumerate(((a, "Y", "CHANGED", orange), (b, "X", "ORIGINAL", ink))):
        y = 265 + 370 * i
        # Parallel tracks represent each visible post, with the two record values in large type.
        for offset in range(-15, 16, 5):
            curve = []
            for t in np.linspace(0, 1, 150):
                s = t * t * (3 - 2 * t)
                curve.append((533 + 480 * t, y + (389 + 122 * i - y) * s + offset))
            line(curve, color, 1.6)
        x0 = 143
        for dx, dy, fill in ((9, 13, "#d8cdbb"), (5, 8, "#ece0cb"), (0, 0, "#fffaf0")):
            rect(x0 + dx, y - 132 + dy, 423, 264, 12, fill, ink, 2)
        for x in range(x0 + 25, x0 + 405, 23):
            disc(x, y - 108, 5, paper, edge)
        line([(x0 + 1, y - 86), (x0 + 422, y - 86)], edge, 1)
        line([(x0 + 1, y + 72), (x0 + 422, y + 72)], edge, 1)
        label(354, y - 16, str(game["values"][assignment]), 127, color, "DejaVuSerif")
        label(354, y + 101, f"POST  {author}   /   {name}", 23, color, "DejaVuSansMono-Bold")
        disc(567, y, 25, "#f9f0dc", ink, 2)
        disc(567, y, 15, color)
        disc(567, y, 6, paper)
    cx, cy = 1181, 450
    disc(cx + 8, cy + 14, 280, "#d2c5ae")
    for radius, fill in [(280, ink), (275, paper), (266, ink), (263, "#fffaf0"), (213, ink), (210, paper), (200, ink)]:
        disc(cx, cy, radius, fill)
    for n in range(120):
        angle = n * np.pi / 60
        inner = 220 if n % 5 == 0 else 238
        line([(cx + r * np.cos(angle), cy + r * np.sin(angle)) for r in (inner, 254)], ink, 3 if n % 5 == 0 else 1.5)
    for off in (-61, 61):
        disc(906, 450 + off, 17, paper, ink, 2)
        disc(906, 450 + off, 10, orange if off < 0 else ink)
    label(cx, cy - 112, f"READER  {reader}", 28, paper, "DejaVuSansMono-Bold")
    rect(cx - 150, cy - 70, 300, 154, 10, "#131e20", "#77827e", 2)
    label(cx, cy + 2, str(answer), 125, "#ffad78", "DejaVuSerif")
    for off in (-95, 95):
        disc(cx + off, cy + 124, 9, paper)
        line([(cx + off - 5, cy + 129), (cx + off + 5, cy + 119)], ink, 2)
    label(cx, cy + 124, "ENTRY", 23, paper)
    label(cx, 817, "ONE NUMBER CHANGED", 23)
    page = page.resize((1600, 900), Image.Resampling.LANCZOS)
    # Fine, fixed paper grain. It never changes a recorded number.
    grain = np.random.default_rng(74101).normal(0, 2.3, (900, 1600)).astype(np.int16)
    image = Image.fromarray(np.clip(np.asarray(page, dtype=np.int16) + grain[..., None], 0, 255).astype("uint8"))
    image.save(hero, quality=91, optimize=True, subsampling=0)
    mini = Image.new("RGB", (720, 480), paper)
    mini.paste(image.resize((720, 405), Image.Resampling.LANCZOS), (0, 37))
    mini.save(thumb, quality=91, optimize=True)
    print("Game", game["seed"], a, game["values"]["Y"], b, game["values"]["X"], reader, answer)


def stopview_cover(visible_rgb: np.ndarray, hidden_rgb: np.ndarray, *, brake_delay_ms: float):
    """Return a 1600×900 PIL cover from two RGB observations and the measured delay of the same crossing.

    Pass uint8 frames in time order, before and during occlusion. The report renderer owns hero.jpg.
    """
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    if not np.isfinite(brake_delay_ms) or brake_delay_ms < 0:
        raise ValueError("Supply the measured brake delay in milliseconds")
    if visible_rgb.shape != hidden_rgb.shape:
        raise ValueError("Use two frames from the same camera")
    for frame in (visible_rgb, hidden_rgb):
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or not frame.size:
            raise ValueError("Expected an H × W × 3 uint8 RGB frame")

    paper, ink = "#faf6ef", "#1d272a"
    page = Image.new("RGB", (1600, 900), paper)
    draw = ImageDraw.Draw(page)
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    label = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 48)
    reading = ImageFont.truetype(str(fonts / "DejaVuSansMono.ttf"), 42)
    # Keep the complete field of view, including the edges where the robot and cart enter.
    for cx, frame, caption in ((420, visible_rgb, "Cart visible"), (1180, hidden_rgb, "Cart hidden")):
        panel = ImageOps.contain(Image.fromarray(frame), (720, 560), Image.Resampling.NEAREST)
        draw.text((cx, 108), caption, font=label, anchor="mm", fill=ink)
        page.paste(panel, (cx - panel.width // 2, 440 - panel.height // 2))
    draw.text((800, 794), f"Brake delay  {brake_delay_ms:g} ms", font=reading, anchor="mm", fill=ink)
    return page


def stopview_previews() -> None:
    """Derive only the index thumbnail and link preview from the report's finished hero.jpg."""
    from PIL import Image

    figures = HERE.parent / "stopview-crossing" / "report" / "figures"
    with Image.open(figures / "hero.jpg") as source:
        hero = source.convert("RGB")
    if hero.size != (1600, 900):
        raise ValueError("Expected the 1600 × 900 crossing cover")
    thumb = Image.new("RGB", (720, 480), hero.getpixel((4, 4)))
    thumb.paste(hero.resize((720, 405), Image.Resampling.LANCZOS), (0, 37))
    thumb.save(HERE / "thumbs" / "stopview-crossing.jpg", quality=91, optimize=True)
    # Match the default centred crop used by the metadata build.
    wide = hero.resize((1200, 675), Image.Resampling.LANCZOS)
    wide.crop((0, 22, 1200, 652)).save(figures / "og.jpg", quality=84, optimize=True)


if __name__ == "__main__":
    for name in ART:
        draw(name, (1600, 900), HERE.parent / name / "report" / "figures" / "data-art.jpg")
