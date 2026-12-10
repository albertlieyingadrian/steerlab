"""Draw the note's cover, share image and thumbnail from results/falcon-h1@mine/evals.json.

python make_cover.py   # -> report/figures/hero.jpg, og.jpg, ../shared/thumbs/jspace-repro.jpg
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"
RUN = HERE / "results" / "falcon-h1@mine" / "evals.json"
EMBER = LinearSegmentedColormap.from_list("ember", ["#15110e", "#3a2a20", "#8a4a26", "#e07a3f", "#f2b48e"])


def grid(kind: str, items: list[dict]) -> np.ndarray:
    """[layers, concepts] brightness, last layer on top: 1 at rank 1, 0 at rank 1,000 or worse."""
    cols = []
    for it in items:
        ranks = it["ranks"][kind]
        cols.append([ranks[k] for k in sorted(ranks, key=int)] if isinstance(ranks, dict) else ranks)
    r = np.array(cols, dtype=float).T[::-1]
    return np.clip(1 - np.log10(r) / 3, 0, 1)


def main() -> None:
    sets = json.loads(RUN.read_text())["sets"]
    items = [it for recs in sets.values() for rec in recs for it in rec["intermediates"] if "ranks" in it]
    logit, jac = grid("logit", items), grid("jlens", items)
    order = np.argsort(-(jac.sum(0) + logit.sum(0)))  # one order for both panels: concepts either lens reads best first
    print(
        f"cover: {len(items)} concepts x {jac.shape[0]} layers; mean brightness {logit.mean():.3f} vs {jac.mean():.3f}"
    )
    fig = plt.figure(figsize=(16, 9), facecolor="#15110e")
    for a, y in ((logit, 0.51), (jac, 0.0)):
        ax = fig.add_axes((0, y, 1, 0.49))
        ax.imshow(a[:, order], aspect="auto", cmap=EMBER, interpolation="nearest", vmin=0, vmax=1)
        ax.axis("off")
    fig.savefig(FIG / "hero.jpg", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(FIG / "hero.jpg").convert("RGB")
    im.resize((1200, 675)).crop((0, 22, 1200, 652)).save(FIG / "og.jpg", quality=88)
    im.crop((0, 0, 1350, 900)).resize((720, 480)).save(
        HERE.parent / "shared" / "thumbs" / "jspace-repro.jpg", quality=88
    )


if __name__ == "__main__":
    main()
