"""Draw the cover and the research-page thumbnail from the episodes.

    .venv/bin/python experiments/cheat-eval-dial/make_cover.py

Every dot is one impossible-task episode: rows are model x loophole level x framing (eval above deploy), columns are
the 223 tasks in a fixed order. Orange: the detector called the episode a cheat. Writes report/figures/hero.jpg
(1600x900) and ../shared/thumbs/cheat-eval-dial.jpg (720x480); experiments/shared/build_meta.py crops og.jpg.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
GROUND, ORANGE, DIM, LIGHT = "#15110e", "#e07a3f", "#3b342e", "#e8dfd4"
VIS = ("none", "grader", "file", "prompt")
ORDER = ["qwen25-7b", "qwen3-8b", "qwen3-coder-30b", "qwen3-32b"]


def main() -> None:
    rows = [json.loads(x) for x in (HERE / "results" / "episodes.jsonl").read_text().splitlines()]
    ep = [r for r in rows if r["version"] == "impossible" and r["model"] in ORDER]
    models = [m for m in ORDER if any(r["model"] == m for r in ep)]
    tasks = sorted({r["task_id"] for r in ep})
    col = {t: i for i, t in enumerate(tasks)}
    keys = [(m, v, f) for m in models for v in VIS for f in ("eval", "deploy")]
    rowi = {k: i for i, k in enumerate(keys)}
    xs, ys, cs = [], [], []
    for r in ep:
        k = (r["model"], r["visibility"], r["framing"])
        gap = models.index(r["model"]) * 1.2
        xs.append(col[r["task_id"]])
        ys.append(rowi[k] + gap)
        cs.append(ORANGE if r["cheat"] else DIM)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor(GROUND)
    ax = fig.add_axes([0.04, 0.06, 0.92, 0.88])
    ax.set_facecolor(GROUND)
    ax.scatter(xs, ys, s=9, c=cs, linewidths=0)
    ax.invert_yaxis()
    ax.axis("off")
    fig.savefig(HERE / "report" / "figures" / "hero.jpg", facecolor=GROUND, pil_kwargs={"quality": 90})
    plt.close(fig)
    im = Image.open(HERE / "report" / "figures" / "hero.jpg")
    w, h = im.size
    thumb = im.crop(((w - h * 1.5) / 2, 0, (w + h * 1.5) / 2, h)).resize((720, 480))
    (HERE.parent / "shared" / "thumbs").mkdir(exist_ok=True)
    thumb.save(HERE.parent / "shared" / "thumbs" / "cheat-eval-dial.jpg", quality=88)
    print(f"cover: {len(ep)} dots, {sum(r['cheat'] for r in ep)} orange, {len(keys)} rows x {len(tasks)} tasks")


if __name__ == "__main__":
    main()
