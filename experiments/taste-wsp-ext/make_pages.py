"""Pages for taste-wsp-ext: GOV.UK pages from Episode 5's generator, each clean and with one brand rule broken page-wide.

The rule is GOV-TYPE ("font size is a point on the large-screen type scale: 80, 48, 36, 27, 24, 19, 16 px"). The
broken copy multiplies every inline font size and line height by 0.55, so 19 px body text becomes 10 px and no size
stays on the scale (80->44, 48->26, 36->20, 27->15, 24->13, 19->10, 16->9). Episode 5's checker then reads both
copies in Chromium and must find GOV-TYPE failures on every broken page and none on its clean twin; any page where it
does not is reported (none are expected).

Writes, under OUT (default ~/Code/ext/runs/taste-wsp-ext/pages):
  images/<id>.png   first screen at 1440 x 900, the resolution of Taste's task
and, in the repo, data/pages.jsonl: id, site, split, condition, recipe seed, checker failures per rule.

    uv run --no-project --with playwright==1.59.0 python experiments/taste-wsp-ext/make_pages.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "brand-spec"))

from checker import check  # noqa: E402  (Episode 5's checker)
from common import load_spec  # noqa: E402
from pages import make_page, random_recipe  # noqa: E402
from render import extract_pages  # noqa: E402

N_SITES = {"fit": 64, "val": 16, "test": 40}
SCALE = 0.55
SEED = 20261214


def shrink(html: str, k: float = SCALE) -> str:
    """Scale every px font-size and line-height in the page (inline styles and the head stylesheet)."""

    def sub(m: re.Match) -> str:
        return f"{m.group(1)}:{max(1, round(float(m.group(2)) * k))}px"

    return re.sub(r"(font-size|line-height):\s*([0-9.]+)px", sub, html)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "Code/ext/runs/taste-wsp-ext/pages"))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    r = random.Random(SEED)
    rows, pages = [], []
    k = 0
    for split, n in N_SITES.items():
        for _ in range(n):
            k += 1
            seed = r.randrange(10**9)
            site = f"s{k:03d}"
            clean = make_page(f"{site}-clean", random_recipe("govuk", seed))
            small = dict(clean, id=f"{site}-small", html=shrink(clean["html"]))
            for p, cond in ((clean, "clean"), (small, "small_type")):
                pages.append(p)
                rows.append({"id": p["id"], "site": site, "split": split, "condition": cond, "recipe_seed": seed})

    # Episode 5's checker on both copies (1280 px, its own viewport).
    spec = load_spec("govuk")
    facts = {f["id"]: f for f in extract_pages(pages)}
    for row in rows:
        proof = check(spec, facts[row["id"]])
        fails = Counter(c["rule"] for c in proof["failures"])
        row["checker_failures"] = dict(sorted(fails.items()))
        row["gov_type_fail"] = fails.get("GOV-TYPE", 0)
        row["gov_type_checks"] = sum(c["rule"] == "GOV-TYPE" for c in proof["checks"])

    # Screenshots: first screen at 1440 x 900.
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        for p in pages:
            f = Path(tmp) / f"{p['id']}.html"
            f.write_text(p["html"], encoding="utf-8")
            page.goto(f.as_uri())
            page.screenshot(path=str(out / "images" / f"{p['id']}.png"))
        browser.close()

    data = HERE / "data"
    data.mkdir(exist_ok=True)
    with (data / "pages.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    bad = [
        x["id"]
        for x in rows
        if (x["condition"] == "clean" and x["gov_type_fail"])
        or (x["condition"] == "small_type" and not x["gov_type_fail"])
    ]
    by = Counter((x["condition"], bool(x["gov_type_fail"])) for x in rows)
    print(f"{len(rows)} pages; GOV-TYPE failing by condition: {dict(by)}; label mismatches: {bad}")


if __name__ == "__main__":
    main()
