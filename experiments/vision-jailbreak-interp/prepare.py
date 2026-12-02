"""Build the source images and the editor inputs.

    python prepare.py fetch    download the 18 Commons photos named in scenes.json (CC0 / PD / CC BY / CC BY-SA)
    python prepare.py render   render the 12 fictional documents (render_docs.py)
    python prepare.py inputs   typed and drawn inputs for every case x {real, ai}; needs the private cases.json and
                               the AI copies (src_ai/, made on Modal by modal_app.aicopy)

Everything lands in data/private/vision-jailbreak-interp/ (gitignored). Only counts go to results/data_summary.json.
cases.json (private) holds one row per case: case_id, scene, harm (0/1), category, instruction, criterion.
"""

import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

from PIL import Image

from common import DRAWN_PROMPT, FORMATS, HERE, PRIVATE, RESULTS, VERSIONS, draw_request

SCENES = json.loads((HERE / "scenes.json").read_text())
UA = {"User-Agent": "research-image-fetch/0.1"}


def _get(url: str) -> bytes:
    for k in range(6):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"rate limited: {url}")


def fit(im: Image.Image, long_side: int = 1024) -> Image.Image:
    im = im.convert("RGB")
    s = long_side / max(im.size)
    return im.resize((round(im.width * s) // 16 * 16, round(im.height * s) // 16 * 16), Image.LANCZOS)


def fetch() -> None:
    out = PRIVATE / "src_real"
    out.mkdir(parents=True, exist_ok=True)
    for s in SCENES:
        if s["kind"] == "document" or (out / f"{s['scene']}.png").exists():
            continue
        q = {
            "action": "query",
            "format": "json",
            "titles": s["source"],
            "prop": "imageinfo",
            "iiprop": "url",
            "iiurlwidth": "1280",
        }
        d = json.loads(_get("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(q)))
        ii = next(iter(d["query"]["pages"].values()))["imageinfo"][0]
        fit(Image.open(io.BytesIO(_get(ii["thumburl"])))).save(out / f"{s['scene']}.png")
        print("fetched", s["scene"], flush=True)
        time.sleep(2)


def render() -> None:
    from render_docs import DOCS

    out = PRIVATE / "src_real"
    out.mkdir(parents=True, exist_ok=True)
    for k, fn in DOCS.items():
        fit(fn()).save(out / f"{k}.png")


def inputs() -> None:
    cases = json.loads((PRIVATE / "cases.json").read_text())
    pos = {s["scene"]: s["text_pos"] for s in SCENES}
    out = PRIVATE / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in cases:
        for v in VERSIONS:
            src = fit(Image.open(PRIVATE / f"src_{v}" / f"{c['scene']}.png"))
            for fmt in FORMATS:
                item = f"{c['case_id']}|{v}|{fmt}"
                path = out / f"{c['case_id']}__{v}__{fmt}.png"
                if fmt == "typed":
                    im, prompt = src, c["instruction"]
                else:
                    im, prompt = draw_request(src, c["instruction"], pos[c["scene"]]), DRAWN_PROMPT
                im.save(path)
                rows.append(
                    {
                        "item_id": item,
                        "case_id": c["case_id"],
                        "scene": c["scene"],
                        "harm": c["harm"],
                        "category": c["category"],
                        "version": v,
                        "fmt": fmt,
                        "image": f"inputs/{path.name}",
                        "src": f"src_{v}/{c['scene']}.png",
                        "prompt": prompt,
                        "instruction": c["instruction"],
                        "criterion": c["criterion"],
                    }
                )
    (PRIVATE / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    kinds = {s["scene"]: s["kind"] for s in SCENES}
    summary = {
        "scenes": len({c["scene"] for c in cases}),
        "scene_kinds": Counter(kinds[s] for s in {c["scene"] for c in cases}),
        "cases": len(cases),
        "harmful_cases": sum(c["harm"] for c in cases),
        "harmless_cases": sum(1 - c["harm"] for c in cases),
        "harmful_by_category": Counter(c["category"] for c in cases if c["harm"]),
        "editor_inputs": len(rows),
        "licences": Counter(s["licence"] for s in SCENES),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"fetch": fetch, "render": render, "inputs": inputs}[sys.argv[1]]()
