"""Mapillary coverage check for candidate NYC areas (metadata only, via the official API).

Usage: .venv/bin/python experiments/swm-nyc/mapillary_coverage.py
Writes data/coverage_<area>.jsonl (one image's metadata per line) and prints a summary.
The token is read from .env (MAPILLARY_ACCESS_TOKEN) and never printed.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import statistics
import sys
import time
from collections import Counter, defaultdict

import requests

HERE = pathlib.Path(__file__).parent
ENV_FILE = pathlib.Path(os.environ.get("SWM_ENV_FILE", HERE.parents[1] / ".env"))  # repo .env by default
FIELDS = (
    "id,captured_at,geometry,computed_geometry,compass_angle,computed_compass_angle,"
    "sequence,camera_type,is_pano,width,height,make,model,creator,quality_score"
)
# ~1 km x 1 km boxes (lon_min, lat_min, lon_max, lat_max)
AREAS = {
    "red_hook": (-74.0170, 40.6730, -74.0050, 40.6820),
    "fidi": (-74.0150, 40.7020, -74.0030, 40.7110),
}


def token() -> str:
    for env in (ENV_FILE,):
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("MAPILLARY_ACCESS_TOKEN="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("MAPILLARY_ACCESS_TOKEN missing")


def fetch_box(bbox, tok, depth=0):
    """Query one bbox; split into 4 if the 2000-result cap is hit."""
    r = requests.get(
        "https://graph.mapillary.com/images",
        params={"access_token": tok, "bbox": ",".join(f"{x:.6f}" for x in bbox), "fields": FIELDS, "limit": 2000},
        timeout=90,
    )
    if r.status_code != 200:
        print("HTTP", r.status_code, r.text[:200].replace(tok, "***"))
        return []
    data = r.json().get("data", [])
    if len(data) >= 2000 and depth < 5:
        x0, y0, x1, y1 = bbox
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        out = []
        for b in ((x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)):
            out += fetch_box(b, tok, depth + 1)
            time.sleep(0.2)
        return out
    return data


def hav(a, b):
    (lon1, lat1), (lon2, lat2) = a, b
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371000 * 2 * math.asin(math.sqrt(h))


def year(i):
    return time.gmtime(i["captured_at"] / 1000).tm_year


def summarise(name, imgs):
    persp = [i for i in imgs if not i.get("is_pano")]
    seqs = defaultdict(list)
    for i in persp:
        seqs[i.get("sequence")].append(i)
    spacings, seq_lens, good = [], [], []
    for sid, s in seqs.items():
        s.sort(key=lambda i: i["captured_at"])
        seq_lens.append(len(s))
        d = [hav(a["geometry"]["coordinates"], b["geometry"]["coordinates"]) for a, b in zip(s, s[1:])]
        spacings += d
        if len(s) >= 15 and d and 3 <= statistics.median(d) <= 20:
            good.append(sid)
    sfm = sum(1 for i in persp if i.get("computed_geometry"))
    landscape = sum(1 for i in persp if (i.get("width") or 0) > (i.get("height") or 0))
    cells = defaultdict(set)  # ~25 m cells -> capture years (cross-temporal pairing)
    for i in persp:
        lon, lat = i["geometry"]["coordinates"]
        cells[(round(lat / 0.000225), round(lon / 0.0003))].add(year(i))
    return {
        "area": name,
        "images": len(imgs),
        "perspective": len(persp),
        "pano": len(imgs) - len(persp),
        "years": dict(sorted(Counter(year(i) for i in imgs).items())),
        "sequences": len(seqs),
        "seq_len_median": statistics.median(seq_lens) if seq_lens else 0,
        "spacing_m_median": round(statistics.median(spacings), 1) if spacings else None,
        "frac_spacing_3_20m": round(sum(3 <= d <= 20 for d in spacings) / max(len(spacings), 1), 2),
        "usable_sequences": len(good),
        "usable_sequence_images": sum(len(seqs[s]) for s in good),
        "frac_sfm_computed_geometry": round(sfm / max(len(persp), 1), 2),
        "frac_landscape": round(landscape / max(len(persp), 1), 2),
        "cells_25m": len(cells),
        "cells_with_2plus_years": sum(len(v) >= 2 for v in cells.values()),
        "camera_types": dict(Counter(i.get("camera_type") for i in imgs)),
        "top_cameras": Counter(f"{i.get('make')}/{i.get('model')}" for i in persp).most_common(5),
    }


def main():
    tok = token()
    out_dir = HERE / "data"
    out_dir.mkdir(exist_ok=True)
    summaries = []
    for name, bbox in AREAS.items():
        imgs = list({i["id"]: i for i in fetch_box(bbox, tok)}.values())
        with open(out_dir / f"coverage_{name}.jsonl", "w") as f:
            f.writelines(json.dumps(i) + "\n" for i in imgs)
        s = summarise(name, imgs)
        summaries.append(s)
        print(json.dumps(s, indent=1))
    (out_dir / "coverage_summary.json").write_text(json.dumps(summaries, indent=1))


if __name__ == "__main__":
    main()
