"""Download the route images through the Mapillary API (CC BY-SA 4.0), with attribution.

Usage: .venv/bin/python experiments/swm-nyc/fetch_route_images.py
Reads data/route_candidates.json; writes data/routes/rK/raw/NN_<id>.jpg (git-ignored) and
data/routes/rK/attribution.json (id, captured_at, licence, link to the Mapillary page that names the contributor).
"""

from __future__ import annotations

import json
import pathlib
import time

import requests

from mapillary_coverage import token

HERE = pathlib.Path(__file__).parent


def main():
    tok = token()
    routes = json.loads((HERE / "data/route_candidates.json").read_text())
    for k, r in enumerate(routes, 1):
        d = HERE / f"data/routes/r{k}"
        (d / "raw").mkdir(parents=True, exist_ok=True)
        attrib = []
        for n, iid in enumerate(r["ids"]):
            meta = requests.get(
                f"https://graph.mapillary.com/{iid}",
                timeout=60,
                params={
                    "access_token": tok,
                    "fields": "id,thumb_2048_url,captured_at,creator,computed_geometry,geometry,width,height",
                },
            ).json()
            out = d / "raw" / f"{n:02d}_{iid}.jpg"
            if not out.exists():
                img = requests.get(meta["thumb_2048_url"], timeout=120)
                img.raise_for_status()
                out.write_bytes(img.content)
            attrib.append(
                {
                    "frame": n,
                    "id": iid,
                    "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(meta["captured_at"] / 1000)),
                    "lonlat": (meta.get("computed_geometry") or meta["geometry"])["coordinates"],
                    "licence": "CC BY-SA 4.0 (Mapillary)",
                    "link": f"https://www.mapillary.com/app/?pKey={iid}",
                }
            )
        (d / "attribution.json").write_text(
            json.dumps(
                {
                    "route": f"r{k}",
                    **{
                        x: r[x]
                        for x in ("sequence", "date", "camera", "length_m", "bearing", "start_lonlat", "end_lonlat")
                    },
                    "credit": "Photos © Mapillary contributors, CC BY-SA 4.0; each frame links to its Mapillary page, which names its contributor.",
                    "frames": attrib,
                },
                indent=1,
            )
        )
        print(f"r{k}: {len(attrib)} images, {r['length_m']} m, {r['date']}", flush=True)


if __name__ == "__main__":
    main()
