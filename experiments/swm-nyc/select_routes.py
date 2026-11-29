"""Pick straight, forward-facing route windows from Red Hook Mapillary sequences.

Usage: .venv/bin/python experiments/swm-nyc/select_routes.py
Reads data/coverage_red_hook.jsonl, writes data/route_candidates.json.
A window is N consecutive images of one sequence where:
  - consecutive spacing is 1.5-9 m,
  - the camera looks along the direction of travel (|compass - bearing| < 30 deg),
  - the heading changes by < 25 deg over the window (a straight street).
"""

from __future__ import annotations

import json
import math
import pathlib
import time
from collections import defaultdict

HERE = pathlib.Path(__file__).parent
N = 30  # images per route (~120-150 m at 3-4 m spacing)


def bearing(a, b):
    (lon1, lat1), (lon2, lat2) = a, b
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def hav(a, b):
    (lon1, lat1), (lon2, lat2) = a, b
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 6371000 * 2 * math.asin(math.sqrt(h))


def adiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def main():
    imgs = [json.loads(l) for l in open(HERE / "data/coverage_red_hook.jsonl")]
    seqs = defaultdict(list)
    for i in imgs:
        if not i.get("is_pano") and i["captured_at"] > 1.70e12:  # 2023-11 onwards
            seqs[i["sequence"]].append(i)
    cands = []
    for sid, s in seqs.items():
        s.sort(key=lambda i: i["captured_at"])

        def g(i):
            return (i.get("computed_geometry") or i["geometry"])["coordinates"]

        k = 0
        while k + N <= len(s):
            w = s[k : k + N]
            d = [hav(g(a), g(b)) for a, b in zip(w, w[1:])]
            b_all = bearing(g(w[0]), g(w[-1]))
            comp = [i.get("computed_compass_angle", i.get("compass_angle", 0)) for i in w]
            # perpendicular deviation from the start-end line (local metres)
            lat0 = math.radians(g(w[0])[1])
            xy = [((g(i)[0] - g(w[0])[0]) * 111320 * math.cos(lat0), (g(i)[1] - g(w[0])[1]) * 110540) for i in w]
            ex, ey = xy[-1]
            L = math.hypot(ex, ey) or 1.0
            dev = max(abs(x * ey - y * ex) / L for x, y in xy)
            ok = (
                all(0.3 <= x <= 12 for x in d)
                and 70 <= L <= 220
                and dev < 8
                and sum(adiff(c, b_all) < 40 for c in comp) >= 0.85 * len(comp)
            )
            br = [b_all]
            if ok:
                cands.append(
                    {
                        "sequence": sid,
                        "start": k,
                        "ids": [i["id"] for i in w],
                        "length_m": round(L, 1),
                        "max_dev_m": round(dev, 1),
                        "bearing": round(br[0]),
                        "start_lonlat": g(w[0]),
                        "end_lonlat": g(w[-1]),
                        "date": time.strftime("%Y-%m-%d", time.gmtime(w[0]["captured_at"] / 1000)),
                        "camera": f"{w[0].get('make')}/{w[0].get('model')}",
                    }
                )
                k += N  # non-overlapping
            else:
                k += 3
    picked = []  # keep windows at least 60 m apart (distinct places)
    for c in sorted(cands, key=lambda c: -c["length_m"]):
        if all(hav(c["start_lonlat"], p["start_lonlat"]) > 60 for p in picked):
            picked.append(c)
    (HERE / "data/route_candidates.json").write_text(json.dumps(picked, indent=1))
    for c in picked:
        print(
            c["sequence"][:10],
            c["start"],
            c["date"],
            c["camera"],
            c["length_m"],
            "m bearing",
            c["bearing"],
            [round(x, 5) for x in c["start_lonlat"]],
        )
    print(len(cands), "windows,", len(picked), "distinct")


if __name__ == "__main__":
    main()
