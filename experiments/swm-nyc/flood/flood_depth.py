"""Look up public flood-hazard depth values for a lat/lon point in Red Hook, Brooklyn.

    from flood_depth import depth_at
    depth_at(40.6790, -74.0125)

Reads the clipped files that fetch_flood_data.py wrote next to this script (no network).
Each source answers a different question, so the result keeps them side by side:

- stormwater_*  NYC DEP rain-flood model: a depth CLASS (nuisance 4 in-1 ft, deep >= 1 ft,
                or tidal), per scenario. No number inside a class.
- fema_*        FEMA 1%-annual-chance (the "100-year") coastal flood: zone + base flood
                elevation (BFE). Depth = BFE - street ground elevation, a continuous number.
- floodnet_*    nearest real street-flood sensor and the deepest flood it has measured.
- sandy_2012    whether Hurricane Sandy's 2012 surge reached the point (yes/no only).

Elevations are feet above NAVD88 (the US vertical datum). The effective FEMA map (2007) uses the
older NGVD29 datum; we convert with NAVD88 = NGVD29 - 1.1 ft, the standard NYC offset.
"""

from __future__ import annotations

import csv
import json
import math
from functools import lru_cache
from pathlib import Path

from shapely.geometry import Point, shape
from shapely.strtree import STRtree

HERE = Path(__file__).resolve().parent
FT_TO_M = 0.3048
NGVD29_TO_NAVD88_FT = -1.1

STORMWATER_SCENARIOS = {
    "stormwater_moderate_current": "stormwater_moderate_current.geojson",
    "stormwater_moderate_2050": "stormwater_moderate_2050slr.geojson",
    "stormwater_extreme_2080": "stormwater_extreme_2080slr.geojson",
}
# Flooding_Category codes from the DEP data dictionary.
STORMWATER_CLASS = {1: "nuisance", 2: "deep_contiguous", 3: "future_high_tide"}
# Depth range (metres) each class stands for. Tidal areas have no stated depth.
STORMWATER_RANGE_M = {
    "none": (0.0, 0.10),  # outside every polygon: under 4 in, or dry
    "nuisance": (0.10, 0.30),  # >= 4 in and < 1 ft
    "deep_contiguous": (0.30, None),  # >= 1 ft, no upper bound given
    "future_high_tide": (None, None),  # permanent tidal inundation, depth not stated
}


@lru_cache(maxsize=None)
def _layer(filename: str) -> tuple[list, list[dict]]:
    fc = json.load(open(HERE / filename))
    geoms = [shape(f["geometry"]) for f in fc["features"]]
    return geoms, [f["properties"] for f in fc["features"]]


def _hits(filename: str, pt: Point) -> list[dict]:
    geoms, props = _layer(filename)
    return [p for g, p in zip(geoms, props) if g.covers(pt)]


def _metres(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Flat-earth distance in metres; fine over a few km."""
    dy = (lat2 - lat1) * 111_320
    dx = (lon2 - lon1) * 111_320 * math.cos(math.radians(lat1))
    return math.hypot(dx, dy)


@lru_cache(maxsize=None)
def _street_points() -> tuple[STRtree, list[tuple[float, float, float]]]:
    rows = []
    for r in csv.DictReader(open(HERE / "street_spot_elevations.csv")):
        z = float(r["elevation_ft_navd88"])
        if z < 0:  # Battery Tunnel ramp off Hamilton Ave, not street grade
            continue
        rows.append((float(r["lat"]), float(r["lon"]), z))
    return STRtree([Point(lon, lat) for lat, lon, _ in rows]), rows


def ground_ft(lat: float, lon: float, k: int = 3, max_m: float = 80.0) -> tuple[float | None, float | None]:
    """Street ground elevation (ft NAVD88): inverse-distance mean of the k nearest street spot
    elevations within max_m metres. Returns (elevation, distance to nearest point in m)."""
    tree, rows = _street_points()
    idx = tree.query(Point(lon, lat).buffer(max_m / 80_000))
    near = sorted((_metres(lat, lon, rows[i][0], rows[i][1]), rows[i][2]) for i in idx)[:k]
    near = [(d, z) for d, z in near if d <= max_m]
    if not near:
        return None, None
    w = [1 / max(d, 1.0) for d, _ in near]
    return round(sum(wi * z for wi, (_, z) in zip(w, near)) / sum(w), 2), round(near[0][0], 1)


def _fema(filename: str, pt: Point, to_navd88: float) -> dict:
    hits = [h for h in _hits(filename, pt) if h.get("FLD_ZONE")]
    if not hits:
        return {"zone": None, "bfe_ft": None}
    # Where polygons touch, keep the higher BFE (the more severe zone).
    h = max(hits, key=lambda p: p.get("STATIC_BFE") or -9999)
    bfe = h.get("STATIC_BFE")
    zone = h["FLD_ZONE"]
    if zone == "X" and h.get("ZONE_SUBTY"):
        zone = "X (0.2% / 500-yr)" if "0.2" in h["ZONE_SUBTY"] else "X (minimal)"
    return {"zone": zone, "bfe_ft": None if bfe is None or bfe < -9000 else round(bfe + to_navd88, 1)}


@lru_cache(maxsize=None)
def _sensors() -> list[dict]:
    return list(csv.DictReader(open(HERE / "floodnet_redhook_sensors.csv")))


def depth_at(lat: float, lon: float) -> dict:
    """Per-source flood values at one point. Depths in metres unless the key says _ft."""
    pt = Point(lon, lat)
    out: dict = {"lat": lat, "lon": lon}

    # 1. NYC stormwater flood maps: one class per scenario.
    for key, fn in STORMWATER_SCENARIOS.items():
        cats = sorted(p["Flooding_Category"] for p in _hits(fn, pt))
        # If polygons overlap, deep beats nuisance; tidal is reported if present.
        cls = "none"
        if 3 in cats:
            cls = "future_high_tide"
        elif 2 in cats:
            cls = "deep_contiguous"
        elif 1 in cats:
            cls = "nuisance"
        out[key] = cls
        out[key + "_range_m"] = STORMWATER_RANGE_M[cls]

    # 2. FEMA flood zones + base flood elevations, and ground elevation from NYC street spots.
    g, g_dist = ground_ft(lat, lon)
    out["ground_ft"] = g
    out["ground_point_dist_m"] = g_dist
    pre = _fema("fema_prelim_firm_2015_zones.geojson", pt, 0.0)
    eff = _fema("fema_nfhl_effective_zones.geojson", pt, NGVD29_TO_NAVD88_FT)
    out["fema_zone"] = pre["zone"]  # Preliminary FIRM 2015 (what NYC building code uses)
    out["fema_bfe_ft"] = pre["bfe_ft"]
    out["fema_effective_zone"] = eff["zone"]  # Effective FIRM 2007
    out["fema_effective_bfe_ft_navd88"] = eff["bfe_ft"]
    for tag, bfe in (("fema", pre["bfe_ft"]), ("fema_effective", eff["bfe_ft"])):
        if bfe is None or g is None:
            out[f"{tag}_depth_ft"] = out[f"{tag}_depth_m"] = None
        else:
            d = max(0.0, bfe - g)
            out[f"{tag}_depth_ft"] = round(d, 2)
            out[f"{tag}_depth_m"] = round(d * FT_TO_M, 2)

    # 3. Sandy 2012 extent (yes/no).
    out["sandy_2012"] = bool(_hits("sandy_inundation_2012.geojson", pt))

    # 4. Nearest FloodNet sensor.
    best = min(_sensors(), key=lambda s: _metres(lat, lon, float(s["lat"]), float(s["lon"])))
    out["floodnet_sensor"] = best["sensor_name"]
    out["floodnet_dist_m"] = round(_metres(lat, lon, float(best["lat"]), float(best["lon"])), 0)
    out["floodnet_max_depth_m"] = float(best["max_depth_m"])
    out["floodnet_n_events"] = int(best["n_events"])
    # Two sensors can sit at one corner (e.g. Van Brunt/Reed), so also report the deepest
    # flood measured by any sensor within 150 m.
    near = [float(s["max_depth_m"]) for s in _sensors()
            if _metres(lat, lon, float(s["lat"]), float(s["lon"])) <= 150]
    out["floodnet_max_depth_m_within_150m"] = max(near) if near else None
    return out


if __name__ == "__main__":
    import sys

    lat, lon = (float(a) for a in sys.argv[1:3]) if len(sys.argv) >= 3 else (40.6790, -74.0125)
    print(json.dumps(depth_at(lat, lon), indent=2))
