"""Download public flood-hazard data for Red Hook, Brooklyn, clipped to a small bbox.

Run once:  .venv/bin/python experiments/swm-nyc/flood/fetch_flood_data.py
Writes GeoJSON/CSV files next to this script. See SOURCES.md for what each file is.
Needs: requests, shapely, pyproj, pyogrio (pyogrio only for the stormwater geodatabase).
No API keys.
"""

from __future__ import annotations

import csv
import glob
import json
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import requests
import shapely
from pyproj import Transformer
from shapely import force_2d, wkb
from shapely.geometry import box, mapping, shape

HERE = Path(__file__).resolve().parent
# Red Hook study box (lon/lat), padded slightly so points on the edge still hit a polygon.
BBOX = (-74.0170, 40.6730, -74.0050, 40.6820)
PAD = 0.001
CLIP = box(BBOX[0] - PAD, BBOX[1] - PAD, BBOX[2] + PAD, BBOX[3] + PAD)
UA = {"User-Agent": "research-script/0.1"}


def transform(fn, geom):
    """Reproject a shapely geometry with a pyproj transform function."""
    return shapely.transform(geom, lambda xy: np.column_stack(fn(xy[:, 0], xy[:, 1])))


FEMA_EFFECTIVE = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28/query"
FEMA_PRELIM = "https://hazards.fema.gov/arcgis/rest/services/PrelimPending/Prelim_NFHL/MapServer/21/query"
STORMWATER_ZIP = (
    "https://data.cityofnewyork.us/api/views/9i7c-xyvv/files/"
    "6ce7b252-a38c-47ae-a823-680f443227e5?download=true&filename=NYCFloodStormwaterFloodMaps.zip"
)
SOCRATA = "https://data.cityofnewyork.us/resource/{}.json"


def write_fc(name: str, feats: list[dict]) -> None:
    path = HERE / f"{name}.geojson"
    json.dump({"type": "FeatureCollection", "name": name, "features": feats}, open(path, "w"))
    print(f"wrote {path.name}: {len(feats)} features, {path.stat().st_size / 1e3:.0f} kB")


def fema_zones(url: str, name: str) -> None:
    """FEMA flood hazard zone polygons (zone letter + static base flood elevation)."""
    params = {
        "geometry": ",".join(map(str, CLIP.bounds)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "outSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "FLD_ZONE,ZONE_SUBTY,STATIC_BFE,V_DATUM,DFIRM_ID,SFHA_TF",
        "returnGeometry": "true",
        "f": "geojson",
    }
    r = requests.get(url, params=params, headers=UA, timeout=120)
    r.raise_for_status()
    feats = []
    for f in r.json()["features"]:
        g = shape(f["geometry"]).intersection(CLIP)
        if g.is_empty:
            continue
        feats.append({"type": "Feature", "properties": f["properties"], "geometry": mapping(g)})
    write_fc(name, feats)


def stormwater() -> None:
    """NYC DEP Stormwater Flood Maps: 3 categories per scenario (nuisance / deep / tidal)."""
    to2263 = Transformer.from_crs(4326, 2263, always_xy=True)
    to4326 = Transformer.from_crs(2263, 4326, always_xy=True)
    clip_ft = transform(to2263.transform, CLIP)
    names = {
        "Extreme_Flood_3_66": "stormwater_extreme_2080slr",
        "Moderate_Flood_2_13_per_hr_with_2050": "stormwater_moderate_2050slr",
        "Moderate_Flood_2_13_inches_per_hr_with_Current": "stormwater_moderate_current",
    }
    import pyogrio  # imported here so the other sources work without it

    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "sw.zip"
        with requests.get(STORMWATER_ZIP, headers=UA, timeout=600, stream=True) as r:
            r.raise_for_status()
            with open(zpath, "wb") as fh:
                fh.writelines(r.iter_content(1 << 20))
        zipfile.ZipFile(zpath).extractall(tmp)
        for gdb in sorted(glob.glob(f"{tmp}/NYCFloodStormwaterFloodMaps/*/*.gdb")):
            key = next((v for k, v in names.items() if k in gdb), None)
            if key is None:  # the Limited layer uses a compressed format GDAL cannot read
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta, _, geoms, fields = pyogrio.raw.read(gdb, bbox=clip_ft.bounds)
            cat_i = list(meta["fields"]).index("Flooding_Category")
            feats = []
            for i, gb in enumerate(geoms):
                g = force_2d(wkb.loads(gb)).intersection(clip_ft)
                if g.is_empty:
                    continue
                g = transform(to4326.transform, g).simplify(0.000005)
                feats.append(
                    {
                        "type": "Feature",
                        "properties": {"Flooding_Category": int(fields[cat_i][i])},
                        "geometry": mapping(g),
                    }
                )
            write_fc(key, feats)


def socrata(dataset: str, **params) -> list[dict]:
    r = requests.get(SOCRATA.format(dataset), params=params, headers=UA, timeout=120)
    r.raise_for_status()
    return r.json()


def street_elevations() -> None:
    """NYC Planimetrics spot elevations on street centerlines (feat_code 3000), NAVD88 feet."""
    w, s, e, n = CLIP.bounds
    rows = socrata(
        "9uxf-ng6q",
        **{"$where": f"within_box(the_geom, {n}, {w}, {s}, {e}) AND feat_code='3000'", "$limit": 5000},
    )
    path = HERE / "street_spot_elevations.csv"
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["lat", "lon", "elevation_ft_navd88", "source_id"])
        for r in rows:
            lon, lat = r["the_geom"]["coordinates"]
            wr.writerow([round(lat, 6), round(lon, 6), round(float(r["elevation"]), 2), r.get("source_id")])
    print(f"wrote {path.name}: {len(rows)} points")


def floodnet() -> None:
    """FloodNet sensors near Red Hook plus a per-sensor summary of measured flood events."""
    sensors = socrata(
        "kb2e-tjy3",
        **{"$where": "latitude between 40.670 and 40.685 and longitude between -74.020 and -74.000", "$limit": 200},
    )
    ids = ",".join(f"'{s['sensor_id']}'" for s in sensors)
    events = socrata(
        "aq7i-eu5q",
        **{
            "$select": "sensor_id, count(*) as n_events, max(max_depth_inches::number) as max_depth_in, "
            "min(flood_start_time) as first_event, max(flood_start_time) as last_event",
            "$where": f"sensor_id in ({ids})",
            "$group": "sensor_id",
        },
    )
    ev = {e["sensor_id"]: e for e in events}
    path = HERE / "floodnet_redhook_sensors.csv"
    cols = [
        "sensor_id",
        "sensor_name",
        "lat",
        "lon",
        "street_name",
        "date_installed",
        "tidally_influenced",
        "lowest_point_height_delta_inches",
        "n_events",
        "max_depth_in",
        "max_depth_m",
        "first_event",
        "last_event",
    ]
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for s in sensors:
            e = ev.get(s["sensor_id"], {})
            mx = float(e["max_depth_in"]) if e.get("max_depth_in") else 0.0
            wr.writerow(
                {
                    "sensor_id": s["sensor_id"],
                    "sensor_name": s["sensor_name"],
                    "lat": s["latitude"],
                    "lon": s["longitude"],
                    "street_name": s.get("street_name"),
                    "date_installed": s.get("date_installed", "")[:10],
                    "tidally_influenced": s.get("tidally_influenced"),
                    "lowest_point_height_delta_inches": s.get("lowest_point_height_delta_inches"),
                    "n_events": e.get("n_events", 0),
                    "max_depth_in": round(mx, 2),
                    "max_depth_m": round(mx * 0.0254, 3),
                    "first_event": e.get("first_event", "")[:10],
                    "last_event": e.get("last_event", "")[:10],
                }
            )
    print(f"wrote {path.name}: {len(sensors)} sensors")


def sandy() -> None:
    """Hurricane Sandy (2012) inundation extent: in/out only, no depth."""
    w, s, e, n = CLIP.bounds
    poly = f"POLYGON(({w} {s}, {e} {s}, {e} {n}, {w} {n}, {w} {s}))"
    rows = socrata("5xsi-dfpx", **{"$where": f"intersects(the_geom, '{poly}')", "$limit": 50})
    feats = []
    for r in rows:
        g = shape(r["the_geom"]).intersection(CLIP).simplify(0.000005)
        if not g.is_empty:
            feats.append({"type": "Feature", "properties": {"sandy_2012": True}, "geometry": mapping(g)})
    write_fc("sandy_inundation_2012", feats)


if __name__ == "__main__":
    fema_zones(FEMA_EFFECTIVE, "fema_nfhl_effective_zones")
    fema_zones(FEMA_PRELIM, "fema_prelim_firm_2015_zones")
    street_elevations()
    floodnet()
    sandy()
    stormwater()
