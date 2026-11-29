# Flood-depth sources for Red Hook, Brooklyn

Study box: lon -74.0170 to -74.0050, lat 40.6730 to 40.6820. Every file here is clipped to that box plus about 100 m of padding.
Retrieved 2026-11-29. `fetch_flood_data.py` rebuilds every file, with no API keys. `flood_depth.py` answers lookups offline.

Heights are in feet above NAVD88, the US vertical datum, unless noted. 1 ft = 0.3048 m.

## 1. NYC Stormwater Flood Maps (NYC DEP)

- **Files:** `stormwater_moderate_current.geojson`, `stormwater_moderate_2050slr.geojson`, `stormwater_extreme_2080slr.geojson`
- **Dataset:** NYC Open Data `9i7c-xyvv` ("NYC Stormwater Flood Maps", file download `NYCFloodStormwaterFloodMaps.zip`, Esri file geodatabases in EPSG:2263). https://data.cityofnewyork.us/d/9i7c-xyvv. Map viewer: http://nyc.gov/stormwater-map. Esri also hosts copies as ArcGIS feature services (for example `services.arcgis.com/P3ePLMYs2RVChkJx/.../NYC_Stormwater_Flood_Map___Extreme_Flood_with_2080_Sea_Level_Rise_gdb/FeatureServer`). We used the official zip instead.
- **Publisher:** NYC Department of Environmental Protection (DEP), Mayor's Office of Climate & Environmental Justice. Methods are in the NYC Stormwater Resiliency Plan (2021).
- **Licence:** NYC Open Data terms of use. The NYC Open Data FAQ says "There are no restrictions on the use of Open Data" (https://www.nyc.gov/opendata/get-started/FAQs). The data dictionary adds a disclaimer: "The map is intended to be an informational tool and does not provide the exact depth of flooding at any location."
- **Scenarios** (rain-driven flooding; the sea-level rise only changes how well the sewers drain):
  - Moderate: 2.13 in/hr of rain with current sea levels.
  - Moderate: 2.13 in/hr with 2050 sea level rise.
  - Extreme: 3.66 in/hr with 2080 sea level rise.
  - A fourth layer, Limited (1.77 in/hr), is stored in a compressed geodatabase format that the open GDAL driver cannot read, so we skipped it.
- **Field `Flooding_Category`:**
  - `1` Nuisance flooding: ponding at least 4 in (about 10 cm) and under 1 ft (30 cm).
  - `2` Deep and contiguous flooding: ponding of 1 ft (30 cm) or more. No upper bound is given.
  - `3` Future high tides (2050 or 2080): ground below the projected daily high tide. This comes from the DCP Flood Hazard Mapper, and the 2080 layer assumes 58 in of sea level rise. It is not a rain depth.
  - Outside every polygon means under 4 in, or dry. Polygons smaller than about 0.25 acre are mostly dropped.
- **Use here:** this source gives depth classes, not numbers. In the box, most street points are `none`. Under Extreme 2080, 44 of 594 street spots are deep and 68 are nuisance.

## 2. FEMA flood zones and base flood elevations

- **Files:** `fema_prelim_firm_2015_zones.geojson` (main) and `fema_nfhl_effective_zones.geojson`.
- **Services** (public ArcGIS REST, no key):
  - Preliminary FIRM: https://hazards.fema.gov/arcgis/rest/services/PrelimPending/Prelim_NFHL/MapServer, layer 21 "Preliminary Flood Hazard Zones". This is NYC preliminary map `360497_20150130`, issued 2015-01-30, in NAVD88.
  - Effective FIRM: https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer, layer 28 "Flood Hazard Zones". This is the National Flood Hazard Layer, from NYC's 2007 effective map, in NGVD29.
- **Publisher:** Federal Emergency Management Agency (FEMA).
- **Licence:** a US federal government work, so it is not subject to US copyright (17 U.S.C. §105). I found no separate FEMA licence page. FEMA notes that preliminary data may not be used to rate flood insurance until it becomes effective. NYC's building code nonetheless uses the 2015 preliminary map, because it is the more conservative of the two.
- **Scenario:** the 1%-annual-chance flood, known as the "100-year" flood. Here that means a coastal storm surge. Zone `X (0.2%)` marks the 500-year floodplain.
- **Fields:**
  - `FLD_ZONE`: AE, VE, X, or OPEN WATER. AE is the 1% flood zone. VE is the same plus waves of 3 ft or more.
  - `STATIC_BFE`: base flood elevation in feet, the predicted water-surface height in a 1% flood. The value -9999 means none.
  - `V_DATUM`: the vertical datum of the BFE.
- **Depth:** depth = BFE minus ground elevation (source 3), floored at 0.
  - Effective-map BFEs are converted from NGVD29 with NAVD88 = NGVD29 - 1.1 ft, the usual NYC offset. That conversion is approximate.
  - In the box, the preliminary map gives AE BFE 11-13 ft NAVD88. For comparison, Hurricane Sandy peaked at about 11.3 ft NAVD88 at the Battery.

## 3. Ground elevation: NYC Planimetric Database spot elevations

- **File:** `street_spot_elevations.csv` (`lat, lon, elevation_ft_navd88, source_id`), with 808 points.
- **Dataset:** NYC Open Data `9uxf-ng6q` "NYC Planimetric Database: Elevation Points", filtered to `feat_code = 3000` (spot elevations). https://data.cityofnewyork.us/d/9uxf-ng6q. Capture rules: https://github.com/CityOfNewYork/nyc-planimetrics/blob/master/Capture_Rules.md
- **Publisher:** NYC Office of Technology and Innovation (OTI). The data comes from the 2022 statewide flyover imagery and meets ASPRS vertical Class 2 accuracy. The vertical datum is NAVD88 ft.
- **Licence:** NYC Open Data terms of use (same as source 1).
- **What it is:** the road-surface height at the centre of the roadbed. Points sit at each intersection, mid-block, and every 200 ft. `flood_depth.ground_ft()` takes an inverse-distance mean of the 3 nearest points within 80 m. Points below 0 ft are dropped; they are the Battery Tunnel ramp off Hamilton Ave.
- **Why not USGS 3DEP EPQS:** the brief asked for `epqs.nationalmap.gov` (USGS, public domain). On 2026-11-29 it returned `{"message": "Internal server error"}` on every try, and the 3DEP ImageServer returned 504. The NYC points are denser and survey-grade, and they share the NAVD88 datum. To cross-check later: `https://epqs.nationalmap.gov/v1/json?x=<lon>&y=<lat>&wkid=4326&units=Feet`.

## 4. FloodNet street flood sensors

- **File:** `floodnet_redhook_sensors.csv`: 9 sensors within about 1 km. Each row holds the sensor's location and a summary of every QC'd flood event it has recorded.
- **Datasets:**
  - NYC Open Data `kb2e-tjy3` "FloodNet: Sensor Deployment Metadata".
  - `aq7i-eu5q` "FloodNet: Street Flooding Events Measured by FloodNet Sensors". This one is updated continuously; the latest update we saw was 2026-11-15.
  - Socrata API: `https://data.cityofnewyork.us/resource/<id>.json`. Dashboard: https://dataviz.floodnet.nyc. Project: https://www.floodnet.nyc
- **Publisher:** FloodNet (NYU and CUNY), with NYC DEP, MOCEJ and OTI.
- **Licence:** NYC Open Data terms of use. The project's data description PDF also asks every publication or presentation to credit "FloodNet (New York University and The City University of New York)" and cite: Mydlarz et al. (2024), *FloodNet: Low-cost ultrasonic sensors for real-time measurement of hyperlocal, street-level floods in New York City*, Water Resources Research 60, e2023WR036806, https://doi.org/10.1029/2023WR036806
- **Fields:**
  - `max_depth_in`: the deepest water measured under the sensor in an event, in inches. Our CSV keeps the maximum over all events.
  - `tidally_influenced`: whether the sensor's water level follows the tides.
  - `lowest_point_height_delta_inches`: how far the monitored surface sits above the lowest nearby point. Water there is deeper than the sensor reads.
- **Use here:** these are real observed depths, but they are small and few. The largest is 18 in (0.46 m) at Van Brunt St/Reed St on 2026-09-26 to 27, a tidal sensor installed in 2026-06. The others peak at 0.05-0.13 m. They are good for grounding "ankle-deep" wording, not for a 0.3-1 m spread.

## 5. Hurricane Sandy inundation extent (2012)

- **File:** `sandy_inundation_2012.geojson`
- **Dataset:** NYC Open Data `5xsi-dfpx` "Sandy Inundation Zone", from NYC Department of Small Business Services (SBS). https://data.cityofnewyork.us/d/5xsi-dfpx
- **Licence:** NYC Open Data terms of use.
- **What it is:** the area Sandy's surge flooded, in or out only. It has no depth values.
- **Depth sources tried:** USGS Sandy high-water marks (STN), which would have given depth above ground. The old `stn.wim.usgs.gov` API now redirects to a web app and returned no JSON, so we skipped it.

## Files

| File | What |
|---|---|
| `fetch_flood_data.py` | Downloads and clips everything above |
| `flood_depth.py` | `depth_at(lat, lon) -> dict` with one key group per source |
| `sample_points.csv` | 12 suggested street points with every source's value |
