# Rebuilding spatial and climate measurements

The offline calculation starts from the measured distances, slope areas, protected-area overlays, carbon densities and lake climate diagnostics described in [DATA.md](DATA.md). The optional scripts below rebuild these intermediates when the caller holds the original source layers. Install `requirements-spatial.txt` for this workflow. Run scripts from the repository root. Use `external/` only for local source files. Optional results are written to `outputs/upstream/` so verification cannot replace the reference inputs.

## Proximity screen

Place the three original point tables in `external/nodes/` under the names `e08_expanded_power_nodes.parquet`, `e08_substation_nodes.parquet` and `e08_compute_peering_nodes.parquet`. Each table needs `node_id`, `lon` and `lat` in WGS84. Run `python gold/corridors.py`. It recomputes nearest distances using a unit-sphere tree, checks agreement with the measured inputs and verifies the IDs used for shared-substation accounting.

## Terrain and protected areas

`python analysis/terrain_from_geometry.py` reproduces a native-resolution terrain example using byte ranges from the public GLO-30 archive. It needs network access. Full protected-area processing requires three locally held inputs.

1. Obtain the December 2026 Protected Planet public WDPA release under the provider's terms and place the authorised file at `external/protected_planet/WDPA_Dec2026_Public.zip`. Run `python gold/index_wdpa.py` to build the local spatial index. The program accepts a local archive only. Keep the raw layers and SQLite database private.
2. Supply `external/screened_geometry.sqlite` with a table `geometry(cid INTEGER PRIMARY KEY, gross BLOB, buffer1 BLOB)`. The blobs are WGS84 WKB multipolygons for a mine footprint and its remnant after 1 km active-mine exclusion. The ID is `cheng_site_id`. The example GeoJSON shows the two masks.
3. Supply `external/coal_footprints.parquet` with unique `part`, `lon`, `lat` and `geometry_wkb` fields. The parts match the 703 yards and 280 ash parcels in `data/gold/parcel_areas.parquet`.

Run `python gold/overlay.py`. The script reads the unmasked 5°, 10° and 15° hectares and terrain flags, intersects suitable pixels with locally buffered masks, measures overlap in EPSG:6933 and compares the resulting areas with the prepared input. DEM cache misses may request GLO-30 byte ranges. The raw index and source layers are intentionally excluded from Git.

## Land carbon

Run `python gold/luc_download.py` for the four public inputs identified in [SOURCES.md](SOURCES.md), or place matching local copies under `external/luc/` as named in the script. Run `python gold/luc.py` to prepare the 10–30 km annulus samples for the 1,523 sites. The source layers can change at the providers. The released density and ecological-zone weight tables preserve the original numerical inputs.

## Standard lake diagnostic

Place a 2025 hourly NPZ per grid in `external/lake_weather/`. File stems are the 1,242 unique `grid_id` values in `data/gold/standard_lake_climate.csv`. Each archive contains 8,760 values for `temperature_c`, `dew_point_c`, `wind_speed_10m_ms` and `sw_down_wm2`. Run `python gold/lake_climate.py`. It replays each series three times and evaluates the last year for three depth and throughflow settings. The eight historical prototypes use separate, included 2005–2023 hourly observations.
