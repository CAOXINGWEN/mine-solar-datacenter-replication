"""FAO GEZ/IPCC Tier 1 with local land-cover filtering and SoilGrids stock."""

import json
from common import BASE, ROOT, WORKERS, np, pd

OUT = ROOT / "outputs/upstream"
OUT.mkdir(exist_ok=True, parents=True)

import rasterio, pyogrio
from rasterio import features
from rasterio.windows import Window
from rasterio.transform import from_origin
from pyproj import Transformer
from functools import lru_cache
import concurrent.futures

DATA = ROOT / "external/luc"
STORE = DATA / "unpacked"


def zones():
    dst = DATA / "gez_0025deg.tif"
    if dst.exists():
        return
    z = pyogrio.read_dataframe(STORE / "gez_2010_wgs84.shp")
    arr = features.rasterize(
        ((g, int(k)) for g, k in zip(z.geometry, z.gez_code) if np.isfinite(k)),
        out_shape=(7200, 14400),
        transform=from_origin(-180, 90, 0.025, 0.025),
        dtype="uint8",
        fill=0,
    )
    tmp = dst.with_suffix(".part.tif")
    with rasterio.open(
        tmp,
        "w",
        driver="GTiff",
        width=14400,
        height=7200,
        count=1,
        crs="EPSG:4326",
        transform=from_origin(-180, 90, 0.025, 0.025),
        nodata=0,
        dtype="uint8",
        compress="LZW",
        tiled=True,
    ) as w:
        w.write(arr, 1)
    tmp.replace(dst)


@lru_cache(4)
def dataset(p):
    return rasterio.open(p)


def cells(path, x, y):
    ds = dataset(str(path))
    inv = ~ds.transform
    col, row = inv * (x, y)
    col = np.floor(col).astype(int)
    row = np.floor(row).astype(int)
    good = (col >= 0) & (col < ds.width) & (row >= 0) & (row < ds.height)
    v = np.full(len(x), np.nan)
    if good.any():
        c = col[good]
        r = row[good]
        left = c.min()
        top = r.min()
        data = ds.read(1, window=Window(left, top, c.max() - left + 1, r.max() - top + 1))
        v[good] = data[r - top, c - left]
        if ds.nodata is not None:
            v[v == ds.nodata] = np.nan
    return v


def unit(site):
    id, lon, lat = site
    p = BASE / "cache/luc_stock_units_v2" / f"{id}.json"
    if p.exists():
        return json.loads(p.read_text())
    # Fixed 1 km² cells in a site-centred equal-area projection. Site coordinates stay local.
    grid = np.arange(-29500, 30000, 1000)
    x, y = np.meshgrid(grid, grid)
    dist = np.hypot(x, y)
    ok = (dist >= 10000) & (dist <= 30000)
    crs = f"+proj=laea +lon_0={lon} +lat_0={lat} +datum=WGS84 +units=m"
    lo, la = Transformer.from_crs(crs, 4326, always_xy=True).transform(x[ok], y[ok])
    cover = cells(STORE / "Tiff/glc2000_v1_1.tif", lo, la)
    veg = 0.01 * cells(
        STORE / "c_1km/hdr.adf", lo, la
    )  # Native integers denote hundredths of a tonne C per ha.
    gez = cells(DATA / "gez_0025deg.tif", lo, la)
    xx, yy = Transformer.from_crs(4326, "ESRI:54052", always_xy=True).transform(lo, la)
    soil = cells(DATA / "soil_ocs.tif", xx, yy)
    mask = (
        (cover >= 1) & (cover <= 18)
    )  # Natural vegetated, cultivated and mixed crop/vegetation. Exclude bare, water, snow, artificial and nodata.
    valid = (
        mask & np.isfinite(veg) & np.isfinite(soil) & (soil >= 0) & (veg >= 0) & np.isfinite(gez) & (gez > 0)
    )
    assert (veg[valid] < 1000).all(), "Check native biomass scale and nodata"
    val = (veg[valid] + 0.25 * soil[valid]) * 44 / 12
    unique, cnt = np.unique(gez[valid].astype(int), return_counts=True)
    res = {
        "site_id": str(id),
        "annulus_cells": len(cover),
        "natural_ag_cells": int(mask.sum()),
        "complete_cells": len(val),
        "coverage": len(val) / max(mask.sum(), 1),
        "dominant_gez": int(unique[cnt.argmax()]) if len(cnt) else None,
        "veg_mean_tc_ha": np.mean(veg[valid]) if len(val) else None,
        "soil_0_30_mean_tc_ha": np.mean(soil[valid]) if len(val) else None,
    }
    for k, func in [
        ("p10", lambda v: np.quantile(v, 0.1)),
        ("mean", np.mean),
        ("p90", lambda v: np.quantile(v, 0.9)),
    ]:
        res[k + "_tco2_ha"] = float(func(val)) if len(val) else None
    res["zones"] = [
        dict(gez_code=int(k), cells=int(n), mean_tco2_ha=float(np.mean(val[gez[valid] == k])))
        for k, n in zip(unique, cnt)
    ]
    p.write_text(json.dumps(res))
    return res


def main():
    zones()
    (BASE / "cache/luc_stock_units_v2").mkdir(exist_ok=True, parents=True)
    mines = pd.read_parquet(ROOT / "data/gold/mine_factors.parquet")
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(3, WORKERS)) as ex:
        rr = list(
            ex.map(
                unit,
                mines[["cheng_site_id", "rep_lon", "rep_lat"]].itertuples(index=False, name=None),
                chunksize=3,
            )
        )
    zr = [dict(site_id=r["site_id"], **z) for r in rr for z in r.pop("zones")]
    pd.DataFrame(zr).to_csv(OUT / "wp5_luc_gez_weights.csv", index=False)
    pd.DataFrame(rr).to_csv(OUT / "wp5_luc_site_densities.csv", index=False)
    print("LUC complete", len(rr), sum(r["complete_cells"] > 0 for r in rr))


if __name__ == "__main__":
    main()
