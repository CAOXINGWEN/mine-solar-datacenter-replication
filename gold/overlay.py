"""Optional parcel overlay using locally licensed protected-area layers."""

from common import DATA, REP, ROOT, S, WORKERS, np, pd
import sqlite3, shapely, math, sys, concurrent.futures
from functools import lru_cache
from pyproj import Transformer, Geod
from shapely.ops import nearest_points

sys.path.insert(0, str(REP / "analysis"))
import terrain_from_geometry as dem

OUT = ROOT / "outputs/upstream"
OUT.mkdir(exist_ok=True, parents=True)

DEGS = S["slopes_deg"]
GEOD = Geod(ellps="WGS84")
ea = Transformer.from_crs(4326, 6933, always_xy=True)


def trans(g, t):
    return shapely.transform(g, t.transform, interleaved=False)


def valid(g):
    if g.is_empty or g.is_valid:
        return g
    return shapely.make_valid(g)


@lru_cache(maxsize=1)
def dbs():
    ps = [ROOT / "external/protected_planet/areas.sqlite", ROOT / "external/screened_geometry.sqlite"]
    return [sqlite3.connect(f"file:{p}?mode=ro", uri=True) for p in ps]


@lru_cache(maxsize=30)
def geom(fid):
    b, strict = dbs()[0].execute("select geom,strict from features where fid=?", (fid,)).fetchone()
    return shapely.from_wkb(b), strict


def near(g, lon, lat):
    outer = valid(g)
    tf = Transformer.from_crs(
        4326, f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m", always_xy=True
    )
    inv = Transformer.from_crs(tf.target_crs, 4326, always_xy=True)
    pg = trans(outer, tf)
    shapely.prepare(pg)
    bx = outer.bounds
    hits = {}
    for radius in [8.0, 25.0, 75.0, 200.0, 500.0, 1200.0, 3000.0]:
        dy = radius / 108
        dx = radius / (108 * max(0.01, math.cos(math.radians(min(89, max(abs(bx[1]), abs(bx[3])) + dy)))))
        bb = (bx[0] - dx, bx[1] - dy, bx[2] + dx, bx[3] + dy)
        window = shapely.box(*bb)
        records = (
            dbs()[0]
            .execute(
                "select b.fid,b.x0,b.x1,b.y0,b.y1,f.strict from bounds b join features f on b.fid=f.fid where b.x0<=? and b.x1>=? and b.y0<=? and b.y1>=?",
                (bb[2], bb[0], bb[3], bb[1]),
            )
            .fetchall()
        )
        lonfactor = 105 * max(0, np.cos(np.deg2rad(min(90, max(abs(bx[1]), abs(bx[3])) + dy * 2))))
        candidates = sorted(
            (
                max(105 * max(0, ry0 - bx[3], bx[1] - ry1), lonfactor * max(0, rx0 - bx[2], bx[0] - rx1)),
                fid,
                st,
            )
            for fid, rx0, rx1, ry0, ry1, st in records
        )
        minima = [min((d for d, st in hits.values() if st or k == 0), default=np.inf) for k in (0, 1)]
        for lower, fid, st in candidates:
            if lower > max(5.25, minima[1 if st else 0]) + 0.1:
                continue
            if fid in hits and hits[fid][0] < radius * 0.33:
                continue
            p, strict = geom(fid)
            # Rectangle clipping before reprojection avoids far-away components and antimeridian artefacts.
            pp = valid(shapely.clip_by_rect(p, *bb))
            if pp.is_empty:
                continue
            projected = valid(trans(shapely.segmentize(pp, 0.025), tf))
            dist = 0.0
            if not pg.intersects(projected):
                x1, x2 = nearest_points(pg, projected)
                a = inv.transform(x1.x, x1.y)
                b = inv.transform(x2.x, x2.y)
                dist = GEOD.inv(*a, *b)[2] / 1000
            hits[fid] = (dist, strict)
            minima[0] = min(minima[0], dist)
            if strict:
                minima[1] = min(minima[1], dist)
        dists = [
            min((d for d, s in hits.values() if s or cat == "all"), default=np.inf)
            for cat in ("all", "strict")
        ]
        if max(dists) < radius * 0.85:
            break
    if not np.isfinite(dists).all():
        raise ValueError(("nearest coverage", lon, lat))
    masks = {}
    # Intersect polygons in equal area. Distance buffers use local metric geometry.
    for cat in ("all", "strict"):
        parts = []
        bb = (
            bx[0] - 0.15 / max(0.12, np.cos(np.deg2rad(lat))),
            bx[1] - 0.15,
            bx[2] + 0.15 / max(0.12, np.cos(np.deg2rad(lat))),
            bx[3] + 0.15,
        )
        for fid, (di, st) in hits.items():
            if di > 5.1 or (cat == "strict" and not st):
                continue
            pp = valid(shapely.clip_by_rect(geom(fid)[0], *bb))
            if not pp.is_empty:
                parts.append(pp)
        merged = valid(shapely.union_all(parts)) if parts else shapely.GeometryCollection()
        masks[cat, 0] = trans(merged, ea)
        projected = valid(trans(merged, tf))
        for b in [1, 5]:
            masks[cat, b] = (
                trans(trans(projected.buffer(1000 * b, quad_segs=32), inv), ea)
                if not projected.is_empty
                else shapely.GeometryCollection()
            )
    return dict(zip(("all", "strict"), dists)), masks


def slope_shapes(g, clip):
    b = g.bounds
    x0, y0, x1, y1 = b
    headers = {
        n: dem.parse_cog_header(n)
        for x in range(math.floor(x0 - 0.0025), math.floor(x1 + 0.0025) + 1)
        for y in range(math.floor(y0 - 0.0025), math.floor(y1 + 0.0025) + 1)
        for n in [dem.copernicus_tile_name(y, x)]
    }
    elev, x, y, sx, sy = dem.extract_dem_patch(*b, headers)
    sl = dem.horn_slope_degrees(elev, y, sx, sy)
    shapely.prepare(clip)
    pieces = {d: [] for d in DEGS}
    for j, yy in enumerate(y):
        inside = shapely.contains_xy(clip, x, np.full_like(x, yy)) & np.isfinite(sl[j])
        for d in DEGS:
            mask = inside & (sl[j] <= d)
            if not mask.any():
                continue
            edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
            pieces[d].extend(
                shapely.box(x[edges[::2]] - sx / 2, yy - sy / 2, x[edges[1::2] - 1] + sx / 2, yy + sy / 2)
            )
    parea = valid(trans(clip, ea))
    return {
        d: valid(trans(shapely.union_all(v), ea)).intersection(parea) if v else shapely.GeometryCollection()
        for d, v in pieces.items()
    }


def task(t):
    kind, id, part, cohort, lon, lat, blob, raw, status = t
    out = {"kind": kind, "site_id": str(id), "part": part, "cohort": cohort, "terrain_status": status}
    if blob is None:
        pair = dbs()[1].execute("select gross,buffer1 from geometry where cid=?", (int(id),)).fetchone()
        g, clip = map(shapely.from_wkb, pair)
    else:
        g = clip = shapely.from_wkb(blob)
    if not g.is_empty:
        point = g.representative_point()
        lon, lat = point.x, point.y
    outer = g if not g.is_empty else shapely.Point(lon, lat)
    out["boundary_basis"] = "gross_footprint" if not g.is_empty else "representative_point_no_footprint"
    ds, masks = near(outer, lon, lat)
    pos = any(a > 0 for a in raw)
    pg = valid(trans(clip, ea))
    spl = None
    if pos and not pg.is_empty and any(not m.is_empty and pg.intersects(m) for m in masks.values()):
        spl = slope_shapes(g, clip)
    for cat, dist in ds.items():
        out[cat + "_distance_km"] = dist
        for b in (0, 1, 5):
            m = masks[cat, b]
            intersects = not pg.is_empty and not m.is_empty and pg.intersects(m)
            for d, a in zip(DEGS, raw):
                ov = 0.0
                if intersects and a > 0:
                    p = spl[d]
                    total = p.area
                    if total <= 0:
                        raise ValueError(
                            ("Missing slope pixels for positive reference area", kind, id, part, d, a, status)
                        )
                    if p.intersects(m):
                        ov = np.clip(p.intersection(m).area / total, 0, 1) * a
                out[f"raw_{d}_ha"] = float(a)
                out[f"{cat}_{b}km_clean_{d}_ha"] = float(a - ov)
        out[cat + "_overlap_frac"] = 1 - out[f"{cat}_0km_clean_15_ha"] / raw[-1] if raw[-1] > 0 else None
        out[cat + "_direct_eligible_overlap_ha"] = raw[-1] - out[f"{cat}_0km_clean_15_ha"]
    return out


def inputs():
    # Load the unmasked slope areas only. Neither protected-area distance nor clipped area enters the calculation.
    raw = pd.read_parquet(
        DATA / "parcel_areas.parquet",
        columns=["kind", "site_id", "part", "cohort", "terrain_status"] + [f"raw_{deg}_ha" for deg in DEGS],
    )
    mines = pd.read_parquet(DATA / "mine_factors.parquet")
    mines.index = mines.cheng_site_id.astype(str)
    coal = pd.read_parquet(ROOT / "external/coal_footprints.parquet").set_index("part", verify_integrity=True)
    for row in raw.itertuples():
        if row.kind == "mine":
            m = mines.loc[row.site_id]
            lon, lat, geometry = m.rep_lon, m.rep_lat, None
        else:
            parcel = coal.loc[row.part]
            lon, lat, geometry = parcel.lon, parcel.lat, parcel.geometry_wkb
        yield (
            row.kind,
            row.site_id,
            row.part,
            row.cohort,
            lon,
            lat,
            geometry,
            [getattr(row, f"raw_{d}_ha") for d in DEGS],
            row.terrain_status,
        )


def main():
    dem.V11_COG_CACHE.mkdir(parents=True, exist_ok=True)
    tasks = list(inputs())
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(5, WORKERS)) as pool:
        data = pd.DataFrame(list(pool.map(task, tasks, chunksize=3)))
    data.to_parquet(OUT / "parcel_rebuild.parquet", index=False)
    measured = pd.read_parquet(DATA / "parcel_areas.parquet")
    assert measured[["site_id", "part"]].equals(data[["site_id", "part"]])
    for c in measured:
        if "_clean_" in c or c.endswith("_distance_km"):
            np.testing.assert_allclose(measured[c], data[c], rtol=1e-7, atol=1e-5, err_msg=c)
    print("Rebuilt", len(data), "parcel overlays")


if __name__ == "__main__":
    main()
