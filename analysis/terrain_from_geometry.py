"""Recalculate terrain areas for a supplied gross/1-km-clipped WGS84 geometry."""
from pathlib import Path
import os
import math
import struct
import zlib
import urllib.request
import json
import argparse
import shapely
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
V11_COG_CACHE=ROOT/'outputs'/'dem_cache'
READ_CACHE_DIRS=[V11_COG_CACHE]
def copernicus_tile_name(lat_floor: int, lon_floor: int) -> str:
    ns = f"N{lat_floor:02d}" if lat_floor >= 0 else f"S{-lat_floor:02d}"
    ew = f"E{lon_floor:03d}" if lon_floor >= 0 else f"W{-lon_floor:03d}"
    return f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"


def fetch_range_bytes(url: str, start: int, end_inclusive: int, fname: str) -> bytes | None:
    expected = end_inclusive - start + 1
    for cdir in READ_CACHE_DIRS:
        cf = cdir / fname
        if cf.exists() and cf.stat().st_size == expected:
            return cf.read_bytes()
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
    with urllib.request.urlopen(req,timeout=60) as response:
        if response.status != 206:
            raise OSError(f"Expected a partial COG response, received {response.status}")
        data=response.read(expected+1)
    if len(data)!=expected:
        raise OSError("Incomplete COG range")
    target=V11_COG_CACHE/fname
    target.write_bytes(data)
    return data


def parse_cog_header(tile_name: str) -> dict | None:
    url = f"https://copernicus-dem-30m.s3.amazonaws.com/{tile_name}/{tile_name}.tif"
    hdr = fetch_range_bytes(url, 0, 16383, f"{tile_name}.hdr16k.bin")
    if hdr is None or len(hdr) < 512 or hdr[:4] != b"II*\x00":
        return None
    ifd_off = struct.unpack_from("<I", hdr, 4)[0]
    n_ent = struct.unpack_from("<H", hdr, ifd_off)[0]
    tags = {}
    type_fmt = {3: ("H", 2), 4: ("I", 4), 12: ("d", 8)}
    for i in range(n_ent):
        pos = ifd_off + 2 + 12 * i
        tag, typ, cnt, vo = struct.unpack_from("<HHII", hdr, pos)
        if typ in type_fmt:
            ch, sz = type_fmt[typ]
            raw_b = hdr[pos + 8 : pos + 12] if cnt * sz <= 4 else hdr[vo : vo + cnt * sz]
            vals = struct.unpack("<" + str(cnt) + ch, raw_b[: cnt * sz])
            tags[tag] = vals[0] if cnt == 1 else vals
    w, h = int(tags[256]), int(tags[257])
    tw, th = int(tags[322]), int(tags[323])
    offsets = (tags[324],) if isinstance(tags[324], int) else tuple(tags[324])
    counts = (tags[325],) if isinstance(tags[325], int) else tuple(tags[325])
    sx, sy, _ = tags[33550]
    _, _, _, lon0, lat0, _ = tags[33922]
    return {
        "tile_name": tile_name,
        "url": url,
        "width": w,
        "height": h,
        "tw": tw,
        "th": th,
        "nx_tiles": math.ceil(w / tw),
        "ny_tiles": math.ceil(h / th),
        "offsets": offsets,
        "counts": counts,
        "sx": float(sx),
        "sy": float(sy),
        "lon0": float(lon0),
        "lat0": float(lat0),
        "predictor": int(tags.get(317, 1)),
    }


def decode_cog_subtile(meta: dict, tx: int, ty: int) -> np.ndarray:
    t_idx = ty * meta["nx_tiles"] + tx
    off = meta["offsets"][t_idx]
    cnt = meta["counts"][t_idx]
    comp = fetch_range_bytes(meta["url"], off, off + cnt - 1, f"{meta['tile_name']}_t{t_idx:02d}.bin")
    if comp is None:
        raise RuntimeError(f"Failed fetching subtile {meta['tile_name']} #{t_idx}")
    tw, th = meta["tw"], meta["th"]
    decomp = zlib.decompress(comp)
    if meta["predictor"] == 3:
        raw = np.frombuffer(decomp, dtype=np.uint8).reshape(th, tw * 4)
        dec = np.cumsum(raw, axis=1, dtype=np.uint64).astype(np.uint8)
        arr = dec.reshape(th, 4, tw).transpose(0, 2, 1).copy().view(">f4").reshape(th, tw).astype("<f4")
    else:
        arr = np.frombuffer(decomp, dtype="<f4").reshape(th, tw)
    return arr


def extract_dem_patch(min_lon: float, min_lat: float, max_lon: float, max_lat: float, header_map: dict):
    pad = 0.0025
    lo0, la0, lo1, la1 = min_lon - pad, min_lat - pad, max_lon + pad, max_lat + pad
    avail_metas = []
    for la_d in range(math.floor(la0), math.floor(la1) + 1):
        for lo_d in range(math.floor(lo0), math.floor(lo1) + 1):
            tname = copernicus_tile_name(la_d, lo_d)
            if header_map.get(tname) is not None:
                avail_metas.append(header_map[tname])
    if not avail_metas:
        return None

    ref = avail_metas[0]
    sx, sy = ref["sx"], ref["sy"]
    ncols = max(5, int(round((lo1 - lo0) / sx)))
    nrows = max(5, int(round((la1 - la0) / sy)))
    lons = lo0 + (np.arange(ncols) + 0.5) * sx
    lats = la1 - (np.arange(nrows) + 0.5) * sy
    elev = np.full((nrows, ncols), np.nan, dtype=np.float32)

    for m in avail_metas:
        c_mask = (lons >= m["lon0"]) & (lons < m["lon0"] + m["width"] * m["sx"])
        r_mask = (lats <= m["lat0"]) & (lats > m["lat0"] - m["height"] * m["sy"])
        if not (c_mask.any() and r_mask.any()):
            continue
        c_idx = np.where(c_mask)[0]
        r_idx = np.where(r_mask)[0]
        px_cols = np.clip(np.floor((lons[c_idx] - m["lon0"]) / m["sx"]).astype(int), 0, m["width"] - 1)
        px_rows = np.clip(np.floor((m["lat0"] - lats[r_idx]) / m["sy"]).astype(int), 0, m["height"] - 1)
        tx_min, tx_max = int(px_cols.min() // m["tw"]), int(px_cols.max() // m["tw"])
        ty_min, ty_max = int(px_rows.min() // m["th"]), int(px_rows.max() // m["th"])
        canvas = np.full(((ty_max - ty_min + 1) * m["th"], (tx_max - tx_min + 1) * m["tw"]), np.nan, dtype=np.float32)
        for ty in range(ty_min, ty_max + 1):
            for tx in range(tx_min, tx_max + 1):
                sub = decode_cog_subtile(m, tx, ty)
                r0 = (ty - ty_min) * m["th"]
                c0 = (tx - tx_min) * m["tw"]
                canvas[r0 : r0 + m["th"], c0 : c0 + m["tw"]] = sub
        elev[np.ix_(r_idx, c_idx)] = canvas[np.ix_(px_rows - ty_min * m["th"], px_cols - tx_min * m["tw"])]
    return elev, lons, lats, sx, sy


def horn_slope_degrees(elev: np.ndarray, lats: np.ndarray, sx_deg: float, sy_deg: float) -> np.ndarray:
    z = elev.astype(np.float64)
    a = 6378137.0
    e2 = 0.0066943799901413165
    phi = np.deg2rad(lats[:, None])
    w2 = 1.0 - e2 * (np.sin(phi) ** 2)
    m_lat = (np.pi / 180.0) * (a * (1.0 - e2)) / (w2**1.5)
    n_lon = (np.pi / 180.0) * (a / np.sqrt(w2)) * np.cos(phi)
    dx = np.maximum(1.0, n_lon * sx_deg)
    dy = float(np.mean(m_lat) * sy_deg)
    zp = np.pad(z, 1, mode="edge")
    dz_dx = ((zp[:-2, 2:] + 2.0 * zp[1:-1, 2:] + zp[2:, 2:]) - (zp[:-2, :-2] + 2.0 * zp[1:-1, :-2] + zp[2:, :-2])) / (8.0 * dx)
    dz_dy = ((zp[:-2, :-2] + 2.0 * zp[:-2, 1:-1] + zp[:-2, 2:]) - (zp[2:, :-2] + 2.0 * zp[2:, 1:-1] + zp[2:, 2:])) / (8.0 * dy)
    return np.rad2deg(np.arctan(np.hypot(dz_dx, dz_dy)))


def evaluate_site(cid: int, meta_row: dict, poly, clipped, headers: dict) -> dict:
    rec = {
        "cheng_site_id": cid,
        "layer": meta_row["layer"],
        "country": meta_row["country"],
        "active_conflict_1km": meta_row["active_conflict_1km"],
        "gross_physical_ha": meta_row["physical_union_candidate_ha"],
        "buffer1_physical_ha": meta_row["buffer1000_retained_ha"],
        "terrain_status": "missing",
        "gross_pixels": 0,
        "clip_pixels": 0,
        "valid_dem_fraction": "",
        "valid_clip_dem_fraction": "",
        "gross_slope5_fraction": "",
        "gross_slope10_fraction": "",
        "gross_slope15_fraction": "",
        "retained_buffer1_dem5_ha": "",
        "retained_buffer1_dem10_ha": "",
        "retained_buffer1_dem15_ha": "",
        "source_pass": "v11_full_dem",
        "error": "",
    }
    if poly.is_empty or meta_row["physical_union_candidate_ha"] <= 0.0:
        rec["terrain_status"] = "zero_candidate_area"
        rec["retained_buffer1_dem5_ha"] = 0.0
        rec["retained_buffer1_dem10_ha"] = 0.0
        rec["retained_buffer1_dem15_ha"] = 0.0
        return rec
    try:
        lo0, la0, lo1, la1 = poly.bounds
        npx = (lo1 - lo0 + 0.005) * (la1 - la0 + 0.005) * (3600**2)
        if npx > 25_000_000:
            raise ValueError("bbox>25M pixels")
        patch = extract_dem_patch(lo0, la0, lo1, la1, headers)
        if patch is None:
            raise ValueError("No DEM tile")
        elev, lons, lats, sx, sy = patch
        slope = horn_slope_degrees(elev, lats, sx, sy)
        shapely.prepare(poly)
        shapely.prepare(clipped)
        accum = {k: 0.0 for k in ("gross", "valid_gross", "clip", "valid_clip", "g5", "g10", "g15", "c5", "c10", "c15")}
        counts = {"gross": 0, "clip": 0}
        for start in range(0, len(lats), 256):
            latv = lats[start : start + 256]
            lonx, latx = np.meshgrid(lons, latv)
            sl = slope[start : start + 256]
            phi = np.deg2rad(latv[:, None])
            w2 = 1.0 - 0.0066943799901413165 * np.sin(phi) ** 2
            weights = np.broadcast_to(
                (np.pi / 180.0) ** 2 * (6378137.0**2) * (1.0 - 0.0066943799901413165) * np.cos(phi) / (w2**2) * sx * sy,
                sl.shape,
            )
            inside = shapely.contains_xy(poly, lonx, latx)
            inc = shapely.contains_xy(clipped, lonx, latx)
            valid = np.isfinite(sl)
            for key, mask in (("gross", inside), ("clip", inc)):
                counts[key] += int((mask & valid).sum())
                accum[key] += float(weights[mask].sum())
                accum["valid_" + key] += float(weights[mask & valid].sum())
                for angle in (5, 10, 15):
                    accum[key[0] + str(angle)] += float(weights[mask & valid & (sl <= angle)].sum())

        rec["gross_pixels"] = counts["gross"]
        rec["clip_pixels"] = counts["clip"]
        if counts["gross"] < 5:
            rec["terrain_status"] = "sub_resolution_microsite"
            rec["error"] = f"gross_pixels={counts['gross']}<5"
            return rec
        if accum["valid_gross"] < 0.95 * accum["gross"]:
            rec["terrain_status"] = "coverage_insufficient"
            rec["error"] = f"valid_gross_frac={accum['valid_gross']/max(accum['gross'],1e-9):.4f}<0.95"
            return rec

        rec["terrain_status"] = "ok"
        rec["valid_dem_fraction"] = accum["valid_gross"] / max(accum["gross"], 1e-9)
        rec["valid_clip_dem_fraction"] = (
            accum["valid_clip"] / accum["clip"] if accum["clip"] > 0 else (1.0 if clipped.is_empty else "")
        )
        for angle in (5, 10, 15):
            rec[f"gross_slope{angle}_fraction"] = accum[f"g{angle}"] / accum["valid_gross"]
            if accum["valid_clip"] > 0:
                rec[f"retained_buffer1_dem{angle}_ha"] = meta_row["buffer1000_retained_ha"] * accum[f"c{angle}"] / accum["valid_clip"]
            elif clipped.is_empty:
                rec[f"retained_buffer1_dem{angle}_ha"] = 0.0
            else:
                rec[f"retained_buffer1_dem{angle}_ha"] = ""

        if not clipped.is_empty and (counts["clip"] < 5 or float(rec["valid_clip_dem_fraction"] or 0.0) < 0.95):
            rec["terrain_status"] = "clip_coverage_insufficient"
            rec["error"] = f"clip_pixels={counts['clip']}"
        del elev, slope, patch
    except Exception as e:
        rec["error"] = str(e)
    return rec



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("footprint",nargs="?",type=Path,default=ROOT/'data/screening/terrain_example.geojson')
    args=parser.parse_args()
    V11_COG_CACHE.mkdir(parents=True,exist_ok=True)
    obj=json.loads(args.footprint.read_text())
    polygons={f['properties']['mask']:shapely.from_geojson(json.dumps(f['geometry'])) for f in obj['features']}
    p=polygons['gross']; x0,y0,x1,y1=p.bounds
    tile_names={copernicus_tile_name(y,x) for x in range(math.floor(x0-.0025),math.floor(x1+.0025)+1)
                for y in range(math.floor(y0-.0025),math.floor(y1+.0025)+1)}
    headers={key:parse_cog_header(key) for key in sorted(tile_names)}
    rec=evaluate_site(obj['properties']['cheng_site_id'],obj['properties'],p,polygons['buffer1'],headers)
    if rec['terrain_status']!='ok':
        raise ValueError(rec)
    if 'expected_ha' in obj['properties']:
        for degree,value in obj['properties']['expected_ha'].items():
            np.testing.assert_allclose(rec[f'retained_buffer1_dem{degree}_ha'],value,atol=1e-7)
    print(json.dumps(rec,indent=2))
if __name__=='__main__':main()
