"""Build a local spatial index for the public December 2026 PA layers."""

import json
from common import L, ROOT, np, sha
import sqlite3, zipfile, shutil
import pyogrio, shapely
from pyproj import CRS, Transformer
from shapely.geometry import Point

OUT = ROOT / "outputs/upstream"
OUT.mkdir(exist_ok=True, parents=True)
WD = ROOT / "external/protected_planet"


def unpack():
    dest = WD / "layers"
    dest.mkdir(exist_ok=True)
    paths = [WD / "WDPA_Dec2026_Public.zip"]
    done = set()
    while paths:
        src = paths.pop()
        if src in done:
            continue
        done.add(src)
        with zipfile.ZipFile(src) as z:
            for rec in z.infolist():
                p = dest / rec.filename
                if not p.resolve().is_relative_to(dest.resolve()):
                    raise ValueError("Unsafe archive path")
                if rec.is_dir():
                    continue
                if p.suffix.lower() in (".pdf", ".xml", ".txt", ".xlsx", ".docx"):
                    continue
                if not p.exists() or p.stat().st_size != rec.file_size:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    tmp = p.with_suffix(p.suffix + ".part")
                    with z.open(rec) as inf, tmp.open("wb") as outf:
                        shutil.copyfileobj(inf, outf, 2**20)
                    tmp.replace(p)
                if p.suffix.lower() == ".zip":
                    paths.append(p)
    return sorted(dest.rglob("*.gdb")) + sorted(dest.rglob("*.shp"))


def write_summary(summary, n, npnt):
    (OUT / "wdpa_source_layers.json").write_text(
        json.dumps(
            {
                "release": "December 2026",
                "layers": summary,
                "features_used": n,
                "points_used": npnt,
                "archive_sha256": sha(WD / "WDPA_Dec2026_Public.zip"),
            },
            indent=2,
        )
    )


def main():
    srcs = unpack()
    print("sources", srcs, flush=True)
    final = WD / "areas.sqlite"
    tmp = WD / "areas_work.sqlite"
    if final.exists():
        if not (OUT / "wdpa_source_layers.json").is_file():
            with sqlite3.connect(f"file:{final}?mode=ro", uri=True) as db:
                summary = db.execute("select * from layers").fetchall()
                n, npnt = db.execute("select count(*),sum(pointorigin) from features").fetchone()
            write_summary(summary, n, npnt)
        return
    db = sqlite3.connect(tmp)
    db.execute("PRAGMA cache_size=-65536")
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute(
        "CREATE TABLE IF NOT EXISTS features(fid integer primary key, src text, oid integer, strict int, pointorigin int, area real, geom blob, unique(src,oid))"
    )
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS bounds USING rtree(fid,x0,x1,y0,y1)")
    db.execute(
        "CREATE TABLE IF NOT EXISTS layers(src text primary key, n integer, used integer, unknown_points int)"
    )
    natgrid = lambda g: shapely.transform(
        g, Transformer.from_crs(4326, 6933, always_xy=True).transform, interleaved=False
    )
    for src in srcs:
        for lname, gtype in pyogrio.list_layers(src):
            if not gtype or not any(k in gtype for k in ("Polygon", "Point")):
                continue
            key = src.name + "/" + lname
            if db.execute("SELECT 1 FROM layers WHERE src=?", (key,)).fetchone():
                continue
            info = pyogrio.read_info(src, layer=lname)
            fields = {f.lower(): f for f in info["fields"]}
            cat = fields.get("iucn_cat")
            rep = fields.get("rep_area")
            typ = fields.get("site_type")
            if not cat or not rep:
                continue
            point = "Point" in gtype
            total = used = unknown = 0
            wh = None
            cols = [cat, rep] + ([typ] if typ else [])
            print("loading", key, gtype, info["features"], flush=True)
            # Process modest batches so the global distribution never resides in RAM.
            with pyogrio.open_arrow(
                src, layer=lname, columns=cols, return_fids=True, batch_size=128, use_pyarrow=True
            ) as (meta, reader):
                geomcol = meta["geometry_name"] or "wkb_geometry"
                fidcol = meta["fid_column"]
                transformer = Transformer.from_crs(info["crs"], "EPSG:4326", always_xy=True)
                reproject = not CRS.from_user_input(info["crs"]).equals(
                    CRS.from_epsg(4326), ignore_axis_order=True
                )
                for batch in reader:
                    df = batch.to_pydict()
                    for i, b in enumerate(df[geomcol]):
                        total += 1
                        if not b:
                            continue
                        if typ and str(df[typ][i]).strip().casefold() not in (
                            "pa",
                            "protected area",
                            "protected areas",
                        ):
                            continue
                        s = str(df[cat][i])
                        strict = int(s in L["wdpa_screening"]["strict_iucn_categories"])
                        g = shapely.from_wkb(b)
                        if g is None or g.is_empty:
                            continue
                        if reproject:
                            g = shapely.transform(g, transformer.transform, interleaved=False)
                        area = float(df[rep][i] or 0)
                        if point:
                            if area <= 0:
                                unknown += 1
                            else:
                                pts = list(g.geoms) if g.geom_type == "MultiPoint" else [g]
                                # Divide a multipoint record's REP_AREA across its points.
                                circ = []
                                for pt in pts:
                                    eps = CRS.from_proj4(
                                        f"+proj=laea +lat_0={pt.y} +lon_0={pt.x} +datum=WGS84 +units=m"
                                    )
                                    back = Transformer.from_crs(eps, 4326, always_xy=True)
                                    cc = Point(0, 0).buffer(
                                        np.sqrt(area * 1e6 / len(pts) / np.pi), quad_segs=128
                                    )
                                    circ.append(shapely.transform(cc, back.transform, interleaved=False))
                                g = shapely.union_all(circ)
                        # Store geographic geometry; overlay metrics subsequently use EPSG:6933, local distances WGS84.
                        x0, y0, x1, y1 = g.bounds
                        cur = db.execute(
                            "INSERT OR IGNORE INTO features(src,oid,strict,pointorigin,area,geom) VALUES(?,?,?,?,?,?)",
                            (key, int(df[fidcol][i]), strict, int(point), area, sqlite3.Binary(g.wkb)),
                        )
                        if cur.rowcount:
                            db.execute(
                                "INSERT INTO bounds VALUES(?,?,?,?,?)", (cur.lastrowid, x0, x1, y0, y1)
                            )
                        used += 1
                    if total % 12800 == 0:
                        db.commit()
            db.execute("INSERT INTO layers VALUES(?,?,?,?)", (key, total, used, unknown))
            db.commit()
            print("done", key, total, used, unknown, flush=True)
    n = db.execute("select count(*) from features").fetchone()[0]
    npnt = db.execute("select sum(pointorigin) from features").fetchone()[0]
    assert n > 100000 and npnt > 1000, (n, npnt)
    summary = db.execute("select * from layers").fetchall()
    db.close()
    tmp.replace(final)
    write_summary(summary, n, npnt)


if __name__ == "__main__":
    main()
