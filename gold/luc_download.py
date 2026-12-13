"""Optional acquisition of four public land cover and carbon inputs."""

from pathlib import Path
import requests, concurrent.futures, json

base = Path(__file__).resolve().parents[1] / "external/luc"
urls = {
    "landcover.zip": "https://forobs.jrc.ec.europa.eu/data/products/glc2000/glc2000_v1_1_Tiff.zip",
    "tier1.zip": "https://datacatalogfiles.worldbank.org/ddh-published/0040227/1/DR0050099/c_1km_0.zip",
    "soil_ocs.tif": "https://files.isric.org/soilgrids/latest/data_aggregated/1000m/ocs/ocs_0-30cm_mean_1000.tif",
    "gez2010.zip": "https://storage.googleapis.com/fao-maps-catalog-data/uuid/2fb209d0-fd34-4e5e-a3d8-a13c241eb61b/resources/gez2010.zip",
}


def run(item):
    name, url = item
    dst = base / name
    if dst.exists():
        return
    q = requests.get(url, timeout=(25, 180), stream=True)
    q.raise_for_status()
    tmp = dst.with_suffix(dst.suffix + ".part")
    with tmp.open("wb") as f:
        for b in q.iter_content(512 * 1024):
            f.write(b)
    if name.endswith(".zip"):
        import zipfile

        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None
            print(name, z.namelist()[:25], flush=True)
    else:
        with tmp.open("rb") as f:
            assert f.read(2) in (b"II", b"MM")
    tmp.replace(dst)
    print(name, dst.stat().st_size, flush=True)


if __name__ == "__main__":
    base.mkdir(parents=True, exist_ok=True)
    (base / "sources.json").write_text(json.dumps(urls, indent=2))
    with concurrent.futures.ThreadPoolExecutor(3) as e:
        list(e.map(run, urls.items()))

    import zipfile, shutil

    for name in ("tier1.zip", "gez2010.zip", "landcover.zip"):
        with zipfile.ZipFile(base / name) as archive:
            for info in archive.infolist():
                path = Path(info.filename)
                if path.is_absolute() or ".." in path.parts or info.is_dir():
                    continue
                if name == "gez2010.zip":
                    if path.stem.lower() != "gez_2010_wgs84":
                        continue
                    path = Path(path.name)
                dst = base / "unpacked" / path
                if dst.is_file() and dst.stat().st_size == info.file_size:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as inp, dst.open("wb") as out:
                    shutil.copyfileobj(inp, out)
