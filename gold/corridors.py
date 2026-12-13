"""Optional audit of the three spherical nearest-neighbour distance measurements."""

from common import DATA, ROOT, np, pd
from scipy.spatial import cKDTree

OUT = ROOT / "outputs/upstream"
OUT.mkdir(exist_ok=True, parents=True)


def xyz(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def main():
    sites = pd.read_parquet(DATA / "corridor_measurements.parquet")
    for k in ["expanded_power", "compute_peering", "substation"]:
        pts = pd.read_parquet(
            ROOT / "external/nodes" / f"e08_{k}_nodes.parquet", columns=["lon", "lat", "node_id"]
        )
        dd, ii = cKDTree(xyz(pts.lon, pts.lat)).query(xyz(sites.lon, sites.lat))
        dist = 2 * 6371 * np.arcsin(np.minimum(dd / 2, 1))
        np.testing.assert_allclose(dist, sites[k + "_km"], rtol=1e-9, atol=1e-6)
        sites[k + "_km"] = dist
        if k == "substation":
            assigned = pts.node_id.to_numpy()[ii]
            np.testing.assert_array_equal(assigned, sites.substation_id)
    sites.to_parquet(OUT / "corridor_measurements.parquet", index=False)


if __name__ == "__main__":
    main()
