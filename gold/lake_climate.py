"""Optional 1,242-cell lake-climate sensitivity from four hourly weather fields."""

from common import DATA, IT, ROOT, WORKERS, X, np, other, pd
from thermal_kernels import lake_kernel

COEFF = np.array(X["evap_coeffs"])
import concurrent.futures

OUT = ROOT / "outputs/upstream"
OUT.mkdir(exist_ok=True, parents=True)


def meteor(gid):
    path = ROOT / "external/lake_weather" / f"{gid}.npz"
    with np.load(path) as w:
        ta, td, u, sw = [
            np.tile(w[k], 3) for k in ["temperature_c", "dew_point_c", "wind_speed_10m_ms", "sw_down_wm2"]
        ]
    it = np.tile(IT, 3)
    bg = 45 * ((1.04 * it) + other(ta))
    rows = []
    for tag, dep, ls in [("low", 6, 5), ("central", 12, 15), ("high", 24, 45)]:
        tw, tn, qs, qt, ev, nat, err, merr = lake_kernel(
            bg,
            ta,
            td,
            u,
            sw,
            1e6,
            dep,
            ls * 0.001,
            float(np.clip(ta.mean() + 1, 6, 26)),
            31.0,
            3.0,
            0.022,
            1.0,
            COEFF,
        )
        ix = slice(-8760, None)
        rows.append(
            dict(
                grid_id=gid,
                hydro=tag,
                trim_hours=int((qt[ix] > 1e-6).sum()),
                ice_hours=int((tn[ix] < 1).sum()),
                passive_no_ice=bool((qt[ix].max() < 1e-6) and (tn[ix].min() >= 1)),
                max_residual_mw=abs(err).max(),
            )
        )
    return rows


if __name__ == "__main__":
    source = pd.read_csv(DATA / "standard_lake_climate.csv")
    grid = source[["grid_id", "lon", "lat"]].drop_duplicates()
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(3, WORKERS)) as ex:
        rows = ex.map(meteor, sorted(grid.grid_id), chunksize=8)
        rebuilt = pd.DataFrame([r for block in rows for r in block]).merge(grid, on="grid_id", validate="m:1")
    rebuilt.to_csv(OUT / "standard_lake_climate.csv", index=False)
    pd.testing.assert_frame_equal(source, rebuilt, rtol=1e-7, atol=1e-7)
