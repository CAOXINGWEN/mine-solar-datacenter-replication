"""Evaluate all PV and battery designs on the hourly weather grids."""

from common import BASE, H, IT, MI, P, R, S, WORKERS, dry, np
import ctypes, concurrent.futures

ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
lib = ctypes.CDLL(str(BASE / "cache/dispatch.so"))
lib.curve.argtypes = [ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ptr]
lib.curve.restype = None


def curve(load, cf, ratios=R):
    load, cf, ratios = map(
        np.ascontiguousarray, (np.asarray(load, float), np.asarray(cf, float), np.asarray(ratios, float))
    )
    out = np.empty((len(H), len(ratios), 5))
    for j, h in enumerate(H):
        lib.curve(load, cf, ratios, len(cf), len(ratios), h, P["bess_roundtrip_efficiency"], out[j])
    assert abs(out[:, :, 4]).max() < 1e-6 and np.isfinite(out).all()
    return out


def make(path):
    with np.load(path) as w:
        ta = w["temperature_c"]
        cf = w["cf_pv"]
    for supply in S["supply_c"]:
        dest = BASE / "cache/frontiers" / f"{path.stem}_{supply}.npz"
        load = dry(IT, ta, supply)
        z = curve(load, cf)
        tmp = dest.with_suffix(".part.npz")
        np.savez_compressed(
            tmp, curves=z, load_sum=load.sum(), load_max=load.max(), cf_sum=cf.sum(), it_sum=IT.sum()
        )
        tmp.replace(dest)
    return path.stem


def main():
    (BASE / "cache/frontiers").mkdir(exist_ok=True)
    # The two model input inventories together use 445 distinct hourly grids.
    paths = sorted((MI / "weather").glob("*.npz"))
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for i, g in enumerate(ex.map(make, paths), 1):
            if i % 20 == 0 or i == len(paths):
                print(i, g, flush=True)


if __name__ == "__main__":
    main()
