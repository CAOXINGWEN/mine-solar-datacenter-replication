"""Replay independent scalar SOC code for representative hourly design points."""

from common import H, IT, MI, OUT, R, dry, np, pd
from frontiers import curve
from numba import njit


@njit(cache=True)
def scalar(load, cf, r, h):
    # The end SOC bracket evaluates a monotone annual map, independently of the SIMD warm start.
    def year(x):
        inj = imp = pk = curt = 0.0
        eff = np.sqrt(0.85)
        for l, f in zip(load, cf):
            gen = r * f
            if gen >= l:
                c = min(gen - l, 1.0, (h - x) / eff)
                x += c * eff
                inj += l
                curt += gen - l - c
            else:
                ds = min(l - gen, 1.0, x * eff)
                x -= ds / eff
                inj += gen + ds
                gap = l - gen - ds
                imp += gap
                pk = max(pk, gap)
        return x, np.array([inj / load.sum(), imp, pk, curt])

    low = 0.0
    high = h
    for i in range(55):
        mid = 0.5 * (low + high)
        end, _ = year(mid)
        if end > mid:
            low = mid
        else:
            high = mid
    return year(0.5 * (low + high))[1]


def main():
    rows = []
    files = sorted((MI / "weather").glob("*.npz"))
    for i in np.linspace(0, len(files) - 1, 7, dtype=int):
        fp = files[i]
        with np.load(fp) as w:
            load = dry(IT, w["temperature_c"], 35)
            cf = w["cf_pv"]
        z = curve(load, cf)
        for hi, ri in [(0, 95), (2, 321), (4, 499), (6, 641), (11, 700)]:
            val = scalar(load, cf, R[ri], H[hi])
            delta = np.abs(val - z[hi, ri, :4])
            assert np.max(delta) < 1.0e-7, (fp, delta)
            rows.append(dict(grid=fp.stem, h=H[hi], pv_ratio=R[ri], max_abs_error=delta.max()))
    pd.DataFrame(rows).to_csv(OUT / "scalar_hourly_replay_check.csv", index=False)


if __name__ == "__main__":
    main()
