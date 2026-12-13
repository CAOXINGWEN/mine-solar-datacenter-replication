"""Materialize environmental factors and the underground heat sink envelope."""

import calendar
from thermal_kernels import ground_kernel
from common import DATA, OUT, TH, np, other, pd
from prototypes import A, M, STATIONS, U, YEARS
from itertools import product
from shutil import copyfile

AS = OUT / "figure_inputs"
AS.mkdir(parents=True, exist_ok=True)


def extras():
    ground = []
    for code in sorted(set(A) - set(STATIONS)):
        site = A[code]
        w = pd.read_parquet(TH / "weather" / f"{code}.parquet")
        ys = w.time_utc.dt.year.to_numpy()
        it = np.concatenate([np.load(TH / f"it_{8784 if calendar.isleap(yr) else 8760}.npy") for yr in YEARS])
        ta = w.temperature_c.to_numpy()
        depth = site["working_depth_m"]
        tg = 11.95 if code == "UK-GLA" else max(8.0, ta.mean() + 1 + 28 * max(0, depth - 25) / 1000)
        pump = U["closed_loop_pump_parasitic_mw_per_mw_th"] + 0.012
        bg = (
            10 * (1.04 * it + other(ta))
            + 10 * M[site["commodity_group"]]["m3_vent_dehum_aux_mw_per_mw_it"][1]
            + 0.008 * 1000 * 9.81 * max(30.0, depth) / (1e6 * 0.72)
        )
        for fl, uw, uf in product(
            U["regional_throughflow_l_s_bounds"],
            U["void_to_rock_conductance_mw_per_k_bounds"],
            U["rock_to_farfield_conductance_mw_per_k_bounds"],
        ):
            g = fl * 0.001 * 4.186
            par = (320000 * 4.186 / 3600, 3600.0, g, uw, uf)
            tw, tr, qs, trim, err = ground_kernel(
                bg, np.zeros(len(it)), par, tg, 31.0, pump, np.zeros(len(it), dtype=np.bool_)
            )
            ground.append(
                dict(
                    site_code=code,
                    flow_ls=fl,
                    void_rock=uw,
                    farfield=uf,
                    steady_sink_mw=max(0.0, 31 - tg) * (g + uw * uf / (uw + uf)),
                    heat_mwh=qs.sum(),
                    adv_fraction=g * (tw - tg).sum() / max(qs.sum(), 1e-9),
                )
            )
    pd.DataFrame(ground).to_csv(AS / "ground_envelope.csv", index=False)
    copyfile(DATA / "standard_lake_climate.csv", AS / "standard_lake_climate.csv")
    for name in ("wp5_luc_site_densities.csv", "wp5_luc_gez_weights.csv"):
        copyfile(DATA / name, OUT / name)


if __name__ == "__main__":
    extras()
