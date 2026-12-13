"""Independent weather holdout and archetype inputs for the extended data."""

import concurrent.futures
from common import DATA, H, OUT, PROFILES, R, TH, WORKERS, dry, np, pd
from economy import design, solve
from portfolios import population
from prototypes import A, STATIONS
from frontiers import curve
from numba import njit
import calendar


@njit(cache=True)
def replay(load, gen, k, h, cap, reserve):
    eff = np.sqrt(0.85)
    soc = k * h * 0.5
    out = np.empty((len(load), 4))
    for i in range(len(load)):
        l = load[i] * k
        direct = min(gen[i], l)
        spill = gen[i] - direct
        need = l - direct
        ch = min(spill, k, (k * h - soc) / eff)
        soc += ch * eff
        # Reserve can discharge below its floor whenever imports would breach the cap.
        dis = min(k, need, soc * eff, max(max(0.0, soc - k * h * reserve) * eff, need - cap))
        soc -= dis / eff
        grid = min(max(0.0, need - dis), cap)
        out[i] = np.array([direct + dis, grid, max(0.0, need - dis - grid), soc])
    return out


def ityears(ys):
    return np.concatenate(
        [np.load(TH / f"it_{8784 if calendar.isleap(int(y)) else 8760}.npy") for y in np.unique(ys)]
    )


def hold(s):
    gid = s["site_id"]
    with np.load(DATA / "holdout" / f"{gid}.npz") as obs:
        w = pd.DataFrame(
            {
                "time_utc": pd.to_datetime(obs["hours"], unit="h", utc=True),
                "temperature_c": obs["temperature_c"],
                "cf_pv": obs["cf_pv"],
            }
        )
    ys = w.time_utc.dt.year.to_numpy()
    it = ityears(ys)
    cf = w.cf_pv.to_numpy()
    load = dry(it, w.temperature_c.to_numpy(), 35)
    zs = []
    rows = []
    for yr in range(2005, 2020):
        ix = ys == yr
        cc = curve(load[ix], cf[ix])
        norm = 8760 / ix.sum()
        cc[:, :, 1] *= norm
        cc[:, :, 3] *= norm
        zs.append(cc)
    z = dict(
        curves=np.mean(zs, axis=0),
        load_sum=load[ys < 2020].mean() * 8760,
        load_max=load[ys < 2020].max(),
        it_sum=it[ys < 2020].mean() * 8760,
        cf_sum=cf[ys < 2020].mean() * 8760,
    )
    z["curves"][:, :, 0] = np.min(np.array(zs)[:, :, :, 0], axis=0)
    z["curves"][:, :, 2] = np.max(np.array(zs)[:, :, :, 2], axis=0)
    p = PROFILES[s["econ_region"]]
    res = solve(
        z,
        p,
        design(z, p),
        0.7,
        0.65 * s["yard_all_0km_clean_15"],
        0,
        s["expanded_power_km"],
        s["compute_peering_km"],
    )
    for pre, kcol in [("physical", "kmax"), ("economic_own_min", "kcost")]:
        col = "physical" if pre == "physical" else "economic"
        k = res[kcol]
        if k <= 1e-10:
            rows.extend(
                dict(site_id=gid, objective=pre, year=y, k=0.0, land_feasible=False)
                for y in range(2005, 2024)
            )
            continue
        r = res[col + "_r"]
        h = res[col + "_h"]
        a = replay(load, cf * k * r, k, h, 60.0, 0)
        for yr in np.unique(ys):
            m = ys == yr
            share = a[m, 0].sum() / (k * load[m].sum())
            ens = a[m, 2].sum()
            rows.append(
                dict(
                    site_id=gid,
                    objective=pre,
                    year=yr,
                    k=k,
                    r=r,
                    h=h,
                    land_feasible=True,
                    green_share=share,
                    eens_mwh=ens,
                    joint_pass=share >= 0.7 - 1e-7 and ens < 1e-4,
                )
            )
    return rows


def archetypes():
    rob = (
        pd.read_csv(OUT / "wp2_robust_15yr.csv")
        .query("series=='M1_robust_land_requirement'")
        .set_index("site_code")
    )
    pp = []
    wind = []
    stress = []
    for code in A:
        w = pd.read_parquet(TH / "weather" / f"{code}.parquet")
        ys = w.time_utc.dt.year.to_numpy()
        it = ityears(ys)
        load = dry(it, w.temperature_c.to_numpy(), 35)
        cf = w.cf_pv.to_numpy()
        u = np.maximum(0, w.wind_speed_10m_ms.to_numpy()) * 10**0.14
        wc = 0.9 * np.where((u >= 3) & (u <= 25), np.clip((u**3 - 27) / (11.5**3 - 27), 0, 1), 0.0)
        # Same total installed MW wind+PV and the same load; finite, upper grid limit.
        ratio = R[-1]
        hyb = 0.5 * (wc + cf)
        wind.append(
            dict(
                site_code=code,
                ratio=ratio,
                mean_pv_cf=cf.mean(),
                mean_wind_cf=wc.mean(),
                pv_ceiling=np.minimum(load, ratio * cf).sum() / load.sum(),
                hybrid_ceiling=np.minimum(load, ratio * hyb).sum() / load.sum(),
            )
        )
        if code not in STATIONS:
            continue
        rr = np.geomspace(0.35, 28, 40)
        v = curve(load, cf, rr * load.mean())
        for j, h in enumerate(H):
            for i, r in enumerate(rr):
                pp.append(dict(site_code=code, h=h, ratio_mean_load=r, green_share=v[j, i, 0]))
        design0 = rob.loc[code]
        k = 10.0
        r = design0.pv_need_mwp / k
        h = design0.robust_h
        for f in np.linspace(0, 1, 11):
            a = replay(load, cf * r * k, k, h, 4.5, f)
            for yr in range(2020, 2024):
                m = ys == yr
                stress.append(
                    dict(
                        site_code=code,
                        year=yr,
                        reserve_fraction=f,
                        k=k,
                        r=r,
                        h=h,
                        green_share=a[m, 0].sum() / (k * load[m].sum()),
                        eens_mwh=a[m, 2].sum(),
                        loss_hours=(a[m, 2] > 1e-4).sum(),
                    )
                )
    for vals, name in [(pp, "phase_surface"), (wind, "wind"), (stress, "reserve_stress")]:
        pd.DataFrame(vals).to_csv(OUT / f"wp2_{name}.csv", index=False)


def main():
    panel = pd.read_csv(DATA / "holdout/panel27.csv")
    ids = set(panel.cheng_site_id.astype(str))
    ss = [s for s in population() if s["kind"] == "mine" and s["site_id"] in ids]
    assert len(ss) == 27
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(3, WORKERS)) as ex:
        rr = list(ex.map(hold, ss))
    pd.DataFrame([row for block in rr for row in block]).to_csv(OUT / "wp2_holdout_27sites.csv", index=False)
    archetypes()


if __name__ == "__main__":
    main()
