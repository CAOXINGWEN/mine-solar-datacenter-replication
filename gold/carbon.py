"""Replay annual dispatch, allocate shared substations and calculate lifecycle ledgers."""

from common import BASE, C, DATA, IT, L, MI, OUT, P, S, T, WORKERS, dry, np, pd
import concurrent.futures
from numba import njit


@njit(cache=True)
def hourly(load, cf, k, r, h, derate, rte):
    n = len(load)
    eff = np.sqrt(rte)
    out = np.zeros((n, 5))
    soc = 0.0
    for cycle in range(10):
        begin = soc
        for i in range(n):
            gen = k * r * cf[i] * derate
            l = k * load[i]
            direct = min(l, gen)
            ch = min(gen - direct, k, max(0.0, k * h - soc) / eff)
            soc += ch * eff
            ds = min(l - direct, k, max(0.0, soc) * eff)
            soc -= ds / eff
            out[i, 0] = direct + ds
            out[i, 1] = l - direct - ds
            out[i, 2] = gen - direct - ch
            out[i, 3] = ch - ds
            out[i, 4] = direct
        if cycle >= 1 and abs(soc - begin) < 1e-6:
            break
        if cycle == 1 and soc > begin + 1e-6:
            soc = k * h
    assert abs(soc - begin) < 1e-6
    return out


def subnational(country, lon, lat, ef):
    if country == "United States":
        return 245 if lon < -114 else (410 if lon < -104 else (435 if lon < -95 else 390))
    if country == "China":
        return 650 if lat >= 34 else (220 if lon < 108 else (430 if lat < 27 else 520))
    if country == "Australia":
        return 510 if lon < 129 else (240 if lon < 138 else 650)
    if country == "Canada":
        return 520 if -120 <= lon <= -101 else 35
    return ef


def cohortdata():
    mines = pd.read_parquet(
        OUT / "wp3_mines_60grid_gold.parquet",
        filters=[
            ("alpha", "==", P["target_green_share_alpha"]),
            ("supply_c", "==", int(T["coolant_supply_temp_c"])),
            ("slope_deg", "==", int(L["dem_slope_threshold_deg"])),
            ("eta", "==", L["usable_land_fraction_eta"]),
        ],
    )
    static = pd.read_parquet(MI / "mines_1523.parquet").merge(
        pd.read_parquet(DATA / "mine_factors.parquet"), on="cheng_site_id", validate="1:1"
    )
    static["site_id"] = static.cheng_site_id.astype(str)
    paired = pd.read_csv(OUT / "wp3_physical_greenfield_pair.csv", dtype={"site_id": str}).query(
        "storage=='flex'"
    )
    mines = mines.merge(paired[["site_id", "physical_greenfield_land_ha"]], on="site_id", validate="1:1")
    return mines.merge(
        static[
            [
                "site_id",
                "rep_lon",
                "rep_lat",
                "hv_corridor_km",
                "backbone_compute_km",
                "country_carbon_gco2_kwh",
            ]
        ],
        on="site_id",
        validate="1:1",
    )


def run_site(group):
    gid, ss = group
    Kcap = P["grid_import_cap_mw"]
    n_year = C["evaluation_horizon_yr"]
    rate = C["pv_degradation_rate_yr"]
    with np.load(MI / "weather" / f"{gid}.npz") as w:
        cf = w["cf_pv"]
        load = dry(IT, w["temperature_c"], T["coolant_supply_temp_c"])
    out = []
    hourdir = BASE / "cache/gridnodes"
    hourdir.mkdir(exist_ok=True)
    for s in ss:
        if s["kmax"] <= 1e-10:
            continue
        for name, key, pre in [("physical", "kmax", "physical"), ("economic", "e_cost", "economic")]:
            k = s[key]
            if k <= 1e-10:
                continue
            r = s[pre + "_r"]
            h = s[pre + "_h"]
            hv = s["hv_corridor_km"]
            f = s["backbone_compute_km"]
            ef = s["country_carbon_gco2_kwh"]
            common = dict(
                site_id=s["site_id"],
                cohort=s["cohort"],
                country=s["country"],
                basis=name,
                k=k,
                h=h,
                r=r,
                onsite_land=s[pre + "_land_ha"],
                land=s[pre + "_greenfield_land_ha"],
                candidate_it60=bool(k <= Kcap + 1e-9),
                hourly_grid_comparator=bool(k * load.max() <= Kcap + 1e-9),
                it_mwh=k * IT.sum(),
                ef=ef,
                subnational_ef=subnational(s["country"], s["rep_lon"], s["rep_lat"], ef),
                hv_km=hv,
                fibre_km=f,
            )
            for year in range(n_year):
                factor = (1 - rate) ** year
                arr = hourly(load, cf, k, r, h, factor, P["bess_roundtrip_efficiency"])
                gen = k * r * cf * factor
                green, grid, curtail, loss, direct = arr.T
                if year == 0:
                    np.testing.assert_allclose(
                        [green.sum(), grid.sum(), curtail.sum()],
                        [s[pre + "_green_mwh"], s[pre + "_grid_mwh"], s[pre + "_curtail_mwh"]],
                        rtol=1e-8,
                        atol=1e-6,
                    )
                    np.savez_compressed(hourdir / f"{s['site_id']}_{name}.npz", imports=grid)
                served_grid = np.minimum(grid, Kcap)
                eens = np.maximum(grid - Kcap, 0)
                frac = IT / load
                flows = dict(
                    pv_mwh=gen.sum(),
                    green_mwh=green.sum(),
                    grid_mwh=served_grid.sum(),
                    uncapped_import_mwh=grid.sum(),
                    curtail_mwh=curtail.sum(),
                    loss_mwh=loss.sum(),
                    green_it_mwh=(green * frac).sum(),
                    grid_it_mwh=(served_grid * frac).sum(),
                    cool_aux_mwh=((green + served_grid) * (1 - frac)).sum(),
                    direct_mwh=direct.sum(),
                    export_mwh=np.minimum(curtail, np.maximum(Kcap - served_grid, 0)).sum(),
                    eens_mwh=eens.sum(),
                    grid_peak_mw=grid.max(),
                )
                assert (
                    abs(
                        flows["pv_mwh"]
                        + flows["grid_mwh"]
                        - sum(
                            flows[k]
                            for k in (
                                "curtail_mwh",
                                "loss_mwh",
                                "green_it_mwh",
                                "grid_it_mwh",
                                "cool_aux_mwh",
                            )
                        )
                    )
                    < 1e-5
                )
                out.append(dict(**common, year=year + 1, pv_factor=factor, **flows))
    return out


def run():
    sites = cohortdata()
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(3, WORKERS)) as e:
        rr = list(
            e.map(run_site, [(g, x.to_dict("records")) for g, x in sites.groupby("grid_id")], chunksize=2)
        )
    df = pd.DataFrame([x for block in rr for x in block])
    df.to_parquet(OUT / "wp5_site_years.parquet", index=False)
    flows = []
    carbon = []
    years = []
    spatial = []
    shared = []
    luc = pd.read_csv(OUT / "wp5_luc_site_densities.csv", dtype={"site_id": str}).set_index("site_id")
    solar = {
        "United States",
        "Australia",
        "Chile",
        "Spain",
        "Germany",
        "Greece",
        "Italy",
        "Portugal",
        "Mexico",
    }
    coal = {"China", "South Africa", "India", "Indonesia", "Poland", "Kazakhstan", "Mongolia", "Turkey"}
    for (cohort, basis), grp in df.groupby(["cohort", "basis"]):
        for scope, table in [
            ("all_positive", grp),
            ("it_le60", grp.loc[grp.candidate_it60]),
            ("grid_only_peak_le60", grp.loc[grp.hourly_grid_comparator]),
        ]:
            first = table[table.year == 1].copy()
            if first.empty:
                continue
            n = len(first)
            missing = int(first.ef.isna().sum())
            assert n == first.site_id.nunique()
            info = dict(cohort=cohort, basis=basis, scope=scope, n_sites=n, carbon_factor_missing_n=missing)
            ff = {
                "pv_twh": first.pv_mwh.sum() / 1e6,
                "grid_twh": first.grid_mwh.sum() / 1e6,
                "curtail_twh": first.curtail_mwh.sum() / 1e6,
                "bess_loss_twh": first.loss_mwh.sum() / 1e6,
                "cool_aux_twh": first.cool_aux_mwh.sum() / 1e6,
                "it_green_twh": first.green_it_mwh.sum() / 1e6,
                "it_grid_twh": first.grid_it_mwh.sum() / 1e6,
            }

            def balanced(d, keys, target):
                x = np.array([d[k] * 100 for k in keys])
                q = np.floor(x).astype(int)
                diff = target - q.sum()
                assert 0 <= diff <= len(x)
                q[np.argsort(-(x - q))[:diff]] += 1
                return {k + "_display": f"{v / 100:.2f}" for k, v in zip(keys, q)}

            ncent = round((ff["pv_twh"] + ff["grid_twh"]) * 100)
            flows.append(
                dict(
                    **info,
                    **ff,
                    **balanced(ff, list(ff)[:2], ncent),
                    **balanced(ff, list(ff)[2:], ncent),
                    it_gw=first.k.sum() / 1000,
                    it_twh=first.it_mwh.sum() / 1e6,
                    facility_twh=(first.grid_mwh + first.green_mwh).sum() / 1e6,
                    iea_it_growth_pct=first.it_mwh.sum() / 1e6 / C["iea_growth_denominator_twh_yr"] * 100,
                    iea_growth_pct=(first.grid_mwh + first.green_mwh).sum()
                    / 1e6
                    / C["iea_growth_denominator_twh_yr"]
                    * 100,
                    land_km2=first.land.sum() / 100,
                )
            )
            zonal = first.merge(luc, left_on="site_id", right_index=True, validate="1:1")
            assert zonal.complete_cells.gt(0).all()
            for country, gg in [("GLOBAL", zonal), *zonal.groupby("country")]:
                spatial.append(
                    dict(
                        **info,
                        country=country,
                        country_n=len(gg),
                        land_ha=gg.land.sum(),
                        **{
                            f"avoided_{k}_mt": np.sum(gg.land * gg[k + "_tco2_ha"]) / 1e6
                            for k in ("p10", "mean", "p90")
                        },
                    )
                )
            # The full-output series uses dated weather. The 0% case replays identical assets and weather every year.
            group0 = first
            emb = first.k * first.r * 800 / 1e6
            batt = first.k * first.h * 100 / 1e6
            for yr, gy in table.groupby("year"):
                for deg, g in [(0.0, group0), (C["pv_degradation_rate_yr"], gy)]:
                    years.append(
                        dict(
                            **info,
                            year=yr,
                            pv_degradation=deg,
                            green_twh=g.green_mwh.sum() / 1e6,
                            grid_twh=g.grid_mwh.sum() / 1e6,
                            unserved_mwh=g.eens_mwh.sum(),
                            meets_alpha=int(
                                (
                                    (g.green_mwh / (g.green_mwh + g.uncapped_import_mwh))
                                    >= P["target_green_share_alpha"] - 1e-9
                                ).sum()
                            ),
                            firstyear_factor_gross_mt=(g.green_mwh * g.ef.fillna(0)).sum() / 1e9,
                        )
                    )
            for horizon in S["life_years"]:
                for deg, ts in [
                    (
                        0.0,
                        pd.concat(
                            [group0.assign(year=yr) for yr in range(1, horizon + 1)], ignore_index=True
                        ),
                    ),
                    (C["pv_degradation_rate_yr"], table[table.year <= horizon]),
                ]:
                    for dec in S["grid_decarbonisation_rates"]:
                        weight = (1 - dec) ** (ts.year - 1)
                        national = (weight * ts.green_mwh * ts.ef.fillna(0)) / 1e9
                        base = national.sum()
                        fixed = emb.sum() + batt.sum() * int(np.ceil(horizon / 15))
                        co = ts.country.values
                        mod = np.where(
                            np.isin(co, list(solar)), 0.675, np.where(np.isin(co, list(coal)), 0.938, 0.85)
                        )
                        sev = np.where(
                            np.isin(co, list(solar)), 0.575, np.where(np.isin(co, list(coal)), 0.90, 0.8)
                        )
                        line_lo = (first.hv_km * 80 + 200 + first.fibre_km * 5).sum() / 1e6
                        line_hi = (first.hv_km * 120 + 300 + first.fibre_km * 8).sum() / 1e6
                        carbon.append(
                            dict(
                                **info,
                                horizon=horizon,
                                pv_degradation=deg,
                                grid_decarb=dec,
                                gw=first.k.sum() / 1000,
                                land_km2=first.land.sum() / 100,
                                embodied_mt=fixed,
                                gross_cum_mt=base,
                                net_cum_mt=base - fixed,
                                net_annual_mt=(base - fixed) / horizon,
                                subnational_net_cum_mt=(
                                    weight * ts.green_mwh * ts.subnational_ef.fillna(0)
                                ).sum()
                                / 1e9
                                - fixed,
                                moderate_net_cum_mt=(national * mod).sum() - fixed,
                                severe_net_cum_mt=(national * sev).sum() - fixed,
                                offsite_low_mt=line_lo,
                                offsite_high_mt=line_hi,
                                export60_extra_mt=(weight * ts.export_mwh * ts.ef.fillna(0)).sum() / 1e9,
                            )
                        )
    for (cohort, basis), g in df[df.year == 1].groupby(["cohort", "basis"]):
        q = g.merge(sites[["site_id", "substation_id"]], on="site_id", validate="1:1")
        for node, gr in q.groupby("substation_id"):
            imports = sum(
                np.load(BASE / "cache/gridnodes" / f"{id}_{basis}.npz")["imports"] for id in gr.site_id
            )
            peak = imports.max()
            mult = min(1.0, P["grid_import_cap_mw"] / max(peak, 1e-12))
            shared.append(
                dict(
                    cohort=cohort,
                    basis=basis,
                    substation_id=node,
                    n_sites=len(gr),
                    individual_mw=gr.k.sum(),
                    concurrent_peak_mw=peak,
                    proportional_shared_mw=gr.k.sum() * mult,
                )
            )
    for data, f in [
        (shared, "wp3_shared_substation.csv"),
        (flows, "wp5_carbon_energy_balance.csv"),
        (years, "wp5_degradation_25yr.csv"),
        (spatial, "wp5_luc_spatial_carbon.csv"),
        (carbon, "wp5_carbon_scenarios.csv"),
    ]:
        pd.DataFrame(data).to_csv(OUT / f, index=False)


if __name__ == "__main__":
    run()
