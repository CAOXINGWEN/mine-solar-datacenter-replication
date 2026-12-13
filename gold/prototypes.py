"""Solve annual, multi-year and thermal scenarios for eight archetypes."""

import json
from common import CFG, H, L, OUT, P, PROFILES, R, S, T, TH, WORKERS, X, air, dry, loop, np, other, pd
from frontiers import curve
from thermal_kernels import lake_kernel, ground_kernel, water_budget_kernel
import concurrent.futures, calendar

A = json.loads((TH / "archetypes.json").read_text())
M = json.loads((TH / "commodity.json").read_text())
U = json.loads((TH / "thermal_priors.json").read_text())
REG = {
    "United States": "United_States",
    "Spain": "Europe_West_North",
    "Australia": "Australia_NZ",
    "Brazil": "Latin_America",
    "China": "China",
    "Poland": "Europe_East_Eurasia",
    "United Kingdom": "Europe_West_North",
}
STATIONS = {
    "AU-COL": "ASN00061387",
    "US-MET": "USC00023668",
    "ES-NIC": "SPE00120512",
    "BR-PIT": "BRM00083566",
}
YEARS = X["years_hydro"]
ROB = X["years_robust"]
K = X["prototype_it_mw"]
COEFF = np.array(X["evap_coeffs"])
AREA = L["usable_land_fraction_eta"]
BASE_ALPHA = P["target_green_share_alpha"]
BASE_T = T["coolant_supply_temp_c"]
rs = np.tile(R, len(H))
hs = np.repeat(H, len(R))


def envelope(load, cf, it):
    z = curve(load, cf).reshape(-1, 5)[:, :3].copy()
    norm = 8760 / len(cf)
    z[:, 1] *= norm
    return (z, float(load.max()), float(it.sum() * norm), float(load.sum() * norm))


def robust(annual):
    a = np.stack([x[0] for x in annual])
    z = a.mean(axis=0)
    z[:, 0] = a[:, :, 0].min(axis=0)
    z[:, 2] = a[:, :, 2].max(axis=0)
    return (z, max(x[1] for x in annual), np.mean([x[2] for x in annual]), np.mean([x[3] for x in annual]))


def option(z, alpha, site, dp, dry_mult, extra, area):
    c, pk, itsum, _ = z
    p = PROFILES[REG[site["country"]]]
    ann = p["annualized"]
    land = K * (0.35 + 0.02 * pk + hs * 0.01 + rs / X["pv_mwp_per_ha"])
    ok = (c[:, 0] >= alpha - 1e-10) & (K * c[:, 2] <= P["grid_import_cap_mw"] + 1e-7) & (land <= area + 1e-7)
    if not ok.any():
        return {"lcoc": np.nan, "pv_mwp": np.nan, "hours": np.nan, "land_ha": np.nan}
    shared = (
        (K * 950000 + dp * 250000 * dry_mult) * p["civil_cost_multiplier"] * ann["civil_ann"]
        + (850000 + 380000 * 18 + 84000 * site["peering_km"]) * ann["line_ann"]
        + extra
    )
    cost = (
        K
        * (
            rs * ann["pv_usd_mw_yr"]
            + np.where(hs > 0, ann["bess_p_usd_mw_yr"] + hs * ann["bess_e_usd_mwh_yr"], 0)
            + c[:, 1] * p["industrial_tariff_usd_mwh"]
            + c[:, 2] * p["demand_charge_usd_mw_yr"]
        )
        + (420000 + 260000 * np.maximum(0.8, np.sqrt(K * rs / X["pv_mwp_per_ha"] / 100) + 0.75))
        * ann["line_ann"]
        + land * p["brownfield_grading_usd_ha"] * ann["land_ann"]
        + shared
    )
    j = np.argmin(np.where(ok, cost, np.inf))
    return {"lcoc": cost[j] / (K * itsum), "pv_mwp": K * rs[j], "hours": hs[j], "land_ha": land[j]}


def analyze(code):
    site = A[code]
    comm = M[site["commodity_group"]]
    profile = PROFILES[REG[site["country"]]]
    ann = profile["annualized"]
    weather = pd.read_parquet(TH / "weather" / f"{code}.parquet")
    y = weather.time_utc.dt.year.to_numpy()
    ta, td, wind, sw, cf = [
        weather[f].to_numpy(dtype=float)
        for f in ("temperature_c", "dew_point_c", "wind_speed_10m_ms", "sw_down_wm2", "cf_pv")
    ]
    it = np.concatenate([np.load(TH / f"it_{8784 if calendar.isleap(yr) else 8760}.npy") for yr in YEARS])
    q = loop(it, ta)
    base = q * K * (1 - X["pump_fraction"])
    area = site["candidate_pv_ha"] * AREA
    idx = {yr: np.flatnonzero(y == yr) for yr in YEARS}
    last = YEARS[-1]

    def yearly(load, yrs):
        return [envelope(load[idx[yr]], cf[idx[yr]], it[idx[yr]]) for yr in yrs]

    rows = []
    scan = []
    evrows = []
    annual = []
    robrows = []
    sif = []
    ground = []
    main_load = dry(it, ta, BASE_T)
    dryyear = yearly(main_load, YEARS)
    dryrob = robust(dryyear[: len(ROB)])
    uncon = option(dryrob, BASE_ALPHA, site, dryrob[1] * K, X["m1_redundancy_factor"], 0, np.inf)
    limited = option(dryrob, BASE_ALPHA, site, dryrob[1] * K, X["m1_redundancy_factor"], 0, area)
    robrows.append(
        dict(
            site_code=code,
            series="M1_robust_land_requirement",
            alpha=BASE_ALPHA,
            years=len(ROB),
            pv_need_mwp=uncon["pv_mwp"],
            robust_h=uncon["hours"],
            land_need_ha=uncon["land_ha"],
            usable_area_ha=area,
            land_ratio=uncon["land_ha"] / area,
            limited_lcoc=limited["lcoc"],
            limited_pv_mwp=limited["pv_mwp"],
        )
    )
    if code not in STATIONS:
        depth = site["working_depth_m"]
        tg = 11.95 if code == "UK-GLA" else max(8.0, ta.mean() + 1 + 28 * max(0, depth - 25) / 1000)
        pars = (
            U["flooded_void_volume_m3_bounds"][1] * 4.186 / 3600,
            U["near_rock_heat_capacity_mwh_th_per_k_bounds"][1],
            U["regional_throughflow_l_s_bounds"][1] * 0.001 * 4.186,
            U["void_to_rock_conductance_mw_per_k_bounds"][1],
            U["rock_to_farfield_conductance_mw_per_k_bounds"][1],
        )
        pump = U["closed_loop_pump_parasitic_mw_per_mw_th"] + 0.012
        extra = comm["m3_vent_dehum_aux_mw_per_mw_it"][1] * K + 0.008 * (K / 10) * 1000 * 9.81 * max(
            30.0, depth
        ) / (1e6 * 0.72)
        bg = K * ((1 + P["electrical_loss_fraction"]) * it + other(ta)) + extra
        for ts in S["supply_c"]:
            tw, tr, qs, trim, err = ground_kernel(
                bg,
                np.zeros(len(it)),
                pars,
                tg,
                ts - T["dry_cooler_approach_k"],
                pump,
                np.zeros(len(it), dtype=np.bool_),
            )
            fac = bg + pump * qs + air(trim, ta, ts)
            assert np.abs(err).max() < 1e-6
            ground.append(
                dict(
                    site_code=code,
                    supply_c=ts,
                    initial_c=tg,
                    accepted_heat_mwh=qs.sum(),
                    pue=fac.sum() / (K * it.sum()),
                    state_residual_mw=np.max(np.abs(err)),
                    trim_hours=int((trim > 1e-6).sum()),
                    source_years=len(YEARS),
                )
            )
    else:
        tgw = float(np.clip(ta.mean() + 1, 6, 26))
        waterarea = site["water_body_ha"] * 1e4
        s = STATIONS[code]
        daily = (
            pd.read_csv(TH / "precip" / f"{s}.csv", parse_dates=["date"]).set_index("date").precipitation_mm
        )
        filled = daily.fillna(daily.groupby(daily.index.month).transform("mean"))
        assert filled.notna().all()
        rain = np.repeat(filled.to_numpy() / 24, 24)
        assert len(rain) == len(q)
        hx = K * 1000 * comm["m2_hex_intake_capex_usd_kw_it"][1] * ann["civil_ann"]

        def chemistry(heat):
            return (
                X["withdrawal_chemistry_fraction"]
                * heat
                * 3600
                / (4.186 * T["loop_delta_t_k"])
                * comm["water_treatment_usd_m3"][1]
            )

        def runlake(ts, scale):
            return lake_kernel(
                base,
                ta,
                td,
                wind,
                sw,
                waterarea,
                X["lake_depth_m"],
                X["lake_flow_m3s"],
                tgw,
                ts - T["dry_cooler_approach_k"],
                X["lake_warm_max_k"],
                X["pump_fraction"],
                scale,
                COEFF,
            )

        def comparison(z1, z2, alpha, extra, m1=None):
            if m1 is None:
                m1 = X["m1_redundancy_factor"]
            d = option(z1, alpha, site, z1[1] * K, m1, 0, area)
            w = option(z2, alpha, site, z1[1] * K, X["m2_full_dry_factor"], extra, area)
            return {
                **{"m1_" + k: v for k, v in d.items()},
                **{"m2_" + k: v for k, v in w.items()},
                "delta_m2_m1": w["lcoc"] - d["lcoc"],
                "land_feasible_both": bool(np.isfinite(w["lcoc"] + d["lcoc"])),
            }

        iy = idx[last]
        main_ev = main_nat = None
        for ts in S["supply_c"] + [14]:
            tw, tn, heat, tr, ev, nat, err, mass = runlake(ts, 1.0)
            assert np.abs(err).max() < 1e-6
            dload = dry(it, ta, ts)
            wload = q + air(np.maximum(q - heat / K, 0), ta, ts)
            z1 = dryyear[-1] if ts == BASE_T else yearly(dload, [last])[0]
            z2 = yearly(wload, [last])[0]
            extra = hx + chemistry(heat[iy]).sum() + (ev[iy] - nat[iy]).sum() * X["water_usd_m3"]
            if ts in S["supply_c"]:
                for a in S["alphas"]:
                    rows.append(
                        dict(
                            site_code=code,
                            architecture="single_loop_vs_lake",
                            year=last,
                            supply_c=ts,
                            alpha=a,
                            **comparison(z1, z2, a, extra),
                        )
                    )
                for a in S["alpha_zoom"]:
                    scan.append(dict(site_code=code, supply_c=ts, alpha=a, **comparison(z1, z2, a, extra)))
            if ts == 14:
                for a in S["alphas"]:
                    rows.append(
                        dict(
                            site_code=code,
                            architecture="chilled14_vs_mixed_lake",
                            year=last,
                            supply_c=ts,
                            alpha=a,
                            **comparison(z1, z2, a, extra),
                        )
                    )
                deep = yearly(q, [last])[0]
                # Strict thermocline upper bound: all heat accepted, with chemistry and a clearly tagged incremental surface-water prior.
                assert main_ev is not None and main_nat is not None
                inc_prior = (main_ev[iy] - main_nat[iy]).sum()
                sif.append(
                    dict(
                        site_code=code,
                        case="14C_10C_deep_upper_bound",
                        alpha=BASE_ALPHA,
                        deep_temp_c=10,
                        water_basis="35C surface increment; legacy deep upper bound",
                        **comparison(
                            z1,
                            deep,
                            BASE_ALPHA,
                            hx + chemistry(K * q[iy]).sum() + inc_prior * X["water_usd_m3"],
                        ),
                    )
                )
            if ts != BASE_T:
                continue
            main_ev, main_nat = ev, nat
            for a in S["alphas"]:
                sif.append(
                    dict(site_code=code, case="symmetric_2N", alpha=a, **comparison(z1, z2, a, extra, 2.0))
                )
            dual = q + air(0.75 * q, ta, ts) + air(0.25 * q, ta, 20)
            dualw = (
                q
                + air(np.maximum(0.75 * q - np.minimum(0.75 * q, heat / K), 0), ta, ts)
                + air(0.25 * q, ta, 20)
            )
            zd = yearly(dual, [last])[0]
            for a in S["alphas"]:
                dr = option(zd, a, site, zd[1] * K, X["m1_redundancy_factor"], 0, area)
                rows.append(
                    dict(
                        site_code=code,
                        architecture="75_25_dual_dry_35_20",
                        year=last,
                        supply_c=ts,
                        alpha=a,
                        **{"m1_" + k: v for k, v in dr.items()},
                    )
                )
            lakes = yearly(wload, ROB)
            rw = robust(lakes)
            watermean = np.mean(
                [((ev - nat + chemistry(heat))[idx[yr]]).sum() * 8760 / len(idx[yr]) for yr in ROB]
            )
            for a in S["alphas"]:
                robrows.append(
                    dict(
                        site_code=code,
                        series="M2_vs_M1_robust",
                        years=len(ROB),
                        alpha=a,
                        **comparison(dryrob, rw, a, hx + watermean),
                    )
                )
            for mult in T["evaporation_coeff_sensitivity"]:
                vals = water_budget_kernel(
                    base,
                    ta,
                    td,
                    wind,
                    sw,
                    rain,
                    waterarea,
                    X["lake_depth_m"],
                    X["lake_flow_m3s"],
                    tgw,
                    ts - T["dry_cooler_approach_k"],
                    X["lake_warm_max_k"],
                    X["pump_fraction"],
                    0.0,
                    0.0,
                    0.0,
                    0.5,
                    mult,
                    COEFF,
                )
                assert (
                    np.isfinite(vals).all()
                    and np.abs(vals[:, 14:16]).max() < 1e-5
                    and np.abs(vals[:, 12:14]).max() < 1e-4
                )
                wet = q + air(np.maximum(q - vals[:, 11] / K, 0), ta, ts)
                yrs = YEARS if mult == 1.0 else [last]
                wyears = yearly(wet, yrs)
                for yr, zw in zip(yrs, wyears):
                    ix = idx[yr]
                    za = dryyear[YEARS.index(yr)]
                    inc = (vals[ix, 9] - vals[ix, 3]).sum()
                    full = vals[ix, 9].sum()
                    chem = chemistry(vals[ix, 11]).sum()
                    inccomp = comparison(za, zw, BASE_ALPHA, hx + inc * X["water_usd_m3"] + chem)
                    fullcomp = comparison(za, zw, BASE_ALPHA, hx + full * X["water_usd_m3"] + chem)
                    rec = dict(
                        site_code=code,
                        year=yr,
                        evap_factor=mult,
                        natural_evap_m3=vals[ix, 2].sum(),
                        heated_evap_m3=vals[ix, 8].sum(),
                        direct_rain_m3=rain[ix].sum() * waterarea / 1000,
                        natural_deficit_m3=(vals[ix, 2].sum() - rain[ix].sum() * waterarea / 1000),
                        increment_share=(vals[ix, 8] - vals[ix, 2]).sum() / vals[ix, 8].sum(),
                        incremental_makeup_m3=inc,
                        total_makeup_m3=full,
                        delta_inc=inccomp["delta_m2_m1"],
                        delta_full=fullcomp["delta_m2_m1"],
                        m1_lcoc=inccomp["m1_lcoc"],
                        m2_inc_lcoc=inccomp["m2_lcoc"],
                        m2_full_lcoc=fullcomp["m2_lcoc"],
                        land_feasible_both=inccomp["land_feasible_both"],
                    )
                    if yr == last:
                        evrows.append(rec)
                    if mult == 1.0:
                        annual.append(rec)
    print(code, len(rows), len(annual), flush=True)
    return [rows, scan, evrows, annual, robrows, sif, ground]


def main():
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(3, WORKERS)) as ex:
        results = list(ex.map(analyze, list(A)))
    files = [
        "wp2_archetypes_thermal_full.parquet",
        "wp2_high_alpha_fine_scan.csv",
        "wp2_evap_sensitivity.csv",
        "wp2_continuous_hydrology_19yr.csv",
        "wp2_robust_15yr.csv",
        "wp2_si_thermal.csv",
        "wp2_underground_thermal.csv",
    ]
    for fname, parts in zip(files, zip(*results)):
        frame = pd.DataFrame([r for part in parts for r in part])
        frame.insert(0, "baseline_id", CFG["baseline_id"])
        if fname.endswith("parquet"):
            frame.to_parquet(OUT / fname, index=False)
        else:
            frame.to_csv(OUT / fname, index=False)


if __name__ == "__main__":
    main()
