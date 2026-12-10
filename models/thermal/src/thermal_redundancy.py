"""Compare step and ramp cooling controls and system redundancy at four sites."""
import itertools
import json
import numpy as np
import pandas as pd
import thermal_support as eng
import solver_core as old
from physical_kernels import lake_kernel
OUT_DIR=eng.BASE/'results'
def profile_country(country: str) -> str:
    return {
        "Australia": "Australia_NZ",
        "Spain": "Europe_West_North",
        "United States": "United_States",
        "Brazil": "Latin_America",
    }[country]


def facility_custom(it: np.ndarray, ta: np.ndarray, arch: str, accepted: np.ndarray | None = None, transition_35: bool = False) -> np.ndarray:
    loss = 0.04
    cap = 7.5
    q = (it + eng.other_load(ta) + loss * it) / (1.0 - 0.022)
    qs = np.zeros(len(it)) if accepted is None else accepted
    if arch == "single35":
        el = eng.air(np.maximum(q - qs, 0.0), ta, 35.0, cap, transition=transition_35)
    elif arch == "dual35":
        el = eng.air(np.maximum(0.75 * q - qs, 0.0), ta, 35.0, cap, transition=transition_35) + eng.air(0.25 * q, ta, 20.0, cap, transition=True)
    elif arch == "chilled14":
        el = eng.air(np.maximum(q - qs, 0.0), ta, 14.0, cap, transition=True)
    else:
        raise ValueError(arch)
    return q + el


def solve_fixed10(
    z: dict,
    alpha: float,
    mode: str,
    site: dict,
    dry_peak_mw: float,
    dry_mult: float = 1.0,
    hex_ann: float = 0.0,
    water_ann: float = 0.0,
    ratios_override: np.ndarray | None = None,
) -> dict:
    k = 10.0
    p = eng.P[profile_country(site["country"])]
    ann = p["annualized"]
    if ratios_override is None:
        c, r, h, lu = old.design_arrays(z, mode)
    else:
        # Custom dense grid arrays
        hs = old.H if mode == "flex48" else np.array([8.0])
        h_idx = np.arange(len(old.H)) if mode == "flex48" else np.array([int(np.where(old.H == 8.0)[0][0])])
        c = z["curves"][h_idx].reshape(-1, 5)
        r = np.tile(ratios_override, len(hs))
        h = np.repeat(hs, len(ratios_override))
        lu = 0.35 + 0.02 * float(z["load_max"]) + r / 0.50 + 0.01 * h

    # Annual costs matching exact legacy_solver / run_history_thermal basis
    pv_cost = k * r * ann["pv_usd_mw_yr"]
    bess_cost = k * np.where(h > 0, ann["bess_p_usd_mw_yr"] + h * ann["bess_e_usd_mwh_yr"], 0.0)
    grid_e = k * c[:, 1] * p["industrial_tariff_usd_mwh"]
    grid_d = k * c[:, 2] * p["demand_charge_usd_mw_yr"]
    shell = k * 950_000.0 * p["civil_cost_multiplier"] * ann["civil_ann"]
    cool = dry_peak_mw * 250_000.0 * p["civil_cost_multiplier"] * ann["civil_ann"] * dry_mult
    coll = (420_000.0 + 260_000.0 * np.maximum(0.8, np.sqrt(k * r / 0.50 / 100.0) + 0.75)) * ann["line_ann"]
    la = k * lu
    land_cost = la * p["brownfield_grading_usd_ha"] * ann["land_ann"]
    ext = (850_000.0 + 380_000.0 * 18.0 + 84_000.0 * site["peering_km"]) * ann["line_ann"]
    co = pv_cost + bess_cost + grid_e + grid_d + shell + cool + coll + land_cost + ext + hex_ann + water_ann

    ok = (c[:, 0] >= alpha - 1e-10) & (k * c[:, 2] <= 60.0 + 1e-7) & (la <= site["candidate_pv_ha"] + 1e-7)
    if not ok.any():
        return dict(feasible=False, lcoc=np.nan, h=np.nan, r=np.nan, pv_mwp=np.nan)
    j = int(np.argmin(np.where(ok, co, np.inf)))
    return dict(
        feasible=True,
        lcoc=float(co[j] / (k * float(z["it_sum"]))),
        h=float(h[j]),
        r=float(r[j]),
        pv_mwp=float(k * r[j]),
        land_ha=float(la[j]),
    )


def run_thermal_audit() -> pd.DataFrame:
    rows = []
    sites = ["AU-COL", "ES-NIC", "US-MET", "BR-PIT"]
    for code in sites:
        site = eng.ARCH[code]
        comm = eng.COMM[site["commodity_group"]]
        p = eng.P[profile_country(site["country"])]
        ann = p["annualized"]
        w = pd.read_parquet(eng.WEATHER / f"{code}.parquet")
        years = w.time_utc.dt.year.to_numpy()
        it = np.concatenate([eng.unit_it(y) for y in range(2005, 2024)])
        ta = w.temperature_c.to_numpy()
        td = w.dew_point_c.to_numpy()
        wind = w.wind_speed_10m_ms.to_numpy()
        sw = w.sw_down_wm2.to_numpy()
        cf = w.cf_pv.to_numpy()
        tgw = float(np.clip(ta.mean() + 1.0, 6.0, 26.0))
        base10 = 10.0 * (it + eng.other_load(ta) + 0.04 * it)
        q_full = base10 / (1.0 - 0.022)
        hex_ann_1x = 10_000.0 * comm["m2_hex_intake_capex_usd_kw_it"][1] * ann["civil_ann"]

        m23 = years == 2023

        # 1) 35 C: step switch vs 6 K series precooling ramp (31-37 C)
        tw35, tn35, qs35, trim35, evap35, nat35, err35, _ = lake_kernel(
            base10, ta, td, wind, sw, site["water_body_ha"] * 1e4, 12.0, 0.015, tgw, 31.0, 3.0, 0.022
        )
        assert abs(err35).max() < 1e-6
        chem35 = 0.025 * qs35 * 3600.0 / (4.186 * 6.0) * comm["water_treatment_usd_m3"][1]
        inc_w35 = float((evap35[m23] - nat35[m23]).sum())
        chem_w35 = float(chem35[m23].sum())

        dry35_step = facility_custom(it, ta, "single35", None, transition_35=False)
        dry35_ramp = facility_custom(it, ta, "single35", None, transition_35=True)
        wet35_step = facility_custom(it, ta, "single35", qs35 / 10.0, transition_35=False)
        wet35_ramp = facility_custom(it, ta, "single35", qs35 / 10.0, transition_35=True)
        trim_peak35_mw = float(np.maximum(q_full[m23] - qs35[m23], 0.0).max())
        dry_peak35_step = float(dry35_step[m23].max() * 10.0)
        dry_peak35_ramp = float(dry35_ramp[m23].max() * 10.0)

        z_dry_step = eng.curves_from(dry35_step[m23], cf[m23], it[m23])
        z_dry_ramp = eng.curves_from(dry35_ramp[m23], cf[m23], it[m23])
        z_wet_step = eng.curves_from(wet35_step[m23], cf[m23], it[m23])
        z_wet_ramp = eng.curves_from(wet35_ramp[m23], cf[m23], it[m23])

        # 2) 14 C: well-mixed 12 m lake vs stratified 10 C deep hypolimnion (full heat rejection qs=q_full)
        tw14, tn14, qs14_mix, trim14, evap14, nat14, err14, _ = lake_kernel(
            base10, ta, td, wind, sw, site["water_body_ha"] * 1e4, 12.0, 0.015, tgw, 10.0, 3.0, 0.022
        )
        assert abs(err14).max() < 1e-6
        chem14_mix = 0.025 * qs14_mix * 3600.0 / (4.186 * 6.0) * comm["water_treatment_usd_m3"][1]
        chem14_strat = 0.025 * q_full * 3600.0 / (4.186 * 6.0) * comm["water_treatment_usd_m3"][1]

        dry14 = facility_custom(it, ta, "chilled14", None)
        wet14_mix = facility_custom(it, ta, "chilled14", qs14_mix / 10.0)
        wet14_strat = facility_custom(it, ta, "chilled14", q_full / 10.0)  # PUE -> 1.0657
        dry_peak14 = float(dry14[m23].max() * 10.0)
        trim_peak14_mix = float(np.maximum(q_full[m23] - qs14_mix[m23], 0.0).max())

        z_dry14 = eng.curves_from(dry14[m23], cf[m23], it[m23])
        z_wet14_mix = eng.curves_from(wet14_mix[m23], cf[m23], it[m23])
        z_wet14_strat = eng.curves_from(wet14_strat[m23], cf[m23], it[m23])

        # Redundancy regimes:
        # (name, m1_dry_mult, m2_dry_mult_type, m2_hex_mult)
        regimes = [
            ("unmatched_1N_vs_2N", 1.00, "full_dry_1x", 1.00),
            ("equal_Nplus1_1.20x", 1.20, "full_dry_1x", 1.00),
            ("equal_Nplus1_1.25x", 1.25, "full_dry_1x", 1.00),
            ("equal_2N", 2.00, "full_dry_1x", 1.00),
            ("partial_trim_1N", 1.00, "trim_only", 1.00),
        ]

        # Evaluate 35 C (step & ramp) across alpha & mode & redundancy
        for variant, zd, zw, dp, pue_m1, pue_m2 in [
            ("35C_step", z_dry_step, z_wet_step, dry_peak35_step, float(dry35_step[m23].sum() / it[m23].sum()), float(wet35_step[m23].sum() / it[m23].sum())),
            ("35C_ramp6K", z_dry_ramp, z_wet_ramp, dry_peak35_ramp, float(dry35_ramp[m23].sum() / it[m23].sum()), float(wet35_ramp[m23].sum() / it[m23].sum())),
        ]:
            for mode in ["fixed8", "flex48"]:
                for alpha in [0.50, 0.60, 0.70, 0.80, 0.90]:
                    for rname, m1_mult, m2_bkp_kind, hex_m in regimes:
                        m2_dry_peak = dp if m2_bkp_kind == "full_dry_1x" else trim_peak35_mw
                        c1 = solve_fixed10(zd, alpha, mode, site, dp, dry_mult=m1_mult)
                        c2 = solve_fixed10(zw, alpha, mode, site, m2_dry_peak, dry_mult=1.0, hex_ann=hex_ann_1x * hex_m, water_ann=inc_w35 + chem_w35)
                        rows.append(dict(
                            site_code=code, variant=variant, grid="210pt", mode=mode, alpha=alpha,
                            redundancy=rname, pue_m1=pue_m1, pue_m2=pue_m2,
                            m1_feasible=c1["feasible"], m2_feasible=c2["feasible"],
                            m1_lcoc=c1["lcoc"], m2_lcoc=c2["lcoc"],
                            delta_m2_minus_m1=(c2["lcoc"] - c1["lcoc"]) if (c1["feasible"] and c2["feasible"]) else np.nan,
                            m1_pv_mwp=c1["pv_mwp"], m2_pv_mwp=c2["pv_mwp"], m1_h=c1["h"], m2_h=c2["h"],
                        ))

        # Dense 837-pt 90% ramp verification
        # 3) 14 C well-mixed vs 14 C stratified 10 C hypolimnion at 70% (fixed8 & flex48) across all redundancy regimes
        for variant, zw, water_c, trim_pk, pue_m2 in [
            ("14C_well_mixed", z_wet14_mix, float((evap14[m23] - nat14[m23]).sum() + chem14_mix[m23].sum()), trim_peak14_mix, float(wet14_mix[m23].sum() / it[m23].sum())),
            ("14C_stratified_10C", z_wet14_strat, float(inc_w35 + chem14_strat[m23].sum()), 0.0, float(wet14_strat[m23].sum() / it[m23].sum())),
        ]:
            for mode in ["fixed8", "flex48"]:
                for rname, m1_mult, m2_bkp_kind, hex_m in regimes:
                    m2_dry_peak = dry_peak14 if m2_bkp_kind == "full_dry_1x" else trim_pk
                    c1 = solve_fixed10(z_dry14, 0.70, mode, site, dry_peak14, dry_mult=m1_mult)
                    c2 = solve_fixed10(zw, 0.70, mode, site, m2_dry_peak, dry_mult=1.0, hex_ann=hex_ann_1x * hex_m, water_ann=water_c)
                    rows.append(dict(
                        site_code=code, variant=variant, grid="210pt", mode=mode, alpha=0.70,
                        redundancy=rname, pue_m1=float(dry14[m23].sum() / it[m23].sum()), pue_m2=pue_m2,
                        m1_feasible=c1["feasible"], m2_feasible=c2["feasible"],
                        m1_lcoc=c1["lcoc"], m2_lcoc=c2["lcoc"],
                        delta_m2_minus_m1=(c2["lcoc"] - c1["lcoc"]) if (c1["feasible"] and c2["feasible"]) else np.nan,
                        m1_pv_mwp=c1["pv_mwp"], m2_pv_mwp=c2["pv_mwp"], m1_h=c1["h"], m2_h=c2["h"],
                    ))

        # 4) 15-year robust (2005-2019) check with 6 K series precooling ramp at 70% and 90%
        z1_yrs = [eng.curves_from(dry35_ramp[years == y], cf[years == y], it[years == y]) for y in range(2005, 2020)]
        z2_yrs = [eng.curves_from(wet35_ramp[years == y], cf[years == y], it[years == y]) for y in range(2005, 2020)]
        z1_rob = eng.aggregate(z1_yrs)
        z2_rob = eng.aggregate(z2_yrs)
        norms = np.array([8760.0 / (years == y).sum() for y in range(2005, 2020)])
        inc_rob = float(np.mean([(evap35[years == y] - nat35[years == y]).sum() * norms[y - 2005] for y in range(2005, 2020)]))
        ch_rob = float(np.mean([chem35[years == y].sum() * norms[y - 2005] for y in range(2005, 2020)]))
        dp_rob = float(dry35_ramp[years <= 2019].max() * 10.0)
        for alpha in [0.70, 0.90]:
            for rname, m1_mult, m2_bkp_kind, hex_m in [("unmatched_1N_vs_2N", 1.0, "full_dry_1x", 1.0), ("equal_Nplus1_1.20x", 1.20, "full_dry_1x", 1.0), ("equal_2N", 2.0, "full_dry_1x", 1.0)]:
                c1 = solve_fixed10(z1_rob, alpha, "flex48", site, dp_rob, dry_mult=m1_mult)
                c2 = solve_fixed10(z2_rob, alpha, "flex48", site, dp_rob, dry_mult=1.0, hex_ann=hex_ann_1x * hex_m, water_ann=inc_rob + ch_rob)
                rows.append(dict(
                    site_code=code, variant="35C_ramp6K_robust15yr", grid="210pt", mode="flex48", alpha=alpha,
                    redundancy=rname, pue_m1=float(dry35_ramp[years <= 2019].sum() / it[years <= 2019].sum()), pue_m2=float(wet35_ramp[years <= 2019].sum() / it[years <= 2019].sum()),
                    m1_feasible=c1["feasible"], m2_feasible=c2["feasible"],
                    m1_lcoc=c1["lcoc"], m2_lcoc=c2["lcoc"],
                    delta_m2_minus_m1=(c2["lcoc"] - c1["lcoc"]) if (c1["feasible"] and c2["feasible"]) else np.nan,
                    m1_pv_mwp=c1["pv_mwp"], m2_pv_mwp=c2["pv_mwp"], m1_h=c1["h"], m2_h=c2["h"],
                ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "route1_thermal_redundancy_audit.csv", index=False)
    return df



if __name__=="__main__":
    run_thermal_audit()
