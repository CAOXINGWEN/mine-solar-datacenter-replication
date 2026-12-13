"""Rebuild source data for the structural comparisons and cross-table statistics."""

import json
import numpy as np
import pandas as pd
from common import ROOT, OUT


def structural(read):
    base = read("wp4_coal_60grid_summary.csv").query(
        "cohort=='clean' and alpha==.7 and slope_deg==15 and supply_c==35"
    )
    stress = read("wp3_sensitivity_summary.csv").query("cohort=='clean' and alpha==.7")
    pairs = read("wp3_physical_greenfield_pair.csv").query("cohort=='clean'")
    shared = (
        read("wp3_shared_substation.csv").query("cohort=='clean'").groupby("basis").sum(numeric_only=True)
    )
    rows = []

    def add(label, physical, n, econ):
        rows.append(dict(case=label, physical_gw=physical, competitive_sites=int(n), competitive_gw=econ))

    def one(label, frame):
        assert len(frame) == 1
        r = frame.iloc[0]
        add(label, r.physical_gw, r.n_economic, r.econ_gw)

    one("baseline", base.query("corridor=='Exp+DC' and eta==.65"))
    one("fixed8_Ecost", stress.query("scenario=='fixed8_si'"))
    for mode, g in pairs.groupby("storage", sort=False):
        add(mode + "_Emax", g.kmax.sum() / 1000, g.emax_si_mw.gt(0).sum(), g.emax_si_mw.sum() / 1000)
    for corridor, eta in [("Exp+DC", 0.50), ("Exp+DC", 1.0), ("Sub+DC", 0.65), ("Sub+DC", 1.0)]:
        one(f"{corridor}_eta{eta:.2f}", base[(base.corridor == corridor) & (base.eta == eta)])
    for tag in ["pa_buffer_1km", "pa_buffer_5km", "robust3"]:
        one(tag, stress[stress.scenario == tag])
    add(
        "shared_node",
        shared.loc["physical", "proportional_shared_mw"] / 1000,
        shared.loc["economic", "n_sites"],
        shared.loc["economic", "proportional_shared_mw"] / 1000,
    )
    df = pd.DataFrame(rows)
    df["competitive_change_pct"] = 100 * (df.competitive_gw / df.competitive_gw.iloc[0] - 1)
    return df


def ledger(read, q, s15):
    rows = []

    def emit(section, scope, metric, value, unit):
        rows.append(dict(section=section, scope=scope, metric=metric, value=float(value), unit=unit))

    def span(section, scope, metric, values, unit):
        emit(section, scope, metric + "_min", values.min(), unit)
        emit(section, scope, metric + "_max", values.max(), unit)

    def batch(section, scope, g, names):
        for metric, unit in names.items():
            emit(section, scope, metric, g[metric], unit)

    dimensions = {
        "n_sites": "sites",
        "n_positive": "sites",
        "n_economic": "sites",
        "physical_gw": "GW",
        "econ_gw": "GW",
    }
    cols = {
        **dimensions,
        "n10": "sites",
        "n50": "sites",
        "feasible50_pct": "%",
        "delta10_median": "USD/MWh IT",
        "wins50": "sites",
    }
    grid = read("wp4_coal_60grid_summary.csv").query("corridor=='Exp+DC' and eta==.65")
    for (cohort, case), g in grid.groupby(["cohort", "land_case"]):
        name = cohort + "_" + case
        b = g.query("alpha==.7 and supply_c==35 and slope_deg==15").iloc[0]
        batch(1, name, b, cols)
        span(4, name, "econ_gw", g.econ_gw, "GW")
    mines = grid.query("cohort=='clean' and alpha==.7 and supply_c==35")
    for r in mines.itertuples():
        emit(1, f"slope_{r.slope_deg}", "physical_gw", r.physical_gw, "GW")
    legacy = read("grid_only_coal.csv")
    for tag in ["net_yard", "gross_plus_ash"]:
        ok = legacy[tag + "_capacity_mw"] >= 50 - 1e-9
        emit(1, "grid_only_" + tag, "feasible50_pct", 100 * ok.mean(), "%")
        emit(1, "grid_only_" + tag, "n50", ok.sum(), "sites")
    area50 = (
        pd.read_parquet(ROOT / "data/diagnostics/e10_minimum_shared_land_by_grid.parquet")
        .query("installed_it_mw==50")
        .min_land_50mw_ha
    )
    span(1, "fixed8_diagnostic", "min_land_50", area50, "ha")
    span(1, "fixed8_diagnostic", "relative_to_hall", area50 / (50 * 0.35), "ratio")
    coal = read("wp4_screen_703.csv")
    emit(1, "coal_screen", "n_sites", len(coal), "sites")
    emit(1, "coal_screen", "retired_capacity", coal.retired_mw.sum() / 1000, "GW")
    terrain = pd.read_csv(ROOT / "data/screening/slope_30m.csv", dtype={"cheng_site_id": str}).set_index(
        "cheng_site_id"
    )
    for label, g in q.groupby(q.site_id.map(terrain.layer)):
        emit(1, label, "n_sites", len(g), "sites")
        emit(1, label, "physical_gw", g.kmax.sum() / 1000, "GW")
    area = read("wp1_wdpa_audit_sites.parquet").query("kind=='mine'").set_index("site_id")
    big = q[q.site_id.map(area.all_0km_clean_15_ha) >= 100]
    emit(1, "net_ge100ha", "n_sites", len(big), "sites")
    emit(1, "net_ge100ha", "n50", big.lcoc_50.count(), "sites")
    emit(1, "net_ge100ha", "feasible50_pct", big.lcoc_50.notna().mean() * 100, "%")
    measured = terrain.query("active_conflict_1km and terrain_status=='ok'")
    emit(
        1,
        "mixed_valid_dem",
        "retention_1km_slope15_median",
        100 * (area.loc[measured.index, "raw_15_ha"] / measured.gross_physical_ha).median(),
        "%",
    )
    g = read("wp1_wdpa_summary.csv").query("cohort=='clean' and pa_set=='all' and buffer_km==0").iloc[0]
    batch(
        1,
        "wdpa_direct",
        g,
        dict(nearby_sites="sites", overlapping_suitable_sites="sites", area_raw_ha="ha", area_net_ha="ha"),
    )
    gate = json.loads((OUT / "wp1_capacity_gate.json").read_text())
    emit(1, "wdpa_direct", "before_clipping", gate["denominator_raw_mw"] / 1000, "GW")
    emit(1, "wdpa_direct", "capacity_lost", 100 * gate["clipped_loss_fraction"], "%")

    ex = read("wp3_sensitivity_summary.csv").query("cohort=='clean' and alpha==.7")
    for _, g in ex.iterrows():
        batch(2, g.scenario + ("" if pd.isna(g.variant) else "_" + str(g.variant)), g, dimensions)
    util = read("wp3_wp4_sensitivity_sites.parquet").query(
        "cohort=='clean' and scenario in ['util75','util85']"
    )
    for label, g in util.groupby("scenario"):
        emit(2, label, "physical_it_twh", g.physical_it_mwh.sum() / 1e6, "TWh/yr")
    holdout = read("wp2_holdout_27sites.csv").query("objective=='physical' and year>=2020")
    emit(2, "holdout", "n_sites", holdout.site_id.nunique(), "sites")
    h = holdout[holdout.k > 0]
    emit(2, "holdout", "n_positive", h.site_id.nunique(), "sites")
    for year, g in h.groupby("year"):
        emit(2, "holdout", f"pass_{year}", g.joint_pass.sum(), "sites")
    emit(2, "holdout", "pass_all", h.groupby("site_id").joint_pass.all().sum(), "sites")
    emit(2, "holdout", "eens_mwh", h.eens_mwh.sum(), "MWh")
    wind = read("wp2_wind.csv")
    span(2, "eight_prototypes", "pv_ceiling", wind.pv_ceiling * 100, "%")
    hybrid = wind.nlargest(4, "hybrid_ceiling")
    span(2, "four_highest_hybrid", "hybrid_ceiling", hybrid.hybrid_ceiling * 100, "%")
    span(
        2,
        "four_highest_hybrid",
        "uplift",
        (hybrid.hybrid_ceiling - hybrid.pv_ceiling) * 100,
        "percentage points",
    )
    reserve = read("wp2_reserve_stress.csv").query("reserve_fraction==1").groupby("site_code").eens_mwh.mean()
    span(2, "full_reserve_4.5MW_import", "backup", reserve, "MWh/yr")
    for cohort, g in read("wp3_site_temperature_inversions.csv").groupby("cohort"):
        emit(2, "temperature_" + cohort, "max_site_drop", g.drop_mw.max(), "MW")

    climate = read("figure_inputs/standard_lake_climate.csv")
    for label, g in climate.groupby("hydro"):
        emit(3, label, "climate_cells", len(g), "cells")
        emit(3, label, "passive_no_ice", g.passive_no_ice.sum(), "cells")
    lake = read("wp2_continuous_hydrology_19yr.csv")
    emit(3, "lake", "site_years", len(lake), "site-years")
    emit(3, "lake", "land_feasible_both", lake.land_feasible_both.sum(), "site-years")
    span(3, "lake", "delta_inc", lake.loc[lake.land_feasible_both, "delta_inc"], "USD/MWh IT")
    ev = read("wp2_evap_sensitivity.csv").query("evap_factor==1")
    span(3, "evap_1x", "increment_share", 100 * ev.increment_share, "%")
    rev = (
        read("wp2_high_alpha_fine_scan.csv")
        .query("supply_c==35 and delta_m2_m1<0")
        .groupby("site_code")
        .alpha.min()
    )
    span(3, "35C", "cost_reversal", 100 * rev, "%")
    for flow, g in read("figure_inputs/ground_envelope.csv").groupby("flow_ls"):
        span(3, f"ground_{flow:g}L_s", "steady_sink", g.steady_sink_mw, "MWth")
        span(3, f"ground_{flow:g}L_s", "site_medians", g.groupby("site_code").steady_sink_mw.median(), "MWth")

    shallow = read("ground_sensitivity.csv").query("flow_ls==90 and site_code in ['US-LIM','UK-GLA']")
    span(3, "shallow_90L_s_35_to_40C", "steady_sink", pd.concat([shallow.mwth_35, shallow.mwth_40]), "MWth")
    corridors = read("spatial_corridor_sites.parquet").query("kind=='mine'")
    sites = q.merge(
        corridors[["site_id", "expanded_power_km", "compute_peering_km"]], on="site_id", validate="1:1"
    )
    for label, g in [("all", sites), ("ge30", sites[sites.kmax >= 30]), ("ge50", sites[sites.kmax >= 50])]:
        emit(4, label, "n_sites", len(g), "sites")
        emit(4, label, "hv_median", g.expanded_power_km.median(), "km")
        emit(4, label, "fibre_median", g.compute_peering_km.median(), "km")
        emit(4, label, "hv_le5", g.expanded_power_km.le(5).sum(), "sites")
    for lo, hi in [(0, 10), (10, 30), (30, 50), (50, np.inf)]:
        label = f"[{lo},{hi})MW"
        g = q[(q.kmax > 1e-10) & (q.kmax >= lo) & (q.kmax < hi)]
        emit(4, label, "n_sites", len(g), "sites")
        emit(4, label, "physical", g.kmax.sum(), "MW")
        emit(4, label, "competitive", g.e_cost.sum(), "MW")
        emit(4, label, "competitive_share", 100 * g.e_cost.sum() / g.kmax.sum(), "%")
        emit(4, label, "delta_median", g.delta.median(), "USD/MWh IT")
    fifty = q[q.lcoc_50.notna()]
    for col in ["delta_50", "land_delta_50", "hv_delta_50", "fibre_delta_50"]:
        emit(4, "50MW", col + "_median", fifty[col].median(), "USD/MWh IT")
    for pt in [0.25, 0.5, 0.75]:
        emit(4, "50MW", f"break_even_p{int(100 * pt)}", fifty.break_even_usd_ha.quantile(pt), "USD/ha")
    for country, g in fifty[fifty.delta_50 < 0].groupby("country"):
        emit(4, country, "wins50", len(g), "sites")
    for _, g in read("wp3_mines_econ_funnel.csv").query("cohort=='clean'").iterrows():
        batch(4, g.scenario, g, dict(econ_gw="GW", n_economic="sites", delta50_median="USD/MWh IT"))
        emit(4, g.scenario, "win_rate_50", 100 * g.wins50 / g.n50, "%")
    rural = read("wp4_5km_rural_pv.csv").query("kind=='coal'").offsite_50_lcoc.dropna()
    emit(4, "coal_rural_5km", "n50", len(rural), "sites")
    emit(4, "coal_rural_5km", "median_50", rural.median(), "USD/MWh IT")
    span(4, "structural", "competitive_gw", s15.competitive_gw, "GW")

    for label, g in read("wp3_shared_substation.csv").query("cohort=='clean'").groupby("basis"):
        emit(5, label, "nodes", len(g), "nodes")
        emit(5, label, "binding_nodes", g.concurrent_peak_mw.gt(60 + 1e-7).sum(), "nodes")
    balances = read("wp5_carbon_energy_balance.csv")
    for _, g in balances.iterrows():
        label = "_".join([g.cohort, g.basis, g.scope])
        batch(5, label, g, {col: "TWh/yr" for col in balances if col.endswith("_twh")})
        batch(5, label, g, dict(n_sites="sites", it_gw="GW", land_km2="km2", iea_growth_pct="%"))
        emit(5, label, "pue", g.facility_twh / g.it_twh, "ratio")
        emit(5, label, "green_it_share", 100 * g.it_green_twh / g.it_twh, "%")
    years = read("wp5_site_years.parquet").query("cohort=='clean'")
    for basis, g in years.query("year==1").groupby("basis"):
        emit(5, basis, "pv", (g.r * g.k).sum() / 1000, "GWp")
        emit(5, basis, "battery", (g.h * g.k).sum() / 1000, "GWh")
        emit(5, basis, "exportable", g.export_mwh.sum() / 1e6, "TWh/yr")
        emit(5, basis, "exportable_share", 100 * g.export_mwh.sum() / g.curtail_mwh.sum(), "%")
    for basis, g in years.query("candidate_it60").groupby("basis"):
        energy = g.groupby("year").green_mwh.sum()
        emit(5, basis + "_it_le60", "retention_y25", 100 * energy.loc[25] / energy.loc[1], "%")
        first = g[g.year == 1]
        for factor in ["ef", "subnational_ef"]:
            emit(
                5,
                basis + "_it_le60",
                factor + "_gross_year1",
                (first.green_mwh * first[factor]).sum() / 1e9,
                "MtCO2e/yr",
            )
    carbon = read("wp5_carbon_scenarios.csv").query("cohort=='clean' and horizon==25")
    for (basis, scope), g in carbon.groupby(["basis", "scope"]):
        label = basis + "_" + scope
        target = g.query("pv_degradation==.005 and grid_decarb==.03").iloc[0]
        batch(5, label, target, dict(embodied_mt="MtCO2e", net_cum_mt="MtCO2e", net_annual_mt="MtCO2e/yr"))
        emit(5, label, "severe_net_annual", target.severe_net_cum_mt / 25, "MtCO2e/yr")
        emit(
            5,
            label,
            "no_degradation",
            g.query("pv_degradation==0 and grid_decarb==.03").iloc[0].net_cum_mt,
            "MtCO2e",
        )
        span(5, label, "decarbonisation_annual", g[g.pv_degradation == 0.005].net_annual_mt, "MtCO2e/yr")
    for _, g in read("wp5_luc_spatial_carbon.csv").query("country=='GLOBAL' and cohort=='clean'").iterrows():
        batch(
            5,
            g.basis + "_" + g.scope,
            g,
            {col: "MtCO2e" for col in ["avoided_p10_mt", "avoided_mean_mt", "avoided_p90_mt"]},
        )
    df = pd.DataFrame(rows)
    assert np.isfinite(df.value).all() and not df.duplicated(["section", "scope", "metric"]).any()
    return df
