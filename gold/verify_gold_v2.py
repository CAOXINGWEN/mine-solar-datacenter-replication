"""Independent closures for dispatch, scenario totals and publication-facing numbers."""

import hashlib
import json
from common import C, CFG, OUT, R, T, air, np, pd
from tables import read, TT


def ssha(x):
    return hashlib.sha256("\n".join(sorted(map(str, x))).encode()).hexdigest()


def verify():
    m = read("wp3_mines_60grid_gold.parquet")
    b = m.query("cohort=='clean' and alpha==.7 and supply_c==35 and slope_deg==15 and eta==.65")
    scenarios = read("wp3_mines_60grid_summary.csv").query("cohort=='clean'")
    econ = read("wp3_mines_econ_funnel.csv").query("cohort=='clean' and scenario=='periurban'").iloc[0]
    f = read("wp5_carbon_energy_balance.csv")
    c = read("wp5_carbon_scenarios.csv")
    y = read("wp5_site_years.parquet")
    c = c.query("cohort=='clean' and scope=='it_le60' and horizon==25 and grid_decarb==.03")
    cf = c.query("pv_degradation==.005").set_index("basis")
    s12 = pd.read_csv(TT / "S12.csv").query("scope=='it_le60'").set_index("basis")
    yrs = y.query("cohort=='clean' and candidate_it60")
    first = yrs.query("year==1")

    def independent(g, deg):
        first = g.query("year==1")
        emb = (first.k * (first.r * 800 + 2 * first.h * 100)).sum() / 1e6
        if deg:
            benefit = (g.green_mwh * g.ef * (0.97 ** (g.year - 1))).sum() / 1e9
        else:
            benefit = (first.green_mwh * first.ef).sum() / 1e9 * sum(0.97**i for i in range(25))
        return benefit - emb

    amount = round(b.e_cost.sum() / 1000, 10)
    ledger_carbon = {k: round(independent(v, True) / 25, 10) for k, v in yrs.groupby("basis")}
    zero = {k: independent(v, False) for k, v in yrs.groupby("basis")}
    routes = read("spatial_corridor_sites.parquet")
    r = routes[(routes.kind == "mine") & (routes.cohort == "clean") & routes["Exp+DC"]]
    temp = read("wp3_temperature_monotonicity.csv")
    inversions = read("wp3_site_temperature_inversions.csv")
    keys = [
        "pv_twh",
        "grid_twh",
        "curtail_twh",
        "bess_loss_twh",
        "cool_aux_twh",
        "it_green_twh",
        "it_grid_twh",
    ]
    errors = abs(f[keys[:2]].sum(axis=1) - f[keys[2:]].sum(axis=1))
    cents = np.rint(100 * f[[k + "_display" for k in keys]].to_numpy()).astype("int64")
    err2 = abs(cents[:, :2].sum(1) - cents[:, 2:].sum(1)).max()
    firstflow = f.query("cohort=='clean' and basis=='economic' and scope=='all_positive'").iloc[0]
    rd = lambda n: round(float(n), 10)
    master = {
        "baseline": CFG["baseline_id"],
        "abstract": {
            "physical_gw": rd(b.kmax.sum() / 1000),
            "econ_gw": amount,
            "econ_co2_net_mt_yr": ledger_carbon["economic"],
            "physical_co2_net_mt_yr": ledger_carbon["physical"],
            "n_candidate": len(b),
            "n_physical": int((b.kmax > 1e-10).sum()),
            "n_economic": int((b.e_cost > 0).sum()),
        },
        "fig4": {"econ_gw": rd(econ.econ_gw)},
        "fig5b": {"econ_gw": rd(firstflow.it_gw)},
        "fig5g": {
            "econ_co2_net_mt_yr": rd(cf.loc["economic", "net_annual_mt"]),
            "physical_co2_net_mt_yr": rd(cf.loc["physical", "net_annual_mt"]),
        },
        "table_s12": {
            "econ_gw": rd(s12.loc["economic", "econ_gw"]),
            "econ_co2_net_mt_yr": rd(s12.loc["economic", "net_annual_mt"]),
        },
        "fig1b": {"mine_cohort_n": len(r), "id_sha256": ssha(r.site_id)},
        "fig1c": {"mine_cohort_n": len(b), "id_sha256": ssha(b.site_id)},
        "wp5_degrad": {
            "baseline_0deg_cum_net_co2_3pct_mt": c.query("basis=='physical' and pv_degradation==0")
            .iloc[0]
            .net_cum_mt
        },
        "ed_fig9f": {"cum_net_co2_3pct_mt": zero["physical"]},
        "wp3_60grid": {
            "max_temp_non_monotonic_drop_mw": max(0.0, float(temp.drop_vs_previous_temp_mw.max())),
            "largest_site_drop_mw": float(inversions.drop_mw.max()),
            "min_physical_gw": scenarios.physical_gw.min(),
            "max_physical_gw": scenarios.physical_gw.max(),
            "min_econ_gw": scenarios.econ_gw.min(),
            "max_econ_gw": scenarios.econ_gw.max(),
        },
        "wp2_archetypes": {
            "grid_resolution_used": f"{len(R)}pt",
            "dry_cooler_mode": T["dry_cooler_mode"],
            "recorded_lake_factorial_n": len(
                read("wp2_archetypes_thermal_full.parquet").query("architecture=='single_loop_vs_lake'")
            ),
        },
        "carbon_and_iea": {
            "iea_growth_twh": C["iea_growth_denominator_twh_yr"],
            "comparable_basis": "positive IT nameplate <=60 MW; 25 yr, 3% grid decarbonisation, 0.5% PV degradation",
        },
        "wdpa": json.loads((OUT / "wp1_capacity_gate.json").read_text()),
        "environment": f.query("cohort=='clean'").to_dict("records"),
        "luc_global": read("wp5_luc_spatial_carbon.csv")
        .query("country=='GLOBAL' and cohort=='clean'")
        .to_dict("records"),
        "thermal_evaporation": read("wp2_evap_sensitivity.csv").replace({np.nan: None}).to_dict("records"),
        "variance": read("wp3_anova_variance.csv").to_dict("records"),
        "economic_funnel": read("wp3_mines_econ_funnel.csv")
        .query("cohort=='clean'")[["scenario", "econ_gw", "n_economic"]]
        .to_dict("records"),
    }
    master["wp3_60grid"]["largest_clean_site_drop_mw"] = float(
        inversions.query("cohort=='clean'").drop_mw.max()
    )
    mon = (
        read("wp3_temperature_monotonicity.csv")
        .query("cohort=='clean'")
        .merge(scenarios, on=["alpha", "slope_deg", "supply_c"], validate="1:1")
    )
    checks = {}

    def check(name, ok, value):
        try:
            assert ok
        except AssertionError:
            checks[name] = (False, str(value))
        else:
            checks[name] = (True, str(value))

    check(
        "1　能量流精确闭合，两位小数显示闭合",
        errors.max() < 1e-6 and err2 == 0,
        f"{errors.max():.3g} TWh；最大显示差 {err2} 个百分位",
    )
    check(
        "2　摘要、图 5g、表 S12 的经济减排相同",
        master["abstract"]["econ_co2_net_mt_yr"]
        == master["fig5g"]["econ_co2_net_mt_yr"]
        == master["table_s12"]["econ_co2_net_mt_yr"],
        ledger_carbon["economic"],
    )
    check(
        "3　摘要、图 4、图 5b、表 S12 的竞争容量相同",
        amount == master["fig4"]["econ_gw"] == master["fig5b"]["econ_gw"] == master["table_s12"]["econ_gw"],
        amount,
    )
    check("4　图 1b、1c 逐址集合完全相同", master["fig1b"] == master["fig1c"] and len(r) == 1104, len(r))
    dif = max(
        abs(c.query("pv_degradation==0 and basis==@k").iloc[0].net_cum_mt - val) for k, val in zero.items()
    )
    check("5　零衰减 25 年累计量独立回算", dif < 0.01, f"{dif:.5g} MtCO₂e")
    check(
        "6　60 格总容量相邻温度降幅",
        master["wp3_60grid"]["max_temp_non_monotonic_drop_mw"] < 0.05
        and np.allclose(mon.kmax_mw, mon.physical_mw),
        f"汇总 {master['wp3_60grid']['max_temp_non_monotonic_drop_mw']} MW；单址最大 {inversions.drop_mw.max():.3f} MW",
    )
    t = np.array([30.0, 31.0, 34.0, 37.0, 38.0])
    q = np.ones(5)
    cop = np.clip(0.45 * 305.15 / np.maximum(t + 8 - 32, 1), 2, 7.5)
    expected = np.array([0.0, 0.0, 0.5, 1.0, 1.0]) / cop
    check(
        "7　原型 837 点、6 K 坡道与全因子完整",
        len(R) == 837
        and np.allclose(air(q, t, 35), expected + 0.03 * (1 + expected))
        and master["wp2_archetypes"]["recorded_lake_factorial_n"] == 80,
        master["wp2_archetypes"],
    )
    check(
        "8　IEA 统一分母",
        C["iea_growth_denominator_twh_yr"] == 465 and np.allclose(f.facility_twh / 4.65, f.iea_growth_pct),
        465,
    )
    # Protected parcels, carbon units and model signs are independently inspected.
    luc = read("wp5_luc_site_densities.csv")
    check(
        "额外　碳库原生单位与均值回算",
        luc.veg_mean_tc_ha.max() < 500
        and np.allclose(luc.mean_tco2_ha, (luc.veg_mean_tc_ha + 0.25 * luc.soil_0_30_mean_tc_ha) * 44 / 12),
        f"{len(luc)} 个邻域",
    )
    check(
        "额外　年度数与正容量、经济筛选",
        len(y) == 25 * len(y[y.year == 1])
        and np.array_equal(b.e_cost > 0, (b.delta < 0) & (b.kcost > 0))
        and (y.k > 0).all(),
        len(y),
    )
    master["checks"] = {k: {"pass": v, "value": s} for k, (v, s) in checks.items()}
    master["ready_for_figures"] = all(v for v, _ in checks.values())
    master["zero_degradation"] = {"zero_pv_degradation_3pct_25yr_cum_net_mt": zero["physical"]}
    master["thermal_robust_15yr"] = read("wp2_robust_15yr.csv").replace({np.nan: None}).to_dict("records")
    master["grid_sensitivity"] = (
        read("wp3_sensitivity_summary.csv")
        .query("cohort=='clean'")[["scenario", "variant", "alpha", "physical_gw", "econ_gw"]]
        .replace({np.nan: None})
        .to_dict("records")
    )
    master["wdpa_summary"] = read("wp1_wdpa_summary.csv").to_dict("records")
    (OUT / "master_numbers.json").write_text(
        json.dumps(master, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    text = ["# Gold v2 一致性审计", "", "| 检验 | 状态 | 实测值 |", "|---|---|---|"] + [
        f"| {k} | {'PASS' if v else 'FAIL'} | {s} |" for k, (v, s) in checks.items()
    ]
    (OUT / "consistency_audit.md").write_text("\n".join(text))
    assert master["ready_for_figures"], checks


if __name__ == "__main__":
    verify()
