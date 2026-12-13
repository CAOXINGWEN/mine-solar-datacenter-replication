"""Machine-readable inputs to the numbered supplementary tables."""

import json
from common import CFG, DATA, OUT, PROFILES, TH, pd
from diagnostics import write_tables
from supplement import structural, ledger

TT = OUT / "tables_v2"
TT.mkdir(exist_ok=True)


def read(name):
    p = OUT / name
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def write(i, t):
    t.to_csv(TT / f"S{i}.csv", index=False)


def combine(**frames):
    return pd.concat([t.assign(section=k) for k, t in frames.items()], ignore_index=True, sort=False)


def run():
    write_tables()
    wp1 = read("wp1_wdpa_summary.csv")
    m = read("wp3_mines_60grid_summary.csv")

    write(1, wp1)
    country = read("wp3_country_baseline.csv")
    y = read("wp5_site_years.parquet")
    y = y.query("cohort=='clean' and candidate_it60 and year==1")
    val = (
        y.groupby(["country", "basis"])
        .agg(eligible_n=("k", "size"), comparable_mw=("k", "sum"))
        .reset_index()
    )
    luc = read("wp5_luc_spatial_carbon.csv").query(
        "cohort=='clean' and scope=='it_le60' and country!='GLOBAL'"
    )
    write(2, combine(capacity=country, environment=luc.merge(val, on=["country", "basis"])))
    write(3, read("wp2_robust_15yr.csv"))
    si = (
        read("wp3_physical_greenfield_pair.csv")
        .groupby(["cohort", "storage"])
        .agg(kmax_mw=("kmax", "sum"), emax_si_mw=("emax_si_mw", "sum"))
        .reset_index()
    )
    write(
        4,
        combine(
            factorial=m,
            decomposition=read("wp3_anova_variance.csv"),
            storage_si=si,
            fixed8=read("wp3_sensitivity_summary.csv").query("scenario=='fixed8_si'"),
        ),
    )
    ms = json.loads((TH / "commodity.json").read_text())
    rows = [
        dict(commodity=k, parameter=key, values=json.dumps(v, ensure_ascii=False))
        for k, dd in ms.items()
        for key, v in dd.items()
    ]
    rows += [
        dict(commodity="underground", parameter=k, values=json.dumps(v))
        for k, v in json.loads((TH / "thermal_priors.json").read_text()).items()
    ]
    rows.extend(
        dict(commodity=k, parameter="ash_impoundment_cap_usd_ha", values=v["ash_impoundment_cap_usd_ha"])
        for k, v in PROFILES.items()
    )
    write(5, pd.DataFrame(rows))
    thermo = read("wp2_archetypes_thermal_full.parquet")
    write(
        6,
        combine(
            cost=thermo,
            water=read("wp2_continuous_hydrology_19yr.csv"),
            evaporation=read("wp2_evap_sensitivity.csv"),
            cooling=read("wp2_si_thermal.csv"),
            crossovers=read("wp2_high_alpha_fine_scan.csv"),
        ),
    )
    write(7, pd.read_csv(DATA / "glasgow_tests.csv"))
    pri = pd.DataFrame(
        [
            dict(region=k, **{j: v for j, v in x.items() if j != "annualized"}, **x["annualized"])
            for k, x in PROFILES.items()
        ]
    )
    q = read("wp3_mines_60grid_gold.parquet").query(
        "alpha==.7 and supply_c==35 and slope_deg==15 and eta==.65 and cohort=='clean'"
    )
    reg = (
        q.groupby("econ_region")
        .agg(
            n=("site_id", "size"),
            optimal_economic_h_median=("economic_h", "median"),
            lcoc_30_median=("lcoc_30", "median"),
        )
        .reset_index()
        .rename(columns={"econ_region": "region"})
    )
    write(8, pri.merge(reg, on="region", how="left"))
    write(9, read("wp4_coal_60grid_summary.csv"))
    write(
        10,
        combine(
            sensitivity=read("wp3_sensitivity_summary.csv"),
            economic=read("wp3_mines_econ_funnel.csv"),
            carbon=read("wp5_carbon_scenarios.csv").query("cohort=='clean' and scope=='it_le60'"),
        ),
    )
    write(
        11,
        combine(
            evaporation=read("wp2_evap_sensitivity.csv"),
            thermal=read("wp2_si_thermal.csv"),
            underground=read("wp2_underground_thermal.csv"),
        ),
    )
    carbon = read("wp5_carbon_scenarios.csv").query(
        "cohort=='clean' and horizon==25 and grid_decarb==.03 and pv_degradation==.005"
    )
    total = q.e_cost.sum() / 1000
    carbon = carbon.assign(econ_gw=total, headline_comparable=carbon.scope == "it_le60")
    write(12, carbon)
    rows = [
        dict(group=s, parameter=k, value=json.dumps(v, ensure_ascii=False))
        for s, g in CFG.items()
        if isinstance(g, dict)
        for k, v in g.items()
    ]
    write(13, pd.DataFrame(rows))

    # S14 compares different scopes. Key the static bibliography by citation number.
    ref = pd.DataFrame(
        [
            (9, "Wang et al.", 2025, "open_pit_pv"),
            (10, "Zhang and Lu", 2025, "mine_pv"),
            (11, "Sartor et al.", 2023, "coal_interconnection"),
            (12, "He et al.", 2026, "abandoned_mines"),
            (13, "Alissa et al.", 2025, "cooling"),
        ],
        columns=["reference_id", "author", "year", "comparison"],
    )
    ref["model_physical_gw"] = q.kmax.sum() / 1000
    ref["model_economic_gw"] = total
    write(14, ref)
    decomposition = structural(read)
    write(15, decomposition)
    write(16, ledger(read, q, decomposition))


if __name__ == "__main__":
    run()
