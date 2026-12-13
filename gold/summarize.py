"""Aggregate site results and partition variance on the balanced factorial design."""

from common import OUT, np, pd
from itertools import combinations


def aggregate(df, cols):
    d = df.copy()
    spec = dict(
        n_sites=("site_id", "size"),
        n_positive=("kmax", lambda a: (a > 1e-10).sum()),
        n_economic=("e_cost", lambda a: (a > 0).sum()),
        physical_mw=("kmax", "sum"),
        econ_mw=("e_cost", "sum"),
    )
    for sc in [10, 30, 50]:
        key = f"lcoc_{sc}"
        if key in d:
            spec.update(
                {
                    f"n{sc}": (key, "count"),
                    f"lcoc{sc}_median": (key, "median"),
                    f"delta{sc}_median": (f"delta_{sc}", "median"),
                    f"wins{sc}": (f"delta_{sc}", lambda a: (a < 0).sum()),
                }
            )
    x = d.groupby(cols, dropna=False).agg(**spec).reset_index()
    x["physical_gw"] = x.physical_mw / 1000
    x["econ_gw"] = x.econ_mw / 1000
    for sc in [10, 30, 50]:
        if f"n{sc}" in x:
            x[f"feasible{sc}_pct"] = 100 * x[f"n{sc}"] / x.n_sites
    return x


def variance(a):
    factors = ["alpha", "supply_c", "slope_deg"]
    rows = []
    for (cohort,), g in a.groupby(["cohort"]):
        for met in ["physical_gw", "econ_gw"]:
            u = g.sort_values(factors)[met].to_numpy().reshape(5, 4, 3)
            tot = np.var(u)
            if tot <= 0:
                raise ValueError("Zero variance")
            effects = {(): u.mean()}
            acc = 0
            for n in (1, 2, 3):
                for dims in combinations(range(3), n):
                    marginal = u.mean(axis=tuple(i for i in range(3) if i not in dims), keepdims=True)
                    effects[dims] = marginal - sum(x for ds, x in effects.items() if set(ds) < set(dims))
                    frac = (effects[dims] ** 2).mean() / tot
                    acc += frac
                    rows.append(
                        dict(
                            cohort=cohort,
                            metric=met,
                            term=" × ".join(factors[i] for i in dims),
                            variance_fraction=frac,
                        )
                    )
            assert abs(acc - 1) < 1e-10
    return pd.DataFrame(rows)


def run():
    f = pd.read_parquet(
        OUT / "wp4_coal_vs_mines_symmetric.parquet",
        columns=[
            "site_id",
            "cohort",
            "kind",
            "land_case",
            "corridor",
            "alpha",
            "supply_c",
            "slope_deg",
            "eta",
            "kmax",
            "e_cost",
            "country",
            "lcoc_10",
            "lcoc_30",
            "lcoc_50",
            "delta_10",
            "delta_30",
            "delta_50",
        ],
    )
    keys = ["kind", "land_case", "cohort", "corridor", "alpha", "supply_c", "slope_deg", "eta"]
    g = aggregate(f, keys)
    g.to_csv(OUT / "wp4_coal_60grid_summary.csv", index=False)
    m = g.query("kind=='mine' and corridor=='Exp+DC' and eta==0.65")
    assert len(m) == 120 and all(m.groupby("cohort").size() == 60)
    m.to_csv(OUT / "wp3_mines_60grid_summary.csv", index=False)
    variance(m).to_csv(OUT / "wp3_anova_variance.csv", index=False)
    b = f.query(
        "alpha==.7 and supply_c==35 and slope_deg==15 and eta==.65 and corridor=='Exp+DC' and kind=='mine'"
    )
    aggregate(b, ["cohort", "country"]).to_csv(OUT / "wp3_country_baseline.csv", index=False)
    c = pd.read_parquet(OUT / "wp3_cost_sensitivity_sites.parquet")
    aggregate(c, ["cohort", "scenario"]).to_csv(OUT / "wp3_mines_econ_funnel.csv", index=False)
    s50 = c[c.lcoc_50.notna()].copy()
    s50["core_figure"] = s50.scenario.isin(
        [
            "periurban",
            "urban2",
            "rural20000",
            "queue_2yr_eligible",
            "dual_fibre",
            "remediation_50000",
            "route_1.6",
            "fixed_om20",
        ]
    )
    s50[
        [
            "site_id",
            "cohort",
            "scenario",
            "core_figure",
            "country",
            "lcoc_50",
            "gf_50",
            "delta_50",
            "break_even_usd_ha",
            "land_delta_50",
            "hv_delta_50",
            "fibre_delta_50",
        ]
    ].to_csv(OUT / "wp3_50mw_sensitivity.csv", index=False)
    ex = pd.read_parquet(OUT / "wp3_wp4_sensitivity_sites.parquet")
    ex.loc[(ex.scenario == "grid_cap") & (ex.variant.astype(str) == "None"), "variant"] = "unlimited"
    agg = aggregate(
        ex[ex.scenario != "coal_5km_rural_upper"], ["kind", "cohort", "scenario", "variant", "alpha"]
    )
    agg.to_csv(OUT / "wp3_sensitivity_summary.csv", index=False)
    off = ex.query("scenario=='coal_5km_rural_upper'")[["kind", "cohort", "site_id", "offsite_50_lcoc"]]
    off.to_csv(OUT / "wp4_5km_rural_pv.csv", index=False)


if __name__ == "__main__":
    run()
