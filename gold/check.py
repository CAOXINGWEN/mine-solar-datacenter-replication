"""Independent ledger checks and comparisons to the frozen Gold v2 source data."""

import sys
from common import ROOT, OUT, pd, np

REF = ROOT / "reference/gold"


def test_totals(folder):
    def load(file):
        p = folder / file
        return pd.read_parquet(p) if file.endswith(".parquet") else pd.read_csv(p)

    m = load("wp3_mines_60grid_gold.parquet")
    assert len(m) == 94426
    assert not m.duplicated(["site_id", "alpha", "supply_c", "slope_deg", "eta"]).any()
    clean = m.query("cohort=='clean' and eta==.65")
    factors = ["alpha", "supply_c", "slope_deg"]
    a = (
        clean.groupby(factors)
        .agg(n=("site_id", "size"), physical_gw=("kmax", "sum"), econ_gw=("e_cost", "sum"))
        .sort_index()
    )
    b = load("wp3_mines_60grid_summary.csv").query("cohort=='clean'").set_index(factors).sort_index()
    assert a.index.equals(b.index) and len(a) == 60 and a.n.eq(1104).all()
    np.testing.assert_allclose(a[["physical_gw", "econ_gw"]] / 1000, b[["physical_gw", "econ_gw"]], rtol=1e-9)
    base = clean.query("alpha==.7 and supply_c==35 and slope_deg==15")
    routes = pd.read_parquet(OUT / "spatial_corridor_sites.parquet")
    assert set(routes.loc[(routes.cohort == "clean") & routes["Exp+DC"], "site_id"]) == set(base.site_id)
    assert len(routes.query("kind=='coal'")) == 703
    assert len(routes[(routes.kind == "coal") & routes["Exp+DC"]]) == 671
    assert (
        base.kmax.gt(1e-10).sum(),
        base.e_cost.gt(0).sum(),
        base.lcoc_50.count(),
        base.delta_50.lt(0).sum(),
    ) == (951, 84, 24, 17)
    np.testing.assert_allclose(
        [base.kmax.sum(), base.e_cost.sum()], [5007.15575854865, 2413.18673110077], rtol=1e-9
    )
    y = load("wp5_site_years.parquet")
    assert len(y) == 34050 and not y.duplicated(["cohort", "site_id", "basis", "year"]).any()
    assert y.groupby(["site_id", "basis"]).year.nunique().eq(25).all()
    flows = load("wp5_carbon_energy_balance.csv")
    for suffix in ["", "_display"]:
        net = sum(flows[c + "_twh" + suffix] for c in ["pv", "grid"])
        uses = sum(
            flows[c + "_twh" + suffix] for c in ["curtail", "bess_loss", "cool_aux", "it_green", "it_grid"]
        )
        np.testing.assert_allclose(net, uses, atol=1e-8, rtol=0)
    carbon = (
        load("wp5_carbon_scenarios.csv")
        .query(
            "cohort=='clean' and scope=='it_le60' and horizon==25 and grid_decarb==.03 and pv_degradation==.005"
        )
        .set_index("basis")
    )
    for basis, n, annual in [("economic", 68, 1.306770583), ("physical", 930, 3.62513762)]:
        g = y[(y.cohort == "clean") & (y.basis == basis) & y.k.gt(0) & y.k.le(60)]
        first = g[g.year == 1]
        assert len(first) == n
        avoided = (g.green_mwh * g.ef * 0.97 ** (g.year - 1)).sum() / 1e9
        embodied = (first.k * (800 * first.r + 200 * first.h)).sum() / 1e6
        computed = (avoided - embodied) / 25
        r = carbon.loc[basis]
        np.testing.assert_allclose(
            [computed, first.k.sum() / 1000, first.land.sum() / 100],
            [r.net_annual_mt, r.gw, r.land_km2],
            rtol=1e-9,
        )
        np.testing.assert_allclose(computed, annual, atol=1e-7, rtol=0)
    t = load("wp2_continuous_hydrology_19yr.csv")
    assert len(t) == 76 and t.land_feasible_both.sum() == 73
    replay = pd.read_csv(OUT / "scalar_hourly_replay_check.csv")
    assert len(replay) == 35 and replay.max_abs_error.max() < 1e-7
    print("Verified 1,104 sites, 60 scenarios, 35 hourly dispatch replays and 34,050 site-years.")
    print("IT capacity 5.007 GW, competitive 2.413 GW, comparable annual net abatement 1.307 MtCO2e.")


def compare_tables():
    from pandas.testing import assert_frame_equal

    count = 0
    for src in sorted(REF.rglob("*")):
        rel = src.relative_to(REF)
        dest = OUT / rel
        if src.suffix == ".parquet":
            wanted = pd.read_parquet(src)
            if src.name == "wp4_coal_vs_mines_symmetric.parquet":
                import pyarrow.parquet as pq

                assert pq.ParquetFile(dest).metadata.num_rows == 416640
                filters = [
                    ("supply_c", "==", 35),
                    ("slope_deg", "==", 15),
                    ("alpha", "==", 0.7),
                    ("eta", "==", 0.65),
                ]
            else:
                filters = None
            got = pd.read_parquet(dest, columns=wanted.columns.tolist(), filters=filters)
        elif src.suffix == ".csv":
            wanted, got = map(pd.read_csv, [src, dest])
        else:
            continue
        if src.name == "ground_envelope.csv":
            wanted, got = [
                d.sort_values(["site_code", "flow_ls", "void_rock", "farfield"]).reset_index(drop=True)
                for d in (wanted, got)
            ]
        try:
            assert_frame_equal(got, wanted, check_dtype=False, check_like=True, atol=1e-6, rtol=1e-9)
        except AssertionError as error:
            raise AssertionError(f"Gold v2 mismatch in {rel}: {str(error)[:450]}") from error
        count += 1
    assert count >= 39
    for i in range(1, 17):
        assert len(pd.read_csv(OUT / "tables_v2" / f"S{i}.csv")) > 0
    print(
        f"Compared {count} CSV/Parquet tables against the Gold v2 reference. All 16 supplementary sources are present."
    )


if __name__ == "__main__":
    full = sys.argv[1] == "full"
    test_totals(OUT if full else REF)
    if full:
        compare_tables()
