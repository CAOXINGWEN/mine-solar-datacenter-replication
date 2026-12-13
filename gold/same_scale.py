"""Independently optimise greenfield land at physical capacity; E_max is SI only."""

from common import OUT, PROFILES, X, np, pd
from economy import design, solve
from portfolios import frontier, population


def run():
    gid = OUT / "wp3_physical_greenfield_pair.csv"
    rows = []
    for s in population():
        if s["kind"] != "mine":
            continue
        z = frontier(s["matched_grid_id"], 35, "")
        p = PROFILES[s["econ_region"]]
        d = design(z, p)
        yard = 0.65 * s["yard_all_0km_clean_15"]
        hv = s["expanded_power_km"]
        ff = s["compute_peering_km"]
        for mode, dd in [("flex", d), ("fixed8", design(z, p, "fixed"))]:
            k = solve(z, p, dd, 0.7, yard, 0, hv, ff, only_phys=True)
            w = dict(
                site_id=s["site_id"],
                cohort=s["cohort"],
                storage=mode,
                kmax=k,
                emax_si_mw=0.0,
                physical_greenfield_land_ha=0.0,
            )
            if k > 1e-10:
                val = solve(z, p, dd, 0.7, yard, 0, hv, ff, scales=[k])
                i = str(int(k))
                c, r, h, foot, unit, core = dd
                ann = p["annualized"]
                col = 420000 + 260000 * np.maximum(0.8, np.sqrt(k * r / X["pv_mwp_per_ha"] / 100) + 0.75)
                g = (
                    k * core
                    + (col + 850000 + 380000 * 2 + 84000 * 2) * ann["line_ann"]
                    + k * unit * p["greenfield_land_usd_ha"] * ann["land_ann"]
                )
                ok = (c[:, 0] >= 0.7 - 1e-10) & (k * c[:, 2] <= 60 + 1e-7)
                sel = int(np.argmin(np.where(ok, g, np.inf)))
                assert abs(g[sel] / (k * z["it_sum"]) - val["gf_" + i]) < 1e-7
                w.update(
                    emax_si_mw=k if val["delta_" + i] < 0 else 0.0,
                    physical_greenfield_land_ha=k * unit[sel],
                    greenfield_r=r[sel],
                    greenfield_h=h[sel],
                )
            rows.append(w)
    pd.DataFrame(rows).to_csv(gid, index=False)


if __name__ == "__main__":
    run()
