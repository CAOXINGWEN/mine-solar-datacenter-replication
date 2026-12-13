"""Check for losses in maximum capacity as coolant supply temperature rises."""

from common import H, L, OUT, P, R, S, X, np, pd
from economy import readfront
from portfolios import population


def check():
    sites = [s for s in population() if s["kind"] == "mine"]
    keys = ["cohort", "alpha", "slope_deg", "supply_c"]
    agg = {}
    by_site = []
    groups = {}
    for s in sites:
        groups.setdefault(s["matched_grid_id"], []).append(s)
    for gid, ss in groups.items():
        for t in S["supply_c"]:
            z = readfront(gid, t)
            curve = z["curves"].reshape(-1, 5)
            unit = (
                0.35
                + 0.02 * z["load_max"]
                + 0.01 * np.repeat(H, len(R))
                + np.tile(R, len(H)) / X["pv_mwp_per_ha"]
            )
            grid = P["grid_import_cap_mw"] / np.maximum(curve[:, 2], 1e-14)
            for a in S["alphas"]:
                ok = curve[:, 0] >= a - 1e-10
                for deg in S["slopes_deg"]:
                    for s in ss:
                        area = L["usable_land_fraction_eta"] * s[f"yard_all_0km_clean_{deg}"]
                        k = np.minimum(area / unit[ok], grid[ok]).max(initial=0.0)
                        idx = (s["cohort"], a, deg, t)
                        agg[idx] = agg.get(idx, 0.0) + k
                        by_site.append((s["site_id"], s["cohort"], a, deg, t, k))
    frame = pd.DataFrame([dict(zip(keys, k), kmax_mw=v) for k, v in agg.items()]).sort_values(keys)
    frame["drop_vs_previous_temp_mw"] = -frame.groupby(keys[:-1]).kmax_mw.diff()
    frame.to_csv(OUT / "wp3_temperature_monotonicity.csv", index=False)
    by = pd.DataFrame(by_site, columns=["site_id", *keys, "kmax_mw"]).sort_values(["site_id", *keys])
    by["drop_mw"] = -by.groupby(["site_id", *keys[:-1]]).kmax_mw.diff()
    by[by.drop_mw > 1e-8].to_csv(OUT / "wp3_site_temperature_inversions.csv", index=False)
    print(frame.groupby("cohort").drop_vs_previous_temp_mw.max())
    print("site maximum", by.drop_mw.max())


if __name__ == "__main__":
    check()
