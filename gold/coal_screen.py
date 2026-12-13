"""Separate excluded coal sites from the in-corridor comparison."""

import itertools
from common import OUT, PROFILES, S, pd
from economy import design, solve
from portfolios import frontier, population


def run():
    subset = [s for s in population() if s["kind"] == "coal"]
    pd.DataFrame(subset)[
        [
            "site_id",
            "plant_name",
            "country",
            "retired_mw",
            "ghi_kwh_m2_day",
            "expanded_power_km",
            "compute_peering_km",
            "substation_km",
            "Exp+DC",
            "Sub+DC",
            "parcel_evidence",
        ]
    ].to_csv(OUT / "wp4_screen_703.csv", index=False)
    rows = []
    for s in subset:
        if s["Exp+DC"]:
            continue
        for t in S["supply_c"]:
            z = frontier(s["matched_grid_id"], t, "")
            p = PROFILES[s["econ_region"]]
            d = design(z, p)
            for a, sl in itertools.product(S["alphas"], S["slopes_deg"]):
                for eta in [0.5, 0.65, 1.0] if (a, t, sl) == (0.7, 35, 15) else [0.65]:
                    for lc in ["yard_new", "yard_ash_new", "yard_ash_reuse"]:
                        r = solve(
                            z,
                            p,
                            d,
                            a,
                            eta * s[f"yard_all_0km_clean_{sl}"],
                            0 if lc == "yard_new" else eta * s[f"ash_all_0km_clean_{sl}"],
                            s["expanded_power_km"],
                            s["compute_peering_km"],
                            "coal",
                            lc.endswith("reuse"),
                            scales=[10, 30, 50],
                        )
                        rows.append(
                            dict(
                                site_id=s["site_id"],
                                alpha=a,
                                supply_c=t,
                                slope_deg=sl,
                                eta=eta,
                                land_case=lc,
                                include_in_primary=False,
                                **r,
                            )
                        )
    pd.DataFrame(rows).to_parquet(OUT / "wp4_outside_corridor_diagnostic.parquet", index=False)


if __name__ == "__main__":
    run()
