"""Additional denominators used in the extended and supplementary analyses."""

import calendar
import json
import numpy as np
import pandas as pd
from common import ROOT, MI, TH, X, S, IT, OUT, air, other, loop, dry
from thermal_kernels import lake_kernel


def grid_only_coal():
    """Historical grid-only comparison. There is no solar target in this diagnostic."""
    evidence = pd.read_parquet(ROOT / "data/diagnostics/e09_coal_evidence_inventory.parquet")
    coal = evidence[evidence.passes_common_GHI3].copy()

    def peak(grid):
        # Historical 35 C step-control load, independent of the Gold v2 6 K ramp.
        with np.load(MI / "weather" / f"{grid}.npz") as w:
            ta = w["temperature_c"]
        q = (IT + np.maximum(0, other(ta)) + 0.008) / 0.978
        cop = np.clip(0.45 * 305.15 / np.maximum(ta + 8 - 32, 1.0), 2.0, 15.0)
        return (q + 0.03 * q + np.where(ta > 31, q / cop, 0.0)).max()

    load = coal.matched_grid_id.map({g: peak(g) for g in coal.matched_grid_id.unique()})
    result = coal[["project_id", "matched_grid_id"]].copy()
    result["peak_load"] = load
    areas = {
        "net_yard": coal.net_yard_65pct_ha,
        "gross_plus_ash": coal.gross_parcel_v6_ha + coal.unique_nearest_uncapped_ash_ha,
    }
    for tag, area in areas.items():
        result[tag + "_capacity_mw"] = np.minimum(area / (0.35 + 0.02 * load), 60 / load)
    return result


def cooling_pue():
    """Hourly model audit of the 2023 PUE series for the four lake archetypes."""
    archetypes = json.loads((TH / "archetypes.json").read_text())
    k = X["prototype_it_mw"]
    it = np.concatenate(
        [np.load(TH / f"it_{8784 if calendar.isleap(year) else 8760}.npy") for year in X["years_hydro"]]
    )
    rows = []
    for code in ["US-MET", "ES-NIC", "AU-COL", "BR-PIT"]:
        weather = pd.read_parquet(TH / "weather" / f"{code}.parquet")
        y = weather.time_utc.dt.year.to_numpy()
        last = y == 2023
        ta, td, u, sw = [
            weather[c].to_numpy(dtype=float)
            for c in ["temperature_c", "dew_point_c", "wind_speed_10m_ms", "sw_down_wm2"]
        ]
        q = loop(it, ta)

        def ratio(load):
            return load[last].sum() / it[last].sum()

        for ts in [14] + S["supply_c"]:
            heat = lake_kernel(
                q * k * (1 - X["pump_fraction"]),
                ta,
                td,
                u,
                sw,
                archetypes[code]["water_body_ha"] * 1e4,
                X["lake_depth_m"],
                X["lake_flow_m3s"],
                float(np.clip(ta.mean() + 1, 6, 26)),
                ts - 4,
                X["lake_warm_max_k"],
                X["pump_fraction"],
                1.0,
                np.array(X["evap_coeffs"]),
            )[2]
            dual = ratio(q + air(0.75 * q, ta, ts) + air(0.25 * q, ta, 20)) if ts == 35 else np.nan
            rows.append(
                dict(
                    site_code=code,
                    supply_c=ts,
                    dry=ratio(dry(it, ta, ts)),
                    lake=ratio(q + air(np.maximum(q - heat / k, 0), ta, ts)),
                    dual=dual,
                    zero_trim=ratio(q),
                )
            )
    return pd.DataFrame(rows)


def shallow_sink(g):
    """Steady heat rejection at median conductances with a 4 K temperature approach."""
    mid = g.sort_values("steady_sink_mw").groupby(["site_code", "flow_ls"]).nth(4).copy()
    ua = mid.flow_ls * 0.001 * 4.186 + mid.void_rock * mid.farfield / (mid.void_rock + mid.farfield)
    mid["mwth_35"] = mid.steady_sink_mw
    mid["mwth_40"] = mid.steady_sink_mw + 5 * ua
    return mid[["site_code", "flow_ls", "mwth_35", "mwth_40"]]


def write_tables():
    grid_only_coal().to_csv(OUT / "grid_only_coal.csv", index=False)
    cooling_pue().to_csv(OUT / "figure_inputs/pue_hourly_audit.csv", index=False)
    shallow_sink(pd.read_csv(OUT / "figure_inputs/ground_envelope.csv")).to_csv(
        OUT / "ground_sensitivity.csv", index=False
    )
