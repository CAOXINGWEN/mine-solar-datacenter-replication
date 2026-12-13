"""Reconstruct corridor eligibility and aggregate measured, screened parcel areas."""

from common import DATA, OUT, L, S, pd, np


def main():
    routes = pd.read_parquet(DATA / "corridor_measurements.parquet")
    counts = []
    for corridor, power in [("Exp+DC", "expanded_power_km"), ("Sub+DC", "substation_km")]:
        routes[corridor] = (
            routes[power].le(L["corridor_hv_max_km"])
            & routes.compute_peering_km.le(L["corridor_fibre_max_km"])
            & routes.ghi_kwh_m2_day.ge(L["solar_ghi_min_kwh_m2_day"])
        )
        for (kind, cohort), g in routes.groupby(["kind", "cohort"], sort=False):
            counts.append(
                dict(
                    kind=kind,
                    cohort=cohort,
                    corridor=corridor,
                    candidate_sites=len(g),
                    passed=int(g[corridor].sum()),
                    stage="before_protected_area_screen",
                )
            )
    assert not routes.duplicated(["site_id", "kind"]).any()
    routes.to_parquet(OUT / "spatial_corridor_sites.parquet", index=False)
    pd.DataFrame(counts).to_csv(OUT / "spatial_corridor_counts.csv", index=False)
    df = pd.read_parquet(DATA / "parcel_areas.parquet")
    assert not df.duplicated(["kind", "site_id", "part"]).any()
    for cat in ("all", "strict"):
        for slope in S["slopes_deg"]:
            previous = df[f"raw_{slope}_ha"]
            for buffer in (0, 1, 5):
                area = df[f"{cat}_{buffer}km_clean_{slope}_ha"]
                assert (area >= -1e-8).all() and (area <= previous + 1e-6).all()
                previous = area
        df[cat + "_direct_eligible_overlap_ha"] = df.raw_15_ha - df[cat + "_0km_clean_15_ha"]
        df[cat + "_overlap_frac"] = df[cat + "_direct_eligible_overlap_ha"] / df.raw_15_ha.where(
            df.raw_15_ha > 0
        )
    # Aggregation retains allocated ash as a separate parcel in the modelling table.
    df.to_parquet(OUT / "wp1_wdpa_audit_parcels.parquet", index=False)
    totals = [c for c in df if c.endswith("_ha")]
    dist = [c for c in df if c.endswith("_distance_km")]
    sites = df.groupby(["kind", "cohort", "site_id"], as_index=False).agg(
        {**dict.fromkeys(totals, "sum"), **dict.fromkeys(dist, "min")}
    )
    for cat in ("all", "strict"):
        sites[cat + "_overlap_frac"] = sites[cat + "_direct_eligible_overlap_ha"] / sites.raw_15_ha.where(
            sites.raw_15_ha > 0
        )
        sites[cat + "_whole_site_direct_clean_15_ha"] = np.where(
            sites[cat + "_distance_km"] < 1e-8, 0.0, sites.raw_15_ha
        )
    assert len(sites) == 2226
    sites.to_parquet(OUT / "wp1_wdpa_audit_sites.parquet", index=False)
    summ = []
    for (kind, cohort), g in sites.groupby(["kind", "cohort"]):
        for cat in ("all", "strict"):
            for b in [0, 1, 5]:
                hit = g[cat + "_distance_km"] <= b + 1e-8
                summ.append(
                    dict(
                        kind=kind,
                        cohort=cohort,
                        pa_set=cat,
                        buffer_km=b,
                        n_sites=len(g),
                        nearby_sites=hit.sum(),
                        area_raw_ha=g.raw_15_ha.sum(),
                        area_net_ha=g[f"{cat}_{b}km_clean_15_ha"].sum(),
                        area_whole_site_exclusion_ha=g.loc[~hit, "raw_15_ha"].sum(),
                        overlapping_suitable_sites=(g[f"{cat}_{b}km_clean_15_ha"] < g.raw_15_ha - 1e-9).sum(),
                    )
                )
    pd.DataFrame(summ).to_csv(OUT / "wp1_wdpa_summary.csv", index=False)


if __name__ == "__main__":
    main()
