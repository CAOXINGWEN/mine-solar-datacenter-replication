"""Evaluate site, corridor, packing, storage and economic scenarios."""

import json
from common import BASE, CJ, DATA, E, L, MI, OUT, P, PROFILES, S, T, WORKERS, X, np, pd
from economy import design, readfront, solve
import concurrent.futures, itertools
from functools import lru_cache

cache_dir = BASE / "cache/scenarios"
cache_dir.mkdir(exist_ok=True)


def population():
    a = pd.read_parquet(OUT / "wp1_wdpa_audit_parcels.parquet")
    routes = pd.read_parquet(OUT / "spatial_corridor_sites.parquet")
    mines = pd.read_parquet(MI / "mines_1523.parquet")
    coal = pd.read_parquet(CJ / "coal_terrain_access.parquet").merge(
        pd.read_parquet(DATA / "coal_evidence.parquet"), on="project_id", validate="1:1"
    )
    frames = []
    for kind, d, idcol in [("mine", mines, "cheng_site_id"), ("coal", coal, "project_id")]:
        d = d.copy()
        d["site_id"] = d[idcol].astype(str)
        d = d.merge(
            routes[routes.kind == kind][
                [
                    "site_id",
                    "Exp+DC",
                    "Sub+DC",
                    "expanded_power_km",
                    "compute_peering_km",
                    "substation_km",
                    "substation_id",
                ]
            ],
            on="site_id",
            validate="1:1",
        )
        aa = a[a.kind == kind].copy()
        aa["type"] = np.where(aa.part.str.startswith("ash_"), "ash", "yard")
        for tag in ["raw", "all_0km_clean", "all_1km_clean", "all_5km_clean"]:
            for deg in S["slopes_deg"]:
                col = f"{tag}_{deg}_ha"
                v = aa.pivot_table(values=col, index="site_id", columns="type", aggfunc="sum")
                for typ in ["yard", "ash"]:
                    d[f"{typ}_{tag}_{deg}"] = d.site_id.map(v[typ]).fillna(0) if typ in v else 0.0
        d["kind"] = kind
        d["cohort"] = np.where(d.active_conflict_1km, "mixed", "clean") if kind == "mine" else "retired_coal"
        if kind == "coal":
            d["country_carbon_gco2_kwh"] = np.nan
        frames.extend(d.to_dict("records"))
    return frames


@lru_cache(8)
def frontier(gid, t, tag):
    return readfront(gid, t, tag)


def raw_decision(sites):
    checks = []
    for s in sites:
        if s["kind"] != "mine" or s["cohort"] != "clean":
            continue
        z = frontier(s["matched_grid_id"], int(T["coolant_supply_temp_c"]), "")
        prof = PROFILES[s["econ_region"]]
        d = design(z, prof)
        vals = [
            solve(
                z,
                prof,
                d,
                P["target_green_share_alpha"],
                L["usable_land_fraction_eta"] * s[f"yard_{tag}_15"],
                0,
                0,
                0,
                cap=P["grid_import_cap_mw"],
                only_phys=True,
            )
            for tag in ["raw", "all_0km_clean"]
        ]
        checks.append(
            dict(
                site_id=s["site_id"],
                raw_mw=vals[0],
                net_mw=vals[1],
                lost_mw=vals[0] - vals[1],
                eligible_overlap=s["yard_raw_15"] - s["yard_all_0km_clean_15"] > 1e-8,
            )
        )
    f = pd.DataFrame(checks)
    f.to_csv(OUT / "wp1_capacity_gate_sites.csv", index=False)
    gate = dict(
        denominator_raw_mw=f.raw_mw.sum(),
        clipped_loss_fraction=f.lost_mw.sum() / f.raw_mw.sum(),
        whole_overlap_site_capacity_fraction=f.loc[f.eligible_overlap, "raw_mw"].sum() / f.raw_mw.sum(),
        threshold=0.10,
    )
    gate["decision"] = (
        "exclude_direct_overlap" if gate["clipped_loss_fraction"] < 0.10 else "author_decision_required"
    )
    (OUT / "wp1_capacity_gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    if gate["decision"] != "exclude_direct_overlap":
        raise RuntimeError(gate)


def scenario(sites):
    group = sites[0]["matched_grid_id"]
    dest = cache_dir / f"{group}.parquet"
    rows = []
    extras = []
    costs = []
    etas = L["eta_sensitivity_grid"]
    std = L["usable_land_fraction_eta"]
    ba = P["target_green_share_alpha"]
    bt = int(T["coolant_supply_temp_c"])
    bs = int(L["dem_slope_threshold_deg"])
    bc = P["grid_import_cap_mw"]

    def record(s, a, t, sl, eta, policy, landcase, access, res, tag="", variant=""):
        return dict(
            site_id=s["site_id"],
            kind=s["kind"],
            cohort=s["cohort"],
            country=s["country"],
            econ_region=s["econ_region"],
            grid_id=group,
            substation_id=s["substation_id"],
            sub_gate=s["Sub+DC"],
            exp_gate=s["Exp+DC"],
            alpha=a,
            supply_c=t,
            slope_deg=sl,
            eta=eta,
            storage=policy,
            land_case=landcase,
            corridor=access,
            scenario=tag,
            variant=variant,
            **res,
        )

    for s in sites:
        mine = s["kind"] == "mine"
        prof = PROFILES[s["econ_region"]]
        for t in S["supply_c"]:
            z = frontier(group, t, "")
            d = design(z, prof)
            d8 = design(z, prof, "fixed")
            for a, sl in itertools.product(S["alphas"], S["slopes_deg"]):
                base = a == ba and t == bt and sl == bs
                for eta in etas if base else [std]:
                    for access in ["Exp+DC", "Sub+DC"] if s["Sub+DC"] else ["Exp+DC"]:
                        # Unscreened coal remains explicitly represented by the WP1 inventory, no capacity imputed.
                        if not s[access]:
                            continue
                        hv = s["expanded_power_km"] if access == "Exp+DC" else s["substation_km"]
                        f = s["compute_peering_km"]
                        yard = eta * s[f"yard_all_0km_clean_{sl}"]
                        ash = eta * s[f"ash_all_0km_clean_{sl}"]
                        for landcase, useash, reuse in (
                            [("mine", 0, False)]
                            if mine
                            else [
                                ("yard_new", 0, False),
                                ("yard_ash_new", ash, False),
                                ("yard_ash_reuse", ash, True),
                            ]
                        ):
                            res = solve(
                                z,
                                prof,
                                d,
                                a,
                                yard,
                                useash,
                                hv,
                                f,
                                s["kind"],
                                reuse,
                                cap=bc,
                                scales=[10, 30, 50],
                            )
                            rows.append(record(s, a, t, sl, eta, "flex", landcase, access, res))
                            if (
                                base
                                and eta == std
                                and access == "Exp+DC"
                                and landcase == ("mine" if mine else "yard_ash_new")
                            ):
                                fixed = solve(
                                    z, prof, d8, a, yard, useash, hv, f, s["kind"], reuse, cap=bc, scales=[50]
                                )
                                extras.append(
                                    record(s, a, t, sl, eta, "fixed8", landcase, access, fixed, "fixed8_si")
                                )
                                if not mine:
                                    hybrid = hybrid50(prof, d, z, a, bc, yard)
                                    extras.append(
                                        record(
                                            s,
                                            a,
                                            t,
                                            sl,
                                            eta,
                                            "flex",
                                            landcase,
                                            access,
                                            hybrid,
                                            "coal_5km_rural_upper",
                                        )
                                    )
                                    continue
                                for tag, delta in policy_cases(s, prof).items():
                                    kwargs = dict(delta)
                                    dm = kwargs.pop("demand", 1)
                                    des = design(z, prof, demand=dm) if dm != 1 else d
                                    out = solve(
                                        z, prof, des, a, yard, 0, hv, f, cap=bc, scales=[50], **kwargs
                                    )
                                    costs.append(record(s, a, t, sl, eta, "flex", "mine", access, out, tag))
                                hybrid = hybrid50(prof, d, z, a, bc)
                                extras.append(
                                    record(
                                        s,
                                        a,
                                        t,
                                        sl,
                                        eta,
                                        "flex",
                                        "mine",
                                        access,
                                        hybrid,
                                        "coal_5km_rural_upper",
                                    )
                                )
                                for b in (1, 5):
                                    yy = eta * s[f"yard_all_{b}km_clean_{sl}"]
                                    extras.append(
                                        record(
                                            s,
                                            a,
                                            t,
                                            sl,
                                            eta,
                                            "flex",
                                            "mine",
                                            access,
                                            solve(z, prof, d, a, yy, 0, hv, f, cap=bc),
                                            f"pa_buffer_{b}km",
                                        )
                                    )
                                for cap in P["grid_cap_sensitivity_mw"]:
                                    rr = solve(z, prof, d, a, yard, 0, hv, f, cap=cap)
                                    extras.append(
                                        record(
                                            s, a, t, sl, eta, "flex", "mine", access, rr, "grid_cap", str(cap)
                                        )
                                    )
                                for tag in ("robust3", "util75", "util85"):
                                    zz = frontier(group, bt, tag)
                                    dd = design(zz, prof)
                                    for aa in [0.5, 0.7, 0.9] if tag == "robust3" else [ba]:
                                        rr = solve(zz, prof, dd, aa, yard, 0, hv, f, cap=bc)
                                        extras.append(
                                            record(s, aa, t, sl, eta, "flex", "mine", access, rr, tag)
                                        )
    for key, data in [("extra", extras), ("cost", costs), ("main", rows)]:
        dst = cache_dir / (group + "_" + key + ".parquet") if key != "main" else dest
        tmp = dst.with_suffix(".part")
        pd.DataFrame(data).to_parquet(tmp, index=False)
        tmp.replace(dst)


def hybrid50(prof, d, z, a, cap, available_yard=np.inf):
    c, r, h, foot, unit, core = d
    ann = prof["annualized"]
    k = 50.0
    it = z["it_sum"]
    ok = (c[:, 0] >= a - 1e-10) & (k * c[:, 2] <= cap + 1e-7) & (k * foot <= available_yard + 1e-7)
    # Co-located switchyard, a 5 km dedicated collector, and 2 km of fibre.
    la = k * unit
    off = k * r / X["pv_mwp_per_ha"]
    yard = la - off
    cost = (
        k * core
        + (
            420000
            + 260000 * np.maximum(0.8, np.sqrt(k * r / X["pv_mwp_per_ha"] / 100) + 0.75)
            + 150000
            + 260000 * 5
            + 84000 * 2
        )
        * ann["line_ann"]
        + (off * E["rural_flat_land_price_usd_per_ha"] + yard * prof["coal_plant_remediation_usd_ha"])
        * ann["land_ann"]
    )
    return {"offsite_50_lcoc": np.min(cost[ok]) / (k * it) if ok.any() else np.nan}


def policy_cases(s, p):
    gp = p["greenfield_land_usd_ha"]
    f = s["compute_peering_km"]
    # Explicit near/mid/far spatial-price proxy, retained separately from uniform land multipliers.
    price_mult = 2 if f <= 50 else (1 if f <= 150 else 0.25)
    cases = {
        "periurban": {},
        "urban2": {"gprice": gp * 2},
        "dual_fibre": {"dual": True},
        "mid0.5": {"gprice": gp * 0.5},
        "rural0.25": {"gprice": gp * 0.25},
        "rural20000": {"gprice": E["rural_flat_land_price_usd_per_ha"]},
        "distance_price": {"gprice": gp * price_mult},
        "fixed_om20": {"fixed_om": 0.2},
        "queue_2yr_eligible": {"queue": s["expanded_power_km"] <= 5},
    }
    cases.update(
        {
            f"remediation_{k}": {"extra": k}
            for k in E["mine_acquisition_remediation_sensitivity_usd_per_ha"]
            if k
        }
    )
    cases.update({f"route_{k}": {"route": k} for k in S["line_sinuosity"] if k != 1})
    cases.update({f"demand_{k}": {"demand": k} for k in S["demand_charge_multipliers"] if k != 1})
    return cases


def main():
    sites = population()
    raw_decision(sites)
    groups = {}
    for s in sites:
        groups.setdefault(s["matched_grid_id"], []).append(s)
    # Run grids with the larger mine sensitivity suite first.
    order = sorted(
        groups,
        key=lambda gid: (
            not (
                (BASE / "cache/frontiers" / f"{gid}_35_util85.npz").exists()
                or all(s["kind"] == "coal" for s in groups[gid])
            ),
            gid,
        ),
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as e:
        for i, _ in enumerate(e.map(scenario, (groups[k] for k in order)), 1):
            if i % 20 == 0:
                print(i, len(groups), flush=True)
    files = [cache_dir / f"{g}.parquet" for g in groups]
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    m = df[(df.kind == "mine") & (df.corridor == "Exp+DC")]
    m.to_parquet(OUT / "wp3_mines_60grid_gold.parquet", index=False)
    df.to_parquet(OUT / "wp4_coal_vs_mines_symmetric.parquet", index=False)
    for key, file in [
        ("extra", "wp3_wp4_sensitivity_sites.parquet"),
        ("cost", "wp3_cost_sensitivity_sites.parquet"),
    ]:
        tables = [pd.read_parquet(cache_dir / (g + "_" + key + ".parquet")) for g in groups]
        pd.concat([t for t in tables if len(t)], ignore_index=True).to_parquet(OUT / file, index=False)


if __name__ == "__main__":
    main()
