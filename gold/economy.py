"""Choose feasible capacity and compare levelised costs at matched IT scale."""

from common import BASE, H, R, X, np


def design(z, prof, mode="flex", demand=1.0):
    hs = H if mode == "flex" else np.array([8.0])
    use = np.isin(H, hs)
    c = z["curves"][use].reshape(-1, 5)
    r = np.tile(R, len(hs))
    h = np.repeat(hs, len(R))
    ann = prof["annualized"]
    lm = float(z["load_max"])
    foot = 0.35 + 0.02 * lm + 0.01 * h
    unit = foot + r / X["pv_mwp_per_ha"]
    # Common cost and plant basis, each in annual USD per MW of nameplate IT.
    core = (
        r * ann["pv_usd_mw_yr"]
        + np.where(h > 0, ann["bess_p_usd_mw_yr"] + h * ann["bess_e_usd_mwh_yr"], 0)
        + c[:, 1] * prof["industrial_tariff_usd_mwh"]
        + c[:, 2] * prof["demand_charge_usd_mw_yr"] * demand
        + (950 + 250 * lm * X["m1_redundancy_factor"])
        * 1000
        * prof["civil_cost_multiplier"]
        * ann["civil_ann"]
    )
    return c, r, h, foot, unit, core


def solve(
    z,
    prof,
    d,
    alpha,
    yard,
    ash,
    hv,
    fibre,
    kind="mine",
    reuse=False,
    cap=60.0,
    gprice=None,
    extra=0.0,
    route=1.0,
    dual=False,
    scales=(),
    fixed_om=0.0,
    queue=False,
    only_phys=False,
):
    c, r, h, foot, unit, core = d
    ann = prof["annualized"]
    it = float(z["it_sum"])
    allow = c[:, 0] >= alpha - 1.0e-10
    caplim = np.inf if cap is None else cap
    sitecap = np.where(
        allow,
        np.minimum(np.minimum((yard + ash) / unit, yard / foot), caplim / np.maximum(c[:, 2], 1e-14)),
        0,
    )
    j = int(np.argmax(sitecap))
    k = sitecap[j]
    out = {"kmax": k}
    if only_phys:
        return k
    out.update(kcost=0.0, e_cost=0.0, delta=np.nan)
    if k <= 1e-10:
        return out
    bp = (
        prof["coal_plant_remediation_usd_ha"] if kind == "coal" else prof["brownfield_grading_usd_ha"]
    ) + extra
    ap = prof["ash_impoundment_cap_usd_ha"]
    gp = prof["greenfield_land_usd_ha"] if gprice is None else gprice
    ext_hv = 150000 + 380000 * 0.5 if reuse else 850000 + 380000 * hv * route
    ext_f = 84000 * fibre * route * (1 + int(dual))
    g_hv = 850000 + 380000 * 2
    g_f = 84000 * 2 * (1 + int(dual))
    ext = ext_hv + ext_f
    extg = g_hv + g_f

    def coll(kk):
        return 420000 + 260000 * np.maximum(0.8, np.sqrt(kk * r / X["pv_mwp_per_ha"] / 100) + 0.75)

    def annual(kk, green=False):
        la = kk * unit
        collection = coll(kk)
        if green:
            charge = (collection + extg) * ann["line_ann"] + la * gp * ann["land_ann"]
            if queue:
                charge += (la * gp + collection + extg) * ann["land_ann"] * ((1 + prof["real_wacc"]) ** 2 - 1)
        else:
            au = np.maximum(la - yard, 0)
            charge = (collection + ext) * ann["line_ann"] + ((la - au) * bp + au * ap) * ann["land_ann"]
        if fixed_om and not green:
            battery = (
                kk
                * 1000
                * np.where(h > 0, prof["bess_power_capex_usd_kw"] + h * prof["bess_energy_capex_usd_kwh"], 0)
            )
            civil = (
                kk
                * 1000
                * (950 + 250 * z["load_max"] * X["m1_redundancy_factor"])
                * prof["civil_cost_multiplier"]
            )
            charge += fixed_om * (
                kk * r * 13000 + 0.015 * battery + 0.02 * civil + 0.015 * (collection + ext)
            )
        return kk * core + charge

    def against(kk):
        possible = allow & (kk * c[:, 2] <= caplim + 1e-7)
        g = annual(kk, True)
        idx = int(np.argmin(np.where(possible, g, np.inf)))
        return g[idx] / (kk * it), idx

    def flows(index, kk, prefix):
        vals = {
            "r": r[index],
            "h": h[index],
            "land_ha": unit[index] * kk,
            "green_mwh": c[index, 0] * z["load_sum"] * kk,
            "grid_mwh": c[index, 1] * kk,
            "pv_mwh": r[index] * z["cf_sum"] * kk,
            "curtail_mwh": c[index, 3] * kk,
            "it_mwh": kk * it,
            "facility_mwh": kk * z["load_sum"],
            "grid_peak_mw": kk * c[index, 2],
            "grid_only_peak_mw": kk * z["load_max"],
        }
        return {prefix + "_" + key: val for key, val in vals.items()}

    out.update(flows(j, k, "physical"))
    best = np.full(len(r), np.inf)
    ks = sitecap.copy()
    endpoints = [sitecap]
    if ash > 0:
        endpoints.append(np.minimum(sitecap, yard / unit))
    for kk in endpoints:
        ok = kk > 1e-10
        scaled = np.maximum(kk, 1e-12)
        value = np.where(ok, annual(scaled) / (scaled * it), np.inf)
        good = value < best
        best[good] = value[good]
        ks[good] = kk[good]
    je = int(best.argmin())
    ke = ks[je]
    gc, jg = against(ke)
    delta = best[je] - gc
    out.update(
        kcost=ke,
        lcoc_site=best[je],
        lcoc_green=gc,
        delta=delta,
        e_cost=ke if delta < 0 else 0.0,
        **flows(je, ke, "economic"),
    )
    out.update(
        economic_greenfield_r=r[jg], economic_greenfield_h=h[jg], economic_greenfield_land_ha=unit[jg] * ke
    )
    for scale in scales:
        key = str(int(scale))
        possible = sitecap >= scale - 1e-7
        if not possible.any():
            continue
        vals = annual(scale)
        ix = int(np.argmin(np.where(possible, vals, np.inf)))
        ml = vals[ix] / (scale * it)
        gl, ig = against(scale)
        out.update(
            {
                f"lcoc_{key}": ml,
                f"delta_{key}": ml - gl,
                f"gf_{key}": gl,
                f"land_{key}": unit[ix] * scale,
                f"land_delta_{key}": (unit[ix] * bp - unit[ig] * gp) * ann["land_ann"] / it,
                f"hv_delta_{key}": (ext_hv - g_hv) * ann["line_ann"] / (scale * it),
                f"fibre_delta_{key}": (ext_f - g_f) * ann["line_ann"] / (scale * it),
            }
        )
        if scale == 50 and kind == "mine":
            # Independent greenfield optimum; maximum feasible budget across all on-site mine designs.
            budgets = (gl * scale * it - vals) / np.maximum(unit * scale * ann["land_ann"], 1e-20)
            out["break_even_usd_ha"] = np.max(np.where(possible, budgets, -np.inf))
    return out


def readfront(gid, ts, variant=""):
    suffix = f"_{variant}" if variant else ""
    with np.load(BASE / "cache/frontiers" / f"{gid}_{ts}{suffix}.npz") as n:
        return dict(n)
