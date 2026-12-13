"""State updates for lake, subsurface and continuous hydrology models."""

from numba import njit
import numpy as np


@njit(cache=True)
def ground_kernel(base, ratio, params, tgeo, limit, pumpfrac, reset):
    cw, cr, ga, uw, uf = params
    n = len(base)
    tw = np.empty(n)
    tr = np.empty(n)
    qs = np.empty(n)
    trim = np.empty(n)
    err = np.empty(n)
    a = cw + ga + uw
    b = -uw
    c = -uw
    d = cr + uw + uf
    det = a * d - b * c
    x = tgeo
    y = tgeo
    for k in range(n):
        if reset[k]:
            x = tgeo
            y = tgeo
        oldx = x
        oldy = y
        b0 = cw * x + ga * tgeo
        b2 = cr * y + uf * tgeo
        avail = 0.0 if limit <= tgeo else max(0.0, (limit * det + b * b2) / d - b0)
        q = min(base[k] / (1.0 - pumpfrac), avail)
        x = ((b0 + q) * d - b * b2) / det
        y = (a * b2 - c * (b0 + q)) / det
        qs[k] = q
        trim[k] = max(0.0, base[k] - (1.0 - pumpfrac) * q)
        tw[k] = x
        tr[k] = y
        err[k] = cw * (x - oldx) + cr * (y - oldy) - q + ga * (x - tgeo) + uf * (y - tgeo)
    return tw, tr, qs, trim, err


@njit(cache=True)
def lake_flux(t, ta, td, u, sw, area, flow, tgw, evscale, coeff):
    ea = 6.112 * np.exp(17.67 * td / (td + 243.5))
    es = 6.112 * np.exp(17.67 * t / (t + 243.5))
    eps = min(0.96, 1.24 * (max(ea, 0.5) / (ta + 273.15)) ** (1.0 / 7.0) * 1.05)
    latent = (
        evscale * (coeff[0] + coeff[1] * u + coeff[2] * max(0.0, t - ta) ** (1.0 / 3.0)) * max(0.0, es - ea)
    )
    rad = 0.93 * sw + eps * 5.670374419e-8 * (ta + 273.15) ** 4 - 0.97 * 5.670374419e-8 * (t + 273.15) ** 4
    sensible = 0.62 * (3.5 + 2.0 * u) * (t - ta)
    evap = latent * area * 3600.0 / 2.44e9
    # Continuous replacement of evaporated water at groundwater/make-up temperature.
    passive = area * (rad - latent - sensible) / 1e6 + (flow * 3600.0 + evap) * 4.186 * (tgw - t) / 3600.0
    return passive, evap


@njit(cache=True)
def lake_kernel(base, temp, dew, wind, sw, area, depth, flow, tgw, limit, delta, pumpfrac, evscale, coeff):
    n = len(base)
    C = area * depth * 4.186 / 3600.0
    tw = np.empty(n)
    tnarr = np.empty(n)
    qs = np.empty(n)
    trim = np.empty(n)
    makeup = np.empty(n)
    natmakeup = np.empty(n)
    err = np.empty(n)
    masserr = np.empty(n)
    tn = tgw
    for k in range(min(17520, n)):
        net, e = lake_flux(tn, temp[k], dew[k], wind[k], sw[k], area, flow, tgw, evscale, coeff)
        tn += net / C
    tl = tn
    for k in range(n):
        old = tl
        netn, en = lake_flux(tn, temp[k], dew[k], wind[k], sw[k], area, flow, tgw, evscale, coeff)
        nextn = tn + netn / C
        net, el = lake_flux(tl, temp[k], dew[k], wind[k], sw[k], area, flow, tgw, evscale, coeff)
        ceiling = min(limit, nextn + delta)
        available = max(0.0, (ceiling - tl) * C - net)
        q = min(base[k] / (1.0 - pumpfrac), available)
        tl += (net + q) / C
        qs[k] = q
        trim[k] = max(0.0, base[k] - (1.0 - pumpfrac) * q)
        err[k] = (tl - old) * C - net - q
        masserr[k] = (flow * 3600.0 + el) - flow * 3600.0 - el
        tw[k] = tl
        tnarr[k] = nextn
        tn = nextn
        makeup[k] = el
        natmakeup[k] = en
    return tw, tnarr, qs, trim, makeup, natmakeup, err, masserr


@njit(cache=True)
def water_budget_kernel(
    base,
    ta,
    td,
    wind,
    sw,
    rain,
    area,
    depth,
    flow,
    tgw,
    limit,
    delta,
    pumpfrac,
    catch_ratio,
    runoff_coeff,
    net_ls,
    drawdown_m,
    evscale,
    coeff,
):
    """Two coupled ponds with finite inventory and explicit rain/runoff/makeup/overflow.
    Net groundwater is a scenario. Storm heat uses air temperature. Well-mixed,
    no ice or stratification; dry-air trim available without limit.
    """
    n = len(base)
    cp = 4.186 / 3600
    v0 = area * depth
    vmin = area * (depth - drawdown_m)
    stateT = np.array([tgw, tgw])
    stateV = np.array([v0, v0])
    out = np.zeros((n, 16))
    for k in range(n):
        rainfall = rain[k] / 1000 * area
        runoff = rainfall * catch_ratio * runoff_coeff
        incoming = rainfall + runoff
        natural_next = 0.0
        for branch in range(2):
            t = stateT[branch]
            v = stateV[branch]
            net, e = lake_flux(t, ta[k], td[k], wind[k], sw[k], area, 0.0, tgw, evscale, coeff)
            # Remove the old instantaneous evaporative replacement enthalpy.
            atm = net - e * cp * (tgw - t)
            gnet = net_ls * 3.6
            rawv = v + incoming + gnet - e
            makeup = max(0.0, vmin - rawv)
            spill = max(0.0, rawv - v0)
            vn = rawv + makeup - spill
            h = (
                v * cp * t
                + atm
                + incoming * cp * ta[k]
                + max(0.0, gnet) * cp * tgw
                + min(0.0, gnet) * cp * t
                + makeup * cp * tgw
                - (spill + e) * cp * t
                + flow * 3600 * cp * (tgw - t)
            )
            passive = h / (vn * cp)
            q = 0.0
            if branch == 0:
                natural_next = passive
            else:
                q = min(
                    base[k] / (1 - pumpfrac), max(0.0, (min(limit, natural_next + delta) - passive) * vn * cp)
                )
            tn = (h + q) / (vn * cp)
            stateT[branch] = tn
            stateV[branch] = vn
            off = branch * 6
            out[k, off] = tn
            out[k, off + 1] = vn
            out[k, off + 2] = e
            out[k, off + 3] = makeup
            out[k, off + 4] = spill
            out[k, off + 5] = q
            out[k, 12 + branch] = vn - v - incoming - gnet + e - makeup + spill
            out[k, 14 + branch] = vn * cp * tn - h - q
    return out
