#!/usr/bin/env python3
"""Fig4 plotting routines for the Gold v2 baseline."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

from style import (
    V2_ROOT, PAL, init_style, style_ax, add_panel_label,
    equal_earth_project, draw_equal_earth_globe, save_dual,
)


def main() -> None:
    init_style()

    # Load v2 datasets
    sc = pd.read_parquet(V2_ROOT / "spatial_corridor_sites.parquet")
    sc["site_id"] = sc["site_id"].astype(str)
    m60 = pd.read_parquet(V2_ROOT / "wp3_mines_60grid_gold.parquet")
    m60["site_id"] = m60["site_id"].astype(str)
    cs = pd.read_parquet(V2_ROOT / "wp3_cost_sensitivity_sites.parquet")
    cs["site_id"] = cs["site_id"].astype(str)
    ws = pd.read_parquet(V2_ROOT / "wp3_wp4_sensitivity_sites.parquet")
    ws["site_id"] = ws["site_id"].astype(str)
    s50 = pd.read_csv(V2_ROOT / "wp3_50mw_sensitivity.csv")
    s50["site_id"] = s50["site_id"].astype(str)
    pgp = pd.read_csv(V2_ROOT / "wp3_physical_greenfield_pair.csv")
    w4s = pd.read_csv(V2_ROOT / "wp4_coal_60grid_summary.csv")
    sens = pd.read_csv(V2_ROOT / "wp3_sensitivity_summary.csv")
    mef = pd.read_csv(V2_ROOT / "wp3_mines_econ_funnel.csv")

    # Baseline clean 50 MW cohort (n = 24)
    s50_cl = s50[s50["cohort"] == "clean"].copy()
    s50_base = s50_cl[s50_cl["scenario"] == "periurban"].merge(
        sc[sc["cohort"] == "clean"][["site_id", "lon", "lat", "expanded_power_km", "compute_peering_km"]],
        on="site_id", how="left"
    )
    c5_df = ws[(ws["scenario"] == "coal_5km_rural_upper") & (ws["cohort"] == "clean")][["site_id", "offsite_50_lcoc"]]
    s50_base = s50_base.merge(c5_df, on="site_id", how="left")
    s50_base["vs_coal5"] = s50_base["lcoc_50"] - s50_base["offsite_50_lcoc"]

    fig = plt.figure(figsize=(7.20, 9.15), dpi=300)

    # =========================================================================
    # PANEL a: Breakeven Extra Budget Distribution Across 5 Land-Price Tiers
    # =========================================================================
    ax_a = fig.add_axes([0.098, 0.778, 0.258, 0.160])
    style_ax(ax_a, grid="x")

    tiers_a = [
        ("urban2",     "2.0×\nUrban",  PAL["TEAL"],    PAL["TEAL_LT"]),
        ("periurban",  "1.0×\nBase",   PAL["NAVY"],    PAL["NAVY_LT"]),
        ("mid0.5",     "0.5×",         PAL["NAVY_MD"], PAL["NAVY_BG"]),
        ("rural0.25",  "0.25×\nRural", PAL["RUST"],    PAL["RUST_LT"]),
        ("rural20000", "US$20,000\n" + r"$\mathrm{ha^{-1}}$", PAL["RUST_DK"], PAL["RUST_BG"]),
    ]
    ya = np.arange(len(tiers_a))[::-1]
    ax_a.axvline(0.0, color=PAL["INK"], lw=0.75, zorder=2)
    ax_a.axvline(50.0, color=PAL["RUST"], lw=0.75, ls=":", zorder=2)
    ax_a.text(53.0, -0.52, "+50", fontsize=5.1, fontweight="bold", color=PAL["RUST"], ha="left", va="bottom")

    rng_a = np.random.default_rng(11)
    x_ka = np.linspace(-155, 275, 220)
    for i, (sc_k, lbl, col_l, col_f) in enumerate(tiers_a):
        y = ya[i]
        g = s50_cl[s50_cl["scenario"] == sc_k]
        vals = g["break_even_usd_ha"].values / 1000.0
        pct = 100.0 * (g["delta_50"] < 0).mean()

        kde = gaussian_kde(vals, bw_method=0.45)(x_ka)
        kde = kde / max(kde.max(), 1e-9) * 0.36
        ax_a.fill_between(x_ka, y + 0.04, y + 0.04 + kde, color=col_f, alpha=0.65, zorder=2)
        ax_a.plot(x_ka, y + 0.04 + kde, color=col_l, lw=0.85, zorder=3)

        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax_a.plot([q10, q90], [y - 0.06, y - 0.06], color=col_l, lw=0.85, zorder=3.5)
        ax_a.plot([q25, q75], [y - 0.06, y - 0.06], color=col_l, lw=3.0, solid_capstyle="butt", zorder=4)
        ax_a.scatter([q50], [y - 0.06], s=14, facecolor="white", edgecolor=col_l, lw=0.9, zorder=5)
        jit = rng_a.uniform(-0.24, -0.14, size=len(vals))
        ax_a.scatter(vals, y + jit, s=5.5, facecolor=col_l, edgecolor="none", alpha=0.65, zorder=3.5)

        ax_a.text(282, y, f"{pct:.1f}%", ha="left", va="center", fontsize=5.3, fontweight="bold",
                  color=PAL["TEAL_DK"] if pct >= 50 else PAL["RUST"])

    ax_a.text(282, 4.55, r"$<\,\mathrm{B_0}$ (n=24)", ha="left", va="bottom", fontsize=5.2, fontweight="bold", color=PAL["INK"])
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([t[1] for t in tiers_a], fontsize=5.5)
    ax_a.set_xlim(-160, 275)
    ax_a.set_ylim(-0.62, 4.65)
    ax_a.set_xticks([-100, 0, 100, 200])
    ax_a.set_xlabel(r"Breakeven extra (thousand US\$ $\mathrm{ha^{-1}}$)", fontsize=6.1)

    # =========================================================================
    # PANEL b: Equal Earth World Map of 50 MW Mine M1 − B0 Differential
    # =========================================================================
    ax_b = fig.add_axes([0.388, 0.775, 0.575, 0.168])
    ax_bcb = fig.add_axes([0.455, 0.752, 0.440, 0.011])

    draw_equal_earth_globe(ax_b, lat_min=-55.0, lat_max=73.0, show_graticule=True, show_lat_labels=True, show_lon_labels=False)

    cmap_b = LinearSegmentedColormap.from_list(
        "gold_div_b", ["#0C5955", "#1F8D86", "#83C5BE", "#E2E8F0", "#E89B8B", "#C44E39", "#8B261C"]
    )
    norm_b = TwoSlopeNorm(vmin=-12.0, vcenter=0.0, vmax=8.0)

    bx, by = equal_earth_project(s50_base["lon"].values, s50_base["lat"].values)
    sc_b = ax_b.scatter(bx, by, c=np.clip(s50_base["delta_50"].values, -12, 8),
                        cmap=cmap_b, norm=norm_b, s=34, edgecolor="white", lw=0.55, zorder=5)

    # Exact regional callouts for n = 24
    # Compute counts dynamically
    def reg_cnt(countries):
        sub = s50_base[s50_base["country"].isin(countries)]
        return int((sub["delta_50"] < 0).sum()), len(sub)

    c_can = reg_cnt(["Canada"])
    c_usa = reg_cnt(["United States"])
    c_lat = reg_cnt(["Mexico", "Colombia", "Peru", "Bolivia", "Chile"])
    c_eur = reg_cnt(["Greece"])
    c_chn = reg_cnt(["China"])
    c_aus = reg_cnt(["Australia"])

    callouts_b = [
        ((-114.6, 53.5), (-148, 63), f"CAN: {c_can[0]}/{c_can[1]}"),
        ((-108.0, 36.5), (-145, 22), rf"USA: {c_usa[0]}/{c_usa[1]} $<\,\mathrm{{B_0}}$"),
        ((-73.0, -10.0), (-128, -22), f"LatAm: {c_lat[0]}/{c_lat[1]}"),
        ((21.6, 40.6),   (4, 58),    f"EUR: {c_eur[0]}/{c_eur[1]}"),
        ((110.0, 40.3),  (142, 48),  f"CHN: {c_chn[0]}/{c_chn[1]}"),
        ((146.0, -33.0), (105, -45), f"AUS: {c_aus[0]}/{c_aus[1]}"),
    ]
    for (lo0, la0), (lo1, la1), txt in callouts_b:
        x0, y0 = equal_earth_project(lo0, la0)
        x1, y1 = equal_earth_project(lo1, la1)
        ax_b.annotate(
            txt, xy=(float(x0), float(y0)), xytext=(float(x1), float(y1)),
            fontsize=5.3, fontweight="bold", color=PAL["INK"],
            arrowprops=dict(arrowstyle="-", color=PAL["SLATE"], lw=0.55),
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.80), zorder=7,
        )

    hv_med = float(s50_base["expanded_power_km"].median())
    n_le5 = int((s50_base["expanded_power_km"] <= 5.0).sum())
    n_win = int((s50_base["delta_50"] < 0).sum())
    cb_b = plt.colorbar(sc_b, cax=ax_bcb, orientation="horizontal", ticks=[-12, -6, -3, 0, 3, 8])
    cb_b.ax.set_xticklabels(["−12", "−6", "−3", "0", "+3", "+8"], fontsize=5.3)
    cb_b.ax.tick_params(length=2.0, pad=1.2)
    cb_b.outline.set_linewidth(0.45)
    cb_b.set_label(r"Baseline M1 − $\mathrm{B_0}$ (US\$ $\mathrm{MWh^{-1}}$ IT; <0 mine cheaper)", fontsize=5.7, labelpad=1.8)

    # =========================================================================
    # PANEL c: 50 MW ΔLCOC Driver Breakdown (n = 24)
    # =========================================================================
    ax_c = fig.add_axes([0.115, 0.562, 0.228, 0.140])
    style_ax(ax_c, grid="x")

    s50_r50 = s50_cl[s50_cl["scenario"] == "remediation_50000"]
    drivers_c = [
        ("Land net",   s50_base["land_delta_50"].values,  PAL["TEAL"],    PAL["TEAL_LT"]),
        ("HV spur",    s50_base["hv_delta_50"].values,    PAL["AMBER"],   PAL["AMBER_LT"]),
        ("Fibre line", s50_base["fibre_delta_50"].values, PAL["RUST"],    PAL["RUST_LT"]),
        ("Base net",   s50_base["delta_50"].values,       PAL["NAVY"],    PAL["NAVY_LT"]),
        ("+US$50,000", s50_r50["delta_50"].values,        PAL["PLUM"],    PAL["PLUM_LT"]),
        ("vs Coal+5km",s50_base["vs_coal5"].values,       PAL["RUST_DK"], PAL["RUST_BG"]),
    ]
    yc = np.array([5.4, 4.4, 3.4, 2.0, 1.0, 0.0])
    ax_c.axvline(0.0, color=PAL["INK"], lw=0.75, zorder=2)
    ax_c.axhline(2.72, color=PAL["MUTED"], lw=0.65, ls="--", zorder=1.5)
    ax_c.text(-16.5, 6.02, "Drivers", fontsize=5.1, fontweight="bold", color=PAL["SUBINK"], ha="left", va="bottom")
    ax_c.text(-16.5, 2.55, "Net ΔLCOC", fontsize=5.0, fontweight="bold", color=PAL["SUBINK"], ha="left", va="top")
    ax_c.text(16.8, 6.02, "Med.", fontsize=5.2, fontweight="bold", color=PAL["INK"], ha="left", va="bottom")

    rng_c = np.random.default_rng(19)
    for idx, (lbl, vals, col_l, col_f) in enumerate(drivers_c):
        y = yc[idx]
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax_c.plot([q10, q90], [y, y], color=col_l, lw=0.85, zorder=3)
        ax_c.plot([q25, q75], [y, y], color=col_l, lw=3.2, solid_capstyle="butt", zorder=3.5)
        ax_c.scatter([q50], [y], s=18, facecolor="white", edgecolor=col_l, lw=1.0, zorder=5)
        jit = rng_c.uniform(-0.18, 0.18, size=len(vals))
        ax_c.scatter(np.clip(vals, -16.5, 15.5), y + jit, s=5.0, facecolor=col_l, edgecolor="none", alpha=0.45, zorder=2.5)
        ax_c.text(16.8, y, f"{q50:+.2f}", ha="left", va="center", fontsize=5.2, fontweight="bold", color=col_l)

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([d[0] for d in drivers_c], fontsize=5.6)
    ax_c.set_xlim(-17.0, 16.0)
    ax_c.set_ylim(-0.65, 6.15)
    ax_c.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax_c.set_xlabel(r"50 MW ΔLCOC (US\$ $\mathrm{MWh^{-1}}$; n = 24)", fontsize=6.0)

    # =========================================================================
    # PANEL d: HV Distance vs Fibre/IX Distance Scatter Parity Phase Plot
    # =========================================================================
    ax_d = fig.add_axes([0.452, 0.562, 0.232, 0.140])
    style_ax(ax_d, grid="both")

    mb = m60[(m60["cohort"] == "clean") & (m60["alpha"] == 0.7) & (m60["supply_c"] == 35) &
             (m60["slope_deg"] == 15) & (m60["eta"] == 0.65)].merge(
        sc[sc["cohort"] == "clean"][["site_id", "expanded_power_km", "compute_peering_km"]],
        on="site_id", how="left"
    )
    pos = mb[mb["kmax"] > 1e-9].copy()
    ec = pos[pos["e_cost"] > 0]
    non_ec = pos[pos["e_cost"] <= 0]

    s_ne = np.clip(4.0 + 0.55 * non_ec["kmax"].values, 4.0, 32.0)
    s_ec = np.clip(6.0 + 0.65 * ec["kmax"].values, 6.0, 40.0)
    ax_d.scatter(non_ec["expanded_power_km"], non_ec["compute_peering_km"],
                 s=s_ne, facecolor=PAL["RUST_LT"], edgecolor=PAL["RUST"], lw=0.25, alpha=0.58, zorder=2)
    ax_d.scatter(ec["expanded_power_km"], ec["compute_peering_km"],
                 s=s_ec, facecolor=PAL["TEAL"], edgecolor="white", lw=0.35, alpha=0.88, zorder=4)

    med_hv = float(ec["expanded_power_km"].median())
    med_fb = float(ec["compute_peering_km"].median())
    ax_d.scatter([med_hv], [med_fb], s=36, marker="D", facecolor=PAL["NAVY_DK"], edgecolor="white", lw=0.8, zorder=6)

    ax_d.set_xlim(-0.8, 30.8)
    ax_d.set_ylim(-5, 310)
    ax_d.set_xticks([0, 10, 20, 30])
    ax_d.set_yticks([0, 100, 200, 300])
    ax_d.set_xlabel("HV distance (km)", fontsize=6.2)
    ax_d.set_ylabel("Fibre / IX (km)", fontsize=6.2)

    leg_d = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["TEAL"], ms=3.8, label=rf"$<\,\mathrm{{B_0}}$ ({len(ec)})"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["RUST_LT"], mec=PAL["RUST"], mew=0.4, ms=3.8, label=r"$>\,\mathrm{B_0}$"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["NAVY_DK"], ms=3.8, label=f"{med_hv:.1f}/{med_fb:.0f} km"),
    ]
    ax_d.legend(handles=leg_d, loc="upper left", bbox_to_anchor=(-0.08, 1.18),
                ncol=3, fontsize=4.9, handletextpad=0.18, columnspacing=0.45)

    # =========================================================================
    # PANEL e: Site IT Scale Bins (<10, 10-30, 30-50, >=50 MW) Nested Bars
    # =========================================================================
    ax_e = fig.add_axes([0.752, 0.562, 0.205, 0.140])
    style_ax(ax_e, grid="y")

    u2_site = cs[(cs["cohort"] == "clean") & (cs["scenario"] == "urban2")][["site_id", "e_cost"]].rename(columns={"e_cost": "e_cost_u2"})
    mb_e = mb.merge(u2_site, on="site_id", how="left")
    mb_e["bin"] = pd.cut(mb_e["kmax"], bins=[-1, 10, 30, 50, 1e9], labels=["<10", "10–30", "30–50", "≥50"])
    gb_e = mb_e.groupby("bin", observed=False)[["kmax", "e_cost_u2", "e_cost"]].sum() / 1000.0

    xe = np.arange(4)
    ax_e.bar(xe, gb_e["kmax"].values, width=0.58, color=PAL["NAVY_BG"], edgecolor=PAL["NAVY_MD"], lw=0.75, zorder=2, label="Physical")
    ax_e.bar(xe, gb_e["e_cost_u2"].values, width=0.44, color=PAL["TEAL_LT"], edgecolor=PAL["TEAL"], lw=0.5, zorder=3, label="2× urban")
    ax_e.bar(xe, gb_e["e_cost"].values, width=0.30, color=PAL["NAVY"], edgecolor="none", zorder=4, label="1× base")

    for i in range(4):
        pct_i = 100.0 * gb_e["e_cost"].values[i] / max(gb_e["kmax"].values[i], 1e-9)
        ax_e.text(xe[i], gb_e["kmax"].values[i] + 0.08, f"{pct_i:.0f}%", ha="center", va="bottom",
                  fontsize=5.4, fontweight="bold",
                  color=PAL["NAVY_DK"] if i >= 2 else (PAL["RUST"] if i == 0 else PAL["AMBER_DK"]))

    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(["<10", "10–30", "30–50", "≥50"], fontsize=5.6)
    ax_e.set_ylim(0, 2.38)
    ax_e.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_e.set_ylabel("Capacity (GW)", fontsize=6.2)
    ax_e.set_xlabel("Site IT scale (MW)", fontsize=6.2)
    ax_e.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=3, fontsize=4.7,
                handlelength=0.8, handletextpad=0.22, columnspacing=0.45)

    # =========================================================================
    # PANEL f: 14-Row Sensitivity Forest/IQR Plot + Right % Mines < Ref. Bars
    # =========================================================================
    ax_f1 = fig.add_axes([0.235, 0.285, 0.495, 0.205])
    ax_f2 = fig.add_axes([0.768, 0.285, 0.175, 0.205])
    style_ax(ax_f1, grid="x")
    style_ax(ax_f2, grid="x")

    # 14 clean sensitivity scenarios (ordered most -> least favorable, exact v2 numbers!)
    forest_specs = [
        ("urban2",             "Greenfield land 2.0× (urban)"),
        ("distance_price",     "Distance-graded land price"),
        ("queue_2yr_eligible", "2-yr queue saving (≤5 km: 14/24)"),
        ("periurban",          "Baseline 50 MW reference (1.0×)"),
        ("demand_0",           "Zero demand charge (0×)"),
        ("route_1.3",          "Route sinuosity (1.3×)"),
        ("remediation_25000",  r"Remediation (+US\$25,000 $\mathrm{ha^{-1}}$)"),
        ("fixed_om20",         "Remote fixed O&M (+20%)"),
        ("route_1.6",          "Route sinuosity (1.6×)"),
        ("dual_fibre",         "Dual-route fibre (2×)"),
        ("mid0.5",             "Greenfield land 0.5×"),
        ("route_2",            "Route sinuosity (2.0×)"),
        ("remediation_50000",  r"Remediation (+US\$50,000 $\mathrm{ha^{-1}}$)"),
        ("rural20000",         r"Rural US\$20,000 $\mathrm{ha^{-1}}$ floor"),
    ]
    yf = np.arange(len(forest_specs))[::-1]
    base_med = float(s50_base["delta_50"].median())

    ax_f1.axvline(0.0, color=PAL["INK"], lw=0.75, zorder=2)
    ax_f1.axvline(base_med, color=PAL["NAVY_MD"], lw=0.75, ls="--", zorder=2)

    rng_f = np.random.default_rng(23)
    for i, (sc_k, lbl) in enumerate(forest_specs):
        y = yf[i]
        vals = s50_cl[s50_cl["scenario"] == sc_k]["delta_50"].values
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        pct_lt = 100.0 * (vals < 0).mean()
        is_base = (sc_k == "periurban")
        col = PAL["NAVY_DK"] if is_base else (PAL["TEAL"] if q50 < 0 else PAL["RUST"])

        if is_base:
            ax_f1.axhspan(y - 0.44, y + 0.44, color=PAL["NAVY_BG"], alpha=0.80, zorder=0.5)
            ax_f2.axhspan(y - 0.44, y + 0.44, color=PAL["NAVY_BG"], alpha=0.80, zorder=0.5)

        # 10-90 whisker + 25-75 IQR + median circle + individual sites (clipped to [-25, 18.5] so median column stays clean)
        ax_f1.plot([max(-25.0, q10), min(18.5, q90)], [y, y], color=col, lw=0.85, zorder=3)
        ax_f1.plot([q25, q75], [y, y], color=col, lw=3.0, solid_capstyle="butt", zorder=3.5)
        v_neg = np.clip(vals[vals < 0], -25.0, 0.0)
        v_pos = np.clip(vals[vals >= 0], 0.0, 18.5)
        ax_f1.scatter(v_neg, np.full(len(v_neg), y) + rng_f.uniform(-0.14, 0.14, len(v_neg)),
                      s=6.5, facecolor=PAL["TEAL_MD"], edgecolor="none", alpha=0.55, zorder=2.5)
        ax_f1.scatter(v_pos, np.full(len(v_pos), y) + rng_f.uniform(-0.14, 0.14, len(v_pos)),
                      s=6.5, facecolor=PAL["RUST_MD"], edgecolor="none", alpha=0.55, zorder=2.5)
        ax_f1.scatter([q50], [y], s=20, facecolor="white", edgecolor=col, lw=1.05, zorder=5)

        # Median value on right edge of ax_f1
        ax_f1.text(24.5, y, f"{q50:+.2f}", ha="right", va="center", fontsize=5.1,
                   fontweight="bold" if is_base else "normal", color=col)

        # Right bar chart: Mines < ref. (%)
        ax_f2.barh(y, pct_lt, height=0.56, color=col, edgecolor="none", alpha=0.88, zorder=3)
        ax_f2.text(104, y, f"{pct_lt:.1f}%", ha="left", va="center", fontsize=5.1,
                   fontweight="bold" if is_base else "normal", color=col)

    ax_f1.set_yticks(yf)
    ax_f1.set_yticklabels([f[1] for f in forest_specs], fontsize=5.4)
    # Bold the baseline y-tick label
    for tick_lbl, (sc_k, _) in zip(ax_f1.get_yticklabels(), forest_specs):
        if sc_k == "periurban":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(PAL["NAVY_DK"])
    ax_f1.set_xlim(-26, 25.2)
    ax_f1.set_ylim(-0.7, 13.7)
    ax_f1.set_xticks([-20, -10, -5, 0, 5, 10, 20])
    ax_f1.set_xlabel(r"50 MW M1 − counterfactual LCOC (US\$ $\mathrm{MWh^{-1}}$ IT; ≤5 km HV: 14/24 sites)", fontsize=6.0)

    leg_f = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["TEAL_MD"], ms=3.6, label="Site < ref."),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["RUST_MD"], ms=3.6, label="Site > ref."),
        Line2D([0], [0], color=PAL["SLATE"], lw=3.0, label="25–75% IQR"),
        Line2D([0], [0], marker="o", color=PAL["SLATE"], mfc="white", ms=3.8, lw=0.9, label="Median (10–90%)"),
    ]
    ax_f1.legend(handles=leg_f, loc="upper left", bbox_to_anchor=(-0.03, 1.13),
                 ncol=4, fontsize=5.0, handlelength=1.0, handletextpad=0.25, columnspacing=0.75)

    ax_f2.set_yticks(yf)
    ax_f2.set_yticklabels([])
    ax_f2.set_xlim(0, 128)
    ax_f2.set_ylim(-0.7, 13.7)
    ax_f2.set_xticks([0, 50, 100])
    ax_f2.set_xticklabels(["0%", "50%", "100%"])
    ax_f2.set_xlabel("Mines < ref. (%)", fontsize=6.0)

    # =========================================================================
    # PANEL g: Competitive IT (GW) vs alpha (Ecost flex, Fixed-8h, Emax, Rural)
    # =========================================================================
    ax_g = fig.add_axes([0.098, 0.068, 0.378, 0.148])
    style_ax(ax_g, grid="y")

    m_g = m60[(m60["cohort"] == "clean") & (m60["supply_c"] == 35) & (m60["slope_deg"] == 15) & (m60["eta"] == 0.65)]
    ec_by_a = (m_g.groupby("alpha")["e_cost"].sum() / 1000.0)
    alphas_g = [0.5, 0.6, 0.7, 0.8, 0.9]
    xg = np.arange(len(alphas_g))
    v_ec = [float(ec_by_a.loc[a]) for a in alphas_g]

    # Bars for Ecost (flex 0-48 h) across alpha 50-90%
    ax_g.bar(xg - 0.12, v_ec, width=0.34, color=PAL["TEAL_LT"], edgecolor=PAL["TEAL"], lw=0.75, zorder=3)
    ax_g.scatter(xg - 0.12, v_ec, s=22, facecolor=PAL["TEAL_DK"], edgecolor="white", lw=0.35, zorder=4.5)

    # At 70%: overlay Fixed-8h Ecost (2.45 GW) and Emax SI (flex 1.36 / 8h 2.45) + 1.00-eta upper sensitivity (3.70)
    f8_ec = float(sens[(sens["cohort"] == "clean") & (sens["scenario"] == "fixed8_si")]["econ_gw"].iloc[0])
    emax_fl = float(pgp[(pgp["cohort"] == "clean") & (pgp["storage"] == "flex")]["emax_si_mw"].sum() / 1000.0)
    emax_f8 = float(pgp[(pgp["cohort"] == "clean") & (pgp["storage"] == "fixed8")]["emax_si_mw"].sum() / 1000.0)
    rur20_ec = float(mef[(mef["cohort"] == "clean") & (mef["scenario"] == "rural20000")]["econ_gw"].iloc[0])

    # Also show 60-grid Ecost range by slope (5 deg to 15 deg) as light marker range on each alpha
    m_sl_e = m60[(m60["cohort"] == "clean") & (m60["supply_c"] == 35) & (m60["eta"] == 0.65)]
    ec_5 = (m_sl_e[m_sl_e["slope_deg"] == 5].groupby("alpha")["e_cost"].sum() / 1000.0)
    v_ec5 = [float(ec_5.loc[a]) for a in alphas_g]
    ax_g.bar(xg + 0.18, v_ec5, width=0.22, color=PAL["NAVY_BG"], edgecolor=PAL["NAVY_MD"], lw=0.65, zorder=2.5)

    ax_g.scatter([2.18], [f8_ec], s=26, marker="s", facecolor="white", edgecolor=PAL["NAVY_DK"], lw=1.0, zorder=5)
    ax_g.scatter([1.88], [emax_fl], s=24, marker="D", facecolor=PAL["AMBER"], edgecolor="white", lw=0.4, zorder=5)
    ax_g.axhline(rur20_ec, color=PAL["RUST"], lw=1.0, ls=":", zorder=3.5)
    ax_g.text(0.55, rur20_ec + 0.12, rf"Rural US\$20,000 $\mathrm{{ha^{{-1}}}}$: {rur20_ec:.2f} GW",
              fontsize=4.9, fontweight="bold", color=PAL["RUST"], ha="left", va="bottom",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86), zorder=5)

    for i in [0, 2, 4]:
        ax_g.text(xg[i] - 0.12, v_ec[i] + 0.10, f"{v_ec[i]:.2f}", ha="center", va="bottom",
                  fontsize=5.4, fontweight="bold", color=PAL["TEAL_DK"])
    ax_g.text(1.88, emax_fl - 0.25, f"{emax_fl:.2f}", ha="center", va="top", fontsize=5.0, fontweight="bold", color=PAL["AMBER_DK"])

    ec_min_60 = float(m60[(m60["cohort"] == "clean") & (m60["eta"] == 0.65)].groupby(["alpha", "supply_c", "slope_deg"])["e_cost"].sum().min() / 1000.0)
    ec_max_60 = float(m60[(m60["cohort"] == "clean") & (m60["eta"] == 0.65)].groupby(["alpha", "supply_c", "slope_deg"])["e_cost"].sum().max() / 1000.0)
    ax_g.text(0.98, 0.94,
              f"60-grid (n = 1,104):\n" + r"$\mathrm{E_{cost}}$" + f" {ec_min_60:.2f}–{ec_max_60:.2f} GW\n70% fixed 8 h: {f8_ec:.2f} GW",
              transform=ax_g.transAxes, ha="right", va="top", fontsize=5.0, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.22", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.45))

    ax_g.set_xticks(xg)
    ax_g.set_xticklabels([f"{int(a*100)}%" for a in alphas_g])
    ax_g.set_ylim(0, 3.65)
    ax_g.set_yticks([0, 1, 2, 3])
    ax_g.set_ylabel("Competitive IT (GW)", fontsize=6.3)
    ax_g.set_xlabel("On-site solar target α (n = 1,104 mines)", fontsize=6.2)

    leg_g = [
        Patch(facecolor=PAL["TEAL_LT"], edgecolor=PAL["TEAL"], lw=0.65, label=r"$\mathrm{E_{cost}}$ ≤15° (flex)"),
        Patch(facecolor=PAL["NAVY_BG"], edgecolor=PAL["NAVY_MD"], lw=0.65, label=r"$\mathrm{E_{cost}}$ ≤5°"),
        Line2D([0], [0], marker="s", color="none", mfc="white", mec=PAL["NAVY_DK"], mew=0.9, ms=3.8, label="Fixed 8 h (70%)"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["AMBER"], ms=3.8, label=r"$\mathrm{E_{max}}$ SI (70%)"),
    ]
    ax_g.legend(handles=leg_g, loc="upper left", bbox_to_anchor=(-0.05, 1.22),
                ncol=2, fontsize=4.9, handlelength=0.9, handletextpad=0.25, columnspacing=0.65, labelspacing=0.18)

    # =========================================================================
    # PANEL h: Common-Access Ecost Coal (Yard + Ash + Tie Reuse) vs Mines
    # =========================================================================
    ax_h = fig.add_axes([0.562, 0.068, 0.388, 0.148])
    style_ax(ax_h, grid="y")

    w4_h = w4s[(w4s["corridor"] == "Exp+DC") & (w4s["supply_c"] == 35) & (w4s["slope_deg"] == 15) &
               (w4s["eta"] == 0.65) & (w4s["cohort"].isin(["clean", "retired_coal"]))]
    piv_h = w4_h.pivot_table(index="alpha", columns="land_case", values="econ_gw")
    xh = np.arange(len(alphas_g))
    cy_v = np.array([float(piv_h.loc[a, "yard_new"]) for a in alphas_g])
    ca_v = np.array([float(piv_h.loc[a, "yard_ash_new"]) for a in alphas_g])
    cr_v = np.array([float(piv_h.loc[a, "yard_ash_reuse"]) for a in alphas_g])
    mn_v = np.array([float(piv_h.loc[a, "mine"]) for a in alphas_g])

    w = 0.30
    ax_h.bar(xh - w * 0.55, cy_v, width=w, color=PAL["TEAL"], edgecolor="white", lw=0.35, zorder=3, label="Coal yard (new)")
    ax_h.bar(xh - w * 0.55, np.maximum(0, ca_v - cy_v), bottom=cy_v, width=w, color=PAL["AMBER"], edgecolor="white", lw=0.35, zorder=3, label="+Ash pond (new)")
    ax_h.bar(xh - w * 0.55, np.maximum(0, cr_v - ca_v), bottom=ca_v, width=w, color=PAL["RUST"], edgecolor="none", zorder=3, label="+Tie reuse")
    ax_h.bar(xh + w * 0.55, mn_v, width=w, color=PAL["NAVY"], edgecolor="white", lw=0.35, zorder=3, label="Mines (η = 0.65)")

    for i in range(len(alphas_g)):
        ax_h.text(xh[i] - w * 0.55, cr_v[i] + 0.06, f"{cr_v[i]:.2f}", ha="center", va="bottom",
                  fontsize=5.0, color=PAL["SUBINK"])
        ax_h.text(xh[i] + w * 0.55, mn_v[i] + 0.06, f"{mn_v[i]:.2f}", ha="center", va="bottom",
                  fontsize=5.2, fontweight="bold", color=PAL["NAVY_DK"])
        mult = mn_v[i] / max(cr_v[i], 1e-6)
        ax_h.text(xh[i] + 0.04, max(mn_v[i], cr_v[i]) + 0.34, f"{mult:.1f}×", ha="center", va="bottom",
                  fontsize=5.0, fontweight="bold", color=PAL["TEAL_DK"],
                  bbox=dict(boxstyle="round,pad=0.14", fc=PAL["TEAL_BG"], ec=PAL["TEAL_MD"], lw=0.45))

    ax_h.text(0.98, 0.94,
              f"70% ≥50 MW: 24 mines vs 2 coal+ash\nSym. η = 0.65: {mn_v[2]:.2f} vs {cy_v[2]:.2f}–{cr_v[2]:.2f} GW",
              transform=ax_h.transAxes, ha="right", va="top", fontsize=4.95, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.22", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.45))

    ax_h.set_xticks(xh)
    ax_h.set_xticklabels([f"{int(a*100)}%" for a in alphas_g])
    ax_h.set_ylim(0, 3.85)
    ax_h.set_yticks([0, 1, 2, 3])
    ax_h.set_ylabel(r"Common-access $\mathrm{E_{cost}}$ (GW)", fontsize=6.2)
    ax_h.set_xlabel("On-site solar target α (671 coal vs 1,104 mines)", fontsize=6.2)

    ax_h.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.22),
                ncol=2, fontsize=4.9, handlelength=0.9, handletextpad=0.25, columnspacing=0.65, labelspacing=0.18)

    # Panel letters a–h (strictly aligned)
    add_panel_label(fig, 0.030, 0.968, "a")
    add_panel_label(fig, 0.376, 0.968, "b")
    add_panel_label(fig, 0.030, 0.728, "c")
    add_panel_label(fig, 0.402, 0.728, "d")
    add_panel_label(fig, 0.702, 0.728, "e")
    add_panel_label(fig, 0.030, 0.518, "f")
    add_panel_label(fig, 0.030, 0.248, "g")
    add_panel_label(fig, 0.506, 0.248, "h")

    save_dual(fig, "Fig4_v2_orig_style")


if __name__ == "__main__":
    main()
