#!/usr/bin/env python3
"""Fig5 plotting routines for the Gold v2 baseline."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from style import (
    V2_ROOT, PAL, init_style, style_ax, add_panel_label,
    equal_earth_project, draw_equal_earth_globe, load_cn_coal_ids,
    load_master_numbers, save_dual,
)


def draw_sankey_ribbon(ax, x0, y0_bot, y0_top, x1, y1_bot, y1_top, color, alpha=0.62, zorder=2):
    """Draw a smooth cubic Bézier Sankey flow ribbon between two vertical intervals."""
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_top),
        (xm, y0_top), (xm, y1_top), (x1, y1_top),
        (x1, y1_bot),
        (xm, y1_bot), (xm, y0_bot), (x0, y0_bot),
        (x0, y0_top),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder))


def main() -> None:
    init_style()
    mn = load_master_numbers()
    cn_coal_ids = load_cn_coal_ids()

    # Load v2 datasets
    sc = pd.read_parquet(V2_ROOT / "spatial_corridor_sites.parquet")
    sc["site_id"] = sc["site_id"].astype(str)
    m60 = pd.read_parquet(V2_ROOT / "wp3_mines_60grid_gold.parquet")
    m60["site_id"] = m60["site_id"].astype(str)
    c60 = pd.read_parquet(V2_ROOT / "wp4_coal_vs_mines_symmetric.parquet")
    c60["site_id"] = c60["site_id"].astype(str)
    cs = pd.read_parquet(V2_ROOT / "wp3_cost_sensitivity_sites.parquet")
    cs["site_id"] = cs["site_id"].astype(str)
    ws = pd.read_parquet(V2_ROOT / "wp3_wp4_sensitivity_sites.parquet")
    ws["site_id"] = ws["site_id"].astype(str)
    w5y = pd.read_parquet(V2_ROOT / "wp5_site_years.parquet")
    w5y["site_id"] = w5y["site_id"].astype(str)
    w5e = pd.read_csv(V2_ROOT / "wp5_carbon_energy_balance.csv")
    w5s = pd.read_csv(V2_ROOT / "wp5_carbon_scenarios.csv")
    w5d = pd.read_csv(V2_ROOT / "wp5_degradation_25yr.csv")
    cb = pd.read_csv(V2_ROOT / "wp3_country_baseline.csv")

    m_cl = m60[(m60["cohort"] == "clean") & (m60["alpha"] == 0.7) & (m60["supply_c"] == 35) &
               (m60["slope_deg"] == 15) & (m60["eta"] == 0.65)].merge(
        sc[sc["cohort"] == "clean"][["site_id", "lon", "lat"]], on="site_id", how="left"
    )
    m_mx = m60[(m60["cohort"] == "mixed") & (m60["alpha"] == 0.7) & (m60["supply_c"] == 35) &
               (m60["slope_deg"] == 15) & (m60["eta"] == 0.65)].merge(
        sc[sc["cohort"] == "mixed"][["site_id", "lon", "lat"]], on="site_id", how="left"
    )

    fig = plt.figure(figsize=(7.20, 8.95), dpi=300)

    # =========================================================================
    # PANEL a: 3x3 Bivariate Choropleth + Bubble Equal Earth World Map
    # =========================================================================
    ax_a = fig.add_axes([0.201, 0.694, 0.759, 0.274])

    # Country Grid CO2 (g/kWh) from wp5_site_years + Isolated-mine capacity, GW from wp3_country_baseline
    ef_by_c = w5y.groupby("country")["ef"].first().to_dict()
    gw_by_c = cb[cb["cohort"] == "clean"].set_index("country")["physical_gw"].to_dict()

    # Exact study 3x3 bivariate matrix: rows = Isolated-mine capacity, GW [low <0.02, mid 0.02-0.25, high >=0.25]
    #                                 cols = Grid CO2 [low <250, mid 250-500, high >=500]
    biv_colors = [
        ["#E9ECE7", "#D9C3CC", "#B8859A"],  # low GW (<0.02)
        ["#88BFB9", "#8E93AD", "#8B4E73"],  # mid GW (0.02-0.25)
        ["#1C7D78", "#345977", "#611D46"],  # high GW (>=0.25)
    ]

    country_colors = {}
    for c, gw in gw_by_c.items():
        ef = ef_by_c.get(c, np.nan)
        if not np.isfinite(ef):
            continue
        ri = 0 if gw < 0.02 else (1 if gw < 0.25 else 2)
        ci = 0 if ef < 250.0 else (1 if ef < 500.0 else 2)
        country_colors[c] = biv_colors[ri][ci]

    draw_equal_earth_globe(
        ax_a, lat_min=-56.0, lat_max=74.0, country_colors=country_colors,
        land_color="#EFEFE9", border_color="#9CA9B5", border_lw=0.28,
        show_graticule=True, show_lat_labels=True, show_lon_labels=False,
    )

    # Plot Mixed (yellow-gold hollow circles)
    mx_pos = m_mx[m_mx["kmax"] > 1e-9]
    mxx, mxy = equal_earth_project(mx_pos["lon"].values, mx_pos["lat"].values)
    s_mx = np.clip(4.0 + 0.72 * mx_pos["kmax"].values, 4.0, 44.0)
    ax_a.scatter(mxx, mxy, s=s_mx, marker="o", facecolor="none", edgecolor="#F2B705", lw=0.75, alpha=0.90, zorder=4)

    # Plot Registered multinational (navy dots with crisp white rim) vs CN coal (high-contrast gold-rimmed navy circles on burgundy)
    cl_pos = m_cl[m_cl["kmax"] > 1e-9]
    is_cn = cl_pos["site_id"].isin(cn_coal_ids)
    cl_reg = cl_pos[~is_cn]
    cl_cnc = cl_pos[is_cn]

    rx, ry = equal_earth_project(cl_reg["lon"].values, cl_reg["lat"].values)
    s_reg = np.clip(4.0 + 0.72 * cl_reg["kmax"].values, 4.0, 44.0)
    ax_a.scatter(rx, ry, s=s_reg, marker="o", facecolor=PAL["NAVY_DK"], edgecolor="white", lw=0.35, alpha=0.88, zorder=5)

    cx, cy = equal_earth_project(cl_cnc["lon"].values, cl_cnc["lat"].values)
    s_cn = np.clip(4.5 + 0.72 * cl_cnc["kmax"].values, 4.5, 36.0)
    ax_a.scatter(cx, cy, s=s_cn, marker="o", facecolor="#FFF6D6", edgecolor=PAL["NAVY_DK"], lw=0.65, alpha=0.92, zorder=5.4)

    # Country callout annotations (exact v2 GW!)
    callouts_5a = [
        ((-108.0, 38.0), (-155, 42), f"USA {gw_by_c.get('United States', 0):.2f} GW", "right"),
        ((-112.0, 54.0), (-58, 63),  f"CAN {gw_by_c.get('Canada', 0):.2f} GW", "left"),
        ((-70.0, -23.0), (-102, -4), f"CHL {gw_by_c.get('Chile', 0):.2f} GW", "right"),
        ((26.5, -28.0),  (2, -45),   f"ZAF {gw_by_c.get('South Africa', 0):.2f} GW", "right"),
        ((146.0, -34.0), (112, -52), f"AUS {gw_by_c.get('Australia', 0):.2f} GW", "right"),
        ((114.0, 38.0),  (156, 48),  f"CHN {gw_by_c.get('China', 0):.2f} GW", "left"),
    ]
    for (lo0, la0), (lo1, la1), txt, ha in callouts_5a:
        x0, y0 = equal_earth_project(lo0, la0)
        x1, y1 = equal_earth_project(lo1, la1)
        ax_a.annotate(
            txt, xy=(float(x0), float(y0)), xytext=(float(x1), float(y1)),
            fontsize=5.6, fontweight="bold", color=PAL["INK"],
            arrowprops=dict(arrowstyle="-", color=PAL["SLATE"], lw=0.6),
            ha=ha, va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.80), zorder=7,
        )

    # 3x3 Bivariate Legend inset in South Pacific
    ax_biv = fig.add_axes([0.079, 0.785, 0.092, 0.077])
    for ri in range(3):
        for ci in range(3):
            ax_biv.add_patch(Rectangle((ci, ri), 1, 1, facecolor=biv_colors[ri][ci], edgecolor="white", lw=0.6))
    ax_biv.set_xlim(0, 3); ax_biv.set_ylim(0, 3)
    ax_biv.set_xticks([1, 2]); ax_biv.set_xticklabels(["250", "500"], fontsize=5.1)
    ax_biv.set_yticks([1, 2]); ax_biv.set_yticklabels(["0.02", "0.25"], fontsize=5.1)
    ax_biv.tick_params(length=1.8, pad=1.2)
    ax_biv.set_xlabel(r"Grid $\mathrm{CO_2}$ ($\mathrm{g\ kWh^{-1}}$)", fontsize=5.4, fontweight="bold", labelpad=1.8)
    ax_biv.set_ylabel("Isolated-mine capacity, GW", fontsize=5.4, fontweight="bold", labelpad=1.8)
    for sp in ("top", "right"):
        ax_biv.spines[sp].set_visible(False)

    # Bottom map legend
    gw_reg = float(cl_reg["kmax"].sum() / 1000.0)
    gw_cnc = float(cl_cnc["kmax"].sum() / 1000.0)
    gw_mix = float(mx_pos["kmax"].sum() / 1000.0)
    leg_5a = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["NAVY_DK"], mec="white", ms=4.5, label=f"Registered ({gw_reg:.2f} GW)"),
        Line2D([0], [0], marker="o", color="none", mfc="#FFF6D6", mec=PAL["NAVY_DK"], mew=0.8, ms=4.5, label=f"CN coal ({gw_cnc:.2f} GW)"),
        Line2D([0], [0], marker="o", color="none", mfc="none", mec="#F2B705", mew=1.0, ms=4.5, label=f"+Mixed ({gw_mix:.2f} GW)"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["MUTED"], ms=2.8, label="5 MW"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["MUTED"], ms=4.2, label="20 MW"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["MUTED"], ms=6.2, label="60 MW"),
    ]
    fig.legend(handles=leg_5a, loc="lower center", bbox_to_anchor=(0.55, 0.655),
               ncol=6, fontsize=5.4, handletextpad=0.3, columnspacing=1.05, labelspacing=0.22, frameon=False)

    # =========================================================================
    # PANEL b: Capacity Extensions & Funnel Bar Chart + IEA 2030 Top Axis
    # =========================================================================
    ax_b = fig.add_axes([0.199, 0.364, 0.179, 0.243])
    ax_bt = ax_b.twiny()
    style_ax(ax_b, grid="x")

    # Compute exact v2 annual facility/IT TWh and Green IT TWh for every funnel row!
    # Ratio of facility TWh / GW is ~5.744 TWh/GW (and IT TWh / GW is ~5.221 TWh/GW)
    # Use exact sums from site parquets wherever available!
    e_phys = w5e[(w5e["cohort"] == "clean") & (w5e["basis"] == "physical") & (w5e["scope"] == "all_positive")].iloc[0]
    e_econ = w5e[(w5e["cohort"] == "clean") & (w5e["basis"] == "economic") & (w5e["scope"] == "all_positive")].iloc[0]
    e_mixp = w5e[(w5e["cohort"] == "mixed") & (w5e["basis"] == "physical") & (w5e["scope"] == "all_positive")].iloc[0]

    # Exact helper for scenario subsets from parquets
    def sums_from_df(df, cap_col, fac_col, grn_col):
        gw = float(df[cap_col].sum() / 1000.0)
        fac = float(df[fac_col].sum() / 1e6)
        grn = float(df[grn_col].sum() / 1e6)
        return gw, fac, grn

    m_200 = ws[(ws["cohort"] == "clean") & (ws["scenario"] == "grid_cap") & (ws["variant"] == "200")]
    m_sub = c60[(c60["kind"] == "mine") & (c60["cohort"] == "clean") & (c60["corridor"] == "Sub+DC") &
                (c60["alpha"] == 0.7) & (c60["supply_c"] == 35) & (c60["slope_deg"] == 15) & (c60["eta"] == 0.65)]
    m_sl5 = m60[(m60["cohort"] == "clean") & (m60["alpha"] == 0.7) & (m60["supply_c"] == 35) & (m60["slope_deg"] == 5) & (m60["eta"] == 0.65)]
    m_g30 = m_cl[m_cl["kmax"] >= 30.0]

    def econ_sc(sc_name):
        sub = cs[(cs["cohort"] == "clean") & (cs["scenario"] == sc_name) & (cs["e_cost"] > 0)]
        gw = float(sub["e_cost"].sum() / 1000.0)
        fac = float(sub["economic_facility_mwh"].sum() / 1e6)
        grn = float(sub["economic_green_mwh"].sum() / 1e6)
        return gw, fac, grn

    iea_denom = 465.0  # IEA 2026 unified denominator (TWh yr-1)
    # Format: (label, gw, fac_twh, grn_twh, cat, bold)
    # Note: show Facility electricity (TWh yr-1) so top IEA share = fac_twh / 465 * 100 matches master_numbers.json 100%!
    funnel_rows = [
        ("With mixed complexes",    float(e_phys["it_gw"] + e_mixp["it_gw"]),
                              float(e_phys["facility_twh"] + e_mixp["facility_twh"]),
                              float(e_phys["it_green_twh"] + e_mixp["it_green_twh"]), "ext", True),
        ("Dedicated 200 MW substation",     *sums_from_df(m_200, "kmax", "physical_facility_mwh", "physical_green_mwh"), "ext2", False),
        ("Physical base",     float(e_phys["it_gw"]), float(e_phys["facility_twh"]), float(e_phys["it_green_twh"]), "phys", True),
        ("Sub+DC corridor",    *sums_from_df(m_sub, "kmax", "physical_facility_mwh", "physical_green_mwh"), "phys", False),
        ("Slope ≤5° strict",  *sums_from_df(m_sl5, "kmax", "physical_facility_mwh", "physical_green_mwh"), "phys", False),
        ("Clusters ≥30 MW",   *sums_from_df(m_g30, "kmax", "physical_facility_mwh", "physical_green_mwh"), "phys", False),
        ("Econ. 2× urban",    *econ_sc("urban2"), "econ", False),
        ("Econ. 1× base",     float(e_econ["it_gw"]), float(e_econ["facility_twh"]), float(e_econ["it_green_twh"]), "econ_b", True),
        ("Econ. + 2× fibre",  *econ_sc("dual_fibre"), "cons", False),
        ("Econ. 0.5× land",   *econ_sc("mid0.5"), "cons", False),
        (r"Rural US\$20,000 $\mathrm{ha^{-1}}$", *econ_sc("rural20000"), "cons", False),
    ]

    yb = np.arange(len(funnel_rows))[::-1]
    ax_b.axhline(8.5, color=PAL["SLATE"], lw=0.75, ls="--", zorder=2)
    ax_b.axhline(4.5, color=PAL["SLATE"], lw=0.65, ls="--", zorder=2)
    # Highlight Econ. 1x base & Physical base rows subtly
    ax_b.axhspan(7.55, 8.45, color=PAL["NAVY_BG"], alpha=0.55, zorder=0.5)
    ax_b.axhspan(2.55, 3.45, color=PAL["TEAL_BG"], alpha=0.65, zorder=0.5)

    for i, (lbl, gw, fac_twh, grn_twh, cat, is_b) in enumerate(funnel_rows):
        y = yb[i]
        if cat == "ext":
            fc_out, ec_out, fc_in = PAL["AMBER_LT"], PAL["AMBER_DK"], PAL["SLATE"]
        elif cat == "ext2":
            fc_out, ec_out, fc_in = PAL["NAVY_LT"], PAL["NAVY"], PAL["TEAL"]
        elif cat == "phys":
            fc_out, ec_out, fc_in = PAL["NAVY_BG"], PAL["NAVY_MD"], PAL["TEAL"]
        elif cat in ("econ", "econ_b"):
            fc_out, ec_out, fc_in = PAL["TEAL_LT"], PAL["TEAL_DK"], PAL["TEAL"]
        else:
            fc_out, ec_out, fc_in = PAL["RUST_LT"], PAL["RUST"], PAL["RUST"]

        ax_b.barh(y, fac_twh, height=0.62, color=fc_out, edgecolor=ec_out, lw=0.65, zorder=3)
        ax_b.barh(y, min(grn_twh, fac_twh), height=0.34, color=fc_in, edgecolor="none", zorder=4)

    # Left y-tick labels with GW & IEA % (exact 2-line style of Original Fig. 5b!)
    yt_lbls = []
    for lbl, gw, fac_twh, _, _, _ in funnel_rows:
        pct_iea = 100.0 * fac_twh / iea_denom
        pct_str = "<0.1%" if 0 < pct_iea < 0.05 else f"{pct_iea:.1f}%"
        yt_lbls.append(f"{lbl}\n{gw:.2f} GW ({pct_str})")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(yt_lbls, fontsize=4.9, linespacing=1.05)
    for t_lbl, row in zip(ax_b.get_yticklabels(), funnel_rows):
        if row[5]:
            t_lbl.set_fontweight("bold")
            t_lbl.set_color(PAL["TEAL_DK"] if row[4] == "econ_b" else PAL["NAVY_DK"])
        elif row[4] == "cons":
            t_lbl.set_color(PAL["RUST_DK"])

    xmax_b = 58.0
    ax_b.set_xlim(0, xmax_b)
    ax_b.set_ylim(-0.65, len(funnel_rows) - 0.35)
    ax_b.set_xticks([0, 20, 40])
    ax_b.set_xlabel(r"Annual facility electricity ($\mathrm{TWh\ yr^{-1}}$)", fontsize=5.9)

    ax_bt.set_xlim(0, xmax_b / iea_denom * 100.0)
    ax_bt.set_xticks([0, 4, 8, 12])
    ax_bt.set_xticklabels(["0%", "4%", "8%", "12%"], fontsize=5.5)
    ax_bt.spines["right"].set_visible(False)
    ax_bt.spines["bottom"].set_visible(False)
    ax_bt.spines["left"].set_visible(False)
    ax_bt.spines["top"].set_color(PAL["SLATE"])
    ax_bt.spines["top"].set_linewidth(0.6)
    ax_bt.set_xlabel(r"IEA growth share (465 $\mathrm{TWh\ yr^{-1}}$)", fontsize=5.8, labelpad=3.0)

    leg_b5 = [
        Patch(facecolor=PAL["NAVY_BG"], edgecolor=PAL["NAVY_MD"], lw=0.6, label="Facility TWh"),
        Patch(facecolor=PAL["TEAL"], edgecolor="none", label="On-site green"),
        Patch(facecolor=PAL["TEAL_LT"], edgecolor=PAL["TEAL_DK"], lw=0.6, label="Econ. (1–2×)"),
        Patch(facecolor=PAL["RUST_LT"], edgecolor=PAL["RUST"], lw=0.6, label="Constrained"),
    ]
    ax_b.legend(handles=leg_b5, loc="lower right", bbox_to_anchor=(1.02, 0.01),
                fontsize=4.7, handlelength=0.85, handletextpad=0.25, labelspacing=0.22, frameon=True,
                facecolor="white", edgecolor="none", framealpha=0.88)

    # =========================================================================
    # PANEL c: Closed 3-Column Annual Sankey Energy Flow Diagram (Gold v2)
    # =========================================================================
    ax_c = fig.add_axes([0.408, 0.364, 0.550, 0.244])
    ax_c.axis("off")

    # Exact closed 2-decimal flows from master_numbers.json (all_positive physical, 5.01 GW)
    pv_tot   = float(e_phys["pv_twh_display"])       # 28.38
    grd_tot  = float(e_phys["grid_twh_display"])     # 8.30
    curt     = float(e_phys["curtail_twh_display"])  # 6.35
    bess_l   = float(e_phys["bess_loss_twh_display"])# 1.57
    cool_aux = float(e_phys["cool_aux_twh_display"]) # 2.62
    it_grn   = float(e_phys["it_green_twh_display"]) # 18.57
    it_grd   = float(e_phys["it_grid_twh_display"])  # 7.57
    sup_tot  = pv_tot + grd_tot                      # 36.68
    pv_bus   = round(pv_tot - curt, 2)               # 22.03
    bus_tot  = round(pv_bus + grd_tot, 2)            # 30.33
    it_tot   = round(it_grn + it_grd, 2)             # 26.14
    fac_tot  = round(it_tot + cool_aux, 2)           # 28.76
    pue_eff  = fac_tot / it_tot                      # 1.100
    grn_pct  = 100.0 * it_grn / it_tot               # 71.0%

    # Split cooling & aux proportionally between PV bus and Grid bus so bus balance closes cleanly:
    # PV bus (22.03) = BESS loss (1.57) + PV cool_aux (1.89) + Green IT (18.57) -> 1.57 + 1.89 + 18.57 = 22.03!
    # Grid bus (8.30) = Grid cool_aux (0.73) + Grid IT (7.57) -> 0.73 + 7.57 = 8.30!
    cool_pv  = round(pv_bus - bess_l - it_grn, 2)    # 1.89
    cool_grd = round(grd_tot - it_grd, 2)            # 0.73

    xL, xM, xR = 0.06, 0.45, 0.80
    bw = 0.032
    gap_l = 1.6
    gap_r = 1.3

    # Left bars (Supply): bottom = Grid, top = On-site PV
    yL_g0, yL_g1 = 0.0, grd_tot
    yL_p0, yL_p1 = yL_g1 + gap_l, yL_g1 + gap_l + pv_tot

    # Middle bars (Site bus): bottom = Grid, top = PV to bus
    yM_g0, yM_g1 = 0.0, grd_tot
    yM_p0, yM_p1 = yM_g1 + gap_l, yM_g1 + gap_l + pv_bus

    # Right bars (End use): bottom-to-top: Grid IT, Green IT, Cooling & aux., BESS loss, Curtail.
    yR_gi0, yR_gi1 = 0.0, it_grd
    yR_gr0, yR_gr1 = yR_gi1 + 0.55, yR_gi1 + 0.55 + it_grn
    yR_co0, yR_co1 = yR_gr1 + gap_r, yR_gr1 + gap_r + cool_aux
    yR_be0, yR_be1 = yR_co1 + gap_r, yR_co1 + gap_r + bess_l
    yR_cu0, yR_cu1 = yR_be1 + gap_r, yR_be1 + gap_r + curt

    # Draw nodes
    nodes = [
        (xL, yL_g0, yL_g1, PAL["NAVY_DK"]),
        (xL, yL_p0, yL_p1, PAL["AMBER"]),
        (xM, yM_g0, yM_g1, PAL["NAVY_DK"]),
        (xM, yM_p0, yM_p1, PAL["TEAL"]),
        (xR, yR_gi0, yR_gi1, PAL["NAVY_DK"]),
        (xR, yR_gr0, yR_gr1, PAL["TEAL"]),
        (xR, yR_co0, yR_co1, PAL["PLUM"]),
        (xR, yR_be0, yR_be1, PAL["MUTED"]),
        (xR, yR_cu0, yR_cu1, "#A8A29E"),
    ]
    for xn, y0, y1, col in nodes:
        ax_c.add_patch(Rectangle((xn, y0), bw, y1 - y0, facecolor=col, edgecolor="white", lw=0.45, zorder=4))

    # Draw ribbons (Left -> Middle & Curtailment)
    # Grid -> Grid bus
    draw_sankey_ribbon(ax_c, xL + bw, yL_g0, yL_g1, xM, yM_g0, yM_g1, PAL["NAVY_MD"], alpha=0.58)
    # PV -> PV bus (lower part of PV bar)
    draw_sankey_ribbon(ax_c, xL + bw, yL_p0, yL_p0 + pv_bus, xM, yM_p0, yM_p1, "#B89A67", alpha=0.58)
    # PV -> Curtailment (top slice of PV bar straight across to right!)
    draw_sankey_ribbon(ax_c, xL + bw, yL_p0 + pv_bus, yL_p1, xR, yR_cu0, yR_cu1, "#C9B9A6", alpha=0.58)

    # Draw ribbons (Middle -> Right)
    # Grid bus -> Grid IT (lower) & Grid cooling (upper)
    draw_sankey_ribbon(ax_c, xM + bw, yM_g0, yM_g0 + it_grd, xR, yR_gi0, yR_gi1, PAL["NAVY_MD"], alpha=0.62)
    draw_sankey_ribbon(ax_c, xM + bw, yM_g0 + it_grd, yM_g1, xR, yR_co0, yR_co0 + cool_grd, PAL["PLUM_LT"], alpha=0.62)
    # PV bus -> Green IT (lower), PV cooling (mid), BESS loss (top)
    draw_sankey_ribbon(ax_c, xM + bw, yM_p0, yM_p0 + it_grn, xR, yR_gr0, yR_gr1, PAL["TEAL"], alpha=0.62)
    draw_sankey_ribbon(ax_c, xM + bw, yM_p0 + it_grn, yM_p0 + it_grn + cool_pv, xR, yR_co0 + cool_grd, yR_co1, PAL["PLUM_LT"], alpha=0.68)
    draw_sankey_ribbon(ax_c, xM + bw, yM_p1 - bess_l, yM_p1, xR, yR_be0, yR_be1, PAL["LIGHT"], alpha=0.72)

    # Column headers
    top_y = max(yL_p1, yR_cu1) + 2.2
    ax_c.text(xL + bw * 0.5, top_y, f"Supply\n({sup_tot:.2f})", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=PAL["INK"])
    ax_c.text(xM + bw * 0.5, top_y, f"Site bus\n({bus_tot:.2f})", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=PAL["INK"])
    ax_c.text(xR + bw * 0.5, top_y, f"End use\n({sup_tot:.2f})", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=PAL["INK"])

    # Node labels
    ax_c.text(xL + bw + 0.015, 0.5 * (yL_p0 + yL_p1) - 1.5, f"On-site PV\n{pv_tot:.2f}", ha="left", va="center",
              fontsize=5.5, fontweight="bold", color="#7C4A12", zorder=6)
    ax_c.text(xL + bw + 0.015, 0.5 * (yL_g0 + yL_g1), f"Grid\n{grd_tot:.2f}", ha="left", va="center",
              fontsize=5.4, fontweight="bold", color=PAL["NAVY_DK"], zorder=6)
    ax_c.text(xM + bw * 0.5, 0.5 * (yM_p0 + yM_p1), f"{pv_bus:.2f}", ha="center", va="center",
              fontsize=5.2, fontweight="bold", color="white", rotation=90, zorder=6)
    ax_c.text(xM + bw * 0.5, 0.5 * (yM_g0 + yM_g1), f"{grd_tot:.2f}", ha="center", va="center",
              fontsize=5.0, fontweight="bold", color="white", rotation=90, zorder=6)

    # Right end-use labels
    ax_c.text(xR + bw + 0.014, 0.5 * (yR_cu0 + yR_cu1), f"Curtail. {curt:.2f}", ha="left", va="center", fontsize=5.4, fontweight="bold", color="#6B6560")
    ax_c.text(xR + bw + 0.014, 0.5 * (yR_be0 + yR_be1), f"BESS loss {bess_l:.2f}", ha="left", va="center", fontsize=5.3, fontweight="bold", color=PAL["SLATE"])
    ax_c.text(xR + bw + 0.014, 0.5 * (yR_co0 + yR_co1), f"Cooling & aux.\n{cool_aux:.2f} (PUE {pue_eff:.3f})", ha="left", va="center", fontsize=5.2, fontweight="bold", color=PAL["PLUM"])
    ax_c.text(xR + bw + 0.014, 0.5 * (yR_gr0 + yR_gr1), f"Green IT\n{it_grn:.2f} ({grn_pct:.1f}%)", ha="left", va="center", fontsize=5.5, fontweight="bold", color=PAL["TEAL_DK"])
    ax_c.text(xR + bw + 0.014, 0.5 * (yR_gi0 + yR_gi1), f"Grid IT\n{it_grd:.2f}", ha="left", va="center", fontsize=5.4, fontweight="bold", color=PAL["NAVY_DK"])

    ax_c.text(0.49, -4.6,
              f"Net IT {it_tot:.2f} TWh/yr ({it_grn:.2f} + {it_grd:.2f})   ·   Facility {fac_tot:.2f} TWh/yr",
              ha="center", va="top", fontsize=5.8, fontweight="bold", color=PAL["INK"])

    ax_c.set_xlim(0.02, 1.08)
    ax_c.set_ylim(-6.2, top_y + 5.8)

    # =========================================================================
    # PANEL d: 25-yr Displaced CO2e Annual Trajectories (<=60 MW, n = 930)
    # =========================================================================
    ax_d = fig.add_axes([0.086, 0.070, 0.224, 0.203])
    style_ax(ax_d, grid="y")

    p_deg = w5d[(w5d["cohort"] == "clean") & (w5d["basis"] == "physical") & (w5d["scope"] == "it_le60") &
                (w5d["pv_degradation"] == 0.005)].sort_values("year")
    yrs = p_deg["year"].values.astype(float)
    base_gross = p_deg["firstyear_factor_gross_mt"].values  # exact year-by-year with 0.5% PV deg & 0% grid decarb!

    sc_phys = w5s[(w5s["cohort"] == "clean") & (w5s["basis"] == "physical") & (w5s["scope"] == "it_le60") &
                  (w5s["horizon"] == 25) & (w5s["pv_degradation"] == 0.005)].set_index("grid_decarb")

    emb_yr = float(sc_phys.loc[0.03, "embodied_mt"]) / 25.0  # 0.69 Mt yr-1

    curve_specs = [
        (0.00, PAL["NAVY_DK"], "--", 1.25, r"0% $\mathrm{yr^{-1}}$"),
        (0.03, PAL["TEAL"],    "-",  1.65, r"3% $\mathrm{yr^{-1}}$"),
        (0.07, PAL["AMBER"],   "-",  1.25, r"7% $\mathrm{yr^{-1}}$"),
        (0.12, PAL["RUST"],    "-",  1.25, r"12% $\mathrm{yr^{-1}}$"),
    ]
    for r, col, ls, lw, lbl in curve_specs:
        y_tr = base_gross * ((1.0 - r) ** (yrs - 1.0))
        ax_d.plot(yrs, y_tr, color=col, ls=ls, lw=lw, zorder=3.5 if r == 0.03 else 3, label=lbl)

    # Moderate diurnal-weighted 3% trajectory scaled by exact ratio of moderate/national cumulative gross
    avg_net3 = float(sc_phys.loc[0.03, "net_annual_mt"])
    sub_net3 = float(sc_phys.loc[0.03, "subnational_net_cum_mt"]) / 25.0
    diu_net3 = float(sc_phys.loc[0.03, "moderate_net_cum_mt"]) / 25.0
    # Compute exact Yr-1 subnational gross from wp5_site_years
    y1_p = w5y[(w5y["cohort"] == "clean") & (w5y["basis"] == "physical") & (w5y["year"] == 1) & (w5y["candidate_it60"] == True)]
    y1_sub_gross = float((y1_p["green_mwh"] * y1_p["subnational_ef"]).sum() / 1e9)
    sub_pct = 100.0 * (y1_sub_gross / base_gross[0] - 1.0)

    diu_ratio = (float(sc_phys.loc[0.03, "moderate_net_cum_mt"]) + float(sc_phys.loc[0.03, "embodied_mt"])) / float(sc_phys.loc[0.03, "gross_cum_mt"])
    y_diu = base_gross * ((1.0 - 0.03) ** (yrs - 1.0)) * diu_ratio
    ax_d.plot(yrs, y_diu, color=PAL["PLUM"], ls=":", lw=1.2, zorder=3.2)
    ax_d.scatter([1.0], [y1_sub_gross], s=22, marker="D", facecolor=PAL["RUST"], edgecolor="white", lw=0.45, zorder=5)

    # Embodied carbon horizontal shaded band
    ax_d.axhspan(0, emb_yr, color=PAL["RUST_BG"], alpha=0.65, zorder=1)
    ax_d.axhline(emb_yr, color=PAL["RUST"], lw=0.85, ls="--", zorder=2.5)
    ax_d.text(2.0, emb_yr + 0.14, f"Embodied ({emb_yr:.2f})", fontsize=5.1, fontweight="bold", color=PAL["RUST_DK"], ha="left", va="bottom")

    ax_d.text(3.2, y1_sub_gross + 0.35, f"Subnat. {y1_sub_gross:.2f} ({sub_pct:+.1f}%)",
              fontsize=5.0, fontweight="bold", color=PAL["RUST"], ha="left", va="bottom")
    ax_d.text(14.5, 4.95, f"Avg +{avg_net3:.2f}\nDiurnal-wt. +{diu_net3:.2f}",
              fontsize=5.0, fontweight="bold", color=PAL["TEAL_DK"], ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.80))

    ax_d.set_xlim(0.5, 25.5)
    ax_d.set_ylim(0, 7.6)
    ax_d.set_xticks([1, 5, 10, 15, 20, 25])
    ax_d.set_yticks([0, 2, 4, 6])
    ax_d.set_xlabel("Operating year (25-yr)", fontsize=6.2)
    ax_d.set_ylabel(r"Displaced $\mathrm{CO_2e}$ ($\mathrm{Mt\ yr^{-1}}$)", fontsize=6.2)
    ax_d.legend(loc="upper left", bbox_to_anchor=(-0.06, 1.24), ncol=2, fontsize=5.0,
                handlelength=1.2, handletextpad=0.3, columnspacing=0.65, labelspacing=0.2)

    # =========================================================================
    # PANEL e: Top-8 Countries Yr-1 Gross CO2e Stacked Bars + Grid EF Labels
    # =========================================================================
    ax_e = fig.add_axes([0.374, 0.070, 0.207, 0.211])
    style_ax(ax_e, grid="x")

    y1_e = w5y[(w5y["cohort"] == "clean") & (w5y["basis"] == "economic") & (w5y["year"] == 1) & (w5y["candidate_it60"] == True)].copy()
    y1_p2 = y1_p.copy()
    y1_p2["gross_mt"] = y1_p2["green_mwh"] * y1_p2["ef"] / 1e9
    y1_e["gross_mt"] = y1_e["green_mwh"] * y1_e["ef"] / 1e9

    c_p = y1_p2.groupby("country").agg(phys=("gross_mt", "sum"), ef=("ef", "first"))
    c_e = y1_e.groupby("country")["gross_mt"].sum().rename("econ")
    top8 = c_p.join(c_e, how="left").fillna(0.0).sort_values("phys", ascending=False).head(8)

    iso_map = {
        "United States": "USA", "China": "CHN", "South Africa": "ZAF", "Indonesia": "IDN",
        "Australia": "AUS", "India": "IND", "Mexico": "MEX", "Chile": "CHL", "Canada": "CAN", "Bolivia": "BOL",
    }
    ye = np.arange(len(top8))[::-1]
    for i, (c, row) in enumerate(top8.iterrows()):
        y = ye[i]
        v_ec = float(row["econ"])
        v_ph = float(row["phys"])
        ef_v = float(row["ef"])
        ax_e.barh(y, v_ec, height=0.56, color=PAL["TEAL"], edgecolor="none", zorder=3)
        ax_e.barh(y, max(0.0, v_ph - v_ec), left=v_ec, height=0.56, color=PAL["NAVY_LT"], edgecolor=PAL["NAVY_MD"], lw=0.45, zorder=3)
        ax_e.text(v_ph + 0.06, y, f"{ef_v:.1f}", ha="left", va="center", fontsize=5.1, fontweight="bold", color=PAL["SUBINK"])

    ax_e.text(0.98, 0.14, "Labels: grid EF\n" + r"($\mathrm{gCO_2e\ kWh^{-1}}$)",
              transform=ax_e.transAxes, ha="right", va="bottom", fontsize=5.0, color=PAL["SUBINK"])
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([iso_map.get(c, c[:3].upper()) for c in top8.index], fontsize=5.6)
    ax_e.set_xlim(0, 3.05)
    ax_e.set_xticks([0, 1, 2, 3])
    ax_e.set_ylim(-0.65, 7.65)
    ax_e.set_xlabel(r"Yr-1 gross $\mathrm{CO_2e}$ ($\mathrm{Mt\ yr^{-1}}$)", fontsize=6.1)

    leg_e5 = [
        Patch(facecolor=PAL["TEAL"], edgecolor="none", label=r"1× econ. ($<\,\mathrm{B_0}$)"),
        Patch(facecolor=PAL["NAVY_LT"], edgecolor=PAL["NAVY_MD"], lw=0.45, label="Add. physical"),
    ]
    ax_e.legend(handles=leg_e5, loc="upper left", bbox_to_anchor=(-0.05, 1.18),
                ncol=2, fontsize=4.9, handlelength=0.85, handletextpad=0.25, columnspacing=0.6)

    # =========================================================================
    # f: full portfolio land areas and land-use carbon in the comparable subsets.
    ax_land = fig.add_axes([0.740, 0.250, 0.210, 0.043])
    land_values = [e_econ["land_km2"], e_phys["land_km2"], e_mixp["land_km2"]]
    colors = [PAL["TEAL"], PAL["NAVY_MD"], PAL["AMBER_LT"]]
    ax_land.barh([2,1,0], land_values, height=.64, color=colors)
    for y,value in zip([2,1,0],land_values):
        ax_land.text(value+8,y,f"{value:.1f}",va="center",fontsize=5.1, fontweight="bold")
    ax_land.set(xlim=(0,500),xticks=[],yticks=[2,1,0],yticklabels=["Competitive","Physical","Mixed addition"])
    ax_land.xaxis.set_label_position("top")
    ax_land.set_xlabel("Land spared (km²)",fontsize=5.7,fontweight="bold")
    ax_luc = fig.add_axes([0.740, 0.186, 0.210, 0.032])
    for y,basis in enumerate(["physical","economic"]):
        row=next(r for r in mn["luc_global"] if r["basis"]==basis and r["scope"]=="it_le60")
        lo,avg,hi=[row["avoided_"+q+"_mt"] for q in ["p10","mean","p90"]]
        col=colors[1-y]
        ax_luc.plot([lo,hi],[y,y],lw=1.1,color=col)
        ax_luc.scatter(avg,y,s=15,edgecolor="white",color=col,zorder=3)
        ax_luc.text(7.0,y,f"{avg:.2f} ({lo:.2f}–{hi:.2f})",va="center",fontsize=5.0,color=col,fontweight="bold")
    ax_luc.set(xlim=(0,16),ylim=(-.5,1.5),xticks=[],yticks=[1,0],yticklabels=["Competitive","Physical"])
    ax_luc.xaxis.set_label_position("top")
    ax_luc.set_xlabel("Avoided LUC (MtCO₂e, ≤60 MW)",fontsize=5.4,fontweight="bold",labelpad=1.1)
    ax_luc.text(.5,-.15,"Mean (10th–90th percentile)",ha="center",va="top",fontsize=4.9,transform=ax_luc.transAxes)
    for axis in [ax_luc,ax_land]:
        axis.tick_params(axis="y",labelsize=5.1,length=0)
        for spine in axis.spines.values(): spine.set_visible(False)
    ax_f2 = fig.add_axes([0.740, 0.070, 0.210, 0.076])

    # Bottom dot plot: 25-yr net CO2e (Mt yr-1) across 0, 3, 7, 12% decarb
    style_ax(ax_f2, grid="x")
    sc_full = w5s[(w5s["cohort"] == "clean") & (w5s["basis"] == "physical") & (w5s["scope"] == "all_positive") &
                  (w5s["horizon"] == 25) & (w5s["pv_degradation"] == 0.005)].set_index("grid_decarb")
    sc_ec60 = w5s[(w5s["cohort"] == "clean") & (w5s["basis"] == "economic") & (w5s["scope"] == "it_le60") &
                  (w5s["horizon"] == 25) & (w5s["pv_degradation"] == 0.005)].set_index("grid_decarb")

    rates = [0.00, 0.03, 0.07, 0.12]
    yf2 = np.array([3, 2, 1, 0])
    for i, r in enumerate(rates):
        y = yf2[i]
        v_c = float(sc_phys.loc[r, "net_annual_mt"])
        v_f = float(sc_full.loc[r, "net_annual_mt"])
        ax_f2.plot([v_c, v_f], [y, y], color=PAL["TEAL_MD"], lw=1.6, zorder=2.5)
        ax_f2.scatter([v_c], [y], s=22, facecolor="white", edgecolor=PAL["NAVY_DK"], lw=1.0, zorder=4)
        ax_f2.scatter([v_f], [y], s=22, marker="D", facecolor=PAL["TEAL"], edgecolor="white", lw=0.4, zorder=4)
        ax_f2.text(v_f + 0.25, y, f"{v_c:.2f}/{v_f:.2f}", ha="left", va="center", fontsize=5.0, fontweight="bold", color=PAL["NAVY_DK"])

    # Special 3% yr-1 markers (y = 2): 1x econ (1.31), Diurnal-wt (2.77), +Exp (4.19)
    v_ec3 = float(sc_ec60.loc[0.03, "net_annual_mt"])
    v_di3 = float(sc_phys.loc[0.03, "moderate_net_cum_mt"]) / 25.0
    v_ex3 = float(sc_phys.loc[0.03, "net_annual_mt"]) + float(sc_phys.loc[0.03, "export60_extra_mt"]) / 25.0
    ax_f2.scatter([v_ec3], [2], s=26, marker="^", facecolor=PAL["AMBER"], edgecolor="white", lw=0.35, zorder=5)
    ax_f2.scatter([v_di3], [2], s=22, marker="s", facecolor=PAL["PLUM"], edgecolor="white", lw=0.35, zorder=5)
    ax_f2.scatter([v_ex3], [2], s=32, marker="*", facecolor=PAL["RUST"], edgecolor="none", zorder=5.2)
    ax_f2.text(v_ec3, 2.38, f"{v_ec3:.2f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["AMBER_DK"])

    ax_f2.set_yticks(yf2)
    ax_f2.set_yticklabels(["0%", "3%", "7%", "12%"], fontsize=5.5)
    ax_f2.set_xlim(0, 10.9)
    ax_f2.set_ylim(-0.6, 3.6)
    ax_f2.set_xticks([0, 3, 6, 9])
    ax_f2.set_xlabel(r"25-yr net $\mathrm{CO_2e}$ ($\mathrm{Mt\ yr^{-1}}$)", fontsize=6.0)
    ax_f2.xaxis.set_label_position("bottom")
    ax_f2.text(.5,1.04,"Grid decarbonisation rate (%/yr)",transform=ax_f2.transAxes,ha="center",va="bottom",fontsize=5.1)

    leg_f2 = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=PAL["NAVY_DK"], mew=0.9, ms=3.5, label="≤60 MW"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["TEAL"], ms=3.5, label="Full"),
        Line2D([0], [0], marker="^", color="none", mfc=PAL["AMBER"], ms=3.8, label="1× econ"),
        Line2D([0], [0], marker="s", color="none", mfc=PAL["PLUM"], ms=3.5, label="Diurnal-wt."),
        Line2D([0], [0], marker="*", color="none", mfc=PAL["RUST"], ms=5.0, label="+Exp"),
    ]
    ax_f2.legend(handles=leg_f2, loc="upper center", bbox_to_anchor=(.50, -.46),
                 ncol=3, fontsize=4.7, handletextpad=.18, columnspacing=.4, borderaxespad=0)
    add_panel_label(fig, .662, .159, "g")

    # Panel letters a–f (matching exact original Fig. 5 placement)
    add_panel_label(fig, 0.032, 0.962, "a")
    add_panel_label(fig, 0.032, 0.652, "b")
    add_panel_label(fig, 0.382, 0.652, "c")
    add_panel_label(fig, 0.032, 0.324, "d")
    add_panel_label(fig, 0.326, 0.324, "e")
    add_panel_label(fig, 0.662, 0.324, "f")

    save_dual(fig, "Fig5_v2_orig_style")


if __name__ == "__main__":
    main()
