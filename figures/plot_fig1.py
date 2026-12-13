#!/usr/bin/env python3
"""Fig1 plotting routines for the Gold v2 baseline."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import gaussian_kde
from PIL import Image

from style import (
    V2_ROOT, ASSETS_ROOT, PAL, init_style, style_ax, add_panel_label,
    equal_earth_project, draw_equal_earth_globe, load_cn_coal_ids,
    load_master_numbers, save_dual,
)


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
    wdpa_s = pd.read_parquet(V2_ROOT / "wp1_wdpa_audit_sites.parquet")
    wdpa_s["site_id"] = wdpa_s["site_id"].astype(str)
    w4s = pd.read_csv(V2_ROOT / "wp4_coal_60grid_summary.csv")
    cb = pd.read_csv(V2_ROOT / "wp3_country_baseline.csv")
    coal703 = pd.read_csv(V2_ROOT / "wp4_screen_703.csv")

    # Baseline clean & mixed site tables (alpha=0.7, 35C, 15deg, eta=0.65)
    m_cl = m60[(m60["cohort"] == "clean") & (m60["alpha"] == 0.7) & (m60["supply_c"] == 35) &
               (m60["slope_deg"] == 15) & (m60["eta"] == 0.65)].merge(
        sc[sc["cohort"] == "clean"][["site_id", "lon", "lat", "Sub+DC"]], on="site_id", how="left"
    )
    m_mx = m60[(m60["cohort"] == "mixed") & (m60["alpha"] == 0.7) & (m60["supply_c"] == 35) &
               (m60["slope_deg"] == 15) & (m60["eta"] == 0.65)].merge(
        sc[sc["cohort"] == "mixed"][["site_id", "lon", "lat", "Sub+DC"]], on="site_id", how="left"
    )
    coal_pts = sc[(sc["kind"] == "coal") & (sc["Exp+DC"] == True)].copy()

    # Sub+DC per country
    m_sub = c60[(c60["kind"] == "mine") & (c60["cohort"] == "clean") & (c60["corridor"] == "Sub+DC") &
                (c60["alpha"] == 0.7) & (c60["supply_c"] == 35) & (c60["slope_deg"] == 15) & (c60["eta"] == 0.65)]
    sub_by_c = (m_sub.groupby("country")["kmax"].sum() / 1000.0).to_dict()

    # Figure canvas (Nature full page 7.20 x 8.70 in)
    fig = plt.figure(figsize=(7.20, 8.95), dpi=300)

    # =========================================================================
    # PANEL a: Equal-Earth World Map + Top/Right Density Margins + 5 Region Bars
    # =========================================================================
    ax_map = fig.add_axes([0.065, 0.705, 0.685, 0.220])
    ax_top = fig.add_axes([0.079, 0.946, 0.660, 0.039])
    ax_rgt = fig.add_axes([0.782, 0.704, 0.170, 0.222])

    ocean_poly = draw_equal_earth_globe(
        ax_map, lat_min=-56.0, lat_max=74.0,
        show_graticule=True, show_lat_labels=True, show_lon_labels=True
    )

    # Plot coal plants (671 in-corridor retired coal)
    cx, cy = equal_earth_project(coal_pts["lon"].values, coal_pts["lat"].values)
    ax_map.scatter(cx, cy, s=5.0, marker="^", facecolor=PAL["RUST"], edgecolor="none", alpha=0.52, zorder=3)

    # Plot mixed complexes (419, amber hollow circles)
    mx_pos = m_mx[m_mx["kmax"] > 0]
    mxx, mxy = equal_earth_project(mx_pos["lon"].values, mx_pos["lat"].values)
    s_mx = np.clip(5.0 + 0.78 * mx_pos["kmax"].values, 5.0, 52.0)
    ax_map.scatter(mxx, mxy, s=s_mx, marker="o", facecolor="none", edgecolor=PAL["AMBER"], lw=0.72, alpha=0.88, zorder=4)

    # Plot isolated multinational (872) vs Closed CN coal (232)
    is_cn = m_cl["site_id"].isin(cn_coal_ids)
    cl_multi = m_cl[~is_cn]
    cl_cncoal = m_cl[is_cn]

    x_mu, y_mu = equal_earth_project(cl_multi["lon"].values, cl_multi["lat"].values)
    s_mu = np.clip(4.5 + 0.78 * cl_multi["kmax"].values, 4.5, 52.0)
    ax_map.scatter(x_mu, y_mu, s=s_mu, marker="o", facecolor=PAL["NAVY"], edgecolor="white", lw=0.25, alpha=0.88, zorder=5)

    x_cn, y_cn = equal_earth_project(cl_cncoal["lon"].values, cl_cncoal["lat"].values)
    s_cn = np.clip(4.5 + 0.78 * cl_cncoal["kmax"].values, 4.5, 42.0)
    ax_map.scatter(x_cn, y_cn, s=s_cn, marker="D", facecolor=PAL["PLUM"], edgecolor="white", lw=0.22, alpha=0.88, zorder=5.2)

    # Callout: East US coal
    ex_us, ey_us = equal_earth_project(-74.0, 36.0)
    ax_map.text(float(ex_us) + 0.14, float(ey_us) - 0.04, "East US coal\n(compact sites)",
                fontsize=5.5, color=PAL["RUST"], fontweight="bold", ha="left", va="center", zorder=8)

    # Regional macro-group totals (Isolated vs +Mix GW)
    def macro_region(er: str) -> str:
        if er in ("United_States", "Canada"):
            return "N. America"
        if er == "Latin_America":
            return "Lat. America"
        if er in ("Europe_West_North", "Europe_East_Eurasia", "Africa", "Middle_East"):
            return "EUR & Africa"
        if er == "China":
            return "China"
        return "Indo-Pacific (excl. CN)"

    cl_reg = m_cl.groupby(m_cl["econ_region"].map(macro_region))["kmax"].sum() / 1000.0
    mx_reg = m_mx.groupby(m_mx["econ_region"].map(macro_region))["kmax"].sum() / 1000.0
    max_reg = max(cl_reg.max(), mx_reg.max(), 2.5)

    # Compare all five regions on one vertical scale below the map.
    regions = ["N. America", "Lat. America", "EUR & Africa", "Indo-Pacific (excl. CN)", "China"]
    for ix, name in enumerate(regions):
        ax = fig.add_axes([0.058 + ix * 0.187, 0.607, 0.142, 0.040])
        col = PAL["TEAL"] if ix == 2 else PAL["PLUM"] if ix == 4 else PAL["NAVY"]
        vals = [cl_reg[name], mx_reg[name]]
        ax.bar([0,1], vals, width=.54, color=[col,PAL["AMBER"]])
        ax.set(xlim=(-.7,1.7), ylim=(0,3.2), xticks=[], yticks=[])
        for sp in ["left","right","top"]: ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_linewidth(.35)
        for j,value in enumerate(vals):
            ax.text(j,value+.08,("+" if j else "")+f"{value:.2f}",ha="center",va="bottom",fontsize=5.2,color=[col,PAL["AMBER_DK"]][j],fontweight="bold")
        ax.text(.5,-.08,name,transform=ax.transAxes,ha="center",va="top",fontsize=5.4,fontweight="bold")
    fig.text(.50,.665,"Regional IT capacity (GW) · isolated mines and additional capacity from mixed complexes",ha="center",fontsize=5.7)

    # Top longitudinal density margin
    lon_grid = np.linspace(-180, 180, 300)
    m_all = pd.concat([m_cl[["lon", "lat", "kmax"]], m_mx[["lon", "lat", "kmax"]]], ignore_index=True)
    m_pos = m_all[m_all["kmax"] > 0]
    kde_m = gaussian_kde(m_pos["lon"].values, weights=m_pos["kmax"].values, bw_method=0.12)(lon_grid)
    kde_c = gaussian_kde(coal_pts["lon"].values, bw_method=0.12)(lon_grid)
    kde_m = kde_m / kde_m.max()
    kde_c = kde_c / kde_c.max()
    ax_top.fill_between(lon_grid, 0, kde_m, color=PAL["NAVY_LT"], alpha=0.62, zorder=2)
    ax_top.plot(lon_grid, kde_m, color=PAL["NAVY"], lw=0.75, zorder=3)
    ax_top.fill_between(lon_grid, 0, kde_c, color=PAL["RUST_LT"], alpha=0.45, zorder=1)
    ax_top.plot(lon_grid, kde_c, color=PAL["RUST"], lw=0.65, ls="--", zorder=2.5)
    ax_top.set_xlim(-180, 180)
    ax_top.set_ylim(0, 1.18)
    ax_top.axis("off")
    # Mini legend at top left
    leg_top = [
        Patch(facecolor=PAL["NAVY_LT"], edgecolor=PAL["NAVY"], lw=0.6, label="Mine GW density"),
        Patch(facecolor=PAL["RUST_LT"], edgecolor=PAL["RUST"], lw=0.6, label="Coal plant density"),
    ]
    ax_top.legend(handles=leg_top, loc="upper left", bbox_to_anchor=(-0.03, 1.38),
                  ncol=2, fontsize=5.6, handlelength=1.1, handletextpad=0.4, columnspacing=1.0)

    # Right latitudinal density margin (Band GW per 5° latitude)
    lat_bins = np.arange(-55, 75, 5)
    lat_mid = lat_bins[:-1] + 2.5
    gw_non, _ = np.histogram(m_cl["lat"].values, bins=lat_bins, weights=m_cl["kmax"].values / 1000.0)
    gw_inc, _ = np.histogram(m_all["lat"].values, bins=lat_bins, weights=m_all["kmax"].values / 1000.0)
    # Smooth slightly visually via polyline on 5-deg centers
    ax_rgt.fill_betweenx(lat_mid, 0, gw_inc, color=PAL["AMBER_LT"], alpha=0.58, zorder=1)
    ax_rgt.plot(gw_inc, lat_mid, color=PAL["AMBER"], lw=0.75, zorder=2)
    ax_rgt.fill_betweenx(lat_mid, 0, gw_non, color=PAL["NAVY_LT"], alpha=0.78, zorder=3)
    ax_rgt.plot(gw_non, lat_mid, color=PAL["NAVY"], lw=0.80, zorder=4)
    ax_rgt.set_ylim(-56, 74)
    xmax_r = max(2.2, float(np.ceil(gw_inc.max() * 1.18 * 2) / 2))
    ax_rgt.set_xlim(0, xmax_r)
    ax_rgt.set_xticks([0, 1, 2])
    ax_rgt.set_yticks([])
    ax_rgt.set_xlabel("Band GW (per 5°)", fontsize=5.8, labelpad=2.0)
    ax_rgt.spines["top"].set_visible(False)
    ax_rgt.spines["right"].set_visible(False)
    ax_rgt.spines["left"].set_color(PAL["SLATE"])
    leg_r = [
        Patch(facecolor=PAL["AMBER_LT"], edgecolor=PAL["AMBER"], lw=0.55, label="Incl. GW"),
        Patch(facecolor=PAL["NAVY_LT"], edgecolor=PAL["NAVY"], lw=0.55, label="Isolated"),
    ]
    ax_rgt.legend(handles=leg_r, loc="lower right", bbox_to_anchor=(1.02, 0.02),
                  fontsize=5.3, handlelength=0.9, handletextpad=0.35, labelspacing=0.25)

    # Bottom map legend (2 rows, centered below globe)
    leg_map = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["NAVY"], mec="white", ms=4.5, label="Isolated mines (872)"),
        Line2D([0], [0], marker="o", color="none", mfc="none", mec=PAL["AMBER"], mew=0.9, ms=4.5, label="Mixed complexes (419)"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["MUTED"], mec="none", ms=3.2, label="10 MW"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["PLUM"], mec="white", ms=4.3, label="Closed CN coal (232)"),
        Line2D([0], [0], marker="^", color="none", mfc=PAL["RUST"], mec="none", ms=4.3, label="Retired coal plants (671)"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["MUTED"], mec="none", ms=6.2, label="60 MW"),
    ]
    fig.legend(handles=[leg_map[i] for i in [0,3,1,4,2,5]], loc="lower center", bbox_to_anchor=(0.407, 0.677),
               ncol=6, fontsize=5.4, handletextpad=0.35, columnspacing=1.0, labelspacing=0.30, frameon=False)

    # =========================================================================
    # PANEL b: 50 MW Feasibility % vs On-site Solar Target alpha (n = 1,104)
    # =========================================================================
    ax_b = fig.add_axes([0.105, 0.386, 0.345, 0.151])
    style_ax(ax_b, grid="y")

    alphas = [0.5, 0.6, 0.7, 0.8, 0.9]
    x_pos = np.arange(len(alphas))
    m_b = w4s[(w4s["corridor"] == "Exp+DC") & (w4s["supply_c"] == 35) & (w4s["eta"] == 0.65) & (w4s["cohort"] == "clean")]
    c_ash = w4s[(w4s["corridor"] == "Exp+DC") & (w4s["supply_c"] == 35) & (w4s["eta"] == 0.65) & (w4s["land_case"] == "yard_ash_new")]
    c_yd = w4s[(w4s["corridor"] == "Exp+DC") & (w4s["supply_c"] == 35) & (w4s["eta"] == 0.65) & (w4s["land_case"] == "yard_new")]

    p5 = [float(m_b[(m_b["alpha"] == a) & (m_b["slope_deg"] == 5)]["feasible50_pct"].iloc[0]) for a in alphas]
    p10 = [float(m_b[(m_b["alpha"] == a) & (m_b["slope_deg"] == 10)]["feasible50_pct"].iloc[0]) for a in alphas]
    p15 = [float(m_b[(m_b["alpha"] == a) & (m_b["slope_deg"] == 15)]["feasible50_pct"].iloc[0]) for a in alphas]
    n15 = [int(m_b[(m_b["alpha"] == a) & (m_b["slope_deg"] == 15)]["n50"].iloc[0]) for a in alphas]

    ca15 = [float(c_ash[(c_ash["alpha"] == a) & (c_ash["slope_deg"] == 15)]["feasible50_pct"].iloc[0]) for a in alphas]
    ca_n = [int(c_ash[(c_ash["alpha"] == a) & (c_ash["slope_deg"] == 15)]["n50"].iloc[0]) for a in alphas]
    cy_max = int(c_yd["n50"].max())

    # Shaded mine 5-15 deg envelope + range bars
    ax_b.fill_between(x_pos, p5, p15, color=PAL["NAVY_BG"], alpha=0.72, zorder=1)
    for i in range(len(alphas)):
        col_bar = PAL["TEAL"] if i == 2 else PAL["NAVY_MD"]
        col_fill = PAL["TEAL_LT"] if i == 2 else PAL["NAVY_LT"]
        ax_b.bar(x_pos[i] - 0.10, p15[i] - p5[i], bottom=p5[i], width=0.19,
                 color=col_fill, edgecolor=col_bar, lw=0.75, zorder=2.5)
        ax_b.plot([x_pos[i] - 0.195, x_pos[i] - 0.005], [p10[i], p10[i]], color=PAL["NAVY_DK"], lw=1.15, zorder=3.5)
        ax_b.scatter([x_pos[i] - 0.10], [p15[i]], s=24, facecolor=PAL["TEAL"] if i == 2 else PAL["NAVY"],
                     edgecolor="white", lw=0.4, zorder=4)
        ax_b.scatter([x_pos[i] - 0.10], [p5[i]], s=20, facecolor="white",
                     edgecolor=PAL["TEAL"] if i == 2 else PAL["NAVY"], lw=0.8, zorder=4)
        ax_b.text(x_pos[i] - 0.10, p15[i] + 0.16, f"{n15[i]}", ha="center", va="bottom",
                  fontsize=5.8, fontweight="bold", color=PAL["TEAL_DK"] if i == 2 else PAL["NAVY"])

    # Coal + ash bars + ribbon
    ax_b.fill_between(x_pos + 0.13, 0, ca15, color=PAL["RUST_BG"], alpha=0.75, zorder=1.2)
    for i in range(len(alphas)):
        if ca15[i] > 0:
            ax_b.bar(x_pos[i] + 0.13, ca15[i], width=0.16, color=PAL["RUST_LT"], edgecolor=PAL["RUST"], lw=0.75, zorder=2.5)
        else:
            ax_b.scatter([x_pos[i] + 0.13], [0.04], s=14, marker="s", facecolor="white", edgecolor=PAL["RUST"], lw=0.75, zorder=3)
        ax_b.text(x_pos[i] + 0.13, ca15[i] + 0.14, f"{ca_n[i]}", ha="center", va="bottom",
                  fontsize=5.5, color=PAL["RUST"])

    # Callout arrow to 70% base
    ax_b.annotate(
        f"70% base (15°):\n{n15[2]} mines ({p15[2]:.1f}%)\nvs {ca_n[2]} coal+ash",
        xy=(2 - 0.02, p15[2] + 0.05), xytext=(2.82, 3.05),
        fontsize=5.6, fontweight="bold", color=PAL["NAVY_DK"],
        arrowprops=dict(arrowstyle="->", color=PAL["TEAL"], lw=0.9, connectionstyle="arc3,rad=0.15"),
        ha="left", va="center", zorder=6,
    )

    # Bottom banner for coal main yard cleanly below y = 0 baseline
    ax_b.text(0.50, 0.032, f"Coal main yard (n = 671): 0–{cy_max} site ≥50 MW across all α & slopes",
              transform=ax_b.transAxes, ha="center", va="bottom", fontsize=5.2, fontweight="bold",
              color=PAL["TEAL_DK"], bbox=dict(boxstyle="round,pad=0.20", fc=PAL["TEAL_BG"], ec=PAL["TEAL_MD"], lw=0.5))

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([f"{int(a*100)}%" for a in alphas])
    ax_b.set_xlim(-0.48, 4.48)
    ax_b.set_ylim(-0.78, 4.25)
    ax_b.set_yticks([0, 1, 2, 3, 4])
    ax_b.axhline(0, color=PAL["MUTED"], lw=0.55, zorder=1.5)
    ax_b.set_ylabel("Sites feasible at 50 MW IT (%)", fontsize=6.5)
    ax_b.set_xlabel("On-site solar target α (35 °C, flex 0–48 h)", fontsize=6.5)

    leg_b = [
        Patch(facecolor=PAL["NAVY_LT"], edgecolor=PAL["NAVY"], lw=0.65, label="Mines 5°–15° (n = 1,104)"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["NAVY"], ms=3.8, label="15° count"),
        Line2D([0], [0], color=PAL["NAVY_DK"], lw=1.2, label="10° mid"),
        Patch(facecolor=PAL["RUST_LT"], edgecolor=PAL["RUST"], lw=0.65, label="Coal+ash (η = 0.65)"),
    ]
    ax_b.legend(handles=leg_b, loc="upper left", bbox_to_anchor=(-0.03, 1.24),
                ncol=2, fontsize=5.4, handlelength=1.1, handletextpad=0.35, columnspacing=0.8, labelspacing=0.25)

    # =========================================================================
    # PANEL c: Top-10 Countries Capacity Span (sqrt scale) + Right 50 MW Bars
    # =========================================================================
    ax_c1 = fig.add_axes([0.548, 0.386, 0.278, 0.151])
    ax_c2 = fig.add_axes([0.848, 0.386, 0.108, 0.151])
    style_ax(ax_c1, grid="x")
    style_ax(ax_c2, grid="x")

    cb_cl = cb[cb["cohort"] == "clean"].sort_values("physical_gw", ascending=False).head(10).reset_index(drop=True)
    cb_mx = cb[cb["cohort"] == "mixed"].set_index("country")
    short_names = {
        "United States": "USA", "South Africa": "S. Africa", "Australia": "Australia",
        "China": "China", "Canada": "Canada", "Chile": "Chile",
        "Indonesia": "Indonesia", "Mexico": "Mexico", "Peru": "Peru", "Colombia": "Colombia",
    }

    y_c = np.arange(len(cb_cl))[::-1]
    # sqrt transform for horizontal visual parity with original Fig. 1c
    def sx(v):
        return np.sqrt(np.maximum(v, 0.0))

    for idx, row in cb_cl.iterrows():
        y = y_c[idx]
        c = row["country"]
        v_non = float(row["physical_gw"])
        v_mix = float(cb_mx.loc[c, "physical_gw"]) if c in cb_mx.index else 0.0
        v_tot = v_non + v_mix
        v_sub = float(sub_by_c.get(c, v_non))
        w50 = int(row["wins50"])
        n50 = int(row["n50"])

        # Connecting bar from sub to non (slate) and non to tot (amber)
        ax_c1.plot([sx(v_sub), sx(v_non)], [y, y], color=PAL["NAVY_MD"], lw=2.0, zorder=2)
        if v_mix > 0.005:
            ax_c1.plot([sx(v_non), sx(v_tot)], [y, y], color=PAL["AMBER_LT"], lw=3.0, solid_capstyle="butt", zorder=2)
            ax_c1.scatter([sx(v_tot)], [y], s=22, facecolor="white", edgecolor=PAL["AMBER"], lw=1.0, zorder=4)
        ax_c1.scatter([sx(v_sub)], [y], s=18, marker="d", facecolor="white", edgecolor=PAL["NAVY_DK"], lw=0.8, zorder=3.5)
        ax_c1.scatter([sx(v_non)], [y], s=20, facecolor=PAL["NAVY"], edgecolor="white", lw=0.35, zorder=4.2)

        lbl = f"{v_non:.2f} (+{v_mix:.2f})" if v_mix >= 0.01 else f"{v_non:.2f}"
        ax_c1.text(sx(v_tot) + 0.055, y, lbl, ha="left", va="center", fontsize=5.4,
                   fontweight="bold" if idx < 3 else "normal", color=PAL["INK"])

        # Right 50 MW bar (<B0 teal + remaining feas light teal)
        if n50 > 0:
            ax_c2.barh(y, n50, height=0.56, color=PAL["TEAL_LT"], edgecolor=PAL["TEAL_MD"], lw=0.45, zorder=2)
            if w50 > 0:
                ax_c2.barh(y, w50, height=0.56, color=PAL["TEAL"], edgecolor="none", zorder=3)
            ax_c2.text(n50 + 0.35, y, f"{w50}/{n50}", ha="left", va="center", fontsize=5.3,
                       fontweight="bold" if w50 > 0 else "normal",
                       color=PAL["TEAL_DK"] if w50 > 0 else PAL["MUTED"])
        else:
            ax_c2.text(0.35, y, "0/0", ha="left", va="center", fontsize=5.2, color=PAL["MUTED"])

    # Scale skew box (>=30 MW)
    ge30 = m_cl[m_cl["kmax"] >= 30.0]
    pct_ge30 = 100.0 * ge30["kmax"].sum() / m_cl["kmax"].sum()
    ax_c1.text(0.97, 0.14, f"Scale skew:\n{len(ge30)} sites ≥30 MW\n= {pct_ge30:.1f}% of GW",
               transform=ax_c1.transAxes, ha="right", va="bottom", fontsize=5.3, fontweight="bold",
               color=PAL["NAVY_DK"], bbox=dict(boxstyle="round,pad=0.28", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.55))

    ticks_v = [0, 0.25, 1.0, 2.5, 4.5]
    ax_c1.set_xticks([sx(v) for v in ticks_v])
    ax_c1.set_xticklabels(["0", "0.25", "1.0", "2.5", "4.5"])
    ax_c1.set_xlim(-0.08, sx(7.2))
    ax_c1.set_yticks(y_c)
    ax_c1.set_yticklabels([short_names.get(c, c) for c in cb_cl["country"]], fontsize=5.8)
    ax_c1.set_ylim(-0.65, 9.65)
    ax_c1.set_xlabel("35 °C dry IT capacity (GW, sqrt scale)", fontsize=6.4)

    leg_c1 = [
        Line2D([0], [0], marker="d", color="none", mfc="white", mec=PAL["NAVY_DK"], mew=0.8, ms=4.0, label="Pure sub.+IX"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["NAVY"], mec="none", ms=4.2, label="Isolated"),
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=PAL["AMBER"], mew=0.95, ms=4.2, label="Incl. (+mix)"),
    ]
    ax_c1.legend(handles=leg_c1, loc="upper left", bbox_to_anchor=(-0.06, 1.18),
                 ncol=3, fontsize=5.3, handletextpad=0.25, columnspacing=0.65)

    ax_c2.set_yticks(y_c)
    ax_c2.set_yticklabels([])
    ax_c2.set_ylim(-0.65, 9.65)
    ax_c2.set_xlim(0, 11.2)
    ax_c2.set_xticks([0, 4, 8])
    ax_c2.set_xlabel(r"50 MW" + "\n" + r"($<\,\mathrm{B_0}$ / feas.)", fontsize=5.8, labelpad=2.0)
    leg_c2 = [
        Patch(facecolor=PAL["TEAL"], edgecolor="none", label=r"$<\,\mathrm{B_0}$"),
        Patch(facecolor=PAL["TEAL_LT"], edgecolor=PAL["TEAL_MD"], lw=0.45, label="Feas."),
    ]
    ax_c2.legend(handles=leg_c2, loc="upper left", bbox_to_anchor=(-0.10, 1.18),
                 ncol=2, fontsize=5.2, handlelength=0.85, handletextpad=0.25, columnspacing=0.55)

    # =========================================================================
    # PANELS d & e: Real 30 m Copernicus DSM 3D Hillshade Maps (ID-2007 & Boron)
    # =========================================================================
    ax_d = fig.add_axes([0.095, 0.130, 0.238, 0.163])
    ax_e = fig.add_axes([0.397, 0.130, 0.254, 0.163])

    img_d = Image.open(ASSETS_ROOT / "terrain_2007.png")
    img_e = Image.open(ASSETS_ROOT / "terrain_boron.png")

    ax_d.imshow(img_d, extent=[0, 1, 0, 1], aspect="auto")
    ax_d.set_xticks([0.28, 0.78])
    ax_d.set_xticklabels(["110.62°W", "110.55°W"], fontsize=5.6)
    ax_d.set_yticks([0.21, 0.74])
    ax_d.set_yticklabels(["32.60°N", "32.65°N"], fontsize=5.6)
    for sp in ("top", "right", "left", "bottom"):
        ax_d.spines[sp].set_visible(True)
        ax_d.spines[sp].set_color(PAL["SLATE"])
        ax_d.spines[sp].set_linewidth(0.6)
    ax_d.set_title("ID-2007 (AZ, isolated)\n2,939 ha · 93.9% ≤15°",
                   fontsize=6.0, fontweight="bold", color=PAL["INK"], pad=4.0)

    mix_gw = float(m_mx["kmax"].sum() / 1000.0)
    ax_e.imshow(img_e, extent=[0, 1, 0, 1], aspect="auto")
    ax_e.set_xticks([0.24, 0.74])
    ax_e.set_xticklabels(["117.73°W", "117.65°W"], fontsize=5.6)
    ax_e.set_yticks([0.22, 0.78])
    ax_e.set_yticklabels(["35.02°N", "35.08°N"], fontsize=5.6)
    for sp in ("top", "right", "left", "bottom"):
        ax_e.spines[sp].set_visible(True)
        ax_e.spines[sp].set_color(PAL["SLATE"])
        ax_e.spines[sp].set_linewidth(0.6)
    ax_e.set_title(f"Boron (CA, mixed complex)\n1 km ring · excl. {mix_gw:.2f} GW mixed",
                   fontsize=6.0, fontweight="bold", color=PAL["RUST"], pad=4.0)

    # Compact legend & warm-earth terrain colorbar below panels d-e
    leg_de = [
        Line2D([0], [0], color=PAL["NAVY_DK"], lw=1.3, label="Retained mine boundary"),
        Line2D([0], [0], color=PAL["RUST"], lw=1.1, ls="--", label="1 km active safety buffer"),
        Line2D([0], [0], marker="*", color="none", mfc=PAL["RUST"], mec="none", ms=5.5, label="Active mine point"),
    ]
    fig.legend(handles=leg_de, loc="lower center", bbox_to_anchor=(0.388, 0.081),
               ncol=3, fontsize=5.5, handlelength=1.4, handletextpad=0.35, columnspacing=1.0, frameon=False)

    ax_cb = fig.add_axes([0.095, 0.054, 0.553, 0.012])
    earth_cmap = LinearSegmentedColormap.from_list(
        "gold_dsm_slope", ["#F6F4E4", "#E6DEB5", "#E8C382", "#D98C45", "#BA5627", "#7D2315"]
    )
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax_cb.imshow(grad, aspect="auto", cmap=earth_cmap, extent=[0, 22, 0, 1])
    ax_cb.set_yticks([])
    ax_cb.set_xticks([0, 2, 5, 10, 15, 22])
    ax_cb.set_xticklabels(["0°", "2°", "5°", "10°", "15°", "22°"], fontsize=5.5)
    ax_cb.set_xlabel("30 m Copernicus DSM slope (3D hillshade; ≤15° buildable)", fontsize=5.8, labelpad=2.0)
    for sp in ("top", "right", "left", "bottom"):
        ax_cb.spines[sp].set_visible(True)
        ax_cb.spines[sp].set_color(PAL["SLATE"])
        ax_cb.spines[sp].set_linewidth(0.5)

    # =========================================================================
    # PANEL f: Ridgeline KDE of Retained Buildable Terrain % (with WDPA clip)
    # =========================================================================
    ax_f = fig.add_axes([0.752, 0.130, 0.208, 0.163])
    style_ax(ax_f, grid="x")

    w_cl = wdpa_s[(wdpa_s["kind"] == "mine") & (wdpa_s["cohort"] == "clean") & (wdpa_s["raw_15_ha"] > 0)].copy()

    r15 = 100.0 * np.clip(w_cl["all_0km_clean_15_ha"] / w_cl["raw_15_ha"], 0, 1)
    r10 = 100.0 * np.clip(w_cl["all_0km_clean_10_ha"] / w_cl["raw_15_ha"], 0, 1)
    r05 = 100.0 * np.clip(w_cl["all_0km_clean_5_ha"] / w_cl["raw_15_ha"], 0, 1)
    r5km = 100.0 * np.clip(w_cl["all_5km_clean_15_ha"] / w_cl["raw_15_ha"], 0, 1)

    gw_by_sl = (m60[(m60["cohort"] == "clean") & (m60["alpha"] == 0.7) & (m60["supply_c"] == 35) & (m60["eta"] == 0.65)]
                .groupby("slope_deg")["kmax"].sum() / 1000.0).to_dict()
    gw15, gw10, gw05 = gw_by_sl[15], gw_by_sl[10], gw_by_sl[5]
    raw_gw = float(mn["wdpa"]["denominator_raw_mw"]) / 1000.0
    wdpa_pct = 100.0 * float(mn["wdpa"]["clipped_loss_fraction"])
    # 5 km WDPA buffer GW from wp3_sensitivity_summary
    sens_df = pd.read_csv(V2_ROOT / "wp3_sensitivity_summary.csv")
    gw_pa5 = float(sens_df[(sens_df["cohort"] == "clean") & (sens_df["scenario"] == "pa_buffer_5km")]["physical_gw"].iloc[0])

    ridges = [
        (r15.values,  3.0, PAL["NAVY"],  PAL["NAVY_LT"],  f"≤15° ({np.mean(r15):.0f}%)\n{gw15:.2f} GW"),
        (r10.values,  2.0, PAL["TEAL"],  PAL["TEAL_LT"],  f"≤10° ({np.median(r10):.0f}%)\n{gw10:.2f} GW"),
        (r05.values,  1.0, PAL["AMBER"], PAL["AMBER_LT"], f"≤5° ({np.median(r05):.0f}%)\n{gw05:.2f} GW"),
        (r5km.values, 0.0, PAL["RUST"],  PAL["RUST_LT"],  f"WDPA 5 km\n{gw_pa5:.2f} GW"),
    ]

    x_grid = np.linspace(0, 100, 250)
    for vals, y0, col_line, col_fill, lbl in ridges:
        vals = vals[np.isfinite(vals)]
        reflected = np.concatenate([vals, -vals, 200.0 - vals])
        kde = gaussian_kde(reflected, bw_method=0.22)(x_grid) * 3.0
        kde = kde / max(kde.max(), 1e-9) * 0.72
        ax_f.fill_between(x_grid, y0, y0 + kde, color=col_fill, alpha=0.68, zorder=2 + y0 * 0.1)
        ax_f.plot(x_grid, y0 + kde, color=col_line, lw=1.05, zorder=3 + y0 * 0.1)
        ax_f.plot([0, 100], [y0, y0], color=col_line, lw=0.55, alpha=0.65, zorder=2)
        stat_x = float(np.mean(vals)) if y0 in (3.0, 0.0) else float(np.median(vals))
        ax_f.scatter([stat_x], [y0], s=18, facecolor="white", edgecolor=col_line, lw=1.0, clip_on=False, zorder=5)
        ax_f.text(-4.5, y0 + 0.22, lbl, ha="right", va="center", fontsize=5.3, fontweight="bold", color=col_line)

    ax_f.set_xlim(0, 103)
    ax_f.set_ylim(-0.18, 3.92)
    ax_f.set_xticks([0, 25, 50, 75, 100])
    ax_f.set_yticks([])
    ax_f.spines["left"].set_visible(False)
    ax_f.set_xlabel("Retained buildable terrain (% of ≤15°)", fontsize=6.0)
    ax_f.set_title(f"WDPA clip: {raw_gw:.2f} → {gw15:.2f} GW (−{wdpa_pct:.1f}%)",
                   fontsize=5.8, fontweight="bold", color=PAL["INK"], pad=5.0)

    # Panel letters a–f (strictly aligned in rows & columns, matching original Fig. 1!)
    add_panel_label(fig, 0.032, 0.991, "a")
    add_panel_label(fig, 0.032, 0.578, "b")
    add_panel_label(fig, 0.495, 0.578, "c")
    add_panel_label(fig, 0.032, 0.327, "d")
    add_panel_label(fig, 0.362, 0.327, "e")
    add_panel_label(fig, 0.692, 0.327, "f")

    save_dual(fig, "Fig1_v2_orig_style")


if __name__ == "__main__":
    main()
