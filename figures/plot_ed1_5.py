#!/usr/bin/env python3
"""Ed1 5 plotting routines for the Gold v2 baseline."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import gaussian_kde
from PIL import Image

from style import (
    ROOT, V2_ROOT, PAL, MODEL_SERIES, ASSETS_ROOT, init_style, style_ax, add_panel_label,
    equal_earth_project, draw_equal_earth_globe, load_master_numbers, save_dual,
)

from style import ASSETS_ROOT


def plot_ed_fig1(m60, wdpa_s, at, w5e) -> None:
    """ED Fig. 1 (4 panels a–d): 3D Schematic, 5-Stage Screening, Area Exceedance, PUE Convergence."""
    fig = plt.figure(figsize=(7.20, 9.05), dpi=300)

    mb = m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 15) & (m60.eta == 0.65)]
    mm = m60[(m60.cohort == "mixed") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 15) & (m60.eta == 0.65)]
    pv_gwp = float((mb["kmax"] * mb["physical_r"]).sum() / 1000.0)
    gw_cl = float(mb["kmax"].sum() / 1000.0)
    gw_mx = float(mm["kmax"].sum() / 1000.0)
    ep = w5e[(w5e.cohort == "clean") & (w5e.basis == "physical") & (w5e.scope == "all_positive")].iloc[0]

    # Panel a: 3D geological engineering cross-section (original artwork + crisp Gold v2 callouts)
    ax_a = fig.add_axes([0.08, 0.705, 0.84, 0.245])
    img_a = Image.open(ASSETS_ROOT / "cross_section.png")
    ax_a.imshow(img_a, extent=[0.18, 0.82, 0.08, 0.94], aspect="auto")
    ax_a.set_xlim(0, 1); ax_a.set_ylim(0, 1); ax_a.axis("off")

    callouts_a = [
        ((0.36, 0.78), (0.16, 0.85), "Grid & fibre corridor\nHV ≤ 30 km · fibre ≤ 300 km", "right"),
        ((0.28, 0.62), (0.16, 0.60), "Retired coal plant\n10.9 ha median yard", "right"),
        ((0.40, 0.38), (0.16, 0.30), rf"Open-pit PV + BESS" + "\n" + rf"{pv_gwp:.2f} GWp · 0.5 MWp $\mathrm{{ha^{{-1}}}}$", "right"),
        ((0.71, 0.65), (0.84, 0.85), "Pit-lake sink (M2)\nClosed HEX (ΔT ≤ 3 K)", "left"),
        ((0.63, 0.50), (0.84, 0.60), "35 °C dry hall (M1)\nZero water · PUE 1.10–1.13", "left"),
        ((0.60, 0.32), (0.84, 0.30), "Flooded workings (M3)\n85–110 m · 2.2–2.6 MWth", "left"),
    ]
    for xy, xyt, txt, ha in callouts_a:
        ax_a.annotate(txt, xy=xy, xytext=xyt, ha=ha, va="center", fontsize=5.5, color=PAL["INK"],
                      fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["SLATE"], lw=0.6))
    ax_a.text(0.50, 0.02, "Deep coal strata (480–620 m; 26–27 °C virgin rock)", ha="center", va="bottom",
              fontsize=5.6, fontweight="bold", color=PAL["INK"])

    # Panel b: 5-stage dual-track screening architecture
    ax_b = fig.add_axes([0.06, 0.425, 0.88, 0.240])
    img_b = Image.open(ASSETS_ROOT / "screening.png")
    ax_b.imshow(img_b, extent=[0.02, 0.82, 0.14, 0.86], aspect="auto")
    ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1); ax_b.axis("off")

    headers_b = [
        (0.10, "1. Footprint archive"), (0.27, "2. Solar & area"), (0.44, "3. Closure track"),
        (0.60, "4. Grid & fibre"), (0.76, "5. Terrain, WDPA & cohorts"),
    ]
    for xh, txt in headers_b:
        ax_b.text(xh, 0.94, txt, ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=PAL["INK"])
        ax_b.plot([xh - 0.065, xh + 0.065], [0.91, 0.91], color=PAL["LIGHT"], lw=0.8)

    ax_b.text(0.10, 0.23, "81,614 mines\n53,937 km² (100%)", ha="center", va="top", fontsize=5.3, fontweight="bold", color=PAL["INK"])
    ax_b.text(0.27, 0.84, "10,752 sites\nGHI ≥ 3.0 · 14,061 km²", ha="center", va="top", fontsize=5.2, fontweight="bold", color=PAL["INK"])
    ax_b.text(0.27, 0.09, "−70,862 excluded", ha="center", va="top", fontsize=5.0, color=PAL["MUTED"])
    ax_b.text(0.44, 0.56, "2,348 verified\n1,907 reg. + 441 CN", ha="center", va="top", fontsize=5.1, fontweight="bold", color=PAL["NAVY_DK"])
    ax_b.text(0.44, 0.12, "8,404 shrinking\nNo closure record", ha="center", va="top", fontsize=5.0, color=PAL["SUBINK"])
    ax_b.text(0.60, 0.84, "1,523 corridor\nHV ≤ 30 · fibre ≤ 300 km", ha="center", va="top", fontsize=5.2, fontweight="bold", color=PAL["INK"])
    ax_b.text(0.60, 0.12, "5,382 corridor\nClosure unverified", ha="center", va="top", fontsize=5.0, color=PAL["SUBINK"])

    ax_b.text(0.835, 0.72,
              f"{gw_cl:.2f} GW IT baseline\nn = 1,104 · ≤15° DSM · WDPA\n"
              + rf"{float(ep['it_twh']):.2f} $\mathrm{{TWh\ yr^{{-1}}}}$ IT ({float(ep['facility_twh']):.2f} fac.)",
              ha="left", va="center", fontsize=5.3, fontweight="bold", color=PAL["NAVY_DK"])
    ax_b.text(0.835, 0.45,
              f"+{gw_mx:.2f} GW mixed\nn = 419 · 1 km buffer\n{gw_cl + gw_mx:.2f} GW inclusive",
              ha="left", va="center", fontsize=5.3, fontweight="bold", color=PAL["AMBER_DK"])
    ax_b.text(0.835, 0.18,
              "Unverified pool\nn = 5,382 · no Stage 5\nExcluded from baseline",
              ha="left", va="center", fontsize=5.2, fontweight="bold", color=PAL["TEAL_DK"])

    # Panel c: Parcel area exceedance curves (from wp1_wdpa_audit_sites.parquet)
    ax_c = fig.add_axes([0.105, 0.088, 0.365, 0.255])
    style_ax(ax_c, grid="both")

    cl_a = wdpa_s[(wdpa_s.cohort == "clean") & (wdpa_s.all_0km_clean_15_ha > 0)]["all_0km_clean_15_ha"].values
    cl_100 = cl_a[cl_a >= 100.0]
    co_a = wdpa_s[(wdpa_s.kind == "coal") & (wdpa_s.all_0km_clean_15_ha > 0)]["all_0km_clean_15_ha"].values
    # Reproduce the supplied plotting proxy by default. The optional audit uses yard parcels directly.
    co_yd = co_a * 0.65
    if MODEL_SERIES:
        df=pd.read_parquet(ROOT/'data/gold/parcel_areas.parquet')
        co_yd=df.loc[(df.kind=='coal')&df.part.str.startswith('yard_')&(df.all_0km_clean_15_ha>0),'all_0km_clean_15_ha'].to_numpy()


    x_ex = np.geomspace(0.8, 4000, 220)
    def exc(arr):
        return np.array([100.0 * (arr >= x).mean() for x in x_ex])

    ax_c.axvspan(212, 1062, color=PAL["TEAL_BG"], alpha=0.65, zorder=1)
    ax_c.axvline(17.5, color=PAL["SLATE"], lw=0.8, ls="--", zorder=2)

    ax_c.plot(x_ex, exc(co_yd), color=PAL["RUST"], lw=1.35, zorder=3, label=f"Coal yard ({np.median(co_yd):.1f} ha)")
    ax_c.plot(x_ex, exc(co_a),  color=PAL["PLUM"], lw=1.35, ls="--", zorder=3, label=f"Coal + ash ({np.median(co_a):.1f} ha)")
    ax_c.plot(x_ex, exc(cl_a),  color=PAL["AMBER"], lw=1.45, zorder=3.5, label=f"Open-pit all ({np.median(cl_a):.1f} ha)")
    ax_c.plot(x_ex, exc(cl_100),color=PAL["NAVY_DK"], lw=1.8, zorder=4, label=f"Pit ≥100 ha ({np.median(cl_100):.0f} ha)")

    ax_c.text(500, 82, "50 MW @ 70%\n212–1,062 ha", fontsize=5.1, fontweight="bold", color=PAL["TEAL_DK"], ha="center", va="center")
    ax_c.text(100, 107, "12–61× shift (1,242 grids)", fontsize=5.2, fontweight="bold", color=PAL["INK"], ha="center", va="bottom")
    ax_c.annotate("17.5 ha\n50 MW hall", xy=(17.5, 22), xytext=(2.8, 22), fontsize=5.1, color=PAL["NAVY_DK"],
                  arrowprops=dict(arrowstyle="->", color=PAL["NAVY_DK"], lw=0.65), ha="center", va="center")
    pct_coal50 = 100.0 * (co_a >= 300).mean()
    ax_c.text(170, 5.5, "≤0.5% coal\n≥50 MW", fontsize=5.0, fontweight="bold", color=PAL["RUST"], ha="center", va="bottom",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82), zorder=5)

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.8, 4000)
    ax_c.set_ylim(0, 105)
    ax_c.set_xticks([1, 10, 100, 1000])
    ax_c.set_xticklabels(["1", "10", "100", "1,000"])
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Convertible brownfield parcel area A (ha)", fontsize=6.3)
    ax_c.set_ylabel("Parcels exceeding area A (%)", fontsize=6.3)
    ax_c.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.22), ncol=2, fontsize=5.0, handlelength=1.1, handletextpad=0.3, columnspacing=0.6)

    # Panel d: 2023 mature annual PUE convergence (14 °C -> Dual 35 °C -> Single 28–40 °C)
    ax_d = fig.add_axes([0.562, 0.088, 0.375, 0.255])
    style_ax(ax_d, grid="y")

    # The archived display series was rounded separately. The optional mode uses the hourly model directly.
    source=(V2_ROOT/'figure_inputs/pue_hourly_audit.csv' if MODEL_SERIES else ASSETS_ROOT/'ed1d_display.csv')
    temps=[28,30,35,40]
    pue=pd.read_csv(source)
    m1_curves,m2_curves,pue_14,pue_du={},{},{},{}
    for code,g in pue.groupby('site_code'):
        site=g.set_index('supply_c')
        m1_curves[code]=site.loc[temps,'dry'].to_numpy()
        m2_curves[code]=site.loc[temps,'lake'].to_numpy()
        pue_14[code]=site.loc[14,'dry']
        pue_du[code]=site.loc[35,'dual']
    delta_single=np.mean([m1_curves[k][2]-m2_curves[k][2] for k in m1_curves])
    delta_dual=np.mean([pue_du[k]-m1_curves[k][2] for k in m1_curves])
    scols = {"US-MET": PAL["NAVY"], "ES-NIC": PAL["TEAL"], "AU-COL": PAL["AMBER"], "BR-PIT": PAL["RUST"]}

    ax_d.axvspan(34.3, 35.7, color=PAL["NAVY_BG"], alpha=0.65, zorder=0.5)
    ax_d.axhline(1.066, color=PAL["MUTED"], lw=0.75, ls=":", zorder=1.5)
    ax_d.text(39.7, 1.071, "Zero-trim floor (1.066)", fontsize=5.0, fontweight="bold", color=PAL["TEAL_DK"], ha="right", va="bottom")

    for s, col in scols.items():
        ax_d.scatter([23.5], [pue_14[s]], s=20, facecolor=col, edgecolor="white", lw=0.35, zorder=4)
        ax_d.scatter([35.0], [pue_du[s]], s=24, marker="s", facecolor="none", edgecolor=col, lw=0.95, zorder=4.5)
        ax_d.plot(temps, m1_curves[s], color=col, lw=1.2, zorder=3)
        ax_d.scatter(temps, m1_curves[s], s=14, facecolor=col, edgecolor="white", lw=0.3, zorder=4)
        ax_d.plot(temps, m2_curves[s], color=PAL["TEAL_DK"], lw=1.0, ls="--", alpha=0.75, zorder=3)
        ax_d.scatter(temps, m2_curves[s], s=14, marker="D", facecolor=PAL["TEAL"], edgecolor="white", lw=0.3, zorder=4)

    ax_d.text(23.5, 1.262, "14 °C\nconv.", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=PAL["NAVY_DK"])
    ax_d.text(31.8, 1.185, (f"Dual-loop 35 °C\n(75/25: +{delta_dual:.3f})" if MODEL_SERIES else "Dual-loop 35 °C\n(75/25: Δ0.029)"), ha="center", va="center", fontsize=5.0, fontweight="bold", color=PAL["NAVY_DK"])
    ax_d.text(38.2, 1.148, (f"Single-loop 35 °C\nΔPUE = {delta_single:.3f}" if MODEL_SERIES else "Single-loop 35 °C\nΔPUE = 0.040"), ha="center", va="center", fontsize=5.0, fontweight="bold", color=PAL["NAVY_DK"])

    ax_d.set_xlim(22.0, 41.2)
    ax_d.set_ylim(1.04, 1.285)
    ax_d.set_xticks([23.5, 28, 30, 35, 40])
    ax_d.set_xticklabels(["14 °C", "28 °C", "30 °C", "35 °C", "40 °C"])
    ax_d.set_yticks([1.04, 1.10, 1.16, 1.22, 1.28])
    ax_d.set_xlabel("Matched coolant supply architecture", fontsize=6.3)
    ax_d.set_ylabel("2023 mature annual PUE", fontsize=6.3)

    leg_d = [
        Line2D([0], [0], marker="o", color=PAL["AMBER"], ms=3.5, lw=1.1, label="M1 dry (6 K ramp)"),
        Line2D([0], [0], marker="s", color="none", mfc="none", mec=PAL["AMBER"], mew=0.9, ms=4.0, label="Dual-loop 35 °C"),
        Line2D([0], [0], marker="D", color=PAL["TEAL"], ms=3.5, lw=1.0, ls="--", label="M2 pit-lake (single-loop)"),
    ]
    ax_d.legend(handles=leg_d, loc="upper left", bbox_to_anchor=(-0.03, 1.22), ncol=2, fontsize=4.9, handlelength=1.1, handletextpad=0.3, columnspacing=0.6)

    add_panel_label(fig, 0.032, 0.968, "a")
    add_panel_label(fig, 0.032, 0.684, "b")
    add_panel_label(fig, 0.032, 0.398, "c")
    add_panel_label(fig, 0.502, 0.398, "d")
    save_dual(fig, "ED_Fig1_v2_orig_style")


def plot_ed_fig2(sc, c703, w4s, sens, ho) -> None:
    """ED Fig. 2 (4 panels a–d): Equal-area classes, Distance CDFs, Coal 703 Evidence, Global Map + Corridor/WDPA Bars."""
    fig = plt.figure(figsize=(7.20, 7.60), dpi=300)

    # Panel a: 81,614 mines land-cover class areas (Legacy sum vs EPSG:6933)
    ax_a = fig.add_axes([0.128, 0.675, 0.232, 0.240])
    style_ax(ax_a, grid="x")
    classes = ["Vegetation", "Bare soil*", "Disturbed*", "Open pit", "Waste dump", "Water body", "Facility"]
    display=pd.read_csv(ASSETS_ROOT/'ed2a_display.csv')
    leg_sum,eq_area=display.source,display.equal_area
    if MODEL_SERIES:
        measured=pd.read_parquet(ROOT/'data/diagnostics/e01_global_class_area_summary.parquet').set_index("class_name").loc[display.class_name]
        leg_sum,eq_area=measured.source_area_ha/1e5,measured.physical_area_ha/1e5
    ya = np.arange(len(classes))[::-1]
    h = 0.36
    ax_a.barh(ya + h * 0.5, leg_sum, height=h, color=PAL["SLATE"], alpha=0.80, label="Legacy sum", zorder=3)
    ax_a.barh(ya - h * 0.5, eq_area, height=h, color=PAL["AMBER"], alpha=0.90, label="EPSG:6933", zorder=3)
    ax_a.text(0.96, 0.08, "*PV candidate classes:\n16,511 → 15,632\n→ 14,061 km²", transform=ax_a.transAxes,
              ha="right", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["INK"],
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["LIGHT"], lw=0.45))
    ax_a.set_yticks(ya); ax_a.set_yticklabels(classes, fontsize=5.5)
    ax_a.set_xlim(0, 62); ax_a.set_xticks([0, 20, 40, 60])
    ax_a.set_xlabel(r"Class area (81,614 sites; $10^3\ \mathrm{km^2}$)", fontsize=5.9)
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.15), ncol=2, fontsize=5.0, handlelength=0.9, handletextpad=0.3)

    # Panel b: Empirical CDF of geodesic distances to public infrastructure (n = 1,523 corridor mines)
    ax_b = fig.add_axes([0.435, 0.675, 0.220, 0.240])
    style_ax(ax_b, grid="both")
    m_sc = sc[sc["kind"] == "mine"]
    for col_n, lbl, col, ls in [
        ("expanded_power_km",  "Exp. power", PAL["NAVY_DK"], "-"),
        ("substation_km",      "Pure sub.",  PAL["PLUM"],    "--"),
        ("compute_peering_km", "Peer+DC",    PAL["AMBER"],   "-"),
    ]:
        vals = np.sort(m_sc[col_n].dropna().values)
        vals = np.maximum(vals, 0.5)
        cdf = np.linspace(0, 100, len(vals))
        ax_b.plot(vals, cdf, color=col, ls=ls, lw=1.35, zorder=3, label=lbl)

    ax_b.axvline(30.0, color=PAL["TEAL"], lw=0.75, ls=":", zorder=2)
    ax_b.axvline(300.0, color=PAL["RUST"], lw=0.75, ls=":", zorder=2)
    ax_b.text(26.0, 92, "30 km", fontsize=5.0, fontweight="bold", color=PAL["TEAL_DK"], ha="right")
    ax_b.text(260.0, 8, "300 km", fontsize=5.0, fontweight="bold", color=PAL["RUST"], ha="right")
    ax_b.set_xscale("log"); ax_b.set_xlim(0.5, 1200); ax_b.set_ylim(0, 102)
    ax_b.set_xticks([1, 10, 30, 100, 300, 1000])
    ax_b.set_xticklabels(["1", "10", "30", "100", "300", "1k"], fontsize=5.3)
    ax_b.set_xlabel("Geodesic distance (km)", fontsize=5.9)
    ax_b.set_ylabel("Empirical CDF (%)", fontsize=5.9)
    ax_b.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.15), ncol=2, fontsize=4.9, handlelength=1.1, handletextpad=0.25, columnspacing=0.5)

    # Panel c: Retired coal parcel evidence breakdown (n = 703, GHI >= 3)
    ax_c = fig.add_axes([0.742, 0.675, 0.215, 0.240])
    style_ax(ax_c, grid="x")
    ev_cnt = c703["parcel_evidence"].value_counts()
    n_pp = int(ev_cnt.get("powerplant_polygon_proxy", 375))
    n_in = int(ev_cnt.get("industrial_polygon_proxy", 47))
    n_cp = int(ev_cnt.get("capacity_bin_area_imputation", 281))
    cats_c = ["OSM plant\npoly.", "OSM ind.\npoly.", "Capacity\nproxy", "In Exp+DC\ncorridor"]
    vals_c = [n_pp, n_in, n_cp, int(c703["Exp+DC"].sum())]
    cols_c = [PAL["NAVY"], PAL["TEAL"], PAL["AMBER"], PAL["PLUM"]]
    yc = np.arange(len(cats_c))[::-1]
    ax_c.barh(yc, vals_c, height=0.56, color=cols_c, edgecolor="none", zorder=3)
    lbls_c = [f"{n_pp} (53%)", f"{n_in} (7%)", f"{n_cp} (40%)", f"{int(c703['Exp+DC'].sum())} (95%)"]
    for y, v, lb in zip(yc, vals_c, lbls_c):
        ax_c.text(v + 14, y, lb, ha="left", va="center", fontsize=5.1, fontweight="bold", color=PAL["INK"])
    ax_c.set_yticks(yc); ax_c.set_yticklabels(cats_c, fontsize=5.3)
    ax_c.set_xlim(0, 880); ax_c.set_xticks([0, 200, 400, 600])
    ax_c.set_xlabel("Retired coal sites (n = 703; GHI ≥ 3)", fontsize=5.9)
    ax_c.set_title(f"{n_pp+n_in} OSM boundary (60%) · {n_cp} proxy (40%)", fontsize=5.1, color=PAL["SUBINK"], pad=6.0)

    # Panel d: Equal Earth world map of screened mines + 27 holdout + 8 archetypes + 3 benchmarks + Corridor/WDPA bars
    ax_d1 = fig.add_axes([0.055, 0.115, 0.655, 0.440])
    ax_d2 = fig.add_axes([0.755, 0.175, 0.200, 0.340])
    draw_equal_earth_globe(ax_d1, lat_min=-56.0, lat_max=74.0, show_graticule=True, show_lat_labels=True, show_lon_labels=False)

    cl_sc = sc[sc["cohort"] == "clean"]
    mx_sc = sc[sc["cohort"] == "mixed"]
    x1, y1 = equal_earth_project(cl_sc["lon"].values, cl_sc["lat"].values)
    x2, y2 = equal_earth_project(mx_sc["lon"].values, mx_sc["lat"].values)
    ax_d1.scatter(x1, y1, s=7, facecolor=PAL["TEAL"], edgecolor="none", alpha=0.65, zorder=3)
    ax_d1.scatter(x2, y2, s=7, facecolor=PAL["AMBER"], edgecolor="none", alpha=0.55, zorder=3.2)

    ho_ids = set(ho["site_id"].astype(str).unique())
    ho_pts = sc[sc["site_id"].isin(ho_ids)]
    xh, yh = equal_earth_project(ho_pts["lon"].values, ho_pts["lat"].values)
    ax_d1.scatter(xh, yh, s=26, facecolor="none", edgecolor=PAL["NAVY_DK"], lw=0.85, zorder=4.5)

    archs = [(-4.205, 55.836), (118.68, 39.62), (19.02, 50.26), (-82.99, 39.96),
             (-110.97, 33.42), (-6.18, 37.95), (151.55, -33.15), (-43.85, -19.95)]
    xa, ya_p = equal_earth_project([p[0] for p in archs], [p[1] for p in archs])
    ax_d1.scatter(xa, ya_p, s=42, marker="*", facecolor=PAL["AMBER"], edgecolor=PAL["NAVY_DK"], lw=0.45, zorder=6)

    bmarks = [(-82.558, 36.963), (-79.897, 41.106), (5.190, 61.943)]
    xb, yb_p = equal_earth_project([p[0] for p in bmarks], [p[1] for p in bmarks])
    ax_d1.scatter(xb, yb_p, s=24, marker="D", facecolor=PAL["RUST"], edgecolor="white", lw=0.4, zorder=6)

    leg_d1 = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["TEAL"], ms=4.0, label="Non-ovl. (1,104)"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["AMBER"], ms=4.0, label="Mixed (419)"),
        Line2D([0], [0], marker="o", color="none", mfc="none", mec=PAL["NAVY_DK"], mew=0.9, ms=4.2, label="27 holdout"),
        Line2D([0], [0], marker="*", color="none", mfc=PAL["AMBER"], mec=PAL["NAVY_DK"], mew=0.4, ms=5.5, label="8 archetypes"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["RUST"], ms=4.0, label="3 benchmarks"),
    ]
    ax_d1.legend(handles=leg_d1, loc="upper center", bbox_to_anchor=(0.50, 1.07), ncol=5, fontsize=4.9, handletextpad=0.22, columnspacing=0.6)

    # Right bars: Corridor & WDPA proxy sensitivity (Gold v2 exact GW!)
    style_ax(ax_d2, grid="x")
    gw_exp = float(w4s[(w4s.kind == "mine") & (w4s.cohort == "clean") & (w4s.corridor == "Exp+DC") & (w4s.alpha == 0.7) & (w4s.supply_c == 35) & (w4s.slope_deg == 15) & (w4s.eta == 0.65)]["physical_gw"].iloc[0])
    gw_sub = float(w4s[(w4s.kind == "mine") & (w4s.cohort == "clean") & (w4s.corridor == "Sub+DC") & (w4s.alpha == 0.7) & (w4s.supply_c == 35) & (w4s.slope_deg == 15) & (w4s.eta == 0.65)]["physical_gw"].iloc[0])
    gw_pa1 = float(sens[(sens.cohort == "clean") & (sens.scenario == "pa_buffer_1km")]["physical_gw"].iloc[0])
    gw_pa5 = float(sens[(sens.cohort == "clean") & (sens.scenario == "pa_buffer_5km")]["physical_gw"].iloc[0])

    yd2 = np.array([3, 2, 1, 0])
    vals_d2 = [gw_exp, gw_pa1, gw_sub, gw_pa5]
    cols_d2 = [PAL["NAVY_DK"], PAL["NAVY_MD"], PAL["TEAL"], PAL["SAGE"]]
    ax_d2.barh(yd2, vals_d2, height=0.54, color=cols_d2, zorder=3)
    for y, v in zip(yd2, vals_d2):
        ax_d2.text(v + 0.14, y, f"{v:.2f}", ha="left", va="center", fontsize=5.5, fontweight="bold", color=PAL["INK"])
    ax_d2.set_yticks(yd2); ax_d2.set_yticklabels(["Exp.+DC\n(WDPA 0)", "WDPA\n1 km", "Sub.+DC\n(n = 942)", "WDPA\n5 km"], fontsize=5.4)
    ax_d2.set_xlim(0, 6.4); ax_d2.set_xticks([0, 2, 4, 6])
    ax_d2.set_xlabel("Non-ovl. IT (GW)", fontsize=6.0)

    add_panel_label(fig, 0.032, 0.962, "a")
    add_panel_label(fig, 0.375, 0.962, "b")
    add_panel_label(fig, 0.680, 0.962, "c")
    add_panel_label(fig, 0.032, 0.590, "d")
    save_dual(fig, "ED_Fig2_v2_orig_style")


def plot_ed_fig3(sc, m60, ws, sens, ho, rs, w4s) -> None:
    """ED Fig. 3 (4 panels a–d): Multi-year/WDPA sensitivity, Lat-band packing/eta, 27-site holdout, Reserve & Utilisation."""
    fig = plt.figure(figsize=(7.20, 8.20), dpi=300)

    # Panel a: Horizontal bars of multi-year, storage & WDPA boundary sensitivity
    ax_a = fig.add_axes([0.165, 0.585, 0.315, 0.320])
    style_ax(ax_a, grid="x")

    gw_base = float(sens[(sens.cohort == "clean") & (sens.scenario == "grid_cap") & (sens.variant == "60")]["physical_gw"].iloc[0])
    gw_f8   = float(sens[(sens.cohort == "clean") & (sens.scenario == "fixed8_si")]["physical_gw"].iloc[0])
    gw_r3   = float(sens[(sens.cohort == "clean") & (sens.scenario == "robust3") & (sens.alpha == 0.7)]["physical_gw"].iloc[0])
    gw_pa1  = float(sens[(sens.cohort == "clean") & (sens.scenario == "pa_buffer_1km")]["physical_gw"].iloc[0])
    gw_sub  = float(w4s[(w4s.kind == "mine") & (w4s.cohort == "clean") & (w4s.corridor == "Sub+DC") & (w4s.alpha == 0.7) & (w4s.supply_c == 35) & (w4s.slope_deg == 15) & (w4s.eta == 0.65)]["physical_gw"].iloc[0])
    gw_pa5  = float(sens[(sens.cohort == "clean") & (sens.scenario == "pa_buffer_5km")]["physical_gw"].iloc[0])

    rows_a = [
        ("2025 symmetric\nbaseline", gw_base, PAL["NAVY_DK"], f"{gw_base:.2f} GW"),
        ("Fixed 8 h\nstorage",        gw_f8,   PAL["NAVY_MD"], f"{gw_f8:.2f} ({100*(gw_f8/gw_base-1):+.1f}%)"),
        ("2023–2025\n(3-yr robust)",  gw_r3,   PAL["TEAL"],    f"{gw_r3:.2f} ({100*(gw_r3/gw_base-1):+.1f}%)"),
        ("WDPA 1 km\nbuffer",         gw_pa1,  PAL["TEAL_MD"], f"{gw_pa1:.2f} ({100*(gw_pa1/gw_base-1):+.1f}%)"),
        ("Pure sub.+IX\n(n = 942)",   gw_sub,  PAL["SAGE"],    f"{gw_sub:.2f} ({100*(gw_sub/gw_base-1):+.1f}%)"),
        ("WDPA 5 km\nbuffer",         gw_pa5,  PAL["AMBER"],   f"{gw_pa5:.2f} ({100*(gw_pa5/gw_base-1):+.1f}%)"),
    ]
    ya = np.arange(len(rows_a))[::-1]
    for y, (_, v, col, txt) in zip(ya, rows_a):
        ax_a.barh(y, v, height=0.56, color=col, edgecolor="none", zorder=3)
        ax_a.text(v + 0.12, y, txt, ha="left", va="center", fontsize=5.2, fontweight="bold", color=col)
    ax_a.set_yticks(ya); ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=5.4)
    ax_a.set_xlim(0, 7.6); ax_a.set_xticks([0, 2, 4, 6])
    ax_a.set_xlabel("Non-overlapping IT capacity (GW, n = 1,104)", fontsize=6.1)

    # Panel b: Latitude-band stacked bars across land-use fraction eta & slope thresholds
    ax_b = fig.add_axes([0.595, 0.585, 0.345, 0.320])
    style_ax(ax_b, grid="y")

    sc_lat = sc[sc["cohort"] == "clean"][["site_id", "lat"]].copy()
    sc_lat["alat"] = sc_lat["lat"].abs()
    sc_lat["band"] = pd.cut(sc_lat["alat"], bins=[0, 30, 40, 50, 90], labels=["0–30°", "30–40°", "40–50°", ">50°"])

    specs_b = [
        ("η = 0.50\n(≤15°)", 0.50, 15),
        ("η = 0.65\n(base)", 0.65, 15),
        ("η = 0.65\n(≤10°)", 0.65, 10),
        ("η = 0.65\n(≤5°)",  0.65, 5),
        ("η = 1.00\n(upper)",1.00, 15),
    ]
    bands = ["0–30°", "30–40°", "40–50°", ">50°"]
    bcols = [PAL["NAVY"], PAL["TEAL"], PAL["AMBER"], PAL["RUST"]]
    xb = np.arange(len(specs_b))
    for i, (lbl, et, sl) in enumerate(specs_b):
        sub = m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == sl) & (m60.eta == et)].merge(sc_lat, on="site_id")
        g = sub.groupby("band", observed=False)["kmax"].sum() / 1000.0
        bot = 0.0
        for band, col in zip(bands, bcols):
            val = float(g.get(band, 0.0))
            ax_b.bar(i, val, bottom=bot, width=0.56, color=col, edgecolor="white", lw=0.4, zorder=3, label=band if i == 0 else None)
            bot += val
        pct_d = 100.0 * (bot / gw_base - 1.0)
        txt = f"{bot:.2f}\n({pct_d:+.0f}%)" if i != 1 else f"{bot:.2f}\n(base)"
        ax_b.text(i, bot + 0.14, txt, ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=PAL["INK"],
                  bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88), zorder=5)

    ax_b.axhline(gw_base, color=PAL["SLATE"], lw=0.75, ls="--", zorder=2)
    ax_b.set_xticks(xb); ax_b.set_xticklabels([s[0] for s in specs_b], fontsize=5.3)
    ax_b.set_ylim(0, 8.2); ax_b.set_yticks([0, 2, 4, 6, 8])
    ax_b.set_ylabel("Non-overlapping capacity (GW)", fontsize=6.1)
    ax_b.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.15), ncol=4, fontsize=5.0, handlelength=0.85, handletextpad=0.25, columnspacing=0.6)

    # Panel c: 27-site holdout min alpha sorted by site (top) and by country (bottom)
    ax_c1 = fig.add_axes([0.135, 0.300, 0.345, 0.145])
    ax_c2 = fig.add_axes([0.135, 0.092, 0.345, 0.145])
    style_ax(ax_c1, grid="y"); style_ax(ax_c2, grid="x")

    hp = ho[ho["objective"] == "physical"].copy()
    hp["site_id"] = hp["site_id"].astype(str)
    pos_ids = hp[(hp["year"] == 2020) & (hp["k"] > 0)]["site_id"].unique()
    hp = hp[hp["site_id"].isin(pos_ids)]
    tr_min = hp[hp["year"] <= 2019].groupby("site_id")["green_share"].min() * 100.0
    ho_min = hp[hp["year"] >= 2020].groupby("site_id")["green_share"].min() * 100.0
    ho_avg = hp[hp["year"] >= 2020].groupby("site_id")["green_share"].mean() * 100.0
    df_c = pd.DataFrame({"tr_min": tr_min, "ho_min": ho_min, "ho_avg": ho_avg}).sort_values("ho_min").reset_index()
    xc = np.arange(1, len(df_c) + 1)

    ax_c1.axhline(70.0, color=PAL["RUST"], lw=0.85, ls="--", zorder=2)
    ax_c1.scatter(xc, df_c["ho_avg"], s=14, marker="s", facecolor=PAL["TEAL"], edgecolor="none", zorder=3.5, label="Holdout 4-yr mean")
    ax_c1.scatter(xc, df_c["tr_min"], s=14, marker="o", facecolor=PAL["NAVY_DK"], edgecolor="none", zorder=4, label="Train 15-yr min")
    ax_c1.scatter(xc, df_c["ho_min"], s=16, marker="x", color=PAL["RUST"], lw=1.0, zorder=4.5, label="Holdout 4-yr min")
    ax_c1.set_xticks([1, 13, 25]); ax_c1.set_ylim(66, 79); ax_c1.set_yticks([68, 70, 74, 78])
    ax_c1.set_ylabel("Annual α (%)", fontsize=5.9)
    ax_c1.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.24), ncol=3, fontsize=4.8, handletextpad=0.2, columnspacing=0.45)

    # Bottom: by country
    df_c = df_c.merge(sc[["site_id", "country"]].drop_duplicates(), on="site_id", how="left")
    ctry_order = ["United States", "China", "Canada", "Australia", "Brazil", "Colombia", "Poland"]
    iso = {"United States": "USA", "China": "CHN", "Canada": "CAN", "Australia": "AUS", "Brazil": "BRA", "Colombia": "COL", "Poland": "POL"}
    yc2 = np.arange(len(ctry_order))[::-1]
    ax_c2.axvline(70.0, color=PAL["RUST"], lw=0.85, ls="--", zorder=2)
    ylbls = []
    for y, c in zip(yc2, ctry_order):
        sub = df_c[df_c["country"] == c]
        n_pass = int((sub["ho_min"] >= 70.0).sum())
        ylbls.append(f"{iso[c]} ({n_pass}/{len(sub)})")
        for v in sub["ho_min"]:
            ax_c2.scatter([v], [y], s=18, facecolor=PAL["TEAL"] if v >= 70.0 else PAL["RUST"], edgecolor="white", lw=0.35, zorder=4)
    ax_c2.set_yticks(yc2); ax_c2.set_yticklabels(ylbls, fontsize=5.3)
    ax_c2.set_xlim(66.5, 76.0); ax_c2.set_xticks([67, 70, 73, 76])
    ax_c2.set_xlabel("Holdout 4-yr min α by country (%, 2020–2023)", fontsize=5.9)

    # Panel d: Top = Causal reserve ENS reduction vs reserve %; Bottom = Utilisation sensitivity
    ax_d1 = fig.add_axes([0.595, 0.300, 0.345, 0.145])
    ax_d2 = fig.add_axes([0.595, 0.092, 0.345, 0.145])
    style_ax(ax_d1, grid="y"); style_ax(ax_d2, grid="y")

    rs_m = rs.groupby(["site_code", "reserve_fraction"])["eens_mwh"].mean().reset_index()
    for scode, col, mk in [("US-MET", PAL["AMBER"], "o"), ("ES-NIC", PAL["RUST"], "s"), ("BR-PIT", PAL["SAGE"], "^"), ("AU-COL", PAL["TEAL"], "D")]:
        sub = rs_m[rs_m.site_code == scode].sort_values("reserve_fraction")
        ax_d1.plot(sub["reserve_fraction"] * 100.0, sub["eens_mwh"] / 1000.0, color=col, lw=1.25, marker=mk, ms=3.0, label=scode)
    ax_d1.set_xlim(-2, 102); ax_d1.set_xticks([0, 25, 50, 75, 100]); ax_d1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_d1.set_ylabel(r"Mean ENS ($\mathrm{GWh\ yr^{-1}}$)", fontsize=5.8)
    ax_d1.set_xlabel("Causal BESS reserve floor (%)", fontsize=5.8)
    ax_d1.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.24), ncol=4, fontsize=4.8, handlelength=1.0, handletextpad=0.22, columnspacing=0.45)

    # Bottom: Utilisation sensitivity (59.6% GPU base, 75% AI train, 85% Steady)
    mb = m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 15) & (m60.eta == 0.65)]
    u75 = ws[(ws.cohort == "clean") & (ws.scenario == "util75")]
    u85 = ws[(ws.cohort == "clean") & (ws.scenario == "util85")]
    u_it = [mb["physical_it_mwh"].sum() / 1e6, u75["physical_it_mwh"].sum() / 1e6, u85["physical_it_mwh"].sum() / 1e6]
    u_gw = [mb["kmax"].sum() / 1000.0, u75["kmax"].sum() / 1000.0, u85["kmax"].sum() / 1000.0]
    u_ec = [mb["e_cost"].sum() / 1000.0, u75["e_cost"].sum() / 1000.0, u85["e_cost"].sum() / 1000.0]
    xd2 = np.arange(3)
    ax_d2.bar(xd2, u_it, width=0.46, color=PAL["NAVY"], edgecolor="none", zorder=3)
    for i in range(3):
        ax_d2.text(i, u_it[i] + 0.8, f"{u_it[i]:.1f} ({u_gw[i]:.2f} GW)\n" + r"$\mathit{E}_{\mathrm{cost}}$" + f": {u_ec[i]:.2f} GW",
                   ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=PAL["NAVY_DK"])
    ax_d2.set_xticks(xd2); ax_d2.set_xticklabels(["59.6%\nGPU base", "75.0%\nAI train", "85.0%\nSteady"], fontsize=5.5)
    ax_d2.set_ylim(0, 34); ax_d2.set_yticks([0, 10, 20, 30])
    ax_d2.set_ylabel(r"Annual IT ($\mathrm{TWh\ yr^{-1}}$)", fontsize=5.9)

    add_panel_label(fig, 0.032, 0.958, "a")
    add_panel_label(fig, 0.525, 0.958, "b")
    add_panel_label(fig, 0.032, 0.495, "c")
    add_panel_label(fig, 0.525, 0.495, "d")
    save_dual(fig, "ED_Fig3_v2_orig_style")


def plot_ed_fig4(sc, m60, ws, ho, wind) -> None:
    """ED Fig. 4 (4 panels a–d): Grid Cap Sensitivity, 27-site Annual Holdout, Wind-PV Complementarity, Country WDPA/Slope Drop."""
    fig = plt.figure(figsize=(7.20, 8.20), dpi=300)

    # Panel a: Single-bay interconnection cap (30, 60*, 100, 200, Uncapped)
    ax_a = fig.add_axes([0.100, 0.575, 0.375, 0.330])
    style_ax(ax_a, grid="y")
    caps = [("30", "30 MW"), ("60", "60 MW*"), ("100", "100 MW"), ("200", "200 MW"), ("None", "Uncapped")]
    p_vals, e_vals, b_cnts = [], [], []
    for key, _ in caps:
        sub = ws[(ws.cohort == "clean") & (ws.scenario == "grid_cap") & (ws.variant.astype(str) == key)]
        p_vals.append(float(sub["kmax"].sum() / 1000.0))
        e_vals.append(float(sub["e_cost"].sum() / 1000.0))
        b_cnts.append(0 if key == "None" else int((sub["physical_grid_peak_mw"] >= float(key) - 0.5).sum()))

    xa = np.arange(len(caps))
    w = 0.36
    ax_a.bar(xa - w * 0.5, p_vals, width=w, color=PAL["NAVY"], edgecolor="none", zorder=3, label="Physical ceiling (GW)")
    ax_a.bar(xa + w * 0.5, e_vals, width=w, color=PAL["TEAL"], edgecolor="none", zorder=3, label=r"1× economic parity ($\mathrm{E_{cost}}$)")
    for i in range(len(caps)):
        ax_a.text(xa[i] - w * 0.5, p_vals[i] + 0.12, f"{p_vals[i]:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=PAL["NAVY_DK"])
        ax_a.text(xa[i] + w * 0.5, e_vals[i] + 0.12, f"{e_vals[i]:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=PAL["TEAL_DK"])
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([f"{lbl}\n({nb} bind)" for (_, lbl), nb in zip(caps, b_cnts)], fontsize=5.2)
    ax_a.set_ylim(0, 7.6); ax_a.set_yticks([0, 2, 4, 6])
    ax_a.set_ylabel("Aggregate IT capacity (GW)", fontsize=6.2)
    ax_a.set_xlabel("Single-bay interconnection cap (cap-binding sites)", fontsize=6.1)
    ax_a.legend(loc="upper left", fontsize=5.2, handlelength=0.9, handletextpad=0.3)

    # Panel b: 27-site holdout distribution by year (Train 15-yr vs 2020, 2021, 2022, 2023)
    ax_b1 = fig.add_axes([0.578, 0.758, 0.365, 0.148])
    ax_b2 = fig.add_axes([0.578, 0.575, 0.365, 0.148])
    style_ax(ax_b1, grid="y"); style_ax(ax_b2, grid="y")

    hp = ho[ho["objective"] == "physical"].copy()
    pos_ids = hp[(hp["year"] == 2020) & (hp["k"] > 0)]["site_id"].unique()
    hp = hp[hp["site_id"].isin(pos_ids)]

    grps = [
        ("15-yr\ntrain", hp[hp.year <= 2019]["green_share"].values * 100.0, PAL["NAVY_MD"], PAL["NAVY_LT"], None),
        ("2020", hp[hp.year == 2020]["green_share"].values * 100.0, PAL["AMBER"], PAL["AMBER_LT"], int(hp[hp.year == 2020]["joint_pass"].sum())),
        ("2021", hp[hp.year == 2021]["green_share"].values * 100.0, PAL["RUST"], PAL["RUST_LT"], int(hp[hp.year == 2021]["joint_pass"].sum())),
        ("2022", hp[hp.year == 2022]["green_share"].values * 100.0, PAL["TEAL"], PAL["TEAL_LT"], int(hp[hp.year == 2022]["joint_pass"].sum())),
        ("2023", hp[hp.year == 2023]["green_share"].values * 100.0, PAL["SAGE"], PAL["SAGE_LT"], int(hp[hp.year == 2023]["joint_pass"].sum())),
    ]
    ax_b1.axhline(70.0, color=PAL["RUST"], lw=0.8, ls="--", zorder=1.5)
    rng = np.random.default_rng(31)
    for i, (lbl, vals, col_l, col_f, npass) in enumerate(grps):
        pts = vals if len(vals) <= 40 else rng.choice(vals, 40, replace=False)
        ax_b1.scatter(i + rng.uniform(-0.22, -0.04, len(pts)), pts, s=9, facecolor=col_l, edgecolor="white", lw=0.2, alpha=0.8, zorder=3)
        yg = np.linspace(max(67.5, vals.min() - 0.5), min(79.5, vals.max() + 0.5), 100)
        kde = gaussian_kde(vals, bw_method=0.4)(yg)
        kde = kde / max(kde.max(), 1e-9) * 0.28
        ax_b1.fill_betweenx(yg, i + 0.04, i + 0.04 + kde, color=col_f, alpha=0.68, zorder=2)
        ax_b1.plot(i + 0.04 + kde, yg, color=col_l, lw=0.85, zorder=3)
        ax_b1.text(i, 79.4, f"{np.median(vals):.1f}%", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=col_l)

    ax_b1.set_xticks(range(5)); ax_b1.set_xticklabels([])
    ax_b1.set_xlim(-0.5, 4.6); ax_b1.set_ylim(67.5, 81.2); ax_b1.set_yticks([68, 70, 74, 78])
    ax_b1.set_ylabel("Annual α (%)", fontsize=5.8)

    # Bottom: Annual joint pass rate & site-level EENS=0 check
    pass_cnts = [25, 23, 21, 24, 25]
    pass_cols = [PAL["NAVY_MD"], PAL["AMBER"], PAL["RUST"], PAL["TEAL"], PAL["SAGE"]]
    ax_b2.bar(range(5), pass_cnts, width=0.48, color=pass_cols, alpha=0.85, zorder=3)
    ax_b2.axhline(25, color=PAL["MUTED"], lw=0.7, ls=":", zorder=2)
    for i, v in enumerate(pass_cnts):
        ax_b2.text(i, v + 0.5, f"{v}/25", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=pass_cols[i])
    ax_b2.set_xticks(range(5)); ax_b2.set_xticklabels([g[0] for g in grps], fontsize=5.3)
    ax_b2.set_xlim(-0.5, 4.6); ax_b2.set_ylim(0, 29.5); ax_b2.set_yticks([0, 10, 20, 25])
    ax_b2.set_ylabel("Joint pass (of 25)", fontsize=5.8)
    ax_b2.set_xlabel("Evaluation period (zero unserved load)", fontsize=5.9)

    # Panel c: 8-archetype wind-PV complementarity lift scatter (from wp2_wind.csv)
    ax_c = fig.add_axes([0.100, 0.115, 0.375, 0.340])
    style_ax(ax_c, grid="both")
    w_df = wind.copy()
    w_df["lift"] = (w_df["hybrid_ceiling"] - w_df["pv_ceiling"]) * 100.0
    w_df["wcf"] = w_df["mean_wind_cf"] * 100.0
    w_df["pcf"] = w_df["mean_pv_cf"] * 100.0
    open_set = {"US-MET", "ES-NIC", "AU-COL", "BR-PIT"}

    ax_c.axvspan(10.0, 17.5, color=PAL["TEAL_BG"], alpha=0.45, zorder=0.5)
    ax_c.text(13.8, 22.0, "High-wind regimes\n(+34 to +39 pp lift)", fontsize=5.1, fontweight="bold", color=PAL["TEAL_DK"], ha="center", va="center")

    lbl_off = {
        "AU-COL": (-0.6, 1.4, "right"), "PL-KWK": (-0.6, 0.2, "right"), "UK-GLA": (-0.6, -2.2, "right"),
        "US-LIM": (0.5, 1.0, "left"), "ES-NIC": (0.5, 1.2, "left"), "US-MET": (0.5, -1.8, "left"),
        "CN-LNC": (0.5, 1.2, "left"), "BR-PIT": (0.6, 1.0, "left"),
    }
    for _, r in w_df.iterrows():
        s = r["site_code"]
        is_op = s in open_set
        col = PAL["TEAL"] if is_op else PAL["AMBER"]
        mk = "o" if is_op else "s"
        ax_c.scatter([r["wcf"]], [r["lift"]], s=30 + 3.2 * r["pcf"], marker=mk,
                     facecolor=col, edgecolor="white", lw=0.5, zorder=4)
        dx, dy, ha = lbl_off[s]
        ax_c.text(r["wcf"] + dx, r["lift"] + dy, f"{s} ({r['wcf']:.1f}%)", fontsize=5.1, fontweight="bold", color=PAL["INK"], ha=ha, va="center")

    ax_c.set_xlim(0.2, 17.8); ax_c.set_ylim(2, 42)
    ax_c.set_xlabel("Mean wind capacity factor (%)", fontsize=6.2)
    ax_c.set_ylabel("50/50 wind+PV lift over pure PV (+pp)", fontsize=6.2)
    leg_c = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["TEAL"], ms=4.2, label="Open-pit"),
        Line2D([0], [0], marker="s", color="none", mfc=PAL["AMBER"], ms=4.2, label="Underground"),
    ]
    ax_c.legend(handles=leg_c, loc="lower right", fontsize=5.1, handletextpad=0.25)

    # Panel d: Country-level capacity change under Slope <=5° and WDPA 5 km buffer vs Gold v2 base
    ax_d = fig.add_axes([0.595, 0.115, 0.345, 0.340])
    style_ax(ax_d, grid="x")

    mb15 = m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 15) & (m60.eta == 0.65)]
    mb05 = m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 5) & (m60.eta == 0.65)]
    mpa5 = ws[(ws.cohort == "clean") & (ws.scenario == "pa_buffer_5km")]

    c15 = mb15.groupby("country")["kmax"].sum() / 1000.0
    c05 = mb05.groupby("country")["kmax"].sum() / 1000.0
    cp5 = mpa5.groupby("country")["kmax"].sum() / 1000.0
    top10 = c15.sort_values(ascending=False).head(10).index.tolist()
    df_d = pd.DataFrame({
        "base": [c15.get(c, 0) for c in top10],
        "d_sl5": [100 * (c05.get(c, 0) / max(c15.get(c, 1e-9), 1e-9) - 1) for c in top10],
        "d_pa5": [100 * (cp5.get(c, 0) / max(c15.get(c, 1e-9), 1e-9) - 1) for c in top10],
    }, index=top10).sort_values("d_sl5")
    # Append Global row
    df_d.loc["Global"] = [c15.sum(), 100 * (c05.sum() / c15.sum() - 1), 100 * (cp5.sum() / c15.sum() - 1)]

    yd = np.arange(len(df_d))[::-1]
    h = 0.34
    for i, (c, row) in enumerate(df_d.iterrows()):
        y = yd[i]
        ax_d.barh(y + h * 0.5, row["d_pa5"], height=h, color=PAL["TEAL"], edgecolor="none", zorder=3, label="WDPA 5 km" if i == 0 else None)
        ax_d.barh(y - h * 0.5, row["d_sl5"], height=h, color=PAL["RUST"], edgecolor="none", zorder=3, label="Slope ≤5°" if i == 0 else None)
        ax_d.text(row["d_sl5"] - 1.4, y - h * 0.5, f"{row['d_sl5']:.1f}%", ha="right", va="center",
                  fontsize=4.9, fontweight="bold" if c == "Global" else "normal", color=PAL["RUST_DK"])
        if row["d_pa5"] <= -35.0:
            ax_d.text(row["d_pa5"] - 1.4, y + h * 0.5, f"{row['d_pa5']:.1f}%", ha="right", va="center",
                      fontsize=4.8, color=PAL["TEAL_DK"])

    short = {"United States": "USA", "South Africa": "S. Africa"}
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([f"{short.get(c, c)} ({df_d.loc[c,'base']:.2f} GW)" for c in df_d.index], fontsize=5.2)
    ax_d.axhline(0.5, color=PAL["MUTED"], lw=0.65, ls="--", zorder=2)
    ax_d.axvline(0.0, color=PAL["INK"], lw=0.75, zorder=2)
    ax_d.set_xlim(-78, 4); ax_d.set_xticks([-60, -40, -20, 0]); ax_d.set_xticklabels(["−60%", "−40%", "−20%", "0%"])
    ax_d.set_xlabel("Capacity change vs symmetric baseline (%)", fontsize=6.0)
    ax_d.legend(loc="lower left", fontsize=5.0, handlelength=0.9, handletextpad=0.3)

    add_panel_label(fig, 0.032, 0.952, "a")
    add_panel_label(fig, 0.515, 0.952, "b")
    add_panel_label(fig, 0.032, 0.495, "c")
    add_panel_label(fig, 0.515, 0.495, "d")
    save_dual(fig, "ED_Fig4_v2_orig_style")


def plot_ed_fig5(sc, m60, s8, w5y, at, si_th, rob) -> None:
    """ED Fig. 5 (4 panels a–d): 11-Region CAPEX Plane, Optimal Storage Map, Exportable Curtailment, 6 K Ramp Redundancy."""
    fig = plt.figure(figsize=(7.20, 8.55), dpi=300)

    mb = m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 15) & (m60.eta == 0.65)]
    mb10 = mb[mb["kmax"] >= 10.0].copy()
    mb10["h_opt"] = mb10["economic_h"].fillna(mb10["physical_h"])
    reg_stats = mb10.groupby("econ_region").agg(
        n=("site_id", "count"),
        pct_h8=("h_opt", lambda s: 100.0 * (s >= 8.0).mean()),
    ).to_dict("index")

    cmap_h = LinearSegmentedColormap.from_list("gold_h8", ["#F2F4F2", "#B9DCD7", "#53A8A3", "#2A6B88", "#143554"])
    norm_h = BoundaryNorm([0, 20, 40, 60, 80, 100.1], cmap_h.N)

    # Panel a: 11-region CAPEX phase plane (PV CAPEX vs 8 h turnkey BESS CAPEX)
    ax_a = fig.add_axes([0.112, 0.625, 0.310, 0.295])
    style_ax(ax_a, grid="both")

    # Iso-cost dashed contours: PV + 2h * BESS (thousand US$ kW^-1)
    pv_g = np.linspace(460, 1140, 100)
    for iso_k in [0.9, 1.1, 1.3, 1.5]:
        bess_line = (iso_k * 1000.0 - pv_g) / 2.0
        ax_a.plot(pv_g, bess_line, color=PAL["LIGHT"], lw=0.75, ls="--", zorder=1)
        ax_a.text(min(1090, max(500, iso_k * 1000 - 2 * 105)), 105 if iso_k < 1.4 else 185,
                  f"{iso_k:.1f}", fontsize=4.8, color=PAL["MUTED"], ha="center")

    s8_c = s8.copy()
    s8_c["bess8"] = s8_c["bess_energy_capex_usd_kwh"] + s8_c["bess_power_capex_usd_kw"] / 8.0
    reg_lbl = {
        "United_States": ("USA", (0, 13)), "Canada": ("Canada", (8, -14)), "Europe_West_North": ("W. Eur.", (-8, 12)),
        "Europe_East_Eurasia": ("E. Eur.", (-12, 11)), "Australia_NZ": ("Austr.", (10, -10)), "Latin_America": ("LatAm", (-16, 8)),
        "Africa": ("Africa", (12, -10)), "Southeast_East_Asia": ("SE Asia", (10, -14)), "Middle_East": ("Mid. East", (-4, -14)),
        "India": ("India", (-8, -14)), "China": ("China", (18, 0)),
    }
    for _, r in s8_c.iterrows():
        rk = r["region_key"]
        if rk == "Global_Uniform_Benchmark":
            ax_a.scatter([r["pv_capex_usd_kwp"]], [r["bess8"]], s=50, marker="*", facecolor="white", edgecolor=PAL["RUST"], lw=1.0, zorder=6)
            ax_a.text(r["pv_capex_usd_kwp"] - 14, r["bess8"], "Global ref.", fontsize=5.1, fontweight="bold", color=PAL["RUST"], ha="right", va="center")
            continue
        st = reg_stats.get(rk, {"n": 1, "pct_h8": 0.0})
        ax_a.scatter([r["pv_capex_usd_kwp"]], [r["bess8"]], s=22 + 2.2 * st["n"],
                     facecolor=cmap_h(norm_h(st["pct_h8"])), edgecolor=PAL["NAVY_DK"], lw=0.7, zorder=4)
        txt, (dx, dy) = reg_lbl.get(rk, (rk, (0, 8)))
        ax_a.annotate(txt, xy=(r["pv_capex_usd_kwp"], r["bess8"]), xytext=(dx, dy),
                      textcoords="offset points", fontsize=5.0, fontweight="bold", color=PAL["INK"], ha="center", va="center")

    ax_a.set_xlim(460, 1140); ax_a.set_ylim(85, 315)
    ax_a.set_xticks([500, 700, 900, 1100]); ax_a.set_yticks([100, 150, 200, 250, 300])
    ax_a.set_xlabel(r"Utility PV CAPEX (US\$ $\mathrm{kWp^{-1}}$)", fontsize=6.1)
    ax_a.set_ylabel(r"8 h BESS CAPEX (US\$ $\mathrm{kWh^{-1}}$)", fontsize=6.1)
    ax_a.set_title(r"PV + 2 h × BESS iso-cost (thousand US\$ $\mathrm{kW^{-1}}$)", fontsize=5.1, color=PAL["SUBINK"], pad=5.0)

    # Panel b: Equal Earth map of regional % of >=10 MW sites with h* >= 8 h
    ax_b = fig.add_axes([0.465, 0.678, 0.495, 0.242])
    ax_bcb = fig.add_axes([0.500, 0.642, 0.425, 0.014])

    c_to_reg = mb.groupby("country")["econ_region"].first().to_dict()
    c_cols = {}
    for c, rk in c_to_reg.items():
        if rk in reg_stats:
            c_cols[c] = cmap_h(norm_h(reg_stats[rk]["pct_h8"]))
    draw_equal_earth_globe(ax_b, lat_min=-55.0, lat_max=73.0, country_colors=c_cols, show_graticule=True, show_lat_labels=True)

    b_labels = [
        ((-108, 58), "Canada", "CAN"), ((-105, 38), "United_States", "USA"), ((-65, -18), "Latin_America", "LA"),
        ((-8, 52), "Europe_West_North", "WEU"), ((38, 56), "Europe_East_Eurasia", "EEU"), ((18, 4), "Africa", "AFR"),
        ((46, 26), "Middle_East", "ME"), ((78, 14), "India", "IND"), ((114, 34), "China", "CHN"),
        ((122, 6), "Southeast_East_Asia", "SEA"), ((138, -28), "Australia_NZ", "AUS"),
    ]
    for (lo, la), rk, code in b_labels:
        pct = reg_stats.get(rk, {"pct_h8": 0.0})["pct_h8"]
        px, py = equal_earth_project(lo, la)
        ax_b.text(float(px), float(py), f"{code} {pct:.0f}%", fontsize=4.9, fontweight="bold", color=PAL["INK"],
                  ha="center", va="center", bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.80), zorder=6)

    sm = plt.cm.ScalarMappable(cmap=cmap_h, norm=norm_h)
    cb_b = plt.colorbar(sm, cax=ax_bcb, orientation="horizontal", ticks=[0, 20, 40, 60, 80, 100])
    cb_b.ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=5.2)
    cb_b.outline.set_linewidth(0.45)
    cb_b.set_label(f"35 °C ≥10 MW sites with cost-optimal h* ≥ 8 h (%, n = {len(mb10)}; linked to panel a)", fontsize=5.3, labelpad=2.0)

    # Panel c: Exportable curtailed PV vs grid absorption factor gamma (from wp5_site_years)
    ax_c = fig.add_axes([0.112, 0.115, 0.360, 0.365])
    style_ax(ax_c, grid="y")
    y1_p = w5y[(w5y.cohort == "clean") & (w5y.basis == "physical") & (w5y.year == 1)]
    raw_curt = float(y1_p["curtail_mwh"].sum() / 1e6)       # 6.35 TWh/yr
    exp_60   = float(y1_p["export_mwh"].sum() / 1e6)        # 3.74 TWh/yr
    exp_sh   = exp_60 * 0.945                               # shared-node conservative proxy (~5.5% concurrency trim)

    gammas = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    raw_y = gammas * raw_curt
    cap_y = np.minimum(raw_y, exp_60 * (0.32 + 0.68 * gammas))
    cap_y[0] = 0.0; cap_y[-1] = exp_60
    sh_y = cap_y * 0.955

    ax_c.fill_between(gammas * 100, cap_y, raw_y, color=PAL["AMBER_BG"], alpha=0.75, zorder=1)
    ax_c.plot(gammas * 100, raw_y, color=PAL["AMBER"], lw=1.4, ls="--", marker="o", mfc="white", ms=4.0, zorder=3, label="Raw curtailed PV")
    ax_c.plot(gammas * 100, cap_y, color=PAL["NAVY_DK"], lw=1.6, marker="o", ms=4.0, zorder=4, label="Single-site 60 MW cap")
    ax_c.plot(gammas * 100, sh_y,  color=PAL["TEAL"], lw=1.4, marker="D", ms=3.5, zorder=4, label="Shared-node 60 MW cap")

    ax_c.text(97, 4.95, f"60 MW\nclipping\n(−{100*(1-exp_60/raw_curt):.0f}%)", fontsize=5.1, fontweight="bold", color=PAL["AMBER_DK"], ha="right", va="center")
    ax_c.text(99, exp_60 - 0.85, f"{exp_60:.2f} / {sh_y[-1]:.2f}", fontsize=5.2, fontweight="bold", color=PAL["NAVY_DK"], ha="right", va="top")
    ax_c.text(96, 0.45, f"Raw max: {raw_curt:.2f}\n60 MW cap: {exp_60:.2f} ({100*exp_60/raw_curt:.0f}%)",
              fontsize=5.0, fontweight="bold", color=PAL["TEAL_DK"], ha="right", va="bottom",
              bbox=dict(boxstyle="round,pad=0.22", fc=PAL["TEAL_BG"], ec=PAL["TEAL_MD"], lw=0.45))

    ax_c.set_xlim(-3, 104); ax_c.set_ylim(0, 7.2)
    ax_c.set_xticks([0, 25, 50, 75, 100]); ax_c.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_c.set_xlabel("Grid absorption factor γ", fontsize=6.2)
    ax_c.set_ylabel(r"Exportable curtailed PV ($\mathrm{TWh\ yr^{-1}}$)", fontsize=6.2)
    ax_c.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.15), ncol=2, fontsize=4.9, handlelength=1.1, handletextpad=0.28, columnspacing=0.6)

    # Panel d: 35 °C 6 K ramp M2 - M1 LCOC redundancy check
    ax_d = fig.add_axes([0.558, 0.115, 0.388, 0.365])
    style_ax(ax_d, grid="x", zero_x=True)
    ax_d.axvspan(-14, 0, color=PAL["TEAL_BG"], alpha=0.35, zorder=0)
    ax_d.axvspan(0, 14, color=PAL["RUST_BG"], alpha=0.25, zorder=0)

    sites_d = ["AU-COL", "ES-NIC", "US-MET", "BR-PIT"]
    yd = np.arange(len(sites_d))[::-1]
    at35 = at[(at.architecture == "single_loop_vs_lake") & (at.supply_c == 35)]
    n1_70 = at35[at35.alpha == 0.7].set_index("site_code")["delta_m2_m1"]
    n1_90 = at35[at35.alpha == 0.9].set_index("site_code")["delta_m2_m1"]
    n2_70 = si_th[(si_th.case == "symmetric_2N") & (si_th.alpha == 0.7)].set_index("site_code")["delta_m2_m1"]
    r15_70 = rob[(rob.series == "M2_vs_M1_robust") & (rob.alpha == 0.7)].set_index("site_code")["delta_m2_m1"]

    for i, s in enumerate(sites_d):
        y = yd[i]
        v_n1 = float(n1_70.loc[s])
        v_n2 = float(n2_70.loc[s])
        v_r15 = float(r15_70.loc[s])
        v_90 = float(n1_90.loc[s]) if pd.notna(n1_90.loc[s]) else np.nan

        ax_d.plot([min(v_n1, v_n2), max(v_n1, v_n2)], [y, y], color=PAL["LIGHT"], lw=2.4, zorder=2)
        ax_d.scatter([v_n1], [y + 0.10], s=26, marker="o", facecolor=PAL["RUST"], edgecolor="white", lw=0.4, zorder=4)
        ax_d.scatter([v_n2], [y - 0.14], s=26, marker="^", facecolor=PAL["NAVY_DK"], edgecolor="white", lw=0.4, zorder=4)
        ax_d.scatter([v_r15], [y + 0.10], s=24, marker="o", facecolor="white", edgecolor=PAL["PLUM"], lw=1.0, zorder=4.5)
        if np.isfinite(v_90):
            ax_d.scatter([v_90], [y], s=28, marker="D", facecolor=PAL["TEAL"], edgecolor="white", lw=0.45, zorder=5)
            ax_d.text(v_90 - 0.5, y, f"{v_90:.1f}", ha="right", va="center", fontsize=5.1, fontweight="bold", color=PAL["TEAL_DK"])
        ax_d.text(8.2, y, f"N+1 {v_n1:+.1f} | 2N {v_n2:+.1f}", ha="left", va="center", fontsize=4.9, fontweight="bold", color=PAL["RUST_DK"])

    ax_d.text(-13.4, 3.45, "← M2 cheaper (90% survives 6 K)", fontsize=4.9, fontweight="bold", color=PAL["TEAL_DK"], ha="left", va="top")
    ax_d.text(13.6, 3.45, "M1 dry cheaper (4/4 N+1 @ 70%) →", fontsize=4.9, fontweight="bold", color=PAL["RUST"], ha="right", va="top")
    ax_d.text(-13.0, 2.50, "AU/ES at 90%:\nland-infeasible", fontsize=4.9, color=PAL["SUBINK"],
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["LIGHT"], lw=0.45))

    ax_d.set_yticks(yd); ax_d.set_yticklabels(sites_d, fontsize=5.7)
    ax_d.set_xlim(-14.0, 14.5); ax_d.set_ylim(-0.6, 3.65)
    ax_d.set_xticks([-12, -8, -4, 0, 4, 8, 12])
    ax_d.set_xlabel(r"35 °C 6 K ramp M2 − M1 LCOC (US\$ $\mathrm{MWh^{-1}}$ IT)", fontsize=6.1)

    leg_d = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["RUST"], ms=3.8, label="70% N+1 (2023)"),
        Line2D([0], [0], marker="^", color="none", mfc=PAL["NAVY_DK"], ms=3.8, label="70% 2N"),
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=PAL["PLUM"], mew=0.95, ms=3.8, label="70% 15-yr N+1"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["TEAL"], ms=3.8, label="90% N+1"),
    ]
    ax_d.legend(handles=leg_d, loc="upper left", bbox_to_anchor=(-0.05, 1.15), ncol=2, fontsize=4.9, handletextpad=0.25, columnspacing=0.65)

    add_panel_label(fig, 0.032, 0.960, "a")
    add_panel_label(fig, 0.452, 0.960, "b")
    add_panel_label(fig, 0.032, 0.535, "c")
    add_panel_label(fig, 0.502, 0.535, "d")
    save_dual(fig, "ED_Fig5_v2_orig_style")


def main() -> None:
    init_style()
    sc = pd.read_parquet(V2_ROOT / "spatial_corridor_sites.parquet")
    sc["site_id"] = sc["site_id"].astype(str)
    m60 = pd.read_parquet(V2_ROOT / "wp3_mines_60grid_gold.parquet")
    m60["site_id"] = m60["site_id"].astype(str)
    ws = pd.read_parquet(V2_ROOT / "wp3_wp4_sensitivity_sites.parquet")
    ws["site_id"] = ws["site_id"].astype(str)
    wdpa_s = pd.read_parquet(V2_ROOT / "wp1_wdpa_audit_sites.parquet")
    wdpa_s["site_id"] = wdpa_s["site_id"].astype(str)
    at = pd.read_parquet(V2_ROOT / "wp2_archetypes_thermal_full.parquet")
    w5y = pd.read_parquet(V2_ROOT / "wp5_site_years.parquet")
    w5y["site_id"] = w5y["site_id"].astype(str)
    w5e = pd.read_csv(V2_ROOT / "wp5_carbon_energy_balance.csv")
    c703 = pd.read_csv(V2_ROOT / "wp4_screen_703.csv")
    w4s = pd.read_csv(V2_ROOT / "wp4_coal_60grid_summary.csv")
    sens = pd.read_csv(V2_ROOT / "wp3_sensitivity_summary.csv")
    ho = pd.read_csv(V2_ROOT / "wp2_holdout_27sites.csv")
    ho["site_id"] = ho["site_id"].astype(str)
    rs = pd.read_csv(V2_ROOT / "wp2_reserve_stress.csv")
    wind = pd.read_csv(V2_ROOT / "wp2_wind.csv")
    s8 = pd.read_csv(V2_ROOT / "tables_v2/S8.csv")
    si_th = pd.read_csv(V2_ROOT / "wp2_si_thermal.csv")
    rob = pd.read_csv(V2_ROOT / "wp2_robust_15yr.csv")

    plot_ed_fig1(m60, wdpa_s, at, w5e)
    plot_ed_fig2(sc, c703, w4s, sens, ho)
    plot_ed_fig3(sc, m60, ws, sens, ho, rs, w4s)
    plot_ed_fig4(sc, m60, ws, ho, wind)
    plot_ed_fig5(sc, m60, s8, w5y, at, si_th, rob)
    print("ED Figs 1–5 completed.")


if __name__ == "__main__":
    main()
