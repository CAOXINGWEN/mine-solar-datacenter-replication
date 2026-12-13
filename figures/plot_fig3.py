#!/usr/bin/env python3
"""Fig3 plotting routines for the Gold v2 baseline."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

from style import (
    V2_ROOT, PAL, init_style, style_ax, add_panel_label, save_dual,
)


def main() -> None:
    init_style()

    # Load v2 datasets
    slc = pd.read_csv(V2_ROOT / "figure_inputs/standard_lake_climate.csv")
    ev = pd.read_csv(V2_ROOT / "wp2_evap_sensitivity.csv")
    at = pd.read_parquet(V2_ROOT / "wp2_archetypes_thermal_full.parquet")
    h19 = pd.read_csv(V2_ROOT / "wp2_continuous_hydrology_19yr.csv")
    si_th = pd.read_csv(V2_ROOT / "wp2_si_thermal.csv")
    rob = pd.read_csv(V2_ROOT / "wp2_robust_15yr.csv")
    ge = pd.read_csv(V2_ROOT / "figure_inputs/ground_envelope.csv")
    ut = pd.read_csv(V2_ROOT / "wp2_underground_thermal.csv")
    fs = pd.read_csv(V2_ROOT / "wp2_high_alpha_fine_scan.csv")

    fig = plt.figure(figsize=(7.20, 9.05), dpi=300)

    # =========================================================================
    # PANEL a: Latitudinal Zonal Regime Stacked Area + Top Grid Histogram
    # =========================================================================
    ax_a_top = fig.add_axes([0.092, 0.892, 0.258, 0.032])
    ax_a     = fig.add_axes([0.092, 0.782, 0.258, 0.102])

    c_slc = slc[slc["hydro"] == "central"].copy()
    c_slc["regime"] = np.where(c_slc["ice_hours"] > 0, "freeze",
                      np.where(c_slc["trim_hours"] > 0, "trim", "zero"))
    n_tot = len(c_slc)
    pct_z = 100.0 * (c_slc["regime"] == "zero").sum() / n_tot
    pct_t = 100.0 * (c_slc["regime"] == "trim").sum() / n_tot
    pct_f = 100.0 * (c_slc["regime"] == "freeze").sum() / n_tot

    lat_edges = np.arange(-45, 70, 5)
    lat_mids = lat_edges[:-1] + 2.5
    cnt_z, _ = np.histogram(c_slc.loc[c_slc["regime"] == "zero", "lat"], bins=lat_edges)
    cnt_t, _ = np.histogram(c_slc.loc[c_slc["regime"] == "trim", "lat"], bins=lat_edges)
    cnt_f, _ = np.histogram(c_slc.loc[c_slc["regime"] == "freeze", "lat"], bins=lat_edges)
    cnt_all = cnt_z + cnt_t + cnt_f
    valid = cnt_all > 0
    lm = lat_mids[valid]
    pz = 100.0 * cnt_z[valid] / cnt_all[valid]
    pt = 100.0 * cnt_t[valid] / cnt_all[valid]
    pf = 100.0 * cnt_f[valid] / cnt_all[valid]

    # Top grid count histogram
    ax_a_top.bar(lat_mids, cnt_z, width=4.0, color=PAL["TEAL"], edgecolor="none", zorder=2)
    ax_a_top.bar(lat_mids, cnt_t, bottom=cnt_z, width=4.0, color=PAL["AMBER"], edgecolor="none", zorder=2)
    ax_a_top.bar(lat_mids, cnt_f, bottom=cnt_z + cnt_t, width=4.0, color=PAL["NAVY_LT"], edgecolor="none", zorder=2)
    ax_a_top.set_xlim(-44, 64)
    ax_a_top.set_ylim(0, max(cnt_all.max() * 1.15, 110))
    ax_a_top.set_yticks([0, 100])
    ax_a_top.set_xticks([])
    ax_a_top.set_ylabel("Grids", fontsize=5.4, labelpad=2.0)
    ax_a_top.tick_params(axis="y", labelsize=5.2)
    style_ax(ax_a_top, grid=None)
    ax_a_top.spines["bottom"].set_linewidth(0.5)

    # Stacked zonal regime area
    ax_a.fill_between(lm, 0, pz, color=PAL["TEAL"], alpha=0.88, zorder=2)
    ax_a.fill_between(lm, pz, pz + pt, color=PAL["AMBER"], alpha=0.86, zorder=2)
    ax_a.fill_between(lm, pz + pt, 100.0, color=PAL["NAVY_LT"], alpha=0.88, zorder=2)
    ax_a.plot(lm, pz, color="white", lw=0.65, zorder=3)
    ax_a.plot(lm, pz + pt, color="white", lw=0.65, zorder=3)

    # 4 pit-lake archetype latitude markers
    arch_lats = [
        ("AU-COL", -33.15, 86, "left", 2.0),
        ("BR-PIT", -19.95, 58, "left", 2.0),
        ("US-MET",  33.42, 86, "right", -2.0),
        ("ES-NIC",  37.95, 22, "left", 2.5),
    ]
    for nm, la, yv, ha, dx in arch_lats:
        ax_a.axvline(la, color="white", lw=0.6, ls="--", alpha=0.85, zorder=3.5)
        ax_a.scatter([la], [yv], s=22, marker="D", facecolor=PAL["NAVY_DK"], edgecolor="white", lw=0.6, zorder=5)
        ax_a.text(la + dx, yv, nm, fontsize=5.1, fontweight="bold", color=PAL["INK"],
                  ha=ha, va="center", bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78), zorder=6)

    ax_a.set_xlim(-44, 64)
    ax_a.set_ylim(0, 100)
    ax_a.set_xticks([-40, -20, 0, 20, 40, 60])
    ax_a.set_xticklabels(["40°S", "20°S", "0°", "20°N", "40°N", "60°N"], fontsize=5.5)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Zonal regime (%)", fontsize=6.3)
    ax_a.set_xlabel("Latitude (1,242 weather grids)", fontsize=6.2)
    style_ax(ax_a, grid=None)

    leg_a = [
        Patch(facecolor=PAL["TEAL"], edgecolor="none", label=f"Zero-trim ({pct_z:.0f}%)"),
        Patch(facecolor=PAL["AMBER"], edgecolor="none", label=f"Trim ({pct_t:.0f}%)"),
        Patch(facecolor=PAL["NAVY_LT"], edgecolor="none", label=f"Freeze ({pct_f:.0f}%)"),
    ]
    ax_a_top.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(-0.08, 1.80),
                    ncol=3, fontsize=5.1, handlelength=0.85, handletextpad=0.25, columnspacing=0.55)

    # =========================================================================
    # PANEL b: Pit-Lake Water Balance (2023) + Bottom ΔM % Mini-Bars
    # =========================================================================
    ax_b1 = fig.add_axes([0.440, 0.836, 0.200, 0.088])
    ax_b2 = fig.add_axes([0.440, 0.782, 0.200, 0.042])

    ev1 = ev[ev["evap_factor"] == 1.0].set_index("site_code")
    sites_b = ["AU-COL", "BR-PIT", "ES-NIC", "US-MET"]
    short_b = ["AU", "BR", "ES", "US"]
    xb = np.arange(len(sites_b))

    nat_def = np.array([float(ev1.loc[s, "natural_deficit_m3"]) / 1e6 for s in sites_b])
    inc_mk  = np.array([float(ev1.loc[s, "incremental_makeup_m3"]) / 1e6 for s in sites_b])
    rain    = np.array([float(ev1.loc[s, "direct_rain_m3"]) / 1e6 for s in sites_b])
    nat_ev  = np.array([float(ev1.loc[s, "natural_evap_m3"]) / 1e6 for s in sites_b])
    dm_pct  = np.array([float(ev1.loc[s, "increment_share"]) * 100.0 for s in sites_b])

    ax_b1.bar(xb, nat_def, width=0.52, color=PAL["NAVY"], edgecolor="none", zorder=3)
    ax_b1.bar(xb, inc_mk, bottom=nat_def, width=0.52, color=PAL["AMBER"], edgecolor="none", zorder=3)
    ax_b1.bar(xb, rain, bottom=nat_def + inc_mk, width=0.52, color=PAL["NAVY_BG"], edgecolor=PAL["NAVY_LT"], lw=0.6, zorder=2.5)
    # Triangle marker showing natural evap level (0-m deficit threshold)
    ax_b1.scatter(xb, nat_ev, s=22, marker="^", facecolor="white", edgecolor=PAL["TEAL"], lw=0.95, zorder=5)
    ax_b1.set_xlim(-0.55, 3.55)
    ax_b1.set_ylim(0, 4.15)
    ax_b1.set_yticks([0, 2, 4])
    ax_b1.set_xticks([])
    ax_b1.set_ylabel(r"Flux ($10^6\ \mathrm{m^3\ yr^{-1}}$)", fontsize=5.8)
    style_ax(ax_b1, grid="y")

    ax_b2.bar(xb, dm_pct, width=0.52, color=PAL["TEAL"], edgecolor="none", zorder=3)
    for i, v in enumerate(dm_pct):
        ax_b2.text(xb[i], v + 1.0, f"{v:.1f}%", ha="center", va="bottom",
                   fontsize=5.2, fontweight="bold", color=PAL["TEAL_DK"])
    ax_b2.set_xlim(-0.55, 3.55)
    ax_b2.set_ylim(0, 19.5)
    ax_b2.set_yticks([0, 10, 20])
    ax_b2.set_xticks(xb)
    ax_b2.set_xticklabels(short_b, fontsize=5.8)
    ax_b2.set_ylabel("ΔM %", fontsize=5.8)
    ax_b2.set_xlabel("Pit-lake site", fontsize=6.2)
    style_ax(ax_b2, grid="y")

    leg_b = [
        Patch(facecolor=PAL["NAVY"], edgecolor="none", label="Ambient deficit"),
        Patch(facecolor=PAL["AMBER"], edgecolor="none", label="Forced ΔM"),
        Patch(facecolor=PAL["NAVY_BG"], edgecolor=PAL["NAVY_LT"], lw=0.6, label="Direct rain"),
        Line2D([0], [0], marker="^", color="none", mfc="white", mec=PAL["TEAL"], mew=0.9, ms=4.0, label="Natural evap."),
    ]
    ax_b1.legend(handles=leg_b, loc="upper left", bbox_to_anchor=(-0.22, 1.38),
                 ncol=2, fontsize=4.9, handlelength=0.85, handletextpad=0.25, columnspacing=0.55, labelspacing=0.18)

    # =========================================================================
    # PANEL c: Cooling Architecture LCOC Contrast (2023, alpha = 70%)
    # =========================================================================
    ax_c = fig.add_axes([0.728, 0.782, 0.225, 0.142])
    style_ax(ax_c, grid="y")

    sites_c = ["AU-COL", "ES-NIC", "US-MET", "BR-PIT"]
    short_c = ["AU", "ES", "US", "BR"]
    xc = np.arange(len(sites_c))
    at70 = at[at["alpha"] == 0.7]

    for i, s in enumerate(sites_c):
        r14 = at70[(at70["site_code"] == s) & (at70["architecture"] == "chilled14_vs_mixed_lake")].iloc[0]
        rdu = at70[(at70["site_code"] == s) & (at70["architecture"] == "75_25_dual_dry_35_20")].iloc[0]
        rsg = at70[(at70["site_code"] == s) & (at70["architecture"] == "single_loop_vs_lake") & (at70["supply_c"] == 35)].iloc[0]

        v14 = float(r14["m1_lcoc"]) if pd.notna(r14["m1_lcoc"]) else np.nan
        vdu = float(rdu["m1_lcoc"])
        vsg = float(rsg["m1_lcoc"])
        vm2 = float(rsg["m2_lcoc"])

        if np.isfinite(v14):
            ax_c.plot([i - 0.14, i - 0.14], [vsg, v14], color=PAL["LIGHT"], lw=1.6, zorder=1.8)
            ax_c.scatter([i - 0.14], [v14], s=22, marker="s", facecolor=PAL["MUTED"], edgecolor="white", lw=0.4, zorder=4)
            ax_c.text(i - 0.14, v14 + 3.0, f"{vsg - v14:.0f}", ha="center", va="bottom",
                      fontsize=5.3, fontweight="bold", color=PAL["TEAL_DK"])
        else:
            ax_c.text(i - 0.14, vdu + 6.5, "14°\nn/a", ha="center", va="bottom", fontsize=4.8, color=PAL["MUTED"])

        ax_c.scatter([i - 0.14], [vdu], s=22, marker="^", facecolor=PAL["NAVY_MD"], edgecolor="white", lw=0.4, zorder=4.2)
        ax_c.scatter([i - 0.14], [vsg], s=24, marker="o", facecolor=PAL["TEAL"], edgecolor="white", lw=0.4, zorder=4.5)
        ax_c.scatter([i + 0.16], [vm2], s=24, marker="o", facecolor=PAL["RUST"], edgecolor="white", lw=0.4, zorder=4.5)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(short_c, fontsize=5.8)
    ax_c.set_xlim(-0.55, 3.55)
    ax_c.set_ylim(174, 252)
    ax_c.set_yticks([180, 200, 220, 240])
    ax_c.set_ylabel(r"LCOC (US\$ $\mathrm{MWh^{-1}}$)", fontsize=6.2)
    ax_c.set_xlabel("Architecture contrast", fontsize=6.2)

    leg_c = [
        Line2D([0], [0], marker="s", color="none", mfc=PAL["MUTED"], ms=3.8, label="14 °C M1"),
        Line2D([0], [0], marker="^", color="none", mfc=PAL["NAVY_MD"], ms=3.8, label="Dual 35 °C"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["TEAL"], ms=3.8, label="Single 35 °C"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["RUST"], ms=3.8, label="35 °C M2 (1×)"),
    ]
    ax_c.legend(handles=leg_c, loc="upper left", bbox_to_anchor=(-0.20, 1.24),
                ncol=2, fontsize=4.9, handletextpad=0.22, columnspacing=0.55, labelspacing=0.18)

    # =========================================================================
    # PANEL d: 3-Column Diverging 35 °C M2 − M1 LCOC Differential at alpha = 70%
    # =========================================================================
    ax_d1 = fig.add_axes([0.092, 0.578, 0.260, 0.118])
    ax_d2 = fig.add_axes([0.390, 0.578, 0.260, 0.118])
    ax_d3 = fig.add_axes([0.688, 0.578, 0.265, 0.118])

    sites_d = ["AU-COL", "ES-NIC", "US-MET", "BR-PIT"]
    yd = np.arange(len(sites_d))[::-1]

    # Pre-index data for Panel d
    si_2n = si_th[(si_th["case"] == "symmetric_2N") & (si_th["alpha"] == 0.7)].set_index("site_code")["delta_m2_m1"]
    si_10 = si_th[(si_th["case"] == "14C_10C_deep_upper_bound") & (si_th["alpha"] == 0.7)].set_index("site_code")["delta_m2_m1"]
    rob70 = rob[(rob["series"] == "M2_vs_M1_robust") & (rob["alpha"] == 0.7)].set_index("site_code")["delta_m2_m1"]
    ev_grp = ev.groupby("site_code")

    for ax_di, title, xl, xr in [
        (ax_d1, "2N & 10 °C deep sensitivity (α = 70%)", -19, 8),
        (ax_d2, "100% dry backup N+1 (2023 all >0)", -6, 16.5),
        (ax_d3, "19-yr climate density (100% backup)", -4, 14),
    ]:
        style_ax(ax_di, grid="x", zero_x=True)
        ax_di.axvspan(xl, 0, color=PAL["TEAL_BG"], alpha=0.35, zorder=0)
        ax_di.axvspan(0, xr, color=PAL["RUST_BG"], alpha=0.25, zorder=0)
        ax_di.set_xlim(xl, xr)
        ax_di.set_ylim(-0.65, 3.65)
        ax_di.set_yticks(yd)
        ax_di.set_yticklabels(sites_d if ax_di is ax_d1 else [], fontsize=5.8)
        ax_di.set_title(title, fontsize=5.6, fontweight="bold", color=PAL["INK"], pad=3.5)

    ax_d3.text(-3.9, 4.6, "← M2 cheaper", fontsize=4.9, fontweight="bold", color=PAL["TEAL_DK"], ha="left", va="top")
    ax_d3.text(12.1, 4.6, "M1 dry cheaper →", fontsize=4.9, fontweight="bold", color=PAL["RUST"], ha="right", va="top")

    # Col 1: Symmetric 2N (bar) + 10 °C hypolimnion vs 14 °C M1 (teal triangle)
    for i, s in enumerate(sites_d):
        y = yd[i]
        v2n = float(si_2n.loc[s])
        v10 = float(si_10.loc[s]) if pd.notna(si_10.loc[s]) else np.nan
        col2n = PAL["TEAL"] if v2n < 0 else PAL["AMBER"]
        ax_d1.barh(y + 0.14, v2n, height=0.26, color=col2n, edgecolor="none", zorder=3)
        ax_d1.text(v2n + (0.45 if v2n >= 0 else -0.45), y + 0.14, f"{v2n:+.1f}",
                   ha="left" if v2n >= 0 else "right", va="center", fontsize=5.0, fontweight="bold", color=col2n)
        if np.isfinite(v10):
            ax_d1.plot([0, v10], [y - 0.18, y - 0.18], color=PAL["TEAL_MD"], lw=0.95, ls=":", zorder=2.5)
            ax_d1.scatter([v10], [y - 0.18], s=20, marker="^", facecolor=PAL["TEAL_DK"], edgecolor="white", lw=0.35, zorder=4)
            ax_d1.text(v10, y - 0.34, f"{v10:.1f}", ha="center", va="top", fontsize=4.7, fontweight="bold", color=PAL["TEAL_DK"])

    # Col 2: N+1 Incremental water (evap 0.8-1.2x band), 15-yr robust N+1, and full-water annotation
    for i, s in enumerate(sites_d):
        y = yd[i]
        g = ev_grp.get_group(s)
        d_lo, d_hi = float(g["delta_inc"].min()), float(g["delta_inc"].max())
        d_mid = float(g[g["evap_factor"] == 1.0]["delta_inc"].iloc[0])
        f_lo, f_hi = float(g["delta_full"].min()), float(g["delta_full"].max())
        r15 = float(rob70.loc[s])

        # Incremental water 2023 bar + evap range whisker
        ax_d2.barh(y + 0.15, d_mid, height=0.25, color=PAL["RUST"], edgecolor="none", zorder=3)
        ax_d2.plot([d_lo, d_hi], [y + 0.15, y + 0.15], color=PAL["NAVY_DK"], lw=1.4, zorder=4)
        # 15-yr robust N+1 bar
        col_r = PAL["TEAL"] if r15 < 0 else PAL["PLUM"]
        ax_d2.barh(y - 0.15, r15, height=0.24, color=col_r, edgecolor="none", alpha=0.85, zorder=3)
        ax_d2.text(max(d_hi, r15) + 0.45, y + 0.02, f"+{d_lo:.1f} to +{d_hi:.1f}\nFull +{f_lo:.0f} to +{f_hi:.0f}",
                   ha="left", va="center", fontsize=4.7, fontweight="bold", color=PAL["RUST_DK"])

    # Col 3: 19-yr continuous hydrology KDE + IQR + jitter dots (delta_inc)
    x_kde = np.linspace(-2, 10, 180)
    rng3 = np.random.default_rng(7)
    for i, s in enumerate(sites_d):
        y = yd[i]
        sub = h19[(h19["site_code"] == s) & (h19["land_feasible_both"] == True)]["delta_inc"].values
        kde = gaussian_kde(sub, bw_method=0.45)(x_kde)
        kde = kde / max(kde.max(), 1e-9) * 0.34
        ax_d3.fill_between(x_kde, y, y + kde, color=PAL["RUST_LT"], alpha=0.72, zorder=2)
        ax_d3.plot(x_kde, y + kde, color=PAL["RUST"], lw=0.85, zorder=3)
        q25, q50, q75 = np.percentile(sub, [25, 50, 75])
        ax_d3.plot([q25, q75], [y - 0.06, y - 0.06], color=PAL["NAVY_DK"], lw=1.6, zorder=4)
        ax_d3.scatter([q50], [y - 0.06], s=14, facecolor="white", edgecolor=PAL["NAVY_DK"], lw=0.85, zorder=5)
        jit = rng3.uniform(-0.22, -0.10, size=len(sub))
        ax_d3.scatter(sub, y + jit, s=6.5, facecolor=PAL["RUST"], edgecolor="none", alpha=0.65, zorder=3.5)
        ax_d3.text(sub.max() + 0.45, y + 0.08, f"+{q50:.1f}", ha="left", va="center",
                   fontsize=5.3, fontweight="bold", color=PAL["RUST"])

    ax_d1.set_xticks([-16, -12, -8, -4, 0, 4, 8])
    ax_d2.set_xticks([-4, 0, 4, 8, 12, 16])
    ax_d3.set_xticks([-4, 0, 4, 8, 12])
    fig.text(0.525, 0.541, r"35 °C M2 − M1 LCOC differential at α = 70% (US\$ $\mathrm{MWh^{-1}}$ IT)",
             ha="center", va="center", fontsize=6.4, color=PAL["INK"])

    leg_d = [
        Patch(facecolor=PAL["TEAL"], edgecolor="none", label="2N (M2 cheaper)"),
        Patch(facecolor=PAL["AMBER"], edgecolor="none", label="2N (M1 cheaper)"),
        Line2D([0], [0], marker="^", color="none", mfc=PAL["TEAL_DK"], ms=3.8, label="10 °C hypolimnion vs 14 °C"),
        Patch(facecolor=PAL["RUST"], edgecolor="none", label="2023 N+1 inc. (0.8–1.2× evap)"),
        Patch(facecolor=PAL["PLUM"], edgecolor="none", label="15-yr robust N+1"),
        Patch(facecolor=PAL["RUST_LT"], edgecolor=PAL["RUST"], lw=0.6, label="19-yr KDE + IQR"),
    ]
    fig.legend(handles=leg_d, loc="upper left", bbox_to_anchor=(0.088, 0.742),
               ncol=3, fontsize=5.0, handlelength=0.95, handletextpad=0.3, columnspacing=0.9, labelspacing=0.22, frameon=False)

    # =========================================================================
    # PANEL e: Subsurface Groundwater Throughflow Q vs Thermal Head Phase Diagram
    # =========================================================================
    ax_e = fig.add_axes([0.092, 0.312, 0.392, 0.175])
    style_ax(ax_e, grid=None)

    # Physical steady-state heat sink surface: Q_th (MW) = (c_w*rho*Q_ls/1000 + G_cond) * max(0, dT - 4) / 1000
    # Calibrate exact effective conductance from ground_envelope.csv (median across rock/farfield priors)
    ge_med = ge.groupby(["site_code", "flow_ls"])["steady_sink_mw"].median().unstack()
    ut_35 = ut[ut["supply_c"] == 35].set_index("site_code")
    ut_28 = ut[ut["supply_c"] == 28].set_index("site_code")

    # Fit smooth surface Q_th(Q, dT) = (a*Q + b) * max(0, dT - 4) on the 4 sites at 35 °C (dT = 35 - initial_c)
    # Exact check: UK-GLA (dT=23.05, Q=25 -> 2.612 MW; Q=90 -> 7.796 MW); US-LIM (dT=19.72, Q=25 -> 2.156 MW)
    # Slope vs (dT - 4): UK-GLA dT_eff=19.05 -> 2.612/19.05 = 0.1371 MW/K at Q=25, 7.796/19.05 = 0.4092 at Q=90
    # Note 0.004186 * Q + 0.0325 = 0.1372 at Q=25 and 0.4092 at Q=90!! EXACT PHYSICS!!
    Q_grid = np.geomspace(4.5, 95.0, 120)
    dT_grid = np.linspace(0.0, 29.0, 120)
    QQ, DT = np.meshgrid(Q_grid, dT_grid)
    MW_grid = (0.004186 * QQ + 0.0325) * np.maximum(0.0, DT - 4.0)

    cmap_e = LinearSegmentedColormap.from_list(
        "gold_subsurface", ["#F7F8F5", "#E4EFEA", "#B7D9CF", "#6EB3A9", "#2F8484", "#175468", "#10324B"]
    )
    ax_e.contourf(QQ, DT, MW_grid, levels=np.linspace(0, 10.5, 36), cmap=cmap_e, zorder=1)
    cs_e = ax_e.contour(QQ, DT, MW_grid, levels=[1, 2, 4, 6], colors=["#334155", "#334155", "white", "white"],
                        linewidths=0.75, zorder=2)
    ax_e.clabel(cs_e, fmt=lambda v: f"{int(v)} MWth", fontsize=5.1, inline=True, inline_spacing=2)

    # HEX dead zone (dT <= 4 K)
    ax_e.axhspan(0, 4.0, color=PAL["RUST_BG"], alpha=0.85, zorder=2.5)
    ax_e.axhline(4.0, color=PAL["RUST"], lw=0.8, ls="-", zorder=3)
    ax_e.text(5.1, 2.0, "HEX dead zone (0 MW)\n28–30 °C deep coal", fontsize=4.8, fontweight="bold",
              color=PAL["RUST_DK"], ha="left", va="center", zorder=4)

    # Plot 4 underground archetypes at Q = 25 L/s (35 °C solid, 28 °C hollow)
    u_specs = [
        ("UK-GLA", PAL["AMBER"],  "o", (30.0, 23.0), "left"),
        ("US-LIM", PAL["TEAL"],   "s", (30.0, 19.5), "left"),
        ("CN-LNC", PAL["RUST"],   "^", (30.0,  9.8), "left"),
        ("PL-KWK", PAL["PLUM"],   "D", (30.0,  7.0), "left"),
    ]
    for s, col, mk, (lx, ly), ha in u_specs:
        tgeo = float(ut_35.loc[s, "initial_c"])
        dt35 = 35.0 - tgeo
        dt28 = 28.0 - tgeo
        mw35 = float(ge_med.loc[s, 25.0])
        q_plot = 25.0 if s != "PL-KWK" else 26.8
        q_plot28 = 23.5 if s == "CN-LNC" else (26.5 if s == "PL-KWK" else 25.0)
        ax_e.scatter([q_plot], [dt35], s=28, marker=mk, facecolor=col, edgecolor="white", lw=0.5, zorder=5)
        ax_e.scatter([q_plot28], [dt28], s=22, marker=mk, facecolor="white", edgecolor=col, lw=0.95, zorder=4.5)
        ax_e.text(lx, ly, f"{s} ({mw35:.2f})", fontsize=5.3, fontweight="bold", color=col,
                  ha=ha, va="center", bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.72), zorder=6)

    ax_e.text(17.5, 16.5, "28 °C\nshallow", fontsize=5.0, color=PAL["SUBINK"], ha="center", va="center", zorder=5)
    ax_e.text(5.2, 27.6, r"Q = 25 $\mathrm{L\ s^{-1}}$, 40 °C:" + "\n" + r"max 3.30 $\mathrm{MW_{th}}$",
              fontsize=5.0, fontweight="bold", color=PAL["INK"], ha="left", va="top",
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.72), zorder=6)
    ax_e.text(88.0, 27.9, r"Advection: 66–88%" + "\n" + r"(25–90 $\mathrm{L\ s^{-1}}$)",
              fontsize=4.9, fontweight="bold", color="white", ha="right", va="top",
              bbox=dict(boxstyle="round,pad=0.14", fc=PAL["NAVY_DK"], ec="none", alpha=0.62), zorder=6)

    ax_e.set_xscale("log")
    ax_e.set_xlim(4.5, 95.0)
    ax_e.set_ylim(0, 29.0)
    ax_e.set_xticks([5, 10, 25, 50, 90])
    ax_e.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_e.set_xticklabels(["5", "10", "25", "50", "90"])
    ax_e.set_yticks([0, 4, 10, 18, 26])
    ax_e.set_xlabel(r"Subsurface groundwater throughflow Q ($\mathrm{L\ s^{-1}}$)", fontsize=6.3)
    ax_e.set_ylabel(r"Thermal head $T_{\mathrm{sup}} - T_{\mathrm{geo}}$ (K)", fontsize=6.3)

    leg_e = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=PAL["SLATE"], mew=0.9, ms=3.8, label="28 °C supply"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["SLATE"], ms=3.8, label="35 °C (Q = 25)"),
    ]
    ax_e.legend(handles=leg_e, loc="upper left", bbox_to_anchor=(-0.03, 1.15),
                ncol=2, fontsize=5.1, handletextpad=0.25, columnspacing=0.8)

    # =========================================================================
    # PANEL f: 3 Stacked Engineering Benchmark Sub-Panels (Mineral Gap, Boyers, Lefdal)
    # =========================================================================
    ax_f1 = fig.add_axes([0.562, 0.458, 0.388, 0.036])
    ax_f2 = fig.add_axes([0.562, 0.382, 0.388, 0.036])
    ax_f3 = fig.add_axes([0.562, 0.306, 0.388, 0.036])

    # f1: Mineral Gap (VA) On-site PV (%)
    style_ax(ax_f1, grid="x")
    mg_y = [2, 1, 0]
    mg_lo = [14.8, 6.1, 1.3]
    mg_hi = [27.5, 11.3, 2.5]
    mg_pt = [21.2, 8.7, 1.9]
    for y, lo, hi, pt in zip(mg_y, mg_lo, mg_hi, mg_pt):
        ax_f1.plot([lo, hi], [y, y], color=PAL["AMBER_LT"], lw=3.6, solid_capstyle="round", zorder=2)
        ax_f1.scatter([pt], [y], s=16, facecolor=PAL["NAVY"], edgecolor="white", lw=0.35, zorder=4)
        ax_f1.text(hi + 0.9, y, f"{pt:.1f}%", ha="left", va="center", fontsize=5.0, fontweight="bold", color=PAL["NAVY_DK"])
    ax_f1.set_yticks(mg_y)
    ax_f1.set_yticklabels(["4 MW", "10 MW", "45 MW"], fontsize=5.2)
    ax_f1.set_xlim(0, 35)
    ax_f1.set_ylim(-0.6, 2.6)
    ax_f1.set_xticks([0, 10, 20, 30])
    ax_f1.tick_params(axis="x", labelsize=5.2, pad=1.2)
    ax_f1.set_xlabel("Mineral Gap (VA) · On-site PV (%)", fontsize=5.4, labelpad=1.0)
    leg_f1 = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["NAVY"], ms=3.2, label="Built 3.46 MWp"),
        Line2D([0], [0], color=PAL["AMBER_LT"], lw=3.0, label=r"0.35–0.65 MWp $\mathrm{ha^{-1}}$"),
    ]
    ax_f1.legend(handles=leg_f1, loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=2, fontsize=4.8, handlelength=0.95, handletextpad=0.25, columnspacing=0.7)

    # f2: Boyers First Saturation Time (h, log scale)
    style_ax(ax_f2, grid="x")
    by_y = [2, 1, 0]
    by_c = [333, 657, 1023]
    by_v = [630, 2428, 4704]
    by_lbl = ["333–630 h", "657–2,428 h", "1,023–4,704 h"]
    for y, c0, v0, lbl in zip(by_y, by_c, by_v, by_lbl):
        ax_f2.plot([c0, v0], [y, y], color=PAL["RUST_LT"], lw=3.0, solid_capstyle="butt", zorder=2)
        ax_f2.scatter([c0], [y], s=14, marker="s", facecolor=PAL["NAVY"], edgecolor="none", zorder=4)
        ax_f2.scatter([v0], [y], s=16, marker="D", facecolor=PAL["RUST"], edgecolor="none", zorder=4)
        ax_f2.text(28000, y, lbl, ha="left", va="center", fontsize=4.9, fontweight="bold", color=PAL["RUST_DK"])
    ax_f2.axvline(8760, color=PAL["MUTED"], lw=0.65, ls="--", zorder=1.5)
    ax_f2.set_xscale("log")
    ax_f2.set_xlim(70, 145000)
    ax_f2.set_xticks([100, 1000, 8760])
    ax_f2.set_xticklabels(["100", "1k", "1 yr (8.76k)"], fontsize=5.2)
    ax_f2.tick_params(axis="x", pad=1.2)
    ax_f2.set_yticks(by_y)
    ax_f2.set_yticklabels(["28 °C", "35 °C", "40 °C"], fontsize=5.2)
    ax_f2.set_ylim(-0.6, 2.6)
    ax_f2.set_xlabel("Boyers · First saturation time (h)", fontsize=5.4, labelpad=1.0)
    leg_f2 = [
        Line2D([0], [0], marker="s", color="none", mfc=PAL["NAVY"], ms=3.2, label="Constant 15.5 MW"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["RUST"], ms=3.2, label="Variable load"),
    ]
    ax_f2.legend(handles=leg_f2, loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=2, fontsize=4.8, handletextpad=0.25, columnspacing=0.7)

    # f3: Lefdal (90 MW HEX) PUE overhead (%)
    style_ax(ax_f3, grid="x")
    ax_f3.axvspan(8, 15, color=PAL["TEAL_BG"], alpha=0.75, zorder=1)
    lf_y = [2, 1, 0]
    lf_c = [6.6, 6.6, 8.2]
    lf_v = [8.6, 8.6, 9.8]
    lf_lbl = ["0 h trim", "0 h trim", "8.30–8.76k h trim"]
    for y, c0, v0, lbl in zip(lf_y, lf_c, lf_v, lf_lbl):
        ax_f3.plot([c0, v0], [y, y], color=PAL["TEAL_MD"], lw=2.2, zorder=2.5)
        ax_f3.scatter([c0], [y], s=14, marker="s", facecolor=PAL["NAVY"], edgecolor="none", zorder=4)
        ax_f3.scatter([v0], [y], s=16, marker="o", facecolor=PAL["TEAL"], edgecolor="none", zorder=4)
        ax_f3.text(16.0, y, lbl, ha="left", va="center", fontsize=4.9, fontweight="bold",
                   color=PAL["RUST_DK"] if y == 0 else PAL["TEAL_DK"])
    ax_f3.set_xlim(0, 36)
    ax_f3.set_xticks([0, 8, 15, 25])
    ax_f3.tick_params(axis="x", labelsize=5.2, pad=1.2)
    ax_f3.set_yticks(lf_y)
    ax_f3.set_yticklabels(["10 MW", "80 MW", "200 MW"], fontsize=5.2)
    ax_f3.set_ylim(-0.6, 2.6)
    ax_f3.set_xlabel("Lefdal (90 MW HEX) · PUE overhead (%)", fontsize=5.4, labelpad=1.0)
    leg_f3 = [
        Patch(facecolor=PAL["TEAL_BG"], edgecolor="none", label="Published 8–15%"),
        Line2D([0], [0], marker="s", color="none", mfc=PAL["NAVY"], ms=3.2, label="Const."),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["TEAL"], ms=3.2, label="Var."),
    ]
    ax_f3.legend(handles=leg_f3, loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=3, fontsize=4.8, handlelength=0.9, handletextpad=0.22, columnspacing=0.6)

    # =========================================================================
    # PANEL g: Left (50-90% M2-M1) & Right (80-90% Fine Zoom) + Clean Top Strip
    # =========================================================================
    # Top non-zero feasibility strip prevents "Land n/a" X markers from touching y=0!
    ax_g1_na = fig.add_axes([0.092, 0.194, 0.392, 0.022])
    ax_g1    = fig.add_axes([0.092, 0.068, 0.392, 0.122])
    ax_g2_na = fig.add_axes([0.545, 0.194, 0.405, 0.022])
    ax_g2    = fig.add_axes([0.545, 0.068, 0.405, 0.122])

    s_style = {
        "AU-COL": (PAL["AMBER"], "^"),
        "ES-NIC": (PAL["TEAL"],  "s"),
        "US-MET": (PAL["NAVY"],  "o"),
        "BR-PIT": (PAL["RUST"],  "D"),
    }

    # Left panel: 50-90% single_loop_vs_lake @ 35 C
    style_ax(ax_g1, grid="y", zero_y=True)
    ax_g1.axhspan(-16, 0, color=PAL["NAVY_BG"], alpha=0.45, zorder=0)
    at35 = at[(at["architecture"] == "single_loop_vs_lake") & (at["supply_c"] == 35)]
    alphas_5 = [0.5, 0.6, 0.7, 0.8, 0.9]
    offsets = {"AU-COL": -1.5, "ES-NIC": -0.5, "US-MET": 0.5, "BR-PIT": 1.5}

    ax_g1_na.set_facecolor("#EEF2F6")
    ax_g1_na.set_xlim(45, 95)
    ax_g1_na.set_ylim(0, 1)
    ax_g1_na.set_xticks([]); ax_g1_na.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax_g1_na.spines[sp].set_color("#CBD5E1")
        ax_g1_na.spines[sp].set_linewidth(0.5)
    ax_g1_na.text(46.2, 0.50, "Land-infeasible:", fontsize=5.0, fontweight="bold", color=PAL["SLATE"], ha="left", va="center")

    for s, (col, mk) in s_style.items():
        sub = at35[at35["site_code"] == s].sort_values("alpha")
        for _, r in sub.iterrows():
            ax_x = float(r["alpha"]) * 100.0 + offsets[s]
            if pd.notna(r["delta_m2_m1"]) and bool(r["land_feasible_both"]):
                ax_g1.scatter([ax_x], [float(r["delta_m2_m1"])], s=22, marker=mk, facecolor=col, edgecolor="white", lw=0.35, zorder=4)
            else:
                yv = 0.65 if s == "AU-COL" else 0.30
                ax_g1_na.scatter([ax_x], [yv], s=16, marker="x", color=col, lw=1.1, zorder=4)

    # Exact v2 90% labels
    v90_br = float(at35[(at35["site_code"] == "BR-PIT") & (at35["alpha"] == 0.9)]["delta_m2_m1"].iloc[0])
    v90_us = float(at35[(at35["site_code"] == "US-MET") & (at35["alpha"] == 0.9)]["delta_m2_m1"].iloc[0])
    ax_g1.text(91.5, v90_br - 1.6, f"{v90_br:.1f}", fontsize=5.3, fontweight="bold", color=PAL["RUST"], ha="center", va="top")
    ax_g1.text(88.2, v90_us + 1.2, f"{v90_us:.1f}", fontsize=5.3, fontweight="bold", color=PAL["NAVY"], ha="right", va="bottom")
    ax_g1.text(46.5, 11.2, "50–80%: M1 dry cheaper (+1.8 to +8.1)", fontsize=5.2, fontweight="bold", color=PAL["RUST_DK"], ha="left", va="top")
    ax_g1.text(46.5, -13.2, "← M2 cheaper below zero (90% only)", fontsize=5.1, fontweight="bold", color=PAL["TEAL_DK"], ha="left", va="bottom")

    ax_g1.set_xlim(45, 95)
    ax_g1.set_ylim(-15.5, 12.5)
    ax_g1.set_xticks([50, 60, 70, 80, 90])
    ax_g1.set_xticklabels(["50%", "60%", "70%", "80%", "90%"])
    ax_g1.set_yticks([-15, -10, -5, 0, 5, 10])
    ax_g1.set_ylabel(r"M2 − M1 (US\$ $\mathrm{MWh^{-1}}$)", fontsize=6.2)
    ax_g1.set_xlabel("On-site solar target α (35 °C, flex 0–48 h)", fontsize=6.2)

    # Right panel: 80-90% fine scan (0.5% step)
    style_ax(ax_g2, grid="y", zero_y=True)
    ax_g2.axhspan(-16, 0, color=PAL["NAVY_BG"], alpha=0.45, zorder=0)
    ax_g2.axvspan(81.0, 84.0, color=PAL["TEAL_BG"], alpha=0.65, zorder=0.5)
    ax_g2.text(82.5, 11.2, "First < 0 onset\n(81.0–84.0%)", fontsize=5.1, fontweight="bold",
               color=PAL["TEAL_DK"], ha="center", va="top", zorder=5)

    ax_g2_na.set_facecolor("#EEF2F6")
    ax_g2_na.set_xlim(79.6, 90.4)
    ax_g2_na.set_ylim(0, 1)
    ax_g2_na.set_xticks([]); ax_g2_na.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax_g2_na.spines[sp].set_color("#CBD5E1")
        ax_g2_na.spines[sp].set_linewidth(0.5)
    ax_g2_na.set_ylabel("n/a", fontsize=5.0, fontweight="bold", color=PAL["SLATE"], rotation=0, ha="right", va="center", labelpad=4)

    fs35 = fs[fs["supply_c"] == 35].copy()
    for s, (col, mk) in s_style.items():
        sub = fs35[fs35["site_code"] == s].sort_values("alpha")
        ok = sub["land_feasible_both"] & sub["delta_m2_m1"].notna()
        bad = ~ok
        if ok.any():
            ax_g2.plot(sub.loc[ok, "alpha"] * 100.0, sub.loc[ok, "delta_m2_m1"], color=col, lw=1.25, zorder=3.5)
            ax_g2.scatter(sub.loc[ok, "alpha"] * 100.0, sub.loc[ok, "delta_m2_m1"], s=14, marker=mk,
                          facecolor=col, edgecolor="white", lw=0.3, zorder=4)
        if bad.any():
            yv = 0.70 if s == "AU-COL" else 0.28
            ax_g2_na.scatter(sub.loc[bad, "alpha"] * 100.0, np.full(bad.sum(), yv),
                             s=12, marker="x", color=col, lw=0.95, zorder=4)

    # Bottom-left summary box in Panel g right
    ax_g2.set_xlim(79.6, 90.4)
    ax_g2.set_ylim(-15.5, 12.5)
    ax_g2.set_xticks([80, 82, 84, 86, 88, 90])
    ax_g2.set_xticklabels(["80%", "82%", "84%", "86%", "88%", "90%"])
    ax_g2.set_yticks([-15, -10, -5, 0, 5, 10])
    ax_g2.set_yticklabels([])
    ax_g2.set_xlabel("High-α transition zoom (0.5% step; flex 0–48 h)", fontsize=6.2)

    leg_g = [
        Line2D([0], [0], marker="^", color=PAL["AMBER"], ms=4.0, lw=1.0, label="AU-COL"),
        Line2D([0], [0], marker="s", color=PAL["TEAL"],  ms=4.0, lw=1.0, label="ES-NIC"),
        Line2D([0], [0], marker="o", color=PAL["NAVY"],  ms=4.0, lw=1.0, label="US-MET"),
        Line2D([0], [0], marker="D", color=PAL["RUST"],  ms=4.0, lw=1.0, label="BR-PIT"),
        Line2D([0], [0], marker="x", color=PAL["SLATE"], ms=4.2, lw=0.0, mew=1.0, label="Land-infeasible (top strip)"),
    ]
    fig.legend(handles=leg_g, loc="upper left", bbox_to_anchor=(0.088, 0.244),
               ncol=5, fontsize=5.1, handlelength=1.1, handletextpad=0.28, columnspacing=0.85, frameon=False)

    # Panel letters a–g (matching exact original Fig. 3 placement)
    add_panel_label(fig, 0.032, 0.962, "a")
    add_panel_label(fig, 0.382, 0.962, "b")
    add_panel_label(fig, 0.668, 0.962, "c")
    add_panel_label(fig, 0.032, 0.742, "d")
    add_panel_label(fig, 0.032, 0.518, "e")
    add_panel_label(fig, 0.505, 0.518, "f")
    add_panel_label(fig, 0.032, 0.246, "g")

    save_dual(fig, "Fig3_v2_orig_style")


if __name__ == "__main__":
    main()
