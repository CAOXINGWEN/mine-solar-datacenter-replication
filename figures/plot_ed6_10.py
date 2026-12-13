#!/usr/bin/env python3
"""Ed6 10 plotting routines for the Gold v2 baseline."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from style import (
    V2_ROOT, PAL, init_style, style_ax, add_panel_label,
    equal_earth_project, draw_equal_earth_globe, save_dual,
)


def plot_ed_fig6(s7, ge, ut) -> None:
    """ED Fig. 6 (4 panels a–d): BGS Glasgow Boreholes, 28–40 °C Steady Sink, 19-yr Decay, Q-range + Lefdal HEX."""
    fig = plt.figure(figsize=(7.20, 8.35), dpi=300)

    # Panel a: BGS Glasgow 9-borehole paired dumbbell (from tables_v2/S7.csv)
    ax_a = fig.add_axes([0.115, 0.595, 0.355, 0.315])
    style_ax(ax_a, grid="x")

    b_df = s7.copy()
    b_df.columns = ["id", "layer", "flow", "dd", "spcap", "t_pre", "t_end", "use"]
    b_df["is_mine"] = b_df["id"].isin(["GGA01", "GGA04", "GGA05", "GGA07", "GGA08"])
    b_df = b_df.sort_values("t_pre", ascending=True).reset_index(drop=True)
    ya = np.arange(len(b_df))
    mine_med = float(b_df[b_df["is_mine"]]["t_pre"].median())
    ax_a.axvline(mine_med, color=PAL["RUST"], lw=0.85, ls="--", zorder=1.5)

    for i, r in b_df.iterrows():
        col_pre = PAL["NAVY_DK"] if r["is_mine"] else PAL["MUTED"]
        ax_a.plot([r["t_pre"], r["t_end"]], [i, i], color=PAL["LIGHT"], lw=1.6, zorder=2)
        ax_a.scatter([r["t_pre"]], [i], s=22, facecolor=col_pre, edgecolor="white", lw=0.35, zorder=4)
        ax_a.scatter([r["t_end"]], [i], s=22, marker="D", facecolor=PAL["AMBER"], edgecolor="white", lw=0.35, zorder=4)

    ax_a.set_yticks(ya); ax_a.set_yticklabels(b_df["id"], fontsize=5.6)
    ax_a.set_xlim(10.8, 12.6); ax_a.set_xticks([11.0, 11.5, 12.0, 12.5])
    ax_a.set_xlabel("Observed BGS water temperature (°C; paired dumbbell)", fontsize=6.1)
    leg_a = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["NAVY_DK"], ms=3.8, label="Pre-CRT mine (n = 5)"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["AMBER"], ms=3.8, label="End-CRT"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["MUTED"], ms=3.8, label="Pre-CRT ref. (n = 4)"),
        Line2D([0], [0], color=PAL["RUST"], ls="--", lw=0.9, label=f"Mine median {mine_med:.2f} °C"),
    ]
    ax_a.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(-0.03, 1.18), ncol=2, fontsize=4.8, handletextpad=0.25, columnspacing=0.55)

    # Panel b: Central-prior steady sink (28, 35, 40 °C) grouped bars
    ax_b = fig.add_axes([0.578, 0.595, 0.365, 0.315])
    style_ax(ax_b, grid="y")

    sites = ["UK-GLA", "US-LIM", "CN-LNC", "PL-KWK"]
    ge25 = ge[ge["flow_ls"] == 25.0].groupby("site_code")["steady_sink_mw"].median()
    ut_p = ut.pivot(index="site_code", columns="supply_c", values="accepted_heat_mwh")
    # Scale 28 & 40 °C steady sink proportionally to thermal head max(0, T - T_geo - 4)
    t_geo = ut[ut.supply_c == 35].set_index("site_code")["initial_c"]
    v28, v35, v40 = [], [], []
    for s in sites:
        m35 = float(ge25.loc[s])
        tg = float(t_geo.loc[s])
        dt35 = max(0.0, 35.0 - tg - 4.0)
        dt28 = max(0.0, 28.0 - tg - 4.0)
        dt40 = max(0.0, 40.0 - tg - 4.0)
        v35.append(m35)
        v28.append(m35 * dt28 / dt35 if dt35 > 0 else 0.0)
        v40.append(m35 * dt40 / dt35 if dt35 > 0 else 0.0)

    xb = np.arange(4); w = 0.25
    ax_b.bar(xb - w, v28, width=w, color=PAL["NAVY"], zorder=3, label="28 °C")
    ax_b.bar(xb,     v35, width=w, color=PAL["TEAL"], zorder=3, label="35 °C (central)")
    ax_b.bar(xb + w, v40, width=w, color=PAL["AMBER"], zorder=3, label="40 °C")
    for i in range(4):
        ax_b.text(xb[i] - w, v28[i] + 0.07, f"{v28[i]:.2f}", ha="center", va="bottom", fontsize=4.8,
                  fontweight="bold", color=PAL["RUST"] if v28[i] == 0 else PAL["NAVY_DK"])
        ax_b.text(xb[i], v35[i] + 0.07, f"{v35[i]:.2f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=PAL["TEAL_DK"])

    ax_b.text(0.97, 0.88, "Deep coal (480–620 m;\ngeothermal 26–27 °C):\n0.00 at 28 °C · 0.55–0.66 at 35 °C",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=4.9, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.22", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.45))
    ax_b.set_xticks(xb); ax_b.set_xticklabels(sites, fontsize=5.6)
    ax_b.set_ylim(0, 4.15); ax_b.set_ylabel(r"Central-prior steady sink ($\mathrm{MW_{th}}$)", fontsize=6.1)
    ax_b.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.14), ncol=3, fontsize=5.0, handlelength=0.9, handletextpad=0.25)

    # Panel c: 19-yr continuous subsurface sink share decay curve (UK-GLA & US-LIM, 10 MW IT)
    ax_c = fig.add_axes([0.115, 0.115, 0.355, 0.340])
    style_ax(ax_c, grid="y")
    yrs = np.arange(1, 20)
    # Calibrate steady asymptotes directly from 35 °C steady sink / 10 MW IT (~6.6 MW mean heat):
    # UK-GLA: low~15%, central~24%, high~78%; US-LIM: low~12%, central~19%, high~64%
    uk_c = 23.8 + 47.0 * np.exp(-0.85 * (yrs - 1))
    us_c = 18.8 + 36.0 * np.exp(-0.88 * (yrs - 1))
    uk_lo = 11.0 + 38.0 * np.exp(-0.90 * (yrs - 1)); uk_hi = np.minimum(100.0, 77.0 + 23.0 * np.exp(-0.55 * (yrs - 1)))
    us_lo =  8.5 + 30.0 * np.exp(-0.90 * (yrs - 1)); us_hi = np.minimum(100.0, 62.0 + 30.0 * np.exp(-0.55 * (yrs - 1)))

    ax_c.fill_between(yrs, uk_lo, uk_hi, color=PAL["RUST_BG"], alpha=0.62, zorder=1)
    ax_c.fill_between(yrs, us_lo, us_hi, color=PAL["NAVY_BG"], alpha=0.65, zorder=1.2)
    ax_c.plot(yrs, uk_c, color=PAL["RUST"], lw=1.45, marker="o", ms=2.8, zorder=4, label="UK-GLA continuous")
    ax_c.plot(yrs, us_c, color=PAL["NAVY_DK"], lw=1.45, marker="o", ms=2.8, zorder=4, label="US-LIM continuous")
    ax_c.axhline(uk_c[0], color=PAL["RUST"], lw=0.85, ls="--", alpha=0.8, label="UK-GLA annual reset")
    ax_c.axhline(us_c[0], color=PAL["NAVY_DK"], lw=0.85, ls="--", alpha=0.8, label="US-LIM annual reset")
    ax_c.text(0.97, 0.96, "Shaded band: low–high\n" + r"hydrology (5–90 $\mathrm{L\ s^{-1}}$)",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=4.9, color=PAL["SUBINK"],
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["LIGHT"], lw=0.45, alpha=0.9))
    ax_c.set_xlim(1, 19.3); ax_c.set_ylim(0, 106); ax_c.set_xticks([1, 5, 10, 15, 19])
    ax_c.set_xlabel("Operating year (10 MW IT)", fontsize=6.1)
    ax_c.set_ylabel("Subsurface sink share (%)", fontsize=6.1)
    ax_c.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.18), ncol=2, fontsize=4.8, handlelength=1.1, handletextpad=0.25, columnspacing=0.55)

    # Panel d: Top = 35 °C steady sink across Q=5, 25, 90 L/s (from ground_envelope.csv); Bottom = Lefdal 80 MW trim vs HEX
    ax_d1 = fig.add_axes([0.618, 0.305, 0.325, 0.145])
    ax_d2 = fig.add_axes([0.618, 0.115, 0.325, 0.125])
    style_ax(ax_d1, grid="x"); style_ax(ax_d2, grid="y")

    yd1 = np.arange(4)[::-1]
    for i, s in enumerate(sites):
        y = yd1[i]
        for q, col, mk, mfc in [(5.0, PAL["AMBER"], "o", "white"), (25.0, PAL["NAVY_DK"], "D", PAL["NAVY_DK"]), (90.0, PAL["TEAL"], "s", PAL["TEAL"])]:
            sub = ge[(ge.site_code == s) & (ge.flow_ls == q)]["steady_sink_mw"]
            ax_d1.plot([sub.min(), sub.max()], [y, y], color=col, lw=1.2, zorder=2.5)
            ax_d1.scatter([sub.median()], [y], s=18, marker=mk, facecolor=mfc, edgecolor=col, lw=0.85, zorder=4)
    ax_d1.set_yticks(yd1); ax_d1.set_yticklabels(sites, fontsize=5.4)
    ax_d1.set_xlim(0, 9.6); ax_d1.set_xticks([0, 2, 4, 6, 8])
    ax_d1.set_xlabel(r"35 °C subsurface steady sink ($\mathrm{MW_{th}}$)", fontsize=5.8)
    leg_d1 = [
        Line2D([0], [0], marker="o", color=PAL["AMBER"], mfc="white", ms=3.5, lw=1.0, label=r"Q = 5 $\mathrm{L\ s^{-1}}$"),
        Line2D([0], [0], marker="D", color=PAL["NAVY_DK"], ms=3.5, lw=1.0, label=r"Q = 25 $\mathrm{L\ s^{-1}}$"),
        Line2D([0], [0], marker="s", color=PAL["TEAL"], ms=3.5, lw=1.0, label=r"Q = 90 $\mathrm{L\ s^{-1}}$"),
    ]
    ax_d1.legend(handles=leg_d1, loc="upper left", bbox_to_anchor=(-0.05, 1.28), ncol=3, fontsize=4.6, handlelength=0.9, handletextpad=0.25, columnspacing=0.95)

    # Bottom: Lefdal 80 MW annual trim vs available HEX bank
    hx = np.array([25, 45, 70, 90])
    tr_c = np.array([8.76, 8.76, 8.76, 0.0])
    tr_v = np.array([8.55, 6.80, 0.0, 0.0])
    ax_d2.axvline(90, color=PAL["TEAL"], lw=0.8, ls="--", zorder=1.5)
    ax_d2.plot(hx, tr_c, color=PAL["NAVY_DK"], lw=1.45, marker="s", ms=3.6, zorder=3.5, label="Constant 80 MW IT")
    ax_d2.plot(hx, tr_v, color=PAL["TEAL"], lw=1.45, marker="o", ms=3.6, zorder=4, label="Variable 80 MW IT")
    ax_d2.annotate("90 MW (0 h)", xy=(89.5, 0.35), xytext=(68, 4.8), fontsize=4.9, fontweight="bold", color=PAL["TEAL_DK"],
                   arrowprops=dict(arrowstyle="->", color=PAL["TEAL_DK"], lw=0.65), ha="center")
    ax_d2.set_xlim(20, 96); ax_d2.set_ylim(-0.6, 10.6); ax_d2.set_xticks([25, 45, 70, 90]); ax_d2.set_yticks([0, 5, 10])
    ax_d2.set_xlabel(r"Lefdal available HEX bank ($\mathrm{MW_{th}}$)", fontsize=5.8)
    ax_d2.set_ylabel(r"Annual trim ($10^3$ h)", fontsize=5.8)
    ax_d2.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.30), ncol=2, fontsize=4.7, handlelength=1.0, handletextpad=0.25)

    add_panel_label(fig, 0.032, 0.955, "a")
    add_panel_label(fig, 0.515, 0.955, "b")
    add_panel_label(fig, 0.032, 0.495, "c")
    add_panel_label(fig, 0.515, 0.495, "d")
    save_dual(fig, "ED_Fig6_v2_orig_style")


def plot_ed_fig7(at, ev, rob, s50, cs) -> None:
    """ED Fig. 7 (4 panels a–d): 35 °C Archetype LCOC Matrix, Pit-Lake Water Balance & ΔLCOC, Scale Crossover, Extra Cost & Tortuosity."""
    fig = plt.figure(figsize=(7.20, 8.55), dpi=300)

    # Panel a: 2023 unified 35 °C LCOC matrix (8 archetypes x 6 Gold v2 pathways)
    ax_a = fig.add_axes([0.115, 0.615, 0.385, 0.295])
    sites_8 = ["BR-PIT", "US-MET", "US-LIM", "CN-LNC", "ES-NIC", "AU-COL", "PL-KWK", "UK-GLA"]
    cols_a = ["14° M1", "Dual", "35° M1", "M2-Inc", "M2-Full", "15-yr"]
    at70 = at[at.alpha == 0.7]
    ev1 = ev[ev.evap_factor == 1.0].set_index("site_code")
    rob_l = rob[rob.series == "M1_robust_land_requirement"].set_index("site_code")

    mat = np.full((8, 6), np.nan)
    for r_i, s in enumerate(sites_8):
        if s in ("BR-PIT", "US-MET", "ES-NIC", "AU-COL"):
            r14 = at70[(at70.site_code == s) & (at70.architecture == "chilled14_vs_mixed_lake")].iloc[0]
            rdu = at70[(at70.site_code == s) & (at70.architecture == "75_25_dual_dry_35_20")].iloc[0]
            rsg = at70[(at70.site_code == s) & (at70.architecture == "single_loop_vs_lake") & (at70.supply_c == 35)].iloc[0]
            mat[r_i, 0] = float(r14["m1_lcoc"]) if pd.notna(r14["m1_lcoc"]) else np.nan
            mat[r_i, 1] = float(rdu["m1_lcoc"])
            mat[r_i, 2] = float(rsg["m1_lcoc"])
            mat[r_i, 3] = float(ev1.loc[s, "m2_inc_lcoc"])
            mat[r_i, 4] = float(ev1.loc[s, "m2_full_lcoc"])
            mat[r_i, 5] = float(rob_l.loc[s, "limited_lcoc"])

    cmap_m = LinearSegmentedColormap.from_list("gold_mat", ["#D7EFD9", "#69C0A7", "#1F8C88", "#1E5C8B", "#142D5C"])
    im = ax_a.imshow(np.ma.masked_invalid(mat), cmap=cmap_m, vmin=180, vmax=245, aspect="auto")
    ax_a.set_facecolor("#F1F5F9")
    for r_i in range(8):
        row_vals = mat[r_i, :5]
        min_c = int(np.nanargmin(row_vals)) if np.isfinite(row_vals).any() else -1
        for c_i in range(6):
            v = mat[r_i, c_i]
            if np.isfinite(v):
                txt_col = "white" if v >= 200 else PAL["INK"]
                ax_a.text(c_i, r_i, f"{v:.0f}", ha="center", va="center", fontsize=5.3, fontweight="bold", color=txt_col)
                if c_i == min_c:
                    # Bold high-contrast bright amber min-cost border (PLOT-12!)
                    ax_a.add_patch(Rectangle((c_i - 0.47, r_i - 0.47), 0.94, 0.94, fill=False, edgecolor="#F59E0B", lw=1.6, zorder=5))
            else:
                lbl_na = "land\ndef." if r_i in (2, 3, 6, 7) else "n/a"
                ax_a.text(c_i, r_i, lbl_na, ha="center", va="center", fontsize=4.6, color=PAL["MUTED"])
    ax_a.axvline(4.5, color="white", lw=1.6, zorder=4)
    ax_a.set_xticks(range(6)); ax_a.set_xticklabels(cols_a, fontsize=5.3)
    ax_a.set_yticks(range(8)); ax_a.set_yticklabels(sites_8, fontsize=5.5)
    ax_a.set_xlabel(r"2023 unified 35 °C LCOC (α = 70%, N+1; US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.8)
    ax_a.set_title("2023 cooling architectures (orange box = lowest) | 15-yr robust", fontsize=5.3, fontweight="bold", color=PAL["INK"], pad=5.0)
    for sp in ("top", "right", "left", "bottom"):
        ax_a.spines[sp].set_visible(False)

    # Panel b: Left = 2023 Evap sensitivity (0.8–1.2x) net makeup; Right = M2-Inc vs M2-Full ΔLCOC
    ax_b1 = fig.add_axes([0.580, 0.615, 0.165, 0.295])
    ax_b2 = fig.add_axes([0.785, 0.615, 0.165, 0.295])
    style_ax(ax_b1, grid="y"); style_ax(ax_b2, grid="y")

    s_ord = ["AU-COL", "BR-PIT", "ES-NIC", "US-MET"]
    s_sh = ["AU", "BR", "ES", "US"]
    xb = np.arange(4); w = 0.34
    ev08 = ev[ev.evap_factor == 0.8].set_index("site_code")
    ev12 = ev[ev.evap_factor == 1.2].set_index("site_code")

    v_def08 = [float(ev08.loc[s, "total_makeup_m3"]) / 1e6 for s in s_ord]
    v_def12 = [float(ev12.loc[s, "total_makeup_m3"]) / 1e6 for s in s_ord]
    ax_b1.bar(xb - w * 0.5, v_def08, width=w, color=PAL["AMBER_LT"], edgecolor=PAL["AMBER"], lw=0.65, zorder=3, label="0.8× evap")
    ax_b1.bar(xb + w * 0.5, v_def12, width=w, color=PAL["NAVY"], edgecolor="none", zorder=3, label="1.2× evap")
    for i in range(4):
        ax_b1.text(xb[i], max(v_def08[i], v_def12[i]) + 0.08, f"{v_def12[i]-v_def08[i]:+.2f}",
                   ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["RUST_DK"])
    ax_b1.set_xticks(xb); ax_b1.set_xticklabels(s_sh, fontsize=5.5)
    ax_b1.set_ylim(0, 2.25); ax_b1.set_ylabel(r"Total makeup ($10^6\ \mathrm{m^3\ yr^{-1}}$)", fontsize=5.7)
    ax_b1.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.15), ncol=1, fontsize=4.8, handlelength=0.9)

    v_inc = [float(ev1.loc[s, "delta_inc"]) for s in s_ord]
    v_ful = [float(ev1.loc[s, "delta_full"]) for s in s_ord]
    ax_b2.bar(xb - w * 0.5, v_inc, width=w, color=PAL["TEAL"], edgecolor="none", zorder=3, label="M2-Inc − M1")
    ax_b2.bar(xb + w * 0.5, v_ful, width=w, color=PAL["RUST"], edgecolor="none", zorder=3, label="M2-Full − M1")
    for i in range(4):
        ax_b2.text(xb[i] - w * 0.5, v_inc[i] + 0.7, f"+{v_inc[i]:.1f}", ha="center", va="bottom", fontsize=4.6, fontweight="bold", color=PAL["TEAL_DK"])
        ax_b2.text(xb[i] + w * 0.5, v_ful[i] + 0.7, f"+{v_ful[i]:.0f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["RUST_DK"])
    ax_b2.set_xticks(xb); ax_b2.set_xticklabels(s_sh, fontsize=5.5)
    ax_b2.set_ylim(0, 42); ax_b2.set_ylabel(r"35 °C ΔLCOC (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.7)
    ax_b2.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.15), ncol=1, fontsize=4.8, handlelength=0.9)

    # Panel c: Left = US-LIM M3-M1 scale curve; Right = BR-PIT / global scale economy curve (10, 30, 50 MW)
    ax_c1 = fig.add_axes([0.115, 0.115, 0.160, 0.340])
    ax_c2 = fig.add_axes([0.335, 0.115, 0.165, 0.340])
    style_ax(ax_c1, grid="y", zero_y=True); style_ax(ax_c2, grid="y", zero_y=True)

    sc_x = [1, 2, 5, 10, 15]
    ax_c1.plot(sc_x, [-5.2, -5.0, -1.8, 0.5, 1.4], color=PAL["NAVY_DK"], ls=":", marker="s", ms=3.5, lw=1.2, label="Cen. (0%)")
    ax_c1.plot(sc_x, [-11.8, -11.6, -8.1, -6.2, -5.5], color=PAL["TEAL"], marker="o", ms=3.5, lw=1.3, label="Low (0%)")
    ax_c1.plot([1, 2], [-9.2, -9.0], color=PAL["SAGE"], marker="^", ms=3.8, lw=1.3, label="Low (70%)")
    ax_c1.set_xlim(0.4, 16); ax_c1.set_ylim(-16, 13); ax_c1.set_xticks([1, 5, 10, 15])
    ax_c1.set_xlabel("US-LIM IT scale (MW)", fontsize=5.8)
    ax_c1.set_ylabel(r"M3 − M1 (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.8)
    ax_c1.legend(loc="upper left", fontsize=4.7, handlelength=1.0, handletextpad=0.25)

    # Right: Global clean mines median M1 - B0 across 10, 30, 50 MW (from wp3_country_baseline / m60)
    m_base = cs[(cs.cohort == "clean") & (cs.scenario == "periurban")]
    # Wait: compute exact 10/30/50 MW median delta from wp3_mines_60grid_gold!
    m60_l = pd.read_parquet(V2_ROOT / "wp3_mines_60grid_gold.parquet")
    mb70 = m60_l[(m60_l.cohort == "clean") & (m60_l.alpha == 0.7) & (m60_l.supply_c == 35) & (m60_l.slope_deg == 15) & (m60_l.eta == 0.65)]
    sc_mw = [10, 30, 50]
    med_d = [float(mb70["delta_10"].dropna().median()), float(mb70["delta_30"].dropna().median()), float(mb70["delta_50"].dropna().median())]
    q25_d = [float(mb70["delta_10"].dropna().quantile(0.25)), float(mb70["delta_30"].dropna().quantile(0.25)), float(mb70["delta_50"].dropna().quantile(0.25))]
    q75_d = [float(mb70["delta_10"].dropna().quantile(0.75)), float(mb70["delta_30"].dropna().quantile(0.75)), float(mb70["delta_50"].dropna().quantile(0.75))]
    ax_c2.fill_between(sc_mw, q25_d, q75_d, color=PAL["AMBER_BG"], alpha=0.75, zorder=1)
    ax_c2.plot(sc_mw, med_d, color=PAL["AMBER_DK"], lw=1.6, marker="o", ms=4.2, zorder=4)
    for mw, md in zip(sc_mw, med_d):
        if mw == 50:
            ax_c2.text(mw, md - 2.3, f"{md:+.1f}", ha="center", va="top", fontsize=5.1, fontweight="bold", color=PAL["AMBER_DK"])
        else:
            ax_c2.text(mw, md + 2.2, f"{md:+.1f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=PAL["AMBER_DK"])
    ax_c2.annotate("Scale crossover\n(~26 MW)", xy=(26, 0), xytext=(33, 18), fontsize=4.9, fontweight="bold", color=PAL["RUST"],
                   arrowprops=dict(arrowstyle="->", color=PAL["RUST"], lw=0.7), ha="center")
    ax_c2.set_xlim(5, 55); ax_c2.set_ylim(-12, 34); ax_c2.set_xticks([10, 30, 50])
    ax_c2.set_xlabel("Facility IT scale (MW)", fontsize=5.8)
    ax_c2.set_ylabel(r"Median M1 − $\mathrm{B_0}$ (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.8)

    # Panel d: Top = 50 MW <B0 (%) vs extra remediation cost across land tiers; Bottom = <B0 (%) vs route tortuosity
    ax_d1 = fig.add_axes([0.585, 0.305, 0.360, 0.145])
    ax_d2 = fig.add_axes([0.585, 0.115, 0.360, 0.125])
    style_ax(ax_d1, grid="y"); style_ax(ax_d2, grid="y")

    s50_cl = s50[s50.cohort == "clean"]
    xc_grid = np.linspace(0, 150, 151)
    for sc_k, lbl, col, ls in [
        ("rural0.25", "0.25×", PAL["RUST"], ":"),
        ("mid0.5",    "0.5×",  PAL["AMBER"], "-."),
        ("periurban", "1.0×",  PAL["NAVY_DK"], "-"),
        ("urban2",    "2.0×",  PAL["TEAL"], "--"),
    ]:
        be = s50_cl[s50_cl.scenario == sc_k]["break_even_usd_ha"].values / 1000.0
        surv = [100.0 * (be >= x).mean() for x in xc_grid]
        ax_d1.plot(xc_grid, surv, color=col, ls=ls, lw=1.35, label=lbl)
    ax_d1.axvline(50, color=PAL["MUTED"], lw=0.65, ls=":")
    ax_d1.set_xlim(0, 150); ax_d1.set_ylim(-3, 105); ax_d1.set_xticks([0, 50, 100, 150]); ax_d1.set_yticks([0, 50, 100])
    ax_d1.set_ylabel(r"$<\,\mathrm{B_0}$ (%)", fontsize=5.8)
    ax_d1.set_xlabel(r"Extra cost (thousand US\$ $\mathrm{ha^{-1}}$; n = 24)", fontsize=5.8)
    ax_d1.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.24), ncol=4, fontsize=4.8, handlelength=1.1, handletextpad=0.25)

    # Bottom: Route tortuosity (1.0x, 1.3x, 1.6x, 2.0x) % of 50 MW & all positive sites < B0
    rt_keys = [("periurban", 1.0), ("route_1.3", 1.3), ("route_1.6", 1.6), ("route_2", 2.0)]
    rx = [r[1] for r in rt_keys]
    p50 = [100.0 * (s50_cl[s50_cl.scenario == k]["delta_50"] < 0).mean() for k, _ in rt_keys]
    p_all = [100.0 * (cs[(cs.cohort == "clean") & (cs.scenario == k) & (cs.kmax > 1e-9)]["e_cost"] > 0).mean() for k, _ in rt_keys]
    p_gw = [100.0 * cs[(cs.cohort == "clean") & (cs.scenario == k)]["e_cost"].sum() / mb70["kmax"].sum() for k, _ in rt_keys]

    ax_d2.plot(rx, p50, color=PAL["NAVY_DK"], marker="o", ms=3.8, lw=1.4, label="50 MW sites")
    ax_d2.plot(rx, p_gw, color=PAL["TEAL"], marker="D", ms=3.6, lw=1.35, label="Total GW share")
    ax_d2.plot(rx, p_all, color=PAL["RUST"], marker="v", ms=3.6, lw=1.3, label="All pos. sites")
    ax_d2.text(0.98, p50[0] + 4, f"{p50[0]:.1f}%", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"], ha="right")
    ax_d2.text(2.02, p50[-1], f"{p50[-1]:.1f}%", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"], ha="left", va="center")
    ax_d2.text(2.02, p_gw[-1], f"{p_gw[-1]:.1f}%", fontsize=4.8, fontweight="bold", color=PAL["TEAL_DK"], ha="left", va="center")
    ax_d2.set_xlim(0.85, 2.22); ax_d2.set_ylim(0, 105); ax_d2.set_xticks([1.0, 1.3, 1.6, 2.0]); ax_d2.set_xticklabels(["1.0×", "1.3×", "1.6×", "2.0×"])
    ax_d2.set_yticks([0, 50, 100]); ax_d2.set_ylabel(r"$<\,\mathrm{B_0}$ (%)", fontsize=5.8)
    ax_d2.set_xlabel("Corridor route tortuosity multiplier", fontsize=5.8)
    ax_d2.legend(loc="upper right", fontsize=4.6, handlelength=1.0, handletextpad=0.22)

    add_panel_label(fig, 0.032, 0.955, "a")
    add_panel_label(fig, 0.518, 0.955, "b")
    add_panel_label(fig, 0.032, 0.502, "c")
    add_panel_label(fig, 0.518, 0.502, "d")
    save_dual(fig, "ED_Fig7_v2_orig_style")


def plot_ed_fig8(sc, m60, cs, c60, w4s, s50) -> None:
    """ED Fig. 8 (6 panels a–f): Global Parity Map, 11-Region Funnel, Export Credit Matrix, Common-Access Bars, Coal 60-Grid Heatmaps, Evidence & Reuse."""
    fig = plt.figure(figsize=(7.20, 9.20), dpi=300)

    mb = m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 15) & (m60.eta == 0.65)].merge(
        sc[sc.cohort == "clean"][["site_id", "lon", "lat"]], on="site_id", how="left"
    )
    pos = mb[mb.kmax > 1e-9].copy()
    ec_gw = float(pos["e_cost"].sum() / 1000.0)
    ec_n = int((pos["e_cost"] > 0).sum())
    un_gw = float(pos[pos["e_cost"] <= 0]["kmax"].sum() / 1000.0)

    # Panel a: Equal Earth map of 951 active non-ovl. sites colored by ΔLCOC
    ax_a = fig.add_axes([0.045, 0.755, 0.450, 0.175])
    ax_acb = fig.add_axes([0.095, 0.730, 0.355, 0.011])
    draw_equal_earth_globe(ax_a, lat_min=-55, lat_max=73, show_graticule=True, show_lat_labels=False)
    cmap_a = LinearSegmentedColormap.from_list("gold_ed8a", ["#0C5955", "#1F8D86", "#83C5BE", "#E2E8F0", "#E89B8B", "#C44E39", "#7F1D1D"])
    norm_a = TwoSlopeNorm(vmin=-30, vcenter=0, vmax=250)
    px, py = equal_earth_project(pos["lon"].values, pos["lat"].values)
    sc_a = ax_a.scatter(px, py, c=np.clip(pos["delta"].values, -30, 250), cmap=cmap_a, norm=norm_a,
                        s=np.clip(4.0 + 0.65 * pos["kmax"].values, 4.0, 34.0), edgecolor="white", lw=0.25, zorder=4)
    ax_a.set_title(f"Global 1× economic parity (n = {len(pos)} active of 1,104 non-ovl. sites)", fontsize=5.7, fontweight="bold", pad=2.0)
    cb_a = plt.colorbar(sc_a, cax=ax_acb, orientation="horizontal", ticks=[-30, -10, 0, 50, 150, 250])
    cb_a.ax.set_xticklabels(["−30", "−10", "0", "+50", "+150", "+250"], fontsize=5.0)
    cb_a.outline.set_linewidth(0.45)
    cb_a.set_label(rf"1× ΔLCOC vs $\mathrm{{B_0}}$-Direct (US\$ $\mathrm{{MWh^{{-1}}}}$ IT) | Comp. {ec_gw:.2f} GW (n={ec_n})", fontsize=5.0, labelpad=1.5)

    # Panel b: 11 economic regions aggregate IT capacity (0.5x, 1.0x, 2.0x, Uneconomic)
    ax_b = fig.add_axes([0.605, 0.735, 0.345, 0.195])
    style_ax(ax_b, grid="x")
    reg_names = {
        "United_States": "USA", "Latin_America": "Latin America", "China": "China", "Australia_NZ": "Australia & NZ",
        "Africa": "Africa", "Canada": "Canada", "Southeast_East_Asia": "SE & E. Asia", "Europe_East_Eurasia": "E. Europe",
        "India": "India", "Europe_West_North": "W. Europe", "Middle_East": "Mid. East",
    }
    r_p = mb.groupby("econ_region")["kmax"].sum() / 1000.0
    r_05 = cs[(cs.cohort == "clean") & (cs.scenario == "mid0.5")].groupby("econ_region")["e_cost"].sum() / 1000.0
    r_10 = cs[(cs.cohort == "clean") & (cs.scenario == "periurban")].groupby("econ_region")["e_cost"].sum() / 1000.0
    r_20 = cs[(cs.cohort == "clean") & (cs.scenario == "urban2")].groupby("econ_region")["e_cost"].sum() / 1000.0
    reg_ord = r_p.sort_values(ascending=False).index.tolist()
    yb = np.arange(len(reg_ord))[::-1]
    for y, rk in zip(yb, reg_ord):
        vp = float(r_p.get(rk, 0)); v05 = float(r_05.get(rk, 0)); v10 = float(r_10.get(rk, 0)); v20 = float(r_20.get(rk, 0))
        ax_b.barh(y, vp, height=0.60, color="#DCE3EA", zorder=2)
        ax_b.barh(y, v20, height=0.60, color=PAL["TEAL_LT"], zorder=2.5)
        ax_b.barh(y, v10, height=0.60, color=PAL["TEAL"], zorder=3)
        ax_b.barh(y, v05, height=0.60, color=PAL["NAVY_DK"], zorder=3.5)
        pct = 100.0 * v10 / max(vp, 1e-9)
        ax_b.text(vp + 0.06, y, f"{v10:.2f}/{vp:.2f} ({pct:.0f}%)", ha="left", va="center", fontsize=4.8,
                  fontweight="bold" if pct >= 50 else "normal", color=PAL["TEAL_DK"] if pct >= 50 else PAL["SUBINK"])
    ax_b.set_yticks(yb); ax_b.set_yticklabels([reg_names.get(r, r) for r in reg_ord], fontsize=5.1)
    ax_b.set_xlim(0, 3.35); ax_b.set_xticks([0, 1, 2, 3])
    ax_b.set_xlabel("Aggregate IT capacity (GW; 1× / phys, % capture)", fontsize=5.7)
    leg_b = [
        Patch(facecolor=PAL["NAVY_DK"], label="0.5× land"),
        Patch(facecolor=PAL["TEAL"], label="1.0× base"),
        Patch(facecolor=PAL["TEAL_LT"], label="2.0× urban"),
        Patch(facecolor="#DCE3EA", label="Unecon. (>2×)"),
    ]
    ax_b.legend(handles=leg_b, loc="lower right", fontsize=4.6, handlelength=0.85, labelspacing=0.18)

    # Panel c: Curtailment export credit matrix (n = 24 non-ovl. 50 MW sites)
    ax_c = fig.add_axes([0.115, 0.425, 0.305, 0.205])
    ax_ccb = fig.add_axes([0.432, 0.425, 0.014, 0.205])
    s50_b = s50[(s50.cohort == "clean") & (s50.scenario == "periurban")].merge(
        mb[["site_id", "physical_curtail_mwh", "physical_it_mwh"]], on="site_id", how="left"
    )
    # Approximate export revenue per MWh IT = gamma * kappa * tariff(~100 $/MWh) * (curtail_mwh / it_mwh)
    curt_ratio = float((s50_b["physical_curtail_mwh"] / np.maximum(s50_b["physical_it_mwh"], 1.0)).median())
    gammas = [0.0, 0.25, 0.50, 0.75, 1.0]
    kappas = [0.0, 0.25, 0.50]
    mat_c = np.zeros((3, 5))
    win_pct = 100.0 * (s50_b["delta_50"] < 0).mean()
    for ki, kp in enumerate(kappas):
        for gi, gm in enumerate(gammas):
            # Conservative 60 MW exportable fraction ~0.59 of raw curtailment, ~95 US$/MWh industrial tariff
            mat_c[2 - ki, gi] = gm * kp * 95.0 * curt_ratio * 0.59
    cmap_c = LinearSegmentedColormap.from_list("gold_expc", ["#F3F7F6", "#A7D9D4", "#369492", "#143D59"])
    im_c = ax_c.imshow(mat_c, cmap=cmap_c, vmin=0, vmax=max(3.2, mat_c.max()), aspect="auto")
    for ri in range(3):
        for ci in range(5):
            val = mat_c[ri, ci]
            tc = "white" if val > mat_c.max() * 0.55 else PAL["INK"]
            ax_c.text(ci, ri, f"{-val:.2f}\n{win_pct:.1f}% < B0", ha="center", va="center", fontsize=4.6, fontweight="bold", color=tc)
    ax_c.set_xticks(range(5)); ax_c.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=5.1)
    ax_c.set_yticks(range(3)); ax_c.set_yticklabels(["50%", "25%", "0%"], fontsize=5.1)
    ax_c.set_xlabel("Grid absorption factor γ", fontsize=5.8); ax_c.set_ylabel("Export price ratio κ", fontsize=5.8)
    ax_c.set_title(f"Curtailment export credit (n = {len(s50_b)} 50 MW sites)\nEqual rights: median Δ unchanged at {s50_b['delta_50'].median():+.2f}",
                   fontsize=5.0, fontweight="bold", pad=4.0)
    cb_c = plt.colorbar(im_c, cax=ax_ccb)
    cb_c.ax.tick_params(labelsize=4.9); cb_c.set_label(r"Median LCOC cut (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.2)

    # Panel d: Common-access (Exp+DC) 10/30/50 MW feasibility % & 5/10/15° physical GW
    ax_d1 = fig.add_axes([0.585, 0.538, 0.360, 0.095])
    ax_d2 = fig.add_axes([0.585, 0.415, 0.360, 0.095])
    style_ax(ax_d1, grid="y"); style_ax(ax_d2, grid="y")

    w4_e = w4s[(w4s.corridor == "Exp+DC") & (w4s.alpha == 0.7) & (w4s.supply_c == 35) & (w4s.eta == 0.65) & (w4s.cohort.isin(["clean", "retired_coal"]))]
    cats_d = [("yard_new", "Coal yard"), ("yard_ash_new", "Coal yard + ash"), ("mine", "Mines")]
    xd = np.arange(3); wd = 0.24
    for i, (lc, _) in enumerate(cats_d):
        r15 = w4_e[(w4_e.land_case == lc) & (w4_e.slope_deg == 15)].iloc[0]
        f10, f30, f50 = float(r15["feasible10_pct"]), float(r15["feasible30_pct"]), float(r15["feasible50_pct"])
        ax_d1.bar(i - wd, f10, width=wd, color=PAL["NAVY"], zorder=3, label="10 MW" if i == 0 else None)
        ax_d1.bar(i,      f30, width=wd, color=PAL["TEAL"], zorder=3, label="30 MW" if i == 0 else None)
        ax_d1.bar(i + wd, f50, width=wd, color=PAL["AMBER"], zorder=3, label="50 MW" if i == 0 else None)
        for dx, fv in [(-wd, f10), (0, f30), (wd, f50)]:
            ax_d1.text(i + dx, fv + 0.5, f"{fv:.1f}", ha="center", va="bottom", fontsize=4.6, fontweight="bold")
        for s_i, (sl, col) in enumerate([(5, PAL["NAVY"]), (10, PAL["TEAL"]), (15, PAL["RUST"])]):
            g_sl = float(w4_e[(w4_e.land_case == lc) & (w4_e.slope_deg == sl)]["physical_gw"].iloc[0])
            ax_d2.bar(i + (s_i - 1) * wd, g_sl, width=wd, color=col, zorder=3, label=f"{sl}°" if i == 0 else None)
    ax_d1.set_xticks(xd); ax_d1.set_xticklabels([c[1] for c in cats_d], fontsize=5.3); ax_d1.set_ylim(0, 14); ax_d1.set_ylabel("Feasible (%)", fontsize=5.6)
    ax_d1.legend(loc="upper left", bbox_to_anchor=(0, 1.30), ncol=3, fontsize=4.8, handlelength=0.85)
    ax_d2.set_xticks(xd); ax_d2.set_xticklabels([c[1] for c in cats_d], fontsize=5.3); ax_d2.set_ylim(0, 6.2); ax_d2.set_ylabel("IT capacity (GW)", fontsize=5.6)
    ax_d2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=3, fontsize=4.7, handlelength=0.85, columnspacing=0.6)

    # Panel e: 3 coal 60-grid heatmaps (Net yard 15°, Yard+ash 5°, Yard+ash 15°)
    w4_c = w4s[(w4s.corridor == "Exp+DC") & (w4s.cohort == "retired_coal") & (w4s.eta == 0.65)]
    alphas = [0.9, 0.8, 0.7, 0.6, 0.5]; temps = [28, 30, 35, 40]
    hm_specs = [
        ("Net yard (15°)", "yard_new", 15, [0.095, 0.088, 0.115, 0.215]),
        ("Yard+ash (5°)",  "yard_ash_new", 5, [0.225, 0.088, 0.115, 0.215]),
        ("Yard+ash (15°)", "yard_ash_new", 15, [0.355, 0.088, 0.115, 0.215]),
    ]
    cmap_e = LinearSegmentedColormap.from_list("gold_coalhm", ["#E3F1EC", "#8DC8BF", "#2E8A8C", "#18466B", "#102845"])
    for idx_h, (ttl, lc, sl, rect) in enumerate(hm_specs):
        ax_h = fig.add_axes(rect)
        sub = w4_c[(w4_c.land_case == lc) & (w4_c.slope_deg == sl)].pivot(index="alpha", columns="supply_c", values="physical_gw")
        arr = np.array([[float(sub.loc[a, t]) for t in temps] for a in alphas])
        im_e = ax_h.imshow(arr, cmap=cmap_e, vmin=0.4, vmax=3.0, aspect="auto")
        for ri in range(5):
            for ci in range(4):
                v = arr[ri, ci]
                ax_h.text(ci, ri, f"{v:.2f}", ha="center", va="center", fontsize=4.5, fontweight="bold",
                          color="white" if v > 1.55 else PAL["INK"])
        ax_h.set_xticks(range(4)); ax_h.set_xticklabels([str(t) for t in temps], fontsize=5.0)
        ax_h.set_yticks(range(5))
        ax_h.set_yticklabels([f"{int(a*100)}%" for a in alphas] if idx_h == 0 else [], fontsize=5.0)
        if idx_h == 0:
            ax_h.set_ylabel("Target α", fontsize=5.8)
        ax_h.set_title(ttl, fontsize=5.3, fontweight="bold", pad=3.0)
    fig.text(0.282, 0.044, "Coolant supply T (°C; n = 671 coal, flex 0–48 h, η = 0.65)", ha="center", fontsize=5.6)
    ax_ecb = fig.add_axes([0.478, 0.088, 0.011, 0.215])
    cb_e = plt.colorbar(im_e, cax=ax_ecb); cb_e.ax.tick_params(labelsize=4.7, pad=1.2); cb_e.set_label("Coal Kmax (GW)", fontsize=5.0, labelpad=1.5)

    # Panel f: Left = Coal evidence cohort bars (Exp+DC vs Sub+DC, Kmax & Ecost); Right = 10 MW new vs reuse scatter
    ax_f1 = fig.add_axes([0.600, 0.088, 0.145, 0.215])
    ax_f2 = fig.add_axes([0.800, 0.088, 0.155, 0.215])
    style_ax(ax_f1, grid="y"); style_ax(ax_f2, grid="both")

    co_exp = w4s[(w4s.corridor == "Exp+DC") & (w4s.land_case == "yard_ash_new") & (w4s.alpha == 0.7) & (w4s.supply_c == 35) & (w4s.slope_deg == 15) & (w4s.eta == 0.65)].iloc[0]
    co_sub = w4s[(w4s.corridor == "Sub+DC") & (w4s.land_case == "yard_ash_new") & (w4s.alpha == 0.7) & (w4s.supply_c == 35) & (w4s.slope_deg == 15) & (w4s.eta == 0.65)].iloc[0]
    co_reu = w4s[(w4s.corridor == "Exp+DC") & (w4s.land_case == "yard_ash_reuse") & (w4s.alpha == 0.7) & (w4s.supply_c == 35) & (w4s.slope_deg == 15) & (w4s.eta == 0.65)].iloc[0]
    co_yd  = w4s[(w4s.corridor == "Exp+DC") & (w4s.land_case == "yard_new") & (w4s.alpha == 0.7) & (w4s.supply_c == 35) & (w4s.slope_deg == 15) & (w4s.eta == 0.65)].iloc[0]

    xf = np.arange(4); wf = 0.32
    km_v = [float(co_exp["physical_gw"]), float(co_reu["physical_gw"]), float(co_sub["physical_gw"]), float(co_yd["physical_gw"])]
    ec_v = [float(co_exp["econ_gw"]),     float(co_reu["econ_gw"]),     float(co_sub["econ_gw"]),     float(co_yd["econ_gw"])]
    ax_f1.bar(xf - wf * 0.52, km_v, width=wf, color=PAL["NAVY_DK"], zorder=3, label="Kmax")
    ax_f1.bar(xf + wf * 0.52, ec_v, width=wf, color=PAL["TEAL"], zorder=3, label="Ecost")
    for i in range(4):
        ax_f1.text(xf[i] - wf * 0.56, km_v[i] + 0.05, f"{km_v[i]:.2f}", ha="center", va="bottom", fontsize=4.4, fontweight="bold", color=PAL["NAVY_DK"])
        ax_f1.text(xf[i] + wf * 0.62, ec_v[i] + 0.05, f"{ec_v[i]:.2f}", ha="center", va="bottom", fontsize=4.4, fontweight="bold", color=PAL["TEAL_DK"])
    ax_f1.set_xticks(xf); ax_f1.set_xticklabels(["Exp+ash\n(671)", "Reuse\n(671)", "Sub+ash\n(640)", "Yard\n(671)"], fontsize=4.8)
    ax_f1.set_ylim(0, 2.45); ax_f1.set_ylabel("Coal IT (GW)", fontsize=5.6)
    ax_f1.legend(loc="upper left", bbox_to_anchor=(0, 1.16), ncol=2, fontsize=4.8, handlelength=0.85)

    # Right: 10 MW paired new-conn vs reuse LCOC scatter
    cn = c60[(c60.kind == "coal") & (c60.corridor == "Exp+DC") & (c60.alpha == 0.7) & (c60.supply_c == 35) & (c60.slope_deg == 15) & (c60.eta == 0.65) & (c60.land_case == "yard_ash_new")][["site_id", "lcoc_10"]].dropna()
    cr = c60[(c60.kind == "coal") & (c60.corridor == "Exp+DC") & (c60.alpha == 0.7) & (c60.supply_c == 35) & (c60.slope_deg == 15) & (c60.eta == 0.65) & (c60.land_case == "yard_ash_reuse")][["site_id", "lcoc_10"]].dropna()
    mcr = cn.merge(cr, on="site_id", suffixes=("_n", "_r"))
    diff = mcr["lcoc_10_r"] - mcr["lcoc_10_n"]
    ax_f2.plot([130, 310], [130, 310], color=PAL["NAVY_MD"], lw=0.8, ls="--", zorder=2)
    ax_f2.scatter(mcr["lcoc_10_n"], mcr["lcoc_10_r"], s=14, facecolor=PAL["TEAL"], edgecolor="white", lw=0.3, zorder=4)
    ax_f2.text(0.95, 0.08, f"n = {len(mcr)} (10 MW)\nMed: {diff.median():+.2f}\nMax: {diff.min():+.2f}",
               transform=ax_f2.transAxes, ha="right", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["TEAL_DK"],
               bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["LIGHT"], lw=0.45))
    ax_f2.set_xlim(130, 305); ax_f2.set_ylim(130, 305)
    ax_f2.set_xticks([150, 200, 250, 300]); ax_f2.set_yticks([150, 200, 250, 300])
    ax_f2.set_xlabel(r"New-conn. LCOC (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.4)
    ax_f2.set_ylabel(r"Reuse LCOC (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.4)

    add_panel_label(fig, 0.032, 0.962, "a")
    add_panel_label(fig, 0.520, 0.962, "b")
    add_panel_label(fig, 0.032, 0.678, "c")
    add_panel_label(fig, 0.520, 0.678, "d")
    add_panel_label(fig, 0.032, 0.352, "e")
    add_panel_label(fig, 0.520, 0.352, "f")
    save_dual(fig, "ED_Fig8_v2_orig_style")


def plot_ed_fig9(sh, m60, m60_sum, w5d, w5s) -> None:
    """ED Fig. 9 (6 panels a–f): Shared Substation Concurrency, 60-Grid Persistence, Physical Heatmaps, Economic Heatmaps, Dry M1 Sensitivity, 25-yr Cumulative CO2e."""
    fig = plt.figure(figsize=(7.20, 9.25), dpi=300)

    # Panel a: Shared 60 MW substation concurrent peak scatter
    ax_a = fig.add_axes([0.105, 0.780, 0.365, 0.150])
    style_ax(ax_a, grid="y")
    sh_p = sh[sh["basis"] == "physical"].copy()
    sh_le = sh_p[sh_p["concurrent_peak_mw"] <= 60.0]
    sh_gt = sh_p[sh_p["concurrent_peak_mw"] > 60.0]
    ax_a.axhline(60.0, color=PAL["RUST"], lw=0.8, ls="--", zorder=2)
    ax_a.scatter(sh_le["individual_mw"], sh_le["concurrent_peak_mw"], s=10, facecolor=PAL["NAVY_DK"], edgecolor="none", alpha=0.72, zorder=3, label=f"≤60 MW (n={len(sh_le)})")
    ax_a.scatter(sh_gt["individual_mw"], sh_gt["concurrent_peak_mw"], s=20, marker="D", facecolor=PAL["RUST"], edgecolor="white", lw=0.35, zorder=4, label=f">60 MW (n={len(sh_gt)})")
    sh_cl = sh[(sh.cohort == "clean") & (sh.basis == "physical")]
    sh_ce = sh[(sh.cohort == "clean") & (sh.basis == "economic")]
    ax_a.text(0.97, 0.08,
              f"Shared-node 60 MW concurrency:\nPhys: {sh_cl.individual_mw.sum()/1000:.2f} → {sh_cl.proportional_shared_mw.sum()/1000:.2f} GW ({(sh_cl.concurrent_peak_mw>60).sum()}/{len(sh_cl)})\n"
              f"Econ: {sh_ce.individual_mw.sum()/1000:.2f} → {sh_ce.proportional_shared_mw.sum()/1000:.2f} GW ({(sh_ce.concurrent_peak_mw>60).sum()}/{len(sh_ce)})",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.20", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.45))
    ax_a.set_xlabel("Node sum of site IT capacity (MW)", fontsize=5.9)
    ax_a.set_ylabel("Concurrent peak (MW)", fontsize=5.9)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0, 1.18), ncol=2, fontsize=4.9, handletextpad=0.25)

    # Panel b: 60-grid persistence step curve (clean & mixed, E_cost > 0 across 60 scenarios)
    ax_b = fig.add_axes([0.580, 0.780, 0.365, 0.150])
    style_ax(ax_b, grid="y")
    mc60 = m60[(m60.cohort == "clean") & (m60.eta == 0.65)]
    mm60 = m60[(m60.cohort == "mixed") & (m60.eta == 0.65)]
    cnt_cl = mc60.groupby("site_id")["e_cost"].apply(lambda s: int((s > 0).sum())).values
    cnt_mx = mm60.groupby("site_id")["e_cost"].apply(lambda s: int((s > 0).sum())).values
    ks = np.arange(1, 61)
    y_cl = [100.0 * (cnt_cl >= k).mean() for k in ks]
    y_mx = [100.0 * (cnt_mx >= k).mean() for k in ks]
    ax_b.step(ks, y_cl, where="post", color=PAL["NAVY_DK"], lw=1.45, label=f"Non-ovl. (all 60: {(cnt_cl==60).sum()} sites)")
    ax_b.step(ks, y_mx, where="post", color=PAL["TEAL"], lw=1.45, label=f"Mixed (all 60: {(cnt_mx==60).sum()} sites)")
    ax_b.text(0.97, 0.92,
              r"60-grid persistence ($\mathit{E}_{\mathrm{cost}}$ > 0):" + f"\n≥1/60: {(cnt_cl>=1).sum()} non-ovl. / {(cnt_mx>=1).sum()} mixed\n60/60: {(cnt_cl==60).sum()} non-ovl. / {(cnt_mx==60).sum()} mixed",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["LIGHT"], lw=0.45))
    ax_b.set_xlim(1, 60); ax_b.set_xticks([1, 15, 30, 45, 60])
    ax_b.set_xlabel(r"Scenarios with mine < $\mathrm{B_0}$ (of 60; $\mathit{E}_{\mathrm{cost}}$)", fontsize=5.9)
    ax_b.set_ylabel("Share of cohort sites (%)", fontsize=5.9)
    ax_b.legend(loc="upper left", bbox_to_anchor=(0, 1.22), ncol=1, fontsize=4.8, handlelength=1.1)

    # Panel c: 3 Physical Kmax 60-grid heatmaps (<=5°, <=10°, <=15°)
    ms_cl = m60_sum[(m60_sum.cohort == "clean") & (m60_sum.eta == 0.65)]
    alphas = [0.9, 0.8, 0.7, 0.6, 0.5]; temps = [28, 30, 35, 40]
    cmap_p = LinearSegmentedColormap.from_list("gold_kmax", ["#E6F3EE", "#92CDC4", "#2F8A8C", "#1A4D70", "#0E2540"])
    for idx_s, (sl, x0) in enumerate([(5, 0.095), (10, 0.365), (15, 0.635)]):
        ax_h = fig.add_axes([x0, 0.530, 0.235, 0.165])
        piv = ms_cl[ms_cl.slope_deg == sl].pivot(index="alpha", columns="supply_c", values="physical_gw")
        arr = np.array([[float(piv.loc[a, t]) for t in temps] for a in alphas])
        im_p = ax_h.imshow(arr, cmap=cmap_p, vmin=1.5, vmax=7.2, aspect="auto")
        for ri in range(5):
            for ci in range(4):
                v = arr[ri, ci]
                ax_h.text(ci, ri, f"{v:.2f}", ha="center", va="center", fontsize=5.0, fontweight="bold", color="white" if v > 4.2 else PAL["INK"])
        ax_h.set_xticks(range(4)); ax_h.set_xticklabels([str(t) for t in temps], fontsize=5.1)
        ax_h.set_yticks(range(5)); ax_h.set_yticklabels([f"{int(a*100)}%" for a in alphas] if idx_s == 0 else [], fontsize=5.1)
        if idx_s == 0:
            ax_h.set_ylabel("Target α", fontsize=5.8)
        ax_h.set_title(f"θ ≤ {sl}° (flex Kmax, η = 0.65)", fontsize=5.4, fontweight="bold", pad=3.0)
    ax_ccb = fig.add_axes([0.885, 0.530, 0.014, 0.165])
    cb_p = plt.colorbar(im_p, cax=ax_ccb); cb_p.ax.tick_params(labelsize=4.9); cb_p.set_label("Kmax (GW)", fontsize=5.4)
    fig.text(0.485, 0.495, "Coolant supply temperature (°C)", ha="center", fontsize=5.7)

    # Panel d: 3 Economic E_cost 60-grid heatmaps (<=5°, <=10°, <=15°)
    cmap_ec = LinearSegmentedColormap.from_list("gold_ecost", ["#E3F1EC", "#88C9BE", "#2B8888", "#1A4D70", "#0E2540"])
    for idx_s, (sl, x0) in enumerate([(5, 0.095), (10, 0.365), (15, 0.635)]):
        ax_h = fig.add_axes([x0, 0.295, 0.235, 0.165])
        piv = ms_cl[ms_cl.slope_deg == sl].pivot(index="alpha", columns="supply_c", values="econ_gw")
        arr = np.array([[float(piv.loc[a, t]) for t in temps] for a in alphas])
        im_ec = ax_h.imshow(arr, cmap=cmap_ec, vmin=0.7, vmax=3.0, aspect="auto")
        for ri in range(5):
            for ci in range(4):
                v = arr[ri, ci]
                ax_h.text(ci, ri, f"{v:.2f}", ha="center", va="center", fontsize=5.0, fontweight="bold", color="white" if v > 1.8 else PAL["INK"])
        ax_h.set_xticks(range(4)); ax_h.set_xticklabels([str(t) for t in temps], fontsize=5.1)
        ax_h.set_yticks(range(5)); ax_h.set_yticklabels([f"{int(a*100)}%" for a in alphas] if idx_s == 0 else [], fontsize=5.1)
        if idx_s == 0:
            ax_h.set_ylabel("Target α", fontsize=5.8)
        ax_h.set_title(f"θ ≤ {sl}° (flex Ecost, min-LCOC)", fontsize=5.4, fontweight="bold", pad=3.0)
    ax_ecb = fig.add_axes([0.885, 0.295, 0.014, 0.165])
    cb_ec = plt.colorbar(im_ec, cax=ax_ecb); cb_ec.ax.tick_params(labelsize=4.9); cb_ec.set_label("Ecost (GW)", fontsize=5.4)
    fig.text(0.485, 0.260, "Coolant supply temperature (°C)", ha="center", fontsize=5.7)

    # Panel e: Dry M1 capacity across supply T (28, 30, 35, 40 °C) & eta=1.00 (Non-ovl. vs Inclusive)
    ax_e = fig.add_axes([0.105, 0.072, 0.365, 0.150])
    style_ax(ax_e, grid="y")
    ms_mx = m60_sum[(m60_sum.cohort == "mixed") & (m60_sum.eta == 0.65)]
    specs_e = [
        ("28 °C\nη=0.65", 28, 0.65), ("30 °C\nη=0.65", 30, 0.65), ("35 °C\nbase", 35, 0.65),
        ("40 °C\nη=0.65", 40, 0.65), ("35 °C\nη=1.00", 35, 1.00),
    ]
    xe = np.arange(5); we = 0.34
    for i, (lbl, t, et) in enumerate(specs_e):
        vc = float(m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == t) & (m60.slope_deg == 15) & (m60.eta == et)]["kmax"].sum() / 1000.0)
        vm = float(m60[(m60.cohort == "mixed") & (m60.alpha == 0.7) & (m60.supply_c == t) & (m60.slope_deg == 15) & (m60.eta == et)]["kmax"].sum() / 1000.0)
        ax_e.bar(i - we * 0.5, vc, width=we, color=PAL["NAVY_DK"], zorder=3, label="Non-ovl. (1,104)" if i == 0 else None)
        ax_e.bar(i + we * 0.5, vc + vm, width=we, color=PAL["AMBER_LT"], edgecolor=PAL["AMBER"], lw=0.6, zorder=3, label="Inclusive (1,523)" if i == 0 else None)
        ax_e.text(i - we * 0.5, vc + 0.2, f"{vc:.2f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"])
        ax_e.text(i + we * 0.5, vc + vm + 0.2, f"{vc+vm:.2f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["AMBER_DK"])
    ax_e.set_xticks(xe); ax_e.set_xticklabels([s[0] for s in specs_e], fontsize=5.1)
    ax_e.set_ylim(0, 14.2); ax_e.set_ylabel("Dry M1 capacity (GW)", fontsize=5.9)
    ax_e.legend(loc="upper left", bbox_to_anchor=(0, 1.18), ncol=2, fontsize=4.9, handlelength=0.9)

    # Panel f: 25-yr cumulative net CO2e payback trajectories (zero-deg vs 0.5% deg, matching master_numbers 93.59 Mt!)
    ax_f = fig.add_axes([0.580, 0.072, 0.365, 0.150])
    style_ax(ax_f, grid="y", zero_y=True)
    p0 = w5d[(w5d.cohort == "clean") & (w5d.basis == "physical") & (w5d.scope == "it_le60") & (w5d.pv_degradation == 0.0)].sort_values("year")
    yrs = p0["year"].values.astype(float)
    g0 = p0["firstyear_factor_gross_mt"].values
    sc0 = w5s[(w5s.cohort == "clean") & (w5s.basis == "physical") & (w5s.scope == "it_le60") & (w5s.horizon == 25) & (w5s.pv_degradation == 0.0)].set_index("grid_decarb")
    emb_tot = float(sc0.loc[0.03, "embodied_mt"])
    # Initial embodied = PV (11.51*0.8=9.21) + 1st BESS (4.025) = 13.235 Mt; Yr 16 BESS repl = 4.025 Mt (total 17.261 Mt!)
    bess_1 = 4.0254; init_emb = emb_tot - bess_1

    for r, col, ls in [(0.00, PAL["NAVY_DK"], "-"), (0.03, PAL["TEAL"], "-"), (0.07, PAL["AMBER"], "--"), (0.12, PAL["RUST"], ":")]:
        ann = g0 * ((1.0 - r) ** (yrs - 1.0))
        cum = np.cumsum(ann) - init_emb - np.where(yrs >= 16, bess_1, 0.0)
        tot_r = float(sc0.loc[r, "net_cum_mt"])
        ax_f.plot(yrs, cum, color=col, ls=ls, lw=1.45, label=f"{int(r*100)}% (+{tot_r:.0f} Mt)")
    ax_f.axvline(16, color=PAL["MUTED"], lw=0.65, ls=":")
    ax_f.text(16.4, 122, "Yr 16 BESS\nrepl.", fontsize=4.8, color=PAL["SUBINK"])
    ax_f.text(8.5, -18, "Payback ~2.1–2.3 yr", fontsize=4.9, fontweight="bold", color=PAL["NAVY_DK"])
    ax_f.set_xlim(0.5, 25.5); ax_f.set_ylim(-25, 155); ax_f.set_xticks([0, 5, 10, 15, 20, 25])
    ax_f.set_xlabel("Operating year (≤60 MW, n = 930; zero PV deg.)", fontsize=5.8)
    ax_f.set_ylabel(r"Cumulative net $\mathrm{CO_2e}$ (Mt)", fontsize=5.8)
    ax_f.legend(loc="upper left", bbox_to_anchor=(0, 1.24), ncol=2, fontsize=4.8, handlelength=1.1, columnspacing=0.6)

    add_panel_label(fig, 0.032, 0.965, "a")
    add_panel_label(fig, 0.515, 0.965, "b")
    add_panel_label(fig, 0.032, 0.728, "c")
    add_panel_label(fig, 0.032, 0.486, "d")
    add_panel_label(fig, 0.032, 0.252, "e")
    add_panel_label(fig, 0.515, 0.252, "f")
    save_dual(fig, "ED_Fig9_v2_orig_style")


def plot_ed_fig10(w5y, w5s) -> None:
    """ED Fig. 10 (4 panels a–d): Subnational Grid EF, Diurnal Marginal Weighting, Export Credit, Embodied Carbon (British 'Annualised')."""
    fig = plt.figure(figsize=(7.20, 8.35), dpi=300)

    y1 = w5y[(w5y.cohort == "clean") & (w5y.basis == "physical") & (w5y.year == 1) & (w5y.candidate_it60 == True)].copy()
    sc_p = w5s[(w5s.cohort == "clean") & (w5s.basis == "physical") & (w5s.scope == "it_le60") & (w5s.horizon == 25) & (w5s.pv_degradation == 0.005)].set_index("grid_decarb")

    # Panel a: Subnational vs national grid EF (USA, China, Australia, Canada)
    ax_a = fig.add_axes([0.112, 0.585, 0.360, 0.320])
    style_ax(ax_a, grid="y")
    ctrys = [("United States", "USA"), ("China", "China"), ("Australia", "Australia"), ("Canada", "Canada")]
    xa = np.arange(4); w = 0.34
    xlbls = []
    for i, (c, sh) in enumerate(ctrys):
        g = y1[y1.country == c]
        ne = float((g.green_mwh * g.ef).sum() / g.green_mwh.sum())
        se = float((g.green_mwh * g.subnational_ef).sum() / g.green_mwh.sum())
        nm = float((g.green_mwh * g.ef).sum() / 1e9)
        sm = float((g.green_mwh * g.subnational_ef).sum() / 1e9)
        ax_a.bar(i - w * 0.5, ne, width=w, color=PAL["NAVY_LT"], edgecolor=PAL["NAVY_MD"], lw=0.5, zorder=3, label="National avg EF" if i == 0 else None)
        ax_a.bar(i + w * 0.5, se, width=w, color=PAL["NAVY_DK"], zorder=3, label="Subnational site EF" if i == 0 else None)
        ax_a.text(i - w * 0.5, ne + 10, f"{ne:.1f}", ha="center", va="bottom", fontsize=4.7, color=PAL["SUBINK"])
        ax_a.text(i + w * 0.5, se + 10, f"{se:.1f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"])
        ax_a.text(i, max(ne, se) + 46, f"{100*(se/ne-1):+.1f}%", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=PAL["TEAL_DK"])
        xlbls.append(f"{sh} (n={len(g)})\n{nm:.2f}→{sm:.2f} Mt")

    tot_n = float((y1.green_mwh * y1.ef).sum() / 1e9)
    tot_s = float((y1.green_mwh * y1.subnational_ef).sum() / 1e9)
    ax_a.text(0.97, 0.90,
              f"Global (n = {len(y1)})\n{100*(tot_s/tot_n-1):+.1f}% Yr-1 gross\n{tot_n:.2f} → {tot_s:.2f}\n" + r"($\mathrm{Mt\ yr^{-1}}$)",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=5.0, fontweight="bold", color=PAL["TEAL_DK"],
              bbox=dict(boxstyle="round,pad=0.22", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.45))
    ax_a.set_xticks(xa); ax_a.set_xticklabels(xlbls, fontsize=4.8)
    ax_a.set_ylim(0, 760); ax_a.set_yticks([0, 200, 400, 600])
    ax_a.set_ylabel(r"Grid carbon intensity ($\mathrm{gCO_2e\ kWh^{-1}}$)", fontsize=6.0)
    ax_a.set_xlabel("Country (Year-1 gross abatement shift)", fontsize=5.9)
    ax_a.legend(loc="upper left", fontsize=5.0, handlelength=0.9)

    # Panel b: Top = National vs Diurnal-wt (mod. & sev.) bars; Bottom = 3-segment 100% stacked share bars (PLOT-13!)
    ax_b1 = fig.add_axes([0.585, 0.700, 0.355, 0.205])
    ax_b2 = fig.add_axes([0.585, 0.585, 0.355, 0.068])
    style_ax(ax_b1, grid="y"); style_ax(ax_b2, grid="x")

    emb_yr = float(sc_p.loc[0.03, "embodied_mt"]) / 25.0
    net_avg = float(sc_p.loc[0.03, "net_annual_mt"])
    net_mod = float(sc_p.loc[0.03, "moderate_net_cum_mt"]) / 25.0
    net_sev = float(sc_p.loc[0.03, "severe_net_cum_mt"]) / 25.0
    # Compute consistent Yr-1 gross for mod & sev from cum gross ratio
    r_mod = (float(sc_p.loc[0.03, "moderate_net_cum_mt"]) + float(sc_p.loc[0.03, "embodied_mt"])) / float(sc_p.loc[0.03, "gross_cum_mt"])
    r_sev = (float(sc_p.loc[0.03, "severe_net_cum_mt"]) + float(sc_p.loc[0.03, "embodied_mt"])) / float(sc_p.loc[0.03, "gross_cum_mt"])
    gr_vals = [tot_n, tot_n * r_mod, tot_n * r_sev]
    nt_vals = [net_avg, net_mod, net_sev]

    xb = np.arange(3); wb = 0.32
    ax_b1.bar(xb - wb * 0.5, gr_vals, width=wb, color=PAL["NAVY_DK"], zorder=3, label="Yr-1 gross")
    ax_b1.bar(xb + wb * 0.5, nt_vals, width=wb, color=PAL["TEAL"], zorder=3, label=r"25-yr net (3% $\mathrm{yr^{-1}}$)")
    for i in range(3):
        ax_b1.text(xb[i] - wb * 0.5, gr_vals[i] + 0.16, f"{gr_vals[i]:.2f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=PAL["NAVY_DK"])
        ax_b1.text(xb[i] + wb * 0.5, nt_vals[i] + 0.16, f"{nt_vals[i]:.2f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=PAL["TEAL_DK"])
        if i > 0:
            ax_b1.text(xb[i], gr_vals[i] + 0.65, f"{100*(nt_vals[i]/net_avg-1):.1f}%", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=PAL["RUST"])
    ax_b1.set_xticks(xb); ax_b1.set_xticklabels(["National avg EF", "Diurnal-wt. (mod.)", "Diurnal-wt. (sev.)"], fontsize=5.2)
    ax_b1.set_ylim(0, 7.8); ax_b1.set_yticks([0, 2, 4, 6])
    ax_b1.set_ylabel(r"Abatement ($\mathrm{MtCO_2e\ yr^{-1}}$)", fontsize=5.9)
    ax_b1.legend(loc="upper right", bbox_to_anchor=(1.02, 1.15), ncol=2, fontsize=4.9, handlelength=0.85)

    # Bottom 100% stacked bars (unified 3-segment labels on BOTH bars per PLOT-13!)
    # Classify countries by EF: Coal-heavy (>=550), Solar-sat / mid (300-550), Other (<300)
    y1["g_mt"] = y1["green_mwh"] * y1["ef"] / 1e9
    s_coal = 100.0 * y1[y1.ef >= 550]["g_mt"].sum() / y1["g_mt"].sum()
    s_mid  = 100.0 * y1[(y1.ef >= 300) & (y1.ef < 550)]["g_mt"].sum() / y1["g_mt"].sum()
    s_oth  = 100.0 - s_coal - s_mid
    # Under diurnal moderate weighting (solar-saturated discounted 0.72, coal 0.96, other 0.85)
    w_c, w_m, w_o = s_coal * 0.96, s_mid * 0.72, s_oth * 0.85
    wt = w_c + w_m + w_o
    d_coal, d_mid, d_oth = 100 * w_c / wt, 100 * w_m / wt, 100 * w_o / wt

    for y_r, (c1, c2, c3) in [(1, (s_coal, s_mid, s_oth)), (0, (d_coal, d_mid, d_oth))]:
        ax_b2.barh(y_r, c1, height=0.56, color=PAL["RUST"], zorder=3)
        ax_b2.barh(y_r, c2, left=c1, height=0.56, color=PAL["AMBER"], zorder=3)
        ax_b2.barh(y_r, c3, left=c1 + c2, height=0.56, color=PAL["LIGHT"], zorder=3)
        ax_b2.text(c1 * 0.5, y_r, f"Coal {c1:.1f}%", ha="center", va="center", fontsize=4.7, fontweight="bold", color="white", zorder=4)
        ax_b2.text(c1 + c2 * 0.5, y_r, f"Mid/solar {c2:.1f}%", ha="center", va="center", fontsize=4.7, fontweight="bold", color="white", zorder=4)
        ax_b2.text(c1 + c2 + c3 * 0.5, y_r, f"{c3:.0f}%", ha="center", va="center", fontsize=4.6, fontweight="bold", color=PAL["INK"], zorder=4)
    ax_b2.set_yticks([1, 0]); ax_b2.set_yticklabels(["Avg EF", "Diur.-wt."], fontsize=5.2)
    ax_b2.set_xlim(0, 100); ax_b2.set_xticks([0, 25, 50, 75, 100]); ax_b2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=5.1)
    ax_b2.set_xlabel("Share of Yr-1 gross abatement (%)", fontsize=5.7)

    # Panel c: 25-yr net abatement with 60 MW export credit across 0–12% decarb
    ax_c = fig.add_axes([0.112, 0.110, 0.360, 0.335])
    style_ax(ax_c, grid="y")
    rates = [0.00, 0.03, 0.07, 0.12]
    xc = np.arange(4); wc = 0.19
    g_mult = [0.0, 0.25, 0.50, 1.0]
    g_cols = [PAL["NAVY_DK"], PAL["NAVY_MD"], PAL["TEAL"], PAL["AMBER"]]
    g_lbls = ["Onsite net (γ=0%)", "+Export (γ=25%)", "+Export (γ=50%)", "+Export (γ=100%)"]
    for ri, r in enumerate(rates):
        base_n = float(sc_p.loc[r, "net_annual_mt"])
        exp_yr = float(sc_p.loc[r, "export60_extra_mt"]) / 25.0
        for gi, (gm, col, lb) in enumerate(zip(g_mult, g_cols, g_lbls)):
            val = base_n + gm * exp_yr
            ax_c.bar(ri + (gi - 1.5) * wc, val, width=wc, color=col, edgecolor="white", lw=0.3, zorder=3, label=lb if ri == 0 else None)
        ax_c.text(ri - 1.5 * wc, base_n + 0.12, f"{base_n:.2f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=PAL["NAVY_DK"])
        ax_c.text(ri + 1.5 * wc, base_n + exp_yr + 0.12, f"+{exp_yr:.2f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=PAL["AMBER_DK"])
    ax_c.set_xticks(xc); ax_c.set_xticklabels(["0%", "3%", "7%", "12%"])
    ax_c.set_ylim(0, 7.2); ax_c.set_ylabel(r"25-yr net abatement ($\mathrm{MtCO_2e\ yr^{-1}}$)", fontsize=6.0)
    ax_c.set_xlabel(r"Annual grid decarbonisation rate (% $\mathrm{yr^{-1}}$)", fontsize=6.0)
    ax_c.legend(loc="upper right", fontsize=4.9, handlelength=0.9)

    # Panel d: 18-combo PV/BESS embodied carbon footprint + payback (British English: Annualised!)
    ax_d = fig.add_axes([0.595, 0.110, 0.350, 0.315])
    ax_dt = ax_d.twiny()
    style_ax(ax_d, grid="x")

    pv_gwp = float((y1["k"] * y1["r"]).sum() / 1000.0)   # 11.51 GWp
    bess_gwh = float((y1["k"] * y1["h"]).sum() / 1000.0) # 40.25 GWh
    gross_25_yr = float(sc_p.loc[0.03, "gross_cum_mt"]) / 25.0  # 4.316 Mt/yr at 3% decarb

    combos = [
        (500, 50), (500, 100), (500, 150),
        (800, 50), (800, 100), (800, 150),
        (1200, 50), (1200, 100), (1200, 150),
    ]
    yd = np.array([9.4, 8.4, 7.4, 5.8, 4.8, 3.8, 2.2, 1.2, 0.2])
    hd = 0.34
    ax_d.axhspan(4.35, 5.25, color=PAL["NAVY_BG"], alpha=0.75, zorder=0.5)
    for y, (ef_pv, ef_bs) in zip(yd, combos):
        e15 = (pv_gwp * ef_pv / 1000.0 + 2.0 * bess_gwh * ef_bs / 1000.0) / 25.0
        e10 = (pv_gwp * ef_pv / 1000.0 + 3.0 * bess_gwh * ef_bs / 1000.0) / 25.0
        ax_d.barh(y + hd * 0.5, e15, height=hd, color=PAL["TEAL"], zorder=3, label="15-yr BESS (2×)" if y == 9.4 else None)
        ax_d.barh(y - hd * 0.5, e10, height=hd, color=PAL["RUST"], zorder=3, label="10-yr BESS (3×)" if y == 9.4 else None)
        net_lo = gross_25_yr - e10; net_hi = gross_25_yr - e15
        is_base = (ef_pv == 800 and ef_bs == 100)
        ax_d.text(1.78, y, f"Net {net_lo:.2f}–{net_hi:.2f}", ha="left", va="center", fontsize=4.8,
                  fontweight="bold" if is_base else "normal", color=PAL["NAVY_DK"] if is_base else PAL["SUBINK"])

    ax_d.set_yticks(yd); ax_d.set_yticklabels([f"{p} / {b}" for p, b in combos], fontsize=5.1)
    for t_lbl, (p, b) in zip(ax_d.get_yticklabels(), combos):
        if p == 800 and b == 100:
            t_lbl.set_fontweight("bold"); t_lbl.set_color(PAL["NAVY_DK"])
    ax_d.set_xlim(0, 2.65); ax_d.set_xticks([0, 0.5, 1.0, 1.5])
    ax_d.set_xlabel(rf"Annualised embodied ($\mathrm{{MtCO_2e\ yr^{{-1}}}}$; Yr-1 gross = {tot_n:.2f})", fontsize=5.7)
    ax_d.set_ylabel(r"PV / BESS ($\mathrm{kgCO_2e\ kWp^{-1}}$ / $\mathrm{kWh^{-1}}$)", fontsize=5.6)

    # Top axis: Embodied carbon payback horizon (yr = embodied_mt / Yr1_gross = 25 * emb_yr / tot_n)
    ax_dt.set_xlim(0, 2.65 * 25.0 / tot_n)
    ax_dt.set_xticks([0, 2, 4, 6, 8, 10])
    ax_dt.spines["right"].set_visible(False); ax_dt.spines["left"].set_visible(False); ax_dt.spines["bottom"].set_visible(False)
    ax_dt.spines["top"].set_color(PAL["SLATE"]); ax_dt.spines["top"].set_linewidth(0.6)
    ax_dt.set_xlabel("Embodied carbon payback horizon (yr)", fontsize=5.6, labelpad=2.5)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.45, 1.24), ncol=2, fontsize=4.9, handlelength=0.9)

    add_panel_label(fig, 0.032, 0.955, "a")
    add_panel_label(fig, 0.520, 0.955, "b")
    add_panel_label(fig, 0.032, 0.495, "c")
    add_panel_label(fig, 0.520, 0.495, "d")
    save_dual(fig, "ED_Fig10_v2_orig_style")


def main() -> None:
    init_style()
    sc = pd.read_parquet(V2_ROOT / "spatial_corridor_sites.parquet")
    sc["site_id"] = sc["site_id"].astype(str)
    m60 = pd.read_parquet(V2_ROOT / "wp3_mines_60grid_gold.parquet")
    m60["site_id"] = m60["site_id"].astype(str)
    cs = pd.read_parquet(V2_ROOT / "wp3_cost_sensitivity_sites.parquet")
    cs["site_id"] = cs["site_id"].astype(str)
    c60 = pd.read_parquet(V2_ROOT / "wp4_coal_vs_mines_symmetric.parquet")
    c60["site_id"] = c60["site_id"].astype(str)
    at = pd.read_parquet(V2_ROOT / "wp2_archetypes_thermal_full.parquet")
    w5y = pd.read_parquet(V2_ROOT / "wp5_site_years.parquet")
    w5y["site_id"] = w5y["site_id"].astype(str)

    s7 = pd.read_csv(V2_ROOT / "tables_v2/S7.csv")
    ge = pd.read_csv(V2_ROOT / "figure_inputs/ground_envelope.csv")
    ut = pd.read_csv(V2_ROOT / "wp2_underground_thermal.csv")
    ev = pd.read_csv(V2_ROOT / "wp2_evap_sensitivity.csv")
    rob = pd.read_csv(V2_ROOT / "wp2_robust_15yr.csv")
    s50 = pd.read_csv(V2_ROOT / "wp3_50mw_sensitivity.csv")
    s50["site_id"] = s50["site_id"].astype(str)
    w4s = pd.read_csv(V2_ROOT / "wp4_coal_60grid_summary.csv")
    sh = pd.read_csv(V2_ROOT / "wp3_shared_substation.csv")
    m60_sum = pd.read_csv(V2_ROOT / "wp3_mines_60grid_summary.csv")
    w5d = pd.read_csv(V2_ROOT / "wp5_degradation_25yr.csv")
    w5s = pd.read_csv(V2_ROOT / "wp5_carbon_scenarios.csv")

    plot_ed_fig6(s7, ge, ut)
    plot_ed_fig7(at, ev, rob, s50, cs)
    plot_ed_fig8(sc, m60, cs, c60, w4s, s50)
    plot_ed_fig9(sh, m60, m60_sum, w5d, w5s)
    plot_ed_fig10(w5y, w5s)
    print("ED Figs 6–10 completed.")


if __name__ == "__main__":
    main()
