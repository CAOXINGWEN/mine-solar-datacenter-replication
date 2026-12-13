#!/usr/bin/env python3
"""Fig2 plotting routines for the Gold v2 baseline."""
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
    ps = pd.read_csv(V2_ROOT / "wp2_phase_surface.csv")
    rob = pd.read_csv(V2_ROOT / "wp2_robust_15yr.csv")
    wind = pd.read_csv(V2_ROOT / "wp2_wind.csv")
    rs = pd.read_csv(V2_ROOT / "wp2_reserve_stress.csv")
    ho = pd.read_csv(V2_ROOT / "wp2_holdout_27sites.csv")
    m60 = pd.read_parquet(V2_ROOT / "wp3_mines_60grid_gold.parquet")
    anova = pd.read_csv(V2_ROOT / "wp3_anova_variance.csv")
    sens = pd.read_csv(V2_ROOT / "wp3_sensitivity_summary.csv")

    fig = plt.figure(figsize=(7.20, 8.95), dpi=300)

    # =========================================================================
    # PANEL a: 2D Contour Phase Surface (4-site mean 19-yr alpha)
    # =========================================================================
    ax_a = fig.add_axes([0.095, 0.778, 0.365, 0.165])
    ax_acb = fig.add_axes([0.468, 0.784, 0.015, 0.152])

    ps_mean = ps.groupby(["h", "ratio_mean_load"])["green_share"].mean().unstack()
    # Restrict h <= 20 h and ratio in [0.35, 28] matching original Fig. 2a
    ps_sub = ps_mean.loc[ps_mean.index <= 24.0]
    X_r = ps_sub.columns.values.astype(float)
    Y_h = ps_sub.index.values.astype(float)
    Z_a = ps_sub.values * 100.0

    # Custom study earth-sage-teal-navy colormap
    cmap_a = LinearSegmentedColormap.from_list(
        "gold_phase",
        ["#F8F6EA", "#E6D2A2", "#CA9C5F", "#7EA37E", "#3B8E8C", "#246684", "#174267", "#0F2946"],
    )
    levels = np.linspace(15, 96, 42)
    cf = ax_a.contourf(X_r, Y_h, Z_a, levels=levels, cmap=cmap_a, extend="both", zorder=1)
    cs_lines = ax_a.contour(X_r, Y_h, Z_a, levels=[30, 50, 85], colors=["#FFFFFF"], linewidths=0.65, alpha=0.82, zorder=2)
    ax_a.clabel(cs_lines, fmt="%d%%", fontsize=5.2, inline=True, inline_spacing=3)
    cs_70 = ax_a.contour(X_r, Y_h, Z_a, levels=[70.0], colors=["#FFFFFF"], linewidths=1.35, linestyles="--", zorder=3)

    # Plot 4 open-pit 15-yr robust working points (h & pv_ratio)
    # Approximate mean facility load at 10 MW IT (Alibaba profile ~59.6% util * PUE ~1.105 = 6.58 MW)
    rob_land = rob[rob["series"] == "M1_robust_land_requirement"].set_index("site_code")
    mean_fac_mw = {"US-MET": 6.58, "ES-NIC": 6.56, "AU-COL": 6.54, "BR-PIT": 6.51}
    site_cols = {"AU-COL": PAL["AMBER"], "ES-NIC": PAL["TEAL"], "US-MET": PAL["NAVY_MD"], "BR-PIT": PAL["RUST"]}
    site_lbl_pos = {
        "AU-COL": (12.0, 18.6, "AU-COL (8 h)"),
        "ES-NIC": (12.0, 15.6, "ES-NIC (8 h)"),
        "BR-PIT": (12.0, 12.6, "BR-PIT (8 h)"),
        "US-MET": (12.0,  9.4, "US-MET (6 h)"),
    }
    for scode in ["AU-COL", "ES-NIC", "BR-PIT", "US-MET"]:
        row = rob_land.loc[scode]
        pv_r = float(row["pv_need_mwp"]) / mean_fac_mw[scode]
        h_r = float(row["robust_h"])
        ax_a.scatter([pv_r], [h_r], s=26, facecolor=site_cols[scode], edgecolor="white", lw=0.75, zorder=5)
        tx, ty, txt = site_lbl_pos[scode]
        ax_a.annotate(
            txt, xy=(pv_r, h_r), xytext=(tx, ty),
            fontsize=5.3, fontweight="bold", color="white",
            arrowprops=dict(arrowstyle="-", color="white", lw=0.6, alpha=0.85),
            ha="left", va="center", zorder=6,
        )

    ax_a.text(9.8, 3.0, "α = 70%\nfrontier", fontsize=5.3, fontweight="bold", color="#FCE7C8", ha="left", va="center", zorder=6)
    pv_min_d = wind["pv_ceiling"].min() * 100.0
    pv_max_d = wind["pv_ceiling"].max() * 100.0
    ax_a.text(0.42, 1.35, f"h = 0 diurnal ceiling:\nPV {pv_min_d:.1f}–{pv_max_d:.1f}%",
              fontsize=5.2, fontweight="bold", color=PAL["INK"], ha="left", va="bottom",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.78), zorder=6)

    ax_a.set_xscale("log")
    ax_a.set_xlim(0.35, 28.0)
    ax_a.set_ylim(0.0, 21.0)
    ax_a.set_xticks([0.5, 1, 2, 4, 8, 16])
    ax_a.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
    ax_a.set_yticks([0, 4, 8, 12, 16, 20])
    ax_a.set_xlabel("PV / mean facility load ratio", fontsize=6.4)
    ax_a.set_ylabel("Storage duration h (h)", fontsize=6.4)
    style_ax(ax_a, grid=None)

    cb = plt.colorbar(cf, cax=ax_acb, ticks=[20, 40, 60, 80])
    cb.ax.tick_params(labelsize=5.5, length=2.0, pad=1.5)
    cb.set_label("4-site mean 19-yr α (%)", fontsize=5.8, labelpad=2.5)
    cb.outline.set_linewidth(0.5)

    # =========================================================================
    # PANEL b: Horizontal Log-Scale PV Capacity Dumbbell at 10 MW IT (8 sites)
    # =========================================================================
    ax_b = fig.add_axes([0.595, 0.778, 0.355, 0.165])
    style_ax(ax_b, grid="x")

    order_b = ["US-MET", "BR-PIT", "ES-NIC", "AU-COL", "CN-LNC", "US-LIM", "PL-KWK", "UK-GLA"]
    y_b = np.arange(len(order_b))[::-1]

    for i, scode in enumerate(order_b):
        y = y_b[i]
        row = rob_land.loc[scode]
        pv_need = float(row["pv_need_mwp"])
        usable_ha = float(row["usable_area_ha"])
        # Net PV cap (MWp) = max(0, usable_ha - non-PV facility footprint ~3.7 ha) * 0.5 MWp/ha
        # Using land_ratio = land_need_ha / usable_area_ha directly so ratio matches Table S3!
        land_ratio = float(row["land_ratio"])
        pv_cap = max(2.0, pv_need / land_ratio)
        is_open = scode in ("US-MET", "BR-PIT", "ES-NIC", "AU-COL")

        if is_open:
            ax_b.plot([pv_need, pv_cap], [y, y], color=PAL["TEAL"], lw=1.6, zorder=2.5)
            ax_b.scatter([pv_need], [y], s=22, facecolor=PAL["NAVY"], edgecolor="white", lw=0.4, zorder=4)
            ax_b.scatter([pv_cap], [y], s=24, marker="s", facecolor="white", edgecolor=PAL["TEAL"], lw=1.0, zorder=4)
            surp = 1.0 / land_ratio
            lbl = f"{pv_need:.0f}→{pv_cap:,.0f} ({surp:.1f}×)" if surp >= 2.0 else f"{pv_need:.0f}→{pv_cap:.0f} ({surp:.2f}×)"
            ax_b.text(max(pv_need, pv_cap) * 1.14, y, lbl, ha="left", va="center",
                      fontsize=5.3, fontweight="bold", color=PAL["TEAL_DK"])
        else:
            ax_b.plot([pv_cap, pv_need], [y, y], color=PAL["RUST"], lw=1.35, ls=":", zorder=2.5)
            ax_b.scatter([pv_cap], [y], s=22, marker="s", facecolor=PAL["RUST"], edgecolor="white", lw=0.4, zorder=4)
            ax_b.scatter([pv_need], [y], s=22, facecolor="white", edgecolor=PAL["RUST"], lw=1.0, zorder=4)
            lbl = f"{pv_cap:.1f} vs {pv_need:.0f} (−{land_ratio:.1f}×)"
            ax_b.text(pv_need * 1.14, y, lbl, ha="left", va="center",
                      fontsize=5.3, fontweight="bold", color=PAL["RUST"])

    ax_b.axhline(3.5, color=PAL["MUTED"], lw=0.75, ls="--", zorder=1.5)
    ax_b.text(0.98, 0.56, "Open-pit surplus ↑", transform=ax_b.transAxes, ha="right", va="bottom",
              fontsize=5.2, fontweight="bold", color=PAL["TEAL_DK"])
    ax_b.text(0.98, 0.44, "Underground deficit ↓", transform=ax_b.transAxes, ha="right", va="top",
              fontsize=5.2, fontweight="bold", color=PAL["RUST"])

    ax_b.set_xscale("log")
    ax_b.set_xlim(3.5, 9500)
    ax_b.set_xticks([10, 50, 250, 1000, 5000])
    ax_b.set_xticklabels(["10", "50", "250", "1k", "5k"])
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(order_b, fontsize=5.8)
    ax_b.set_ylim(-0.65, 7.65)
    ax_b.set_xlabel("PV capacity at 10 MW IT (MWp, log scale)", fontsize=6.4)

    leg_b = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["NAVY"], ms=3.8, label="15-yr PV need"),
        Line2D([0], [0], marker="s", color="none", mfc="white", mec=PAL["TEAL"], mew=0.9, ms=4.0, label="Open-pit cap"),
        Line2D([0], [0], marker="s", color="none", mfc=PAL["RUST"], ms=3.8, label="Shaft yard cap"),
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=PAL["RUST"], mew=0.9, ms=3.8, label="Deficit need"),
    ]
    ax_b.legend(handles=leg_b, loc="upper left", bbox_to_anchor=(-0.05, 1.20),
                ncol=2, fontsize=5.1, handletextpad=0.25, columnspacing=0.65, labelspacing=0.2)

    # =========================================================================
    # PANEL c: Zero-Storage Diurnal Ceiling alpha (Pure PV vs 50/50 Wind+PV)
    # =========================================================================
    ax_c = fig.add_axes([0.095, 0.545, 0.370, 0.160])
    style_ax(ax_c, grid="x")

    w_df = wind.sort_values("hybrid_ceiling", ascending=False).reset_index(drop=True)
    y_c = np.arange(len(w_df))[::-1]

    ax_c.axvline(70.0, color=PAL["RUST"], lw=0.95, ls="--", zorder=1.5)
    ax_c.text(70.8, 0.45, "70% target", fontsize=5.2, fontweight="bold", color=PAL["RUST"], ha="left", va="center")

    for idx, row in w_df.iterrows():
        y = y_c[idx]
        p0 = float(row["pv_ceiling"]) * 100.0
        ph = float(row["hybrid_ceiling"]) * 100.0
        gain = ph - p0
        col = PAL["TEAL"] if ph >= 70.0 else PAL["NAVY_MD"]
        ax_c.plot([p0, ph], [y, y], color=col, lw=1.6, alpha=0.85, zorder=2.5)
        ax_c.scatter([p0], [y], s=20, facecolor=PAL["AMBER"], edgecolor="white", lw=0.35, zorder=4)
        ax_c.scatter([ph], [y], s=24, marker="D", facecolor=col, edgecolor="white", lw=0.35, zorder=4)
        ax_c.text(92.5, y, f"{ph:.1f}% (+{gain:.1f})", ha="left", va="center",
                  fontsize=5.3, fontweight="bold" if ph >= 70.0 else "normal",
                  color=PAL["TEAL_DK"] if ph >= 70.0 else PAL["SUBINK"])

    ax_c.set_xlim(38, 113)
    ax_c.set_xticks([40, 55, 70, 85])
    ax_c.set_xticklabels(["40%", "55%", "70%", "85%"])
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(w_df["site_code"], fontsize=5.8)
    ax_c.set_ylim(-0.65, 7.65)
    ax_c.set_xlabel("Zero-storage diurnal ceiling α (%; +pp gain)", fontsize=6.4)

    leg_c = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["AMBER"], ms=3.8, label="Pure PV (h = 0)"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["TEAL"], ms=3.8, label="50/50 Wind+PV (≥70%)"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["NAVY_MD"], ms=3.8, label="<70%"),
    ]
    ax_c.legend(handles=leg_c, loc="upper left", bbox_to_anchor=(-0.06, 1.18),
                ncol=3, fontsize=5.1, handletextpad=0.22, columnspacing=0.55)

    # =========================================================================
    # PANEL d: Drought Length (P90 & Max) + Right-Axis 100%-Res. Backup ENS %
    # =========================================================================
    ax_d = fig.add_axes([0.595, 0.545, 0.300, 0.160])
    ax_d2 = ax_d.twinx()
    style_ax(ax_d, grid="y")
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(True)
    ax_d2.spines["right"].set_color(PAL["RUST"])
    ax_d2.spines["right"].set_linewidth(0.65)

    sites_d = ["US-MET", "ES-NIC", "BR-PIT", "AU-COL"]
    # Historical 19-yr PVGIS low-irradiance drought lengths (meteorological property of coordinates)
    p90_d = [1.8, 2.8, 2.2, 3.8]
    max_d = [3.0, 7.0, 6.0, 11.0]
    # Exact Gold v2 4-yr residual ENS % of annual IT delivery (52,210 MWh/yr at 10 MW IT) at 100% reserve
    rs1 = rs[rs["reserve_fraction"] == 1.0].groupby("site_code")["eens_mwh"].mean()
    ens_pct = [float(rs1.loc[s]) / 52210.0 * 100.0 for s in sites_d]

    xd = np.arange(len(sites_d))
    w = 0.21
    ax_d.bar(xd - w - 0.02, p90_d, width=w, color=PAL["NAVY"], edgecolor="none", zorder=3, label="P90 drought")
    ax_d.bar(xd,            max_d, width=w, color=PAL["NAVY_LT"], edgecolor=PAL["NAVY"], lw=0.6, zorder=3, label="Max drought")
    ax_d2.bar(xd + w + 0.06, ens_pct, width=w, color=PAL["RUST_MD"], edgecolor=PAL["RUST_DK"], lw=0.55, zorder=3, label="100% reserve ENS %")

    for i in range(len(sites_d)):
        ax_d.text(xd[i], max_d[i] + 0.35, f"{int(max_d[i])} d", ha="center", va="bottom",
                  fontsize=5.4, fontweight="bold", color=PAL["NAVY_DK"])
        ax_d2.text(xd[i] + w + 0.11, ens_pct[i] + 0.06, f"{ens_pct[i]:.2f}%", ha="center", va="bottom",
                   fontsize=5.1, fontweight="bold", color=PAL["RUST"])

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(sites_d, fontsize=5.8)
    ax_d.set_ylim(0, 13.5)
    ax_d.set_yticks([0, 3, 6, 9, 12])
    ax_d.set_ylabel("Drought length (days)", fontsize=6.4, color=PAL["NAVY_DK"])
    ax_d.set_xlabel("Feasible open-pit archetypes", fontsize=6.4)
    ax_d2.set_ylim(0, 2.15)
    ax_d2.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_d2.tick_params(axis="y", colors=PAL["RUST"], labelsize=5.8)
    ax_d2.set_ylabel(r"Residual backup (% $\mathrm{yr^{-1}}$)", fontsize=6.3, color=PAL["RUST"])

    leg_d = [
        Patch(facecolor=PAL["NAVY"], edgecolor="none", label="P90 drought"),
        Patch(facecolor=PAL["NAVY_LT"], edgecolor=PAL["NAVY"], lw=0.6, label="Max drought"),
        Patch(facecolor=PAL["RUST_MD"], edgecolor=PAL["RUST_DK"], lw=0.55, label="Residual ENS %"),
    ]
    ax_d.legend(handles=leg_d, loc="upper left", bbox_to_anchor=(-0.08, 1.18),
                ncol=3, fontsize=5.1, handlelength=0.95, handletextpad=0.3, columnspacing=0.65)

    # =========================================================================
    # PANEL e: 4-yr ENS (symlog) vs Worst-Year Solar Share alpha Pareto Curves
    # =========================================================================
    ax_e = fig.add_axes([0.095, 0.305, 0.370, 0.160])
    style_ax(ax_e, grid="both")

    ax_e.axvline(70.0, color=PAL["RUST"], lw=0.95, ls="--", zorder=1.5)
    ax_e.text(76.2, 26000, "α ≥ 70%\ntarget", fontsize=5.2, fontweight="bold", color=PAL["RUST"], ha="center", va="top")

    rs_agg = rs.groupby(["site_code", "reserve_fraction"]).agg(
        worst_alpha=("green_share", "min"),
        ens4=("eens_mwh", "sum"),
    ).reset_index()

    markers_e = {"AU-COL": "o", "ES-NIC": "^", "BR-PIT": "s", "US-MET": "v"}
    cols_e = {"AU-COL": PAL["TEAL"], "ES-NIC": PAL["PLUM"], "BR-PIT": PAL["AMBER"], "US-MET": PAL["NAVY_MD"]}

    for scode in ["AU-COL", "ES-NIC", "BR-PIT", "US-MET"]:
        sub = rs_agg[rs_agg["site_code"] == scode].sort_values("reserve_fraction")
        ax_e.plot(sub["worst_alpha"] * 100.0, sub["ens4"], color=cols_e[scode], lw=0.95, alpha=0.80, zorder=3)
        # Plot key points (0, 0.2, 0.5, 0.8, 1.0)
        key = sub[sub["reserve_fraction"].round(1).isin([0.0, 0.2, 0.5, 0.8, 1.0])]
        ax_e.scatter(key["worst_alpha"] * 100.0, key["ens4"], s=18, marker=markers_e[scode],
                     facecolor="white", edgecolor=cols_e[scode], lw=0.85, zorder=4)

    # Median curve across 4 sites
    med_e = rs_agg.groupby("reserve_fraction").agg(
        worst_alpha=("worst_alpha", "median"),
        ens4=("ens4", "median"),
    ).reset_index().sort_values("reserve_fraction")
    ax_e.plot(med_e["worst_alpha"] * 100.0, med_e["ens4"], color=PAL["NAVY_DK"], lw=1.9, zorder=5)

    # Annotate key reserve fractions along median curve
    for rf, txt, off in [
        (0.0, "0% reserve", (-2.8, 0.0)),
        (0.3, "30%", (1.1, 0.0)),
        (0.5, "50%", (0.9, -450.0)),
        (1.0, "100% reserve", (0.8, -500)),
    ]:
        row_m = med_e[np.isclose(med_e["reserve_fraction"], rf)].iloc[0]
        mx, my = float(row_m["worst_alpha"] * 100.0), float(row_m["ens4"])
        ax_e.scatter([mx], [my], s=20, facecolor=PAL["NAVY_DK"], edgecolor="white", lw=0.4, zorder=6)
        if rf == 0.0:
            ax_e.annotate(f"0% reserve\n({mx:.1f}%, {my/1000:.1f}k)", xy=(mx, my), xytext=(61.5, 11500),
                          fontsize=5.1, fontweight="bold", color=PAL["NAVY_DK"],
                          arrowprops=dict(arrowstyle="->", color=PAL["NAVY_DK"], lw=0.65), ha="center", va="center")
        elif rf == 1.0:
            ax_e.annotate(f"100% reserve\n({mx:.1f}%, {my/1000:.2f}k)", xy=(mx, my), xytext=(59.5, 220),
                          fontsize=5.1, fontweight="bold", color=PAL["NAVY_DK"],
                          arrowprops=dict(arrowstyle="->", color=PAL["NAVY_DK"], lw=0.65), ha="center", va="center")
        else:
            ax_e.text(mx + off[0], my + off[1], txt, fontsize=5.1, fontweight="bold", color=PAL["NAVY_DK"],
                      ha="left", va="center",
                      bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.78), zorder=7)

    ax_e.set_yscale("symlog", linthresh=500)
    ax_e.set_xlim(53.0, 78.5)
    ax_e.set_ylim(0, 32000)
    ax_e.set_yticks([0, 500, 2000, 5000, 15000])
    ax_e.set_yticklabels(["0", "500", "2k", "5k", "15k"])
    ax_e.set_xlabel("Worst-year solar share α (%)", fontsize=6.4)
    ax_e.set_ylabel("4-yr ENS (MWh, symlog)", fontsize=6.4)

    leg_e = [
        Line2D([0], [0], marker="o", color=cols_e["AU-COL"], mfc="white", ms=3.5, lw=0.9, label="AU-COL"),
        Line2D([0], [0], marker="^", color=cols_e["ES-NIC"], mfc="white", ms=3.5, lw=0.9, label="ES-NIC"),
        Line2D([0], [0], marker="s", color=cols_e["BR-PIT"], mfc="white", ms=3.5, lw=0.9, label="BR-PIT"),
        Line2D([0], [0], marker="v", color=cols_e["US-MET"], mfc="white", ms=3.5, lw=0.9, label="US-MET"),
        Line2D([0], [0], color=PAL["NAVY_DK"], lw=1.8, label="Median"),
    ]
    ax_e.legend(handles=leg_e, loc="upper left", bbox_to_anchor=(-0.05, 1.22),
                ncol=3, fontsize=5.0, handlelength=1.1, handletextpad=0.3, columnspacing=0.65, labelspacing=0.2)

    # =========================================================================
    # PANEL f: 27-Site Holdout Validation Half-Violin + Jitter (v2 Gold)
    # =========================================================================
    ax_f = fig.add_axes([0.595, 0.305, 0.355, 0.160])
    style_ax(ax_f, grid="y")

    ho_pos_ids = ho[(ho["objective"] == "physical") & (ho["year"] == 2020) & (ho["k"] > 0)]["site_id"].unique()
    ho_tr = ho[(ho["objective"] == "physical") & (ho["year"] <= 2019) & (ho["site_id"].isin(ho_pos_ids))]["green_share"].values * 100.0
    ho_p  = ho[(ho["objective"] == "physical") & (ho["year"] >= 2020) & (ho["site_id"].isin(ho_pos_ids))]
    ho_ec = ho[(ho["objective"] == "economic_own_min") & (ho["year"] >= 2020) & (ho["site_id"].isin(ho_pos_ids))]

    pass_p = int(ho_p.groupby("site_id")["joint_pass"].all().sum())
    pass_e = int(ho_ec.groupby("site_id")["joint_pass"].all().sum())
    pass_tr_pct = 100.0 * (ho_tr >= 70.0).mean()

    groups_f = [
        (0, ho_tr, PAL["NAVY_MD"], PAL["NAVY_LT"], f"{pass_tr_pct:.0f}% yr ≥70%", "Train 15-yr\n(2005–2019)"),
        (1, ho_p["green_share"].values * 100.0, PAL["TEAL"], PAL["TEAL_LT"], f"{pass_p}/25 ({100*pass_p/25:.0f}%)", "Holdout phys.\n(2020–2023)"),
        (2, ho_ec["green_share"].values * 100.0, PAL["SAGE"], PAL["SAGE_LT"], f"{pass_e}/25 ({100*pass_e/25:.0f}%)", "Holdout econ.\n(2020–2023)"),
    ]

    ax_f.axhline(70.0, color=PAL["RUST"], lw=0.95, ls="--", zorder=1.5)
    rng = np.random.default_rng(42)
    y_grid_f = np.linspace(67.0, 81.0, 200)

    for xpos, vals, col_l, col_f, hdr, xlbl in groups_f:
        # Left jittered scatter (subsample train slightly for crisp visibility, show all 100 holdout points)
        pts = vals if len(vals) <= 120 else rng.choice(vals, size=120, replace=False)
        jit = rng.uniform(-0.22, -0.04, size=len(pts))
        ok = pts >= 70.0
        ax_f.scatter(xpos + jit[ok], pts[ok], s=10, facecolor=PAL["TEAL"], edgecolor="white", lw=0.2, alpha=0.80, zorder=3)
        if (~ok).any():
            ax_f.scatter(xpos + jit[~ok], pts[~ok], s=11, facecolor=PAL["RUST"], edgecolor="white", lw=0.2, alpha=0.88, zorder=3.5)

        # Right half-violin KDE clipped to [min(vals)-0.5, max(vals)+0.5]
        y_lo, y_hi = max(67.2, vals.min() - 0.5), min(79.6, vals.max() + 0.5)
        yg_loc = np.linspace(y_lo, y_hi, 160)
        kde = gaussian_kde(vals, bw_method=0.35)(yg_loc)
        kde = kde / max(kde.max(), 1e-9) * 0.28
        ax_f.fill_betweenx(yg_loc, xpos + 0.03, xpos + 0.03 + kde, color=col_f, alpha=0.68, zorder=2)
        ax_f.plot(xpos + 0.03 + kde, yg_loc, color=col_l, lw=0.95, zorder=3)

        # IQR & median bar on violin spine
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax_f.plot([xpos + 0.03, xpos + 0.03], [q25, q75], color=PAL["NAVY_DK"], lw=1.8, zorder=4)
        ax_f.scatter([xpos + 0.03], [q50], s=16, facecolor="white", edgecolor=PAL["NAVY_DK"], lw=0.9, zorder=5)
        ax_f.text(xpos, 79.9, hdr, ha="center", va="bottom", fontsize=5.2, fontweight="bold",
                  color=PAL["TEAL_DK"] if xpos > 0 else PAL["NAVY_DK"])

    ax_f.text(0.02, 0.98, "Strict 4-yr pass (25 pos. / 27 sites)", transform=ax_f.transAxes,
              ha="left", va="top", fontsize=5.2, color=PAL["SUBINK"])
    ax_f.annotate("α = 70%", xy=(2.22, 70.0), xytext=(2.05, 67.8),
                  fontsize=5.3, fontweight="bold", color=PAL["RUST"],
                  arrowprops=dict(arrowstyle="->", color=PAL["RUST"], lw=0.65), ha="center", va="center")

    ax_f.set_xticks([0, 1, 2])
    ax_f.set_xticklabels([g[5] for g in groups_f], fontsize=5.6)
    ax_f.set_xlim(-0.45, 2.50)
    ax_f.set_ylim(67.2, 83.2)
    ax_f.set_yticks([68, 70, 74, 78])
    ax_f.set_ylabel("Annual α (%)\n(n = 100 holdout site-yrs)", fontsize=6.1)

    leg_f = [
        Line2D([0], [0], marker="o", color="none", mfc=PAL["TEAL"], ms=3.8, label="Site-yr ≥ 70%"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["RUST"], ms=3.8, label="Site-yr < 70%"),
    ]
    ax_f.legend(handles=leg_f, loc="upper left", bbox_to_anchor=(0.0, 1.18),
                ncol=2, fontsize=5.2, handletextpad=0.25, columnspacing=0.8)

    # =========================================================================
    # PANEL g: Global Physical IT (GW) vs alpha by Slope + Fixed-8h Marker
    # =========================================================================
    ax_g = fig.add_axes([0.095, 0.068, 0.370, 0.155])
    style_ax(ax_g, grid="y")

    m_g = m60[(m60["cohort"] == "clean") & (m60["supply_c"] == 35) & (m60["eta"] == 0.65)]
    piv_g = m_g.pivot_table(index="alpha", columns="slope_deg", values="kmax", aggfunc="sum") / 1000.0
    alphas_g = [0.5, 0.6, 0.7, 0.8, 0.9]
    xg = np.arange(len(alphas_g))
    s5 = np.array([piv_g.loc[a, 5] for a in alphas_g])
    s10 = np.array([piv_g.loc[a, 10] for a in alphas_g])
    s15 = np.array([piv_g.loc[a, 15] for a in alphas_g])

    ax_g.bar(xg, s5, width=0.52, color=PAL["AMBER"], edgecolor="white", lw=0.4, zorder=3, label="≤5°")
    ax_g.bar(xg, s10 - s5, bottom=s5, width=0.52, color=PAL["TEAL"], edgecolor="white", lw=0.4, zorder=3, label="+5°–10°")
    ax_g.bar(xg, s15 - s10, bottom=s10, width=0.52, color=PAL["NAVY"], edgecolor="white", lw=0.4, zorder=3, label="+10°–15°")

    # Fixed 8 h marker at 70% (4.99 vs 5.01 GW)
    f8_gw = float(sens[(sens["cohort"] == "clean") & (sens["scenario"] == "fixed8_si")]["physical_gw"].iloc[0])
    ax_g.scatter([2], [f8_gw], s=32, marker="*", facecolor="white", edgecolor=PAL["RUST"], lw=0.85, zorder=5)

    for i in range(len(alphas_g)):
        if i == 2:
            ax_g.text(xg[i], s15[i] + 0.18, f"{f8_gw:.2f} → {s15[i]:.2f}", ha="center", va="bottom",
                      fontsize=5.4, fontweight="bold", color=PAL["RUST"])
        else:
            ax_g.text(xg[i], s15[i] + 0.16, f"{s15[i]:.2f}", ha="center", va="bottom",
                      fontsize=5.5, fontweight="bold", color=PAL["NAVY_DK"])

    # Top-right summary box
    g_min = float(m60[(m60["cohort"] == "clean") & (m60["eta"] == 0.65)].groupby(["alpha", "supply_c", "slope_deg"])["kmax"].sum().min() / 1000.0)
    g_max = float(m60[(m60["cohort"] == "clean") & (m60["eta"] == 0.65)].groupby(["alpha", "supply_c", "slope_deg"])["kmax"].sum().max() / 1000.0)
    pct_5_15 = 100.0 * (s5[2] / s15[2] - 1.0)
    ax_g.text(0.98, 0.94,
              f"60-grid: {g_min:.2f}–{g_max:.2f} GW\n70% flex vs 8 h: +{(s15[2]-f8_gw)*1000:.0f} MW\n≤5° vs ≤15°: {pct_5_15:.0f}%",
              transform=ax_g.transAxes, ha="right", va="top", fontsize=5.1, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.25", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.5))

    ax_g.set_xticks(xg)
    ax_g.set_xticklabels([f"{int(a*100)}%" for a in alphas_g])
    ax_g.set_ylim(0, 8.2)
    ax_g.set_yticks([0, 2, 4, 6, 8])
    ax_g.set_xlabel("On-site solar target α (T = 35 °C, η = 0.65)", fontsize=6.4)
    ax_g.set_ylabel("Global physical IT (GW)", fontsize=6.4)

    leg_g = [
        Patch(facecolor=PAL["AMBER"], edgecolor="none", label="≤5°"),
        Patch(facecolor=PAL["TEAL"], edgecolor="none", label="+5°–10°"),
        Patch(facecolor=PAL["NAVY"], edgecolor="none", label="+10°–15°"),
        Line2D([0], [0], marker="*", color="none", mfc="white", mec=PAL["RUST"], mew=0.8, ms=5.5, label="Fixed 8 h (70%)"),
    ]
    ax_g.legend(handles=leg_g, loc="upper left", bbox_to_anchor=(-0.05, 1.19),
                ncol=4, fontsize=5.1, handlelength=0.9, handletextpad=0.28, columnspacing=0.6)

    # =========================================================================
    # PANEL h: 100% Horizontal Stacked 60-Scenario Variance Share Bars
    # =========================================================================
    ax_h = fig.add_axes([0.595, 0.068, 0.320, 0.155])
    style_ax(ax_h, grid="x")

    rows_h = [
        ("clean", "physical_gw", "Isolated, physical"),
        ("clean", "econ_gw",     r"Isolated $\mathrm{E_{cost}}$"),
        ("mixed", "physical_gw", "Mixed Phys."),
        ("mixed", "econ_gw",     r"Mixed $\mathrm{E_{cost}}$"),
    ]
    yh = np.arange(len(rows_h))[::-1]

    t_main_vals = []
    for i, (coh, met, lbl) in enumerate(rows_h):
        y = yh[i]
        sub = anova[(anova["cohort"] == coh) & (anova["metric"] == met)].set_index("term")["variance_fraction"] * 100.0
        va = float(sub.get("alpha", 0.0))
        vs = float(sub.get("slope_deg", 0.0))
        vi = float(sub.get("alpha × slope_deg", 0.0))
        vt = max(0.0, 100.0 - va - vs - vi)
        t_main_vals.append(float(sub.get("supply_c", 0.0)))

        ax_h.barh(y, va, height=0.52, color=PAL["NAVY"], edgecolor="white", lw=0.4, zorder=3)
        ax_h.barh(y, vs, left=va, height=0.52, color=PAL["TEAL"], edgecolor="white", lw=0.4, zorder=3)
        ax_h.barh(y, vi, left=va + vs, height=0.52, color=PAL["NAVY_LT"], edgecolor="white", lw=0.4, zorder=3)
        ax_h.barh(y, vt, left=va + vs + vi, height=0.52, color=PAL["AMBER"], edgecolor="none", zorder=3)

        ax_h.text(va * 0.5, y, f"{va:.1f}%", ha="center", va="center", fontsize=5.3, fontweight="bold", color="white", zorder=4)
        if vs >= 12.0:
            ax_h.text(va + vs * 0.5, y, f"{vs:.1f}%", ha="center", va="center", fontsize=5.2, fontweight="bold", color="white", zorder=4)
        ax_h.text(102.2, y, f"{va + vs:.1f}%", ha="left", va="center", fontsize=5.4, fontweight="bold", color=PAL["NAVY_DK"])

    ax_h.text(102.2, 3.58, "α + θ", ha="left", va="bottom", fontsize=5.4, fontweight="bold", color=PAL["NAVY_DK"])
    ax_h.text(0.50, 0.06,
              f"Isolated α + θ = 98.6–99.0% | T main = {min(t_main_vals):.2f}–{max(t_main_vals):.2f}%",
              ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.22", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.45),
              transform=ax_h.transAxes)

    ax_h.set_yticks(yh)
    ax_h.set_yticklabels([r[2] for r in rows_h], fontsize=5.6)
    ax_h.set_xlim(0, 100)
    ax_h.set_ylim(-1.15, 3.65)
    ax_h.set_xticks([0, 25, 50, 75, 100])
    ax_h.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_h.set_xlabel("Equal-grid 60-scenario variance share (%)", fontsize=6.4)

    leg_h = [
        Patch(facecolor=PAL["NAVY"], edgecolor="none", label="Solar α"),
        Patch(facecolor=PAL["TEAL"], edgecolor="none", label="Slope θ"),
        Patch(facecolor=PAL["NAVY_LT"], edgecolor="none", label="α × θ"),
        Patch(facecolor=PAL["AMBER"], edgecolor="none", label="T & other"),
    ]
    ax_h.legend(handles=leg_h, loc="upper left", bbox_to_anchor=(-0.05, 1.19),
                ncol=4, fontsize=5.1, handlelength=0.9, handletextpad=0.25, columnspacing=0.6)

    # Panel letters a–h (strictly aligned 4x2 grid)
    add_panel_label(fig, 0.032, 0.966, "a")
    add_panel_label(fig, 0.515, 0.966, "b")
    add_panel_label(fig, 0.032, 0.732, "c")
    add_panel_label(fig, 0.515, 0.732, "d")
    add_panel_label(fig, 0.032, 0.494, "e")
    add_panel_label(fig, 0.515, 0.494, "f")
    add_panel_label(fig, 0.032, 0.254, "g")
    add_panel_label(fig, 0.515, 0.254, "h")

    save_dual(fig, "Fig2_v2_orig_style")


if __name__ == "__main__":
    main()
