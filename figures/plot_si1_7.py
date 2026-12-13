#!/usr/bin/env python3
"""Si1 7 plotting routines for the Gold v2 baseline."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

from style import (
    ROOT, V2_ROOT, PAL, init_style, style_ax, add_panel_label,
    load_cn_coal_ids, load_master_numbers, save_dual,
)


def plot_si_fig1(cb, m60, m60_sum, wdpa_s, cn_coal_ids) -> None:
    """SI Fig. S1 (4 panels a–d): CN Coal Closure Years, Top-10 Clean+Mixed, Slope Thresholds, Audited Area Cohorts."""
    fig = plt.figure(figsize=(7.20, 8.20), dpi=300)

    # Panel a: Documented China coal-mine closure year (2011–2019, upstream archive metadata unchanged)
    ax_a = fig.add_axes([0.115, 0.585, 0.355, 0.320])
    style_ax(ax_a, grid="y")
    archive=pd.read_parquet(ROOT/'data/diagnostics/e08_china_closure_year_counts.parquet').sort_values('Closure_Year')
    yrs=archive.Closure_Year.astype(int).to_numpy()
    cnts=archive.unique_uid.to_numpy()
    cols = [PAL["NAVY_DK"] if y in (2013, 2014, 2016) else PAL["NAVY_MD"] for y in yrs]
    ax_a.axvspan(2012.5, 2016.5, color=PAL["AMBER_BG"], alpha=0.65, zorder=0.5)
    ax_a.bar(yrs, cnts, width=0.62, color=cols, zorder=3)
    for y, c in zip(yrs, cnts):
        ax_a.text(y, c + 45, f"{c:,}", ha="center", va="bottom", fontsize=4.8, fontweight="bold" if c >= 2000 else "normal", color=PAL["NAVY_DK"])
    ax_a.text(2014.5, 2680, "2013–2016 wave (65.0%)", ha="center", va="center", fontsize=5.1, fontweight="bold", color=PAL["AMBER_DK"])
    ax_a.text(0.97, 0.94, "Total: 11,715 UIDs\nMatched: 441 sites\nCorridor non-ovl.: 232",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=4.9, color=PAL["INK"],
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["LIGHT"], lw=0.45))
    ax_a.set_xticks(yrs); ax_a.set_ylim(0, 2900); ax_a.set_yticks([0, 500, 1000, 1500, 2000, 2500])
    ax_a.set_xlabel("Documented coal-mine closure year", fontsize=6.0)
    ax_a.set_ylabel("Closed mines in archive (UIDs)", fontsize=6.0)

    # Panel b: Top-10 countries Documented non-ovl. (5.01 GW) + Mixed 1 km (+3.53 GW)
    ax_b = fig.add_axes([0.585, 0.585, 0.355, 0.320])
    style_ax(ax_b, grid="x")
    c_cl = cb[cb.cohort == "clean"].set_index("country")["physical_gw"]
    c_mx = cb[cb.cohort == "mixed"].set_index("country")["physical_gw"]
    all_c = pd.DataFrame({"clean": c_cl, "mixed": c_mx}).fillna(0.0)
    all_c["tot"] = all_c["clean"] + all_c["mixed"]
    top10 = all_c.sort_values("tot", ascending=False).head(10)
    yb = np.arange(len(top10))[::-1]
    sh_n = {"United States": "USA", "South Africa": "South Africa"}
    for i, (c, r) in enumerate(top10.iterrows()):
        y = yb[i]
        ax_b.barh(y, r["clean"], height=0.58, color=PAL["NAVY_DK"], zorder=3, label=f"Non-ovl. (1,104; {c_cl.sum():.2f} GW)" if i == 0 else None)
        ax_b.barh(y, r["mixed"], left=r["clean"], height=0.58, color=PAL["AMBER_LT"], edgecolor=PAL["AMBER"], lw=0.55, zorder=3, label=f"Mixed 1 km (419; {c_mx.sum():.2f} GW)" if i == 0 else None)
        lbl = f"{r['clean']:.2f} + {r['mixed']:.2f}" if r["mixed"] >= 0.01 else f"{r['clean']:.2f}"
        ax_b.text(r["tot"] + 0.08, y, lbl, ha="left", va="center", fontsize=5.0, fontweight="bold" if i < 3 else "normal", color=PAL["INK"])
    ax_b.set_yticks(yb); ax_b.set_yticklabels([sh_n.get(c, c) for c in top10.index], fontsize=5.3)
    ax_b.set_xlim(0, 5.1); ax_b.set_xticks([0, 1, 2, 3, 4])
    ax_b.set_xlabel("Corridor physical IT capacity (GW; symmetric baseline)", fontsize=5.9)
    ax_b.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.15), ncol=1, fontsize=4.9, handlelength=0.9)

    # Panel c: Slope thresholds (<=5°, <=10°, <=15°) Non-ovl. vs Inclusive GW & >=50 MW counts
    ax_c = fig.add_axes([0.115, 0.115, 0.355, 0.340])
    style_ax(ax_c, grid="y")
    sls = [5, 10, 15]
    xc = np.arange(3); wc = 0.34
    cl_g, inc_g, n50s = [], [], []
    for sl in sls:
        rc = m60_sum[(m60_sum.cohort == "clean") & (m60_sum.alpha == 0.7) & (m60_sum.supply_c == 35) & (m60_sum.slope_deg == sl)].iloc[0]
        rm = m60_sum[(m60_sum.cohort == "mixed") & (m60_sum.alpha == 0.7) & (m60_sum.supply_c == 35) & (m60_sum.slope_deg == sl)].iloc[0]
        cl_g.append(float(rc["physical_gw"]))
        inc_g.append(float(rc["physical_gw"] + rm["physical_gw"]))
        n50s.append(int(rc["n50"]))
    ax_c.bar(xc - wc * 0.5, cl_g, width=wc, color=PAL["NAVY_DK"], zorder=3, label="Non-ovl. (n = 1,104)")
    ax_c.bar(xc + wc * 0.5, inc_g, width=wc, color=PAL["TEAL_LT"], edgecolor=PAL["TEAL"], lw=0.65, zorder=3, label="Inclusive (n = 1,523)")
    for i in range(3):
        ax_c.text(xc[i] - wc * 0.5, cl_g[i] + 0.15, f"{cl_g[i]:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=PAL["NAVY_DK"])
        ax_c.text(xc[i] + wc * 0.5, inc_g[i] + 0.15, f"{inc_g[i]:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=PAL["TEAL_DK"])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([f"≤{sl}°\n({n50} ≥50 MW)" for sl, n50 in zip(sls, n50s)], fontsize=5.3)
    ax_c.set_ylim(0, 10.2); ax_c.set_ylabel("IT capacity (GW)", fontsize=6.1)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2, fontsize=5.0, handlelength=0.9)

    # Panel d: 4-cohort audited buildable area half-violin + jitter (log scale)
    ax_d = fig.add_axes([0.585, 0.115, 0.355, 0.340])
    style_ax(ax_d, grid="y")
    mb = m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 15) & (m60.eta == 0.65)]
    mm = m60[(m60.cohort == "mixed") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 15) & (m60.eta == 0.65)]
    w_m = wdpa_s[wdpa_s.kind == "mine"][["site_id", "cohort", "all_0km_clean_15_ha"]]
    mb = mb.merge(w_m, on=["site_id", "cohort"], how="left")
    mm = mm.merge(w_m, on=["site_id", "cohort"], how="left")

    g_core_c = mb[~mb.site_id.isin(cn_coal_ids)]
    g_cn_c   = mb[mb.site_id.isin(cn_coal_ids)]
    g_core_m = mm[mm.country != "China"]
    g_cn_m   = mm[mm.country == "China"]

    cohorts_d = [
        ("Core\nnon-ovl.", g_core_c, PAL["NAVY"],  PAL["NAVY_LT"]),
        ("Core\nmixed",    g_core_m, PAL["AMBER"], PAL["AMBER_LT"]),
        ("CN coal\nnon-ovl.", g_cn_c, PAL["TEAL"], PAL["TEAL_LT"]),
        ("CN\nmixed",      g_cn_m,   PAL["RUST"],  PAL["RUST_LT"]),
    ]
    ax_d.axhspan(212, 732, color=PAL["TEAL_BG"], alpha=0.55, zorder=0.5)
    ax_d.text(3.45, 920, "50 MW, 70% band", ha="right", va="bottom", fontsize=4.9, fontweight="bold", color=PAL["TEAL_DK"])
    rng = np.random.default_rng(13)
    for i, (lbl, df_i, col_l, col_f) in enumerate(cohorts_d):
        vals = df_i["all_0km_clean_15_ha"].dropna().values
        pos_v = vals[vals >= 0.1]
        logv = np.log10(pos_v)
        pts = logv if len(logv) <= 140 else rng.choice(logv, 140, replace=False)
        ax_d.scatter(i + rng.uniform(-0.24, -0.04, len(pts)), 10 ** pts, s=6, facecolor=col_l, edgecolor="none", alpha=0.65, zorder=3)
        yg = np.linspace(max(-1.0, logv.min() - 0.15), min(4.1, logv.max() + 0.15), 120)
        kde = gaussian_kde(logv, bw_method=0.35)(yg)
        kde = kde / max(kde.max(), 1e-9) * 0.30
        ax_d.fill_betweenx(10 ** yg, i + 0.04, i + 0.04 + kde, color=col_f, alpha=0.68, zorder=2)
        ax_d.plot(i + 0.04 + kde, 10 ** yg, color=col_l, lw=0.85, zorder=3)
        q25, q50, q75 = np.percentile(logv, [25, 50, 75])
        ax_d.plot([i + 0.04, i + 0.04], [10 ** q25, 10 ** q75], color=PAL["NAVY_DK"], lw=1.6, zorder=4)
        ax_d.scatter([i + 0.04], [10 ** q50], s=14, facecolor="white", edgecolor=PAL["NAVY_DK"], lw=0.85, zorder=5)
        gw_i = float(df_i["kmax"].sum() / 1000.0)
        ax_d.text(i, 17000, f"{gw_i:.2f} GW\nn={len(df_i)}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=col_l)

    ax_d.set_yscale("log"); ax_d.set_ylim(0.08, 35000); ax_d.set_xlim(-0.5, 3.6)
    ax_d.set_xticks(range(4)); ax_d.set_xticklabels([c[0] for c in cohorts_d], fontsize=5.2)
    ax_d.set_yticks([0.1, 1, 10, 100, 1000, 10000]); ax_d.set_yticklabels(["0.1", "1", "10", "100", "1k", "10k"])
    ax_d.set_ylabel("Audited buildable area (ha, positive)", fontsize=5.9)
    ax_d.set_xlabel("Documented cohort & 1 km conflict status", fontsize=5.9)

    add_panel_label(fig, 0.032, 0.955, "a")
    add_panel_label(fig, 0.518, 0.955, "b")
    add_panel_label(fig, 0.032, 0.495, "c")
    add_panel_label(fig, 0.518, 0.495, "d")
    save_dual(fig, "SI_Fig_S1_v2_orig_style")


def plot_si_fig2(ho, m60, ws, rs, w4s, sens) -> None:
    """SI Fig. S2 (6 panels a–f): 27-site Train vs Holdout, 2025 vs 3-yr Robust Scatter, 2x2 Causal Reserve, Annual Holdout, WDPA/Storage Deltas, Coal 60-Grid."""
    fig = plt.figure(figsize=(7.20, 9.25), dpi=300)

    # Panel a: 27-site Training (2005-19) vs Holdout (2020-23) parity scatter
    ax_a = fig.add_axes([0.105, 0.720, 0.365, 0.215])
    style_ax(ax_a, grid="both")
    hp = ho[ho.objective == "physical"]
    pos_ids = hp[(hp.year == 2020) & (hp.k > 0)]["site_id"].unique()
    hp = hp[hp.site_id.isin(pos_ids)]
    tr_m = hp[hp.year <= 2019].groupby("site_id")["green_share"].mean() * 100.0
    ho_m = hp[hp.year >= 2020].groupby("site_id")["green_share"].mean() * 100.0
    ho_p4 = hp[hp.year >= 2020].groupby("site_id")["joint_pass"].all()
    ax_a.plot([69, 77], [69, 77], color=PAL["NAVY_DK"], lw=0.85, ls="--", zorder=2)
    ax_a.axhline(70.0, color=PAL["RUST"], lw=0.7, ls=":", zorder=1.5)
    for sid in pos_ids:
        col = PAL["TEAL"] if bool(ho_p4.loc[sid]) else PAL["RUST"]
        ax_a.scatter([tr_m.loc[sid]], [ho_m.loc[sid]], s=22, facecolor=col, edgecolor="white", lw=0.35, zorder=4)
    ax_a.text(0.04, 0.94, f"n = {len(pos_ids)} positive sites\nStrict 4-yr pass: {int(ho_p4.sum())}/{len(pos_ids)}\nMedian Δ: {(ho_m-tr_m).median():+.2f} pp",
              transform=ax_a.transAxes, ha="left", va="top", fontsize=4.9, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["LIGHT"], lw=0.45))
    ax_a.set_xlim(69.5, 76.5); ax_a.set_ylim(69.5, 76.5)
    ax_a.set_xlabel("Training 15-yr mean α (%)", fontsize=5.9); ax_a.set_ylabel("Holdout 4-yr mean α (%)", fontsize=5.9)

    # Panel b: 2025 Gold v2 vs 2023-2025 3-yr robust log-log site parity scatter
    ax_b = fig.add_axes([0.580, 0.720, 0.365, 0.215])
    style_ax(ax_b, grid="both")
    mb = m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 15) & (m60.eta == 0.65)][["site_id", "kmax"]]
    r3 = ws[(ws.cohort == "clean") & (ws.scenario == "robust3") & (ws.alpha == 0.7)][["site_id", "kmax"]]
    m_rb = mb.merge(r3, on="site_id", suffixes=("_25", "_r3"))
    m_rb = m_rb[(m_rb.kmax_25 > 0.05) & (m_rb.kmax_r3 > 0.05)]
    corr = float(m_rb["kmax_25"].corr(m_rb["kmax_r3"]))
    ax_b.plot([0.04, 150], [0.04, 150], color=PAL["NAVY_DK"], lw=0.8, ls="--", zorder=2)
    ax_b.fill_between([0.04, 150], [0.036, 135], [0.044, 165], color=PAL["NAVY_BG"], alpha=0.55, zorder=1)
    ax_b.scatter(m_rb["kmax_25"], m_rb["kmax_r3"], s=8, facecolor=PAL["AMBER"], edgecolor="none", alpha=0.72, zorder=3)
    ax_b.text(0.04, 0.94, f"n = {len(m_rb)} non-ovl. (>0.05 MW)\nr = {corr:.4f} | ±10% band\n3-yr rob.: {r3.kmax.sum()/1000:.2f} vs {mb.kmax.sum()/1000:.2f} GW",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["LIGHT"], lw=0.45))
    ax_b.set_xscale("log"); ax_b.set_yscale("log"); ax_b.set_xlim(0.05, 130); ax_b.set_ylim(0.05, 130)
    ax_b.set_xlabel("2025 symmetric baseline IT (MW)", fontsize=5.9); ax_b.set_ylabel("2023–2025 3-yr robust IT (MW)", fontsize=5.9)

    # Panel c: 2x2 sub-panels of 2020–2023 causal reserve trajectories for 4 open-pit archetypes
    sub_c = [("US-MET", [0.105, 0.515, 0.165, 0.100], PAL["NAVY_MD"]),
             ("ES-NIC", [0.298, 0.515, 0.165, 0.100], PAL["TEAL"]),
             ("AU-COL", [0.105, 0.390, 0.165, 0.100], PAL["AMBER"]),
             ("BR-PIT", [0.298, 0.390, 0.165, 0.100], PAL["RUST"])]
    ymks = {2020: "o", 2021: "s", 2022: "^", 2023: "D"}
    for idx_s, (sc_n, rect, col) in enumerate(sub_c):
        ax_ci = fig.add_axes(rect)
        style_ax(ax_ci, grid="y")
        ax_ci.axhline(70.0, color=PAL["RUST"], lw=0.65, ls="--", zorder=1.5)
        for yr, mk in ymks.items():
            sub = rs[(rs.site_code == sc_n) & (rs.year == yr) & (rs.reserve_fraction.round(1).isin([0.0, 0.5, 1.0]))].sort_values("reserve_fraction")
            ax_ci.plot(sub["eens_mwh"], sub["green_share"] * 100.0, color=col, lw=0.85, alpha=0.75, zorder=3)
            ax_ci.scatter(sub["eens_mwh"], sub["green_share"] * 100.0, s=11, marker=mk, facecolor=col, edgecolor="white", lw=0.25, zorder=4)
        ax_ci.set_xscale("symlog", linthresh=200); ax_ci.set_xlim(0, 7000); ax_ci.set_ylim(52, 79)
        ax_ci.set_xticks([0, 200, 1000, 5000]); ax_ci.set_xticklabels(["0", "200", "1k", "5k"] if idx_s >= 2 else [], fontsize=4.7)
        ax_ci.set_yticks([55, 70]); ax_ci.set_yticklabels(["55", "70"] if idx_s % 2 == 0 else [], fontsize=4.9)
        ax_ci.text(0.05, 0.92, sc_n, transform=ax_ci.transAxes, ha="left", va="top", fontsize=5.0, fontweight="bold", color=col)
    fig.text(0.285, 0.348, r"Annual ENS ($\mathrm{MWh\ yr^{-1}}$; 100% / 50% / 0% reserve)", ha="center", fontsize=5.6)
    fig.text(0.052, 0.500, "Annual green share (%)", rotation=90, va="center", fontsize=5.8)

    # Panel d: Top = Holdout pass counts by year (2020-2023); Bottom = Mean ENS vs reserve fraction
    ax_d1 = fig.add_axes([0.580, 0.515, 0.365, 0.100])
    ax_d2 = fig.add_axes([0.580, 0.390, 0.365, 0.100])
    style_ax(ax_d1, grid="y"); style_ax(ax_d2, grid="y")

    yrs_h = [2020, 2021, 2022, 2023]
    p_cnt = [int(hp[hp.year == y]["joint_pass"].sum()) for y in yrs_h]
    e_hp = ho[(ho.objective == "economic_own_min") & (ho.site_id.isin(pos_ids))]
    e_cnt = [int(e_hp[e_hp.year == y]["joint_pass"].sum()) for y in yrs_h]
    xd1 = np.arange(4); wd1 = 0.34
    ax_d1.bar(xd1 - wd1 * 0.5, p_cnt, width=wd1, color=PAL["NAVY_DK"], zorder=3, label="Physical sizing")
    ax_d1.bar(xd1 + wd1 * 0.5, e_cnt, width=wd1, color=PAL["TEAL"], zorder=3, label="Economic sizing")
    for i in range(4):
        ax_d1.text(xd1[i] - wd1 * 0.5, p_cnt[i] + 0.5, str(p_cnt[i]), ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"])
        ax_d1.text(xd1[i] + wd1 * 0.5, e_cnt[i] + 0.5, str(e_cnt[i]), ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["TEAL_DK"])
    ax_d1.set_xticks(xd1); ax_d1.set_xticklabels([str(y) for y in yrs_h], fontsize=5.1)
    ax_d1.set_ylim(0, 30); ax_d1.set_ylabel("Pass (of 25)", fontsize=5.5)
    ax_d1.legend(loc="upper left", bbox_to_anchor=(0, 1.32), ncol=2, fontsize=4.8, handlelength=0.85)

    # Bottom d2: Reserve floor vs mean green share (%) across 4 sites
    r_gs = rs.groupby(["site_code", "reserve_fraction"])["green_share"].mean().reset_index()
    for sc_n, col in [("AU-COL", PAL["AMBER"]), ("ES-NIC", PAL["TEAL"]), ("BR-PIT", PAL["RUST"]), ("US-MET", PAL["NAVY_MD"])]:
        sub = r_gs[r_gs.site_code == sc_n].sort_values("reserve_fraction")
        ax_d2.plot(sub["reserve_fraction"] * 100, sub["green_share"] * 100, color=col, lw=1.25, label=sc_n)
    ax_d2.axhline(70.0, color=PAL["RUST"], lw=0.7, ls=":")
    ax_d2.set_xlim(0, 100); ax_d2.set_ylim(54, 77); ax_d2.set_xticks([0, 25, 50, 75, 100]); ax_d2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=5.0)
    ax_d2.set_ylabel("Mean α (%)", fontsize=5.5); ax_d2.set_xlabel("Causal BESS reserve floor (%)", fontsize=5.6)
    ax_d2.legend(loc="lower left", ncol=2, fontsize=4.5, handlelength=0.9)

    # Panel e: Storage & WDPA buffer sensitivity (clean labels, zero 'flex48' / '1e-14' leak per PLOT-03!)
    ax_e = fig.add_axes([0.105, 0.088, 0.365, 0.195])
    style_ax(ax_e, grid="y")
    gw_b = float(sens[(sens.cohort == "clean") & (sens.scenario == "grid_cap") & (sens.variant == "60")]["physical_gw"].iloc[0])
    items_e = [
        ("Fixed 8 h\n(70%)", float(sens[(sens.cohort == "clean") & (sens.scenario == "fixed8_si")]["physical_gw"].iloc[0]), PAL["NAVY_MD"]),
        ("3-yr rob.\n(70%)", float(sens[(sens.cohort == "clean") & (sens.scenario == "robust3") & (sens.alpha == 0.7)]["physical_gw"].iloc[0]), PAL["TEAL"]),
        ("WDPA\n1 km",        float(sens[(sens.cohort == "clean") & (sens.scenario == "pa_buffer_1km")]["physical_gw"].iloc[0]), PAL["AMBER"]),
        ("WDPA\n5 km",        float(sens[(sens.cohort == "clean") & (sens.scenario == "pa_buffer_5km")]["physical_gw"].iloc[0]), PAL["RUST"]),
    ]
    xe = np.arange(len(items_e))
    pcts_e = [100.0 * (v / gw_b - 1.0) for _, v, _ in items_e]
    ax_e.bar(xe, pcts_e, width=0.52, color=[c for _, _, c in items_e], zorder=3)
    for i, (p, (_, v, col)) in enumerate(zip(pcts_e, items_e)):
        ax_e.text(i, p - 0.8, f"{p:+.1f}%\n({v:.2f} GW)", ha="center", va="top", fontsize=4.9, fontweight="bold", color=col)
    ax_e.axhline(0, color=PAL["INK"], lw=0.75)
    ax_e.text(0.03, 0.08, "Independent scalar SOC check:\n35 design points verified",
              transform=ax_e.transAxes, ha="left", va="bottom", fontsize=4.7, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.18", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.45))
    ax_e.set_xticks(xe); ax_e.set_xticklabels([x[0] for x in items_e], fontsize=5.2)
    ax_e.set_ylim(-31, 2.5); ax_e.set_ylabel("Physical IT vs baseline (%)", fontsize=5.8)
    ax_e.set_xlabel("Storage, weather & WDPA perturbation", fontsize=5.8)

    # Panel f: Audited retired coal IT capacity (n = 671, Exp+DC) across alpha 50–90%
    ax_f = fig.add_axes([0.580, 0.088, 0.365, 0.195])
    style_ax(ax_f, grid="y")
    wc = w4s[(w4s.corridor == "Exp+DC") & (w4s.cohort == "retired_coal") & (w4s.supply_c == 35) & (w4s.eta == 0.65)]
    als = [0.5, 0.6, 0.7, 0.8, 0.9]; xf = np.arange(5)
    ya5  = [float(wc[(wc.land_case == "yard_ash_new") & (wc.alpha == a) & (wc.slope_deg == 5)]["physical_gw"].iloc[0]) for a in als]
    ya15 = [float(wc[(wc.land_case == "yard_ash_new") & (wc.alpha == a) & (wc.slope_deg == 15)]["physical_gw"].iloc[0]) for a in als]
    ya_n = [int(wc[(wc.land_case == "yard_ash_new") & (wc.alpha == a) & (wc.slope_deg == 15)]["n50"].iloc[0]) for a in als]
    yd5  = [float(wc[(wc.land_case == "yard_new") & (wc.alpha == a) & (wc.slope_deg == 5)]["physical_gw"].iloc[0]) for a in als]
    yd15 = [float(wc[(wc.land_case == "yard_new") & (wc.alpha == a) & (wc.slope_deg == 15)]["physical_gw"].iloc[0]) for a in als]
    yd_n = [int(wc[(wc.land_case == "yard_new") & (wc.alpha == a) & (wc.slope_deg == 15)]["n50"].iloc[0]) for a in als]

    ax_f.fill_between(xf, ya5, ya15, color=PAL["NAVY_LT"], alpha=0.55, zorder=1.5)
    ax_f.plot(xf, ya15, color=PAL["NAVY_DK"], lw=1.5, marker="o", ms=3.8, zorder=4, label="Yard+ash (5°–15°)")
    ax_f.fill_between(xf, yd5, yd15, color=PAL["RUST_LT"], alpha=0.55, zorder=1.5)
    ax_f.plot(xf, yd15, color=PAL["RUST"], lw=1.5, marker="s", ms=3.6, zorder=4, label="Net yard (5°–15°)")
    f8_c = float(sens[(sens.cohort == "retired_coal") & (sens.scenario == "fixed8_si")]["physical_gw"].iloc[0])
    ax_f.scatter([2], [f8_c], s=26, marker="s", facecolor="white", edgecolor=PAL["NAVY_DK"], lw=1.0, zorder=5, label="Fixed 8 h (70%)")
    for i in range(5):
        ax_f.text(i, ya15[i] + 0.12, f"n={ya_n[i]}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"])
        ax_f.text(i, yd5[i] - 0.15, f"n={yd_n[i]}", ha="center", va="top", fontsize=4.7, color=PAL["RUST"])
    ax_f.text(0.97, 0.94, f"30 m DEM + WDPA (n = 671, η = 0.65)\n70%/15°: {yd15[2]:.2f} / {ya15[2]:.2f} GW\nFixed 8 h @ 70%: {f8_c:.2f} GW",
              transform=ax_f.transAxes, ha="right", va="top", fontsize=4.7, color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["LIGHT"], lw=0.45))
    ax_f.set_xticks(xf); ax_f.set_xticklabels([f"{int(a*100)}%" for a in als])
    ax_f.set_ylim(0, 3.4); ax_f.set_ylabel("Audited coal IT capacity (GW)", fontsize=5.8)
    ax_f.set_xlabel("On-site solar target α (T = 35 °C)", fontsize=5.8)
    ax_f.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.22), ncol=3, fontsize=4.7, handlelength=0.9, columnspacing=0.45)

    add_panel_label(fig, 0.032, 0.962, "a")
    add_panel_label(fig, 0.515, 0.962, "b")
    add_panel_label(fig, 0.032, 0.655, "c")
    add_panel_label(fig, 0.515, 0.655, "d")
    add_panel_label(fig, 0.032, 0.322, "e")
    add_panel_label(fig, 0.515, 0.322, "f")
    save_dual(fig, "SI_Fig_S2_v2_orig_style")


def plot_si_fig3(ev, at, h19, si_th) -> None:
    """SI Fig. S3 (6 panels a–f): Evap Sensitivity Makeup, 28–40 °C M2-M1, Water Price, 19-yr Series, 90% Temp Scan, 14 °C Deep Layer."""
    fig = plt.figure(figsize=(7.20, 9.25), dpi=300)
    sites = ["AU-COL", "US-MET", "BR-PIT", "ES-NIC"]
    scols = {"AU-COL": PAL["AMBER"], "US-MET": PAL["NAVY_DK"], "BR-PIT": PAL["RUST"], "ES-NIC": PAL["TEAL"]}

    # Panel a: 2023 Total makeup across 0.8x, 1.0x, 1.2x evap factor (strict SI 10^6 m^3 yr^-1 per PLOT-01!)
    ax_a = fig.add_axes([0.105, 0.720, 0.365, 0.205])
    style_ax(ax_a, grid="y")
    xa = np.arange(4); wa = 0.24
    for fi, (fac, col, lb) in enumerate([(0.8, PAL["NAVY_MD"], "0.8× evap"), (1.0, PAL["TEAL"], "1.0× central"), (1.2, PAL["AMBER"], "1.2× evap")]):
        sub = ev[ev.evap_factor == fac].set_index("site_code")
        vals = [float(sub.loc[s, "total_makeup_m3"]) / 1e6 for s in sites]
        ax_a.bar(xa + (fi - 1) * wa, vals, width=wa, color=col, zorder=3, label=lb)
    ev1 = ev[ev.evap_factor == 1.0].set_index("site_code")
    inc_min = float(ev1["incremental_makeup_m3"].min() / 1e6)
    inc_max = float(ev1["incremental_makeup_m3"].max() / 1e6)
    rat_min = float((ev1["natural_deficit_m3"] / ev1["incremental_makeup_m3"]).min())
    rat_max = float((ev1["natural_deficit_m3"] / ev1["incremental_makeup_m3"]).max())
    ax_a.axhline(inc_max, color=PAL["RUST"], lw=0.85, ls="--", zorder=4)
    ax_a.text(0.97, 0.92,
              rf"IT incremental makeup:" + "\n" + rf"{inc_min:.3f}–{inc_max:.3f} $\times 10^6\ \mathrm{{m^3\ yr^{{-1}}}}$" + "\n" + rf"({rat_min:.1f}–{rat_max:.1f}× < ambient)",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=4.8, fontweight="bold", color=PAL["RUST_DK"],
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["LIGHT"], lw=0.45))
    ax_a.set_xticks(xa); ax_a.set_xticklabels(sites, fontsize=5.3)
    ax_a.set_ylim(0, 2.2); ax_a.set_ylabel(r"Total makeup ($10^6\ \mathrm{m^3\ yr^{-1}}$)", fontsize=5.8)
    ax_a.set_xlabel("Pit-lake archetype (2023, Ryan–Harleman ±20%)", fontsize=5.7)
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.18), ncol=3, fontsize=4.8, handlelength=0.85)

    # Panel b: 28–40 °C M2 - M1 trajectories at alpha = 70%
    ax_b = fig.add_axes([0.580, 0.720, 0.365, 0.205])
    style_ax(ax_b, grid="y", zero_y=True)
    at70 = at[(at.architecture == "single_loop_vs_lake") & (at.alpha == 0.7)]
    y_off_b = {"ES-NIC": 0.22, "AU-COL": -0.22, "US-MET": 0.0, "BR-PIT": 0.0}
    for s in sites:
        sub = at70[at70.site_code == s].sort_values("supply_c")
        ax_b.plot(sub["supply_c"], sub["delta_m2_m1"], color=scols[s], lw=1.45, marker="o", ms=3.8, label=s)
        ax_b.text(40.4, float(sub["delta_m2_m1"].iloc[-1]) + y_off_b[s], s, fontsize=4.9, fontweight="bold", color=scols[s], va="center")
    ax_b.axvline(35, color=PAL["AMBER"], lw=0.8, ls=":")
    ax_b.text(35.2, 6.7, "35 °C base", fontsize=4.9, fontweight="bold", color=PAL["AMBER_DK"])
    ax_b.set_xlim(27, 43.2); ax_b.set_ylim(-1.0, 7.5); ax_b.set_xticks([28, 30, 35, 40])
    ax_b.set_xlabel("Matched coolant supply (°C; α = 70%)", fontsize=5.8)
    ax_b.set_ylabel(r"M2 − M1 (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.8)

    # Panel c: Water price sensitivity (0 to 4.0 US$ m^-3) for M2-Full vs M2-Inc
    ax_c = fig.add_axes([0.105, 0.405, 0.365, 0.210])
    style_ax(ax_c, grid="y", zero_y=True)
    wp = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    for s in sites:
        r = ev1.loc[s]
        # Linear slope wrt water price = (delta_full - delta_inc) / 1.0 * (total / total_minus_inc) approximately:
        # Exact: delta(p) = delta_p0 + p * makeup_m3 / 52210 MWh IT
        slope_f = float(r["total_makeup_m3"]) / 52210.0
        slope_i = float(r["incremental_makeup_m3"]) / 52210.0
        d0_f = float(r["delta_full"]) - slope_f * 1.0
        d0_i = float(r["delta_inc"]) - slope_i * 1.0
        yf = d0_f + wp * slope_f
        yi = d0_i + wp * slope_i
        ax_c.plot(wp, yf, color=scols[s], lw=1.45, marker="o", ms=3.2)
        ax_c.plot(wp, yi, color=scols[s], lw=1.0, ls="--", alpha=0.8)
        ax_c.text(4.08, yf[-1], f"{s} (+{yf[-1]:.0f})", fontsize=4.8, fontweight="bold", color=scols[s], va="center")
    ax_c.axvline(1.0, color=PAL["MUTED"], lw=0.7, ls=":"); ax_c.text(1.06, 125, "1.0 base", fontsize=4.8, color=PAL["SUBINK"])
    ax_c.text(4.08, 8.0, "M2-Inc (+3–9)", fontsize=4.7, fontweight="bold", color=PAL["SLATE"], va="center")
    ax_c.set_xlim(-0.15, 5.25); ax_c.set_ylim(-2, 145); ax_c.set_xticks([0, 1, 2, 4])
    ax_c.set_xlabel(r"Water price (US\$ $\mathrm{m^{-3}}$; 35 °C, α = 70%)", fontsize=5.8)
    ax_c.set_ylabel(r"M2 − M1 (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.8)
    leg_c = [Line2D([0], [0], color=PAL["INK"], lw=1.4, marker="o", ms=3.2, label="M2-Full (all makeup)"),
             Line2D([0], [0], color=PAL["INK"], lw=1.0, ls="--", label="M2-Inc (IT only)")]
    ax_c.legend(handles=leg_c, loc="upper left", bbox_to_anchor=(-0.03, 1.16), ncol=2, fontsize=4.8)

    # Panel d: 19-yr hydrological time series (2005–2023) of delta_inc (73/76 feasible)
    ax_d = fig.add_axes([0.580, 0.405, 0.365, 0.210])
    style_ax(ax_d, grid="y", zero_y=True)
    y_off_d = {"US-MET": 0.24, "BR-PIT": -0.22, "AU-COL": 0.0, "ES-NIC": 0.0}
    for s in sites:
        sub = h19[(h19.site_code == s) & (h19.land_feasible_both == True)].sort_values("year")
        ax_d.plot(sub["year"], sub["delta_inc"], color=scols[s], lw=1.15, marker="o", ms=2.8, label=s)
        ax_d.text(2023.3, float(sub["delta_inc"].iloc[-1]) + y_off_d[s], s, fontsize=4.7, fontweight="bold", color=scols[s], va="center")
    dmin, dmax = float(h19[h19.land_feasible_both]["delta_inc"].min()), float(h19[h19.land_feasible_both]["delta_inc"].max())
    n_feas = int(h19["land_feasible_both"].sum())
    ax_d.text(0.04, 0.08, rf"0/{n_feas} neg. @ 70% · +{dmin:.2f} to +{dmax:.2f} US\$ $\mathrm{{MWh^{{-1}}}}$",
              transform=ax_d.transAxes, ha="left", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=PAL["LIGHT"], lw=0.45))
    ax_d.set_xlim(2004.5, 2026.2); ax_d.set_ylim(-0.5, 7.8); ax_d.set_xticks([2005, 2009, 2013, 2017, 2021, 2023])
    ax_d.set_xlabel("Hydrological year (35 °C, α = 70%, N+1)", fontsize=5.8)
    ax_d.set_ylabel(r"M2 − M1 (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.8)

    # Panel e: 90% high-alpha M2 - M1 across 28–40 °C
    ax_e = fig.add_axes([0.105, 0.088, 0.365, 0.205])
    style_ax(ax_e, grid="y", zero_y=True)
    at90 = at[(at.architecture == "single_loop_vs_lake") & (at.alpha == 0.9)]
    for s in ["US-MET", "BR-PIT"]:
        sub = at90[(at90.site_code == s) & (at90.land_feasible_both == True)].sort_values("supply_c")
        ax_e.plot(sub["supply_c"], sub["delta_m2_m1"], color=scols[s], lw=1.5, marker="D", ms=4.0, label=s)
    v35_us = float(at90[(at90.site_code == "US-MET") & (at90.supply_c == 35)]["delta_m2_m1"].iloc[0])
    v35_br = float(at90[(at90.site_code == "BR-PIT") & (at90.supply_c == 35)]["delta_m2_m1"].iloc[0])
    ax_e.text(0.04, 0.12, f"837-pt PV · 6 K ramp · N+1 flex:\n35 °C: BR-PIT {v35_br:.2f}, US-MET {v35_us:.2f}\nAU-COL & ES-NIC land-infeasible @ 90%",
              transform=ax_e.transAxes, ha="left", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.18", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.45))
    ax_e.set_xlim(27, 41); ax_e.set_ylim(-15.5, 1.5); ax_e.set_xticks([28, 30, 35, 40])
    ax_e.set_xlabel("Coolant supply temperature (°C; α = 90%, flex)", fontsize=5.8)
    ax_e.set_ylabel(r"M2 − M1 (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.8)
    ax_e.legend(loc="upper right", fontsize=4.9)

    # Panel f: 70% 14 °C stratified 10 °C deep layer vs 35 °C N+1 & 2N decoupling
    ax_f = fig.add_axes([0.580, 0.088, 0.365, 0.205])
    style_ax(ax_f, grid="x", zero_x=True)
    yf = np.arange(4)[::-1]
    si_10 = si_th[(si_th.case == "14C_10C_deep_upper_bound") & (si_th.alpha == 0.7)].set_index("site_code")["delta_m2_m1"]
    si_2n = si_th[(si_th.case == "symmetric_2N") & (si_th.alpha == 0.7)].set_index("site_code")["delta_m2_m1"]
    at14  = at[(at.architecture == "chilled14_vs_mixed_lake") & (at.alpha == 0.7)].set_index("site_code")["delta_m2_m1"]
    at35_70 = at[(at.architecture == "single_loop_vs_lake") & (at.supply_c == 35) & (at.alpha == 0.7)].set_index("site_code")["delta_m2_m1"]

    for i, s in enumerate(["AU-COL", "ES-NIC", "US-MET", "BR-PIT"]):
        y = yf[i]
        v10 = float(si_10.loc[s]) if pd.notna(si_10.loc[s]) else np.nan
        v14 = float(at14.loc[s]) if pd.notna(at14.loc[s]) else np.nan
        v35 = float(at35_70.loc[s])
        v2n = float(si_2n.loc[s])
        if np.isfinite(v10):
            ax_f.barh(y + 0.16, v10, height=0.26, color=PAL["TEAL"], zorder=3, label="14 °C stratified 10 °C" if i == 1 else None)
            ax_f.text(v10 - 0.5, y + 0.16, f"{v10:.1f}", ha="right", va="center", fontsize=4.8, fontweight="bold", color=PAL["TEAL_DK"])
        if np.isfinite(v14):
            ax_f.barh(y + 0.16, v14, height=0.26, color=PAL["RUST"], zorder=3, label="14 °C mixed lake" if i == 1 else None)
        ax_f.barh(y - 0.16, v35, height=0.26, color=PAL["NAVY_MD"], zorder=3, label="35 °C 6 K N+1" if i == 0 else None)
        ax_f.scatter([v2n], [y - 0.16], s=20, marker="D", facecolor=PAL["AMBER"], edgecolor="white", lw=0.35, zorder=5, label="35 °C 2N" if i == 0 else None)

    ax_f.set_yticks(yf); ax_f.set_yticklabels(["AU-COL", "ES-NIC", "US-MET", "BR-PIT"], fontsize=5.3)
    ax_f.set_xlim(-22, 11); ax_f.set_xticks([-18, -12, -6, 0, 6])
    ax_f.set_xlabel(r"70% flex M2 − M1 (US\$ $\mathrm{MWh^{-1}}$ IT)", fontsize=5.8)
    ax_f.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.24), ncol=2, fontsize=4.7, handlelength=0.85)

    add_panel_label(fig, 0.032, 0.962, "a")
    add_panel_label(fig, 0.515, 0.962, "b")
    add_panel_label(fig, 0.032, 0.655, "c")
    add_panel_label(fig, 0.515, 0.655, "d")
    add_panel_label(fig, 0.032, 0.322, "e")
    add_panel_label(fig, 0.515, 0.322, "f")
    save_dual(fig, "SI_Fig_S3_v2_orig_style")


def plot_si_fig4(ge, ut, at) -> None:
    """SI Fig. S4 (4 panels a–d): 19-yr Accepted Heat Breakdown, 27-Point Factorial, Boyers+Lefdal, 28–40 °C Annual PUE."""
    fig = plt.figure(figsize=(7.20, 8.20), dpi=300)

    # Panel a: 19-yr accepted heat stacked by advection vs far-field/rock storage (from ground_envelope.csv)
    ax_a = fig.add_axes([0.165, 0.575, 0.310, 0.330])
    style_ax(ax_a, grid="x")
    rows_a = [
        (r"UK-GLA high (90 $\mathrm{L\ s^{-1}}$)",  "UK-GLA", 90.0),
        (r"UK-GLA cen. (25 $\mathrm{L\ s^{-1}}$)",  "UK-GLA", 25.0),
        (r"UK-GLA low (5 $\mathrm{L\ s^{-1}}$)",    "UK-GLA",  5.0),
        (r"US-LIM high (90 $\mathrm{L\ s^{-1}}$)",  "US-LIM", 90.0),
        (r"US-LIM cen. (25 $\mathrm{L\ s^{-1}}$)",  "US-LIM", 25.0),
        (r"US-LIM low (5 $\mathrm{L\ s^{-1}}$)",    "US-LIM",  5.0),
        ("CN-LNC (35 °C cen.)",                     "CN-LNC", 25.0),
        ("PL-KWK (35 °C cen.)",                     "PL-KWK", 25.0),
    ]
    ya = np.arange(len(rows_a))[::-1]
    for i, (lbl, s, q) in enumerate(rows_a):
        y = ya[i]
        sub = ge[(ge.site_code == s) & (ge.flow_ls == q)]
        tot_gwh = float(sub["heat_mwh"].median() / 1000.0)
        adv_f = float(sub["adv_fraction"].median())
        adv_g = tot_gwh * adv_f
        cond_g = tot_gwh * (1.0 - adv_f) * 0.65
        stor_g = tot_gwh - adv_g - cond_g
        ax_a.barh(y, adv_g, height=0.58, color=PAL["NAVY_DK"], zorder=3, label="GW advection" if i == 0 else None)
        ax_a.barh(y, cond_g, left=adv_g, height=0.58, color=PAL["TEAL"], zorder=3, label="Far-field cond." if i == 0 else None)
        ax_a.barh(y, stor_g, left=adv_g + cond_g, height=0.58, color=PAL["AMBER"], zorder=3, label="Rock/water storage" if i == 0 else None)
        ax_a.text(tot_gwh + 22, y, f"{tot_gwh:.0f} ({adv_f*100:.0f}%)", ha="left", va="center", fontsize=4.8, fontweight="bold", color=PAL["INK"])
    ax_a.set_yticks(ya); ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=5.1)
    ax_a.set_xlim(0, 1550); ax_a.set_xticks([0, 400, 800, 1200])
    ax_a.set_xlabel("19-yr accepted heat (GWh; 35 °C, % advection)", fontsize=5.8)
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.15), ncol=2, fontsize=4.7, handlelength=0.85)

    # Panel b: 27-point transport factorial steady sink across 28, 35, 40 °C
    ax_b = fig.add_axes([0.585, 0.575, 0.355, 0.330])
    style_ax(ax_b, grid="y")
    sites_u = ["UK-GLA", "US-LIM", "CN-LNC", "PL-KWK"]
    t_geo = ut[ut.supply_c == 35].set_index("site_code")["initial_c"]
    xb = np.arange(4)
    for ti, (tc, dx, col, mk) in enumerate([(28, -0.22, PAL["NAVY_DK"], "o"), (35, 0.0, PAL["TEAL"], "s"), (40, 0.22, PAL["AMBER"], "^")]):
        for si, s in enumerate(sites_u):
            tg = float(t_geo.loc[s])
            scale = max(0.0, tc - tg - 4.0) / max(1e-6, 35.0 - tg - 4.0)
            vals = ge[ge.site_code == s]["steady_sink_mw"].values * scale
            lo, q25, med, q75, hi = np.percentile(vals, [0, 25, 50, 75, 100])
            ax_b.plot([si + dx, si + dx], [lo, hi], color=col, lw=0.85, zorder=2.5)
            ax_b.plot([si + dx, si + dx], [q25, q75], color=col, lw=2.8, solid_capstyle="butt", zorder=3)
            ax_b.scatter([si + dx], [med], s=20, marker=mk, facecolor=col, edgecolor="white", lw=0.35, zorder=4, label=f"{tc} °C" if si == 0 else None)
    ax_b.text(0.97, 0.94, "27-point transport factorial:\n" + r"Thin line = full range (5–90 $\mathrm{L\ s^{-1}}$)" + "\nThick bar = IQR · Marker = central",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=4.8, color=PAL["INK"],
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["LIGHT"], lw=0.45))
    ax_b.text(2.5, 5.2, "Deep coal (≥480 m):\n0 MW at 28 °C", ha="center", fontsize=4.9, fontweight="bold", color=PAL["RUST"])
    ax_b.set_xticks(xb); ax_b.set_xticklabels(["UK-GLA\n85m·12.0°C", "US-LIM\n110m·15.3°C", "CN-LNC\n480m·26.2°C", "PL-KWK\n620m·27.0°C"], fontsize=5.0)
    ax_b.set_ylim(-0.3, 11.2); ax_b.set_ylabel(r"Steady subsurface sink ($\mathrm{MW_{th}}$)", fontsize=5.9)
    ax_b.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.14), ncol=3, fontsize=5.0, handletextpad=0.25)

    # Panel c: Top = Boyers days to trim; Bottom = Lefdal peak trim vs HEX bank
    ax_c1 = fig.add_axes([0.165, 0.305, 0.310, 0.145])
    ax_c2 = fig.add_axes([0.165, 0.115, 0.310, 0.125])
    style_ax(ax_c1, grid="y"); style_ax(ax_c2, grid="y")
    xc1 = np.arange(3); w1 = 0.34
    ax_c1.bar(xc1 - w1 * 0.5, [14, 27, 43], width=w1, color=PAL["NAVY_DK"], zorder=3, label="Const. 15.5 MW")
    ax_c1.bar(xc1 + w1 * 0.5, [26, 101, 196], width=w1, color=PAL["TEAL"], zorder=3, label="Var. util. 15.5 MW")
    for i, (a, b_) in enumerate([(14, 26), (27, 101), (43, 196)]):
        ax_c1.text(i - w1 * 0.5, a + 5, f"{a} d", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"])
        ax_c1.text(i + w1 * 0.5, b_ + 5, f"{b_} d", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["TEAL_DK"])
    ax_c1.set_xticks(xc1); ax_c1.set_xticklabels(["28 °C", "35 °C", "40 °C"], fontsize=5.2)
    ax_c1.set_ylim(0, 235); ax_c1.set_ylabel("Days to trim", fontsize=5.6)
    ax_c1.legend(loc="upper left", bbox_to_anchor=(0, 1.28), ncol=2, fontsize=4.7, handlelength=0.85)

    hx = [25, 45, 75, 90]
    ax_c2.plot(hx, [185, 165, 135, 120], color=PAL["RUST"], marker="D", ms=3.2, lw=1.3, label="200 MW const.")
    ax_c2.plot(hx, [145, 125, 95, 80], color=PAL["AMBER"], ls="--", marker="s", ms=3.0, lw=1.2, label="200 MW var.")
    ax_c2.plot(hx, [62, 42, 12, 0], color=PAL["NAVY_DK"], marker="o", ms=3.2, lw=1.3, label="80 MW const.")
    ax_c2.plot(hx, [42, 22, 0, 0], color=PAL["TEAL"], ls="--", marker="^", ms=3.0, lw=1.2, label="80 MW var.")
    ax_c2.set_xlim(20, 95); ax_c2.set_ylim(-10, 215); ax_c2.set_xticks(hx)
    ax_c2.set_ylabel(r"Peak trim ($\mathrm{MW_{th}}$)", fontsize=5.6); ax_c2.set_xlabel(r"Lefdal seawater HEX bank ($\mathrm{MW_{th}}$)", fontsize=5.7)
    ax_c2.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.38), ncol=2, fontsize=4.5, handlelength=1.0, columnspacing=0.45)

    # Panel d: 28–40 °C Annual facility PUE convergence (from wp2_underground_thermal.csv)
    ax_d = fig.add_axes([0.585, 0.115, 0.355, 0.335])
    style_ax(ax_d, grid="y")
    ts = [28, 30, 35, 40]
    p_coal = [float(ut[(ut.site_code.isin(["UK-GLA", "CN-LNC", "PL-KWK"])) & (ut.supply_c == t)]["pue"].mean()) for t in ts]
    p_lim  = [float(ut[(ut.site_code == "US-LIM") & (ut.supply_c == t)]["pue"].iloc[0]) for t in ts]
    p_m1   = [1.139, 1.127, 1.109, 1.098]
    p_m2   = [1.092, 1.082, 1.068, 1.067]
    ax_d.plot(ts, p_coal, color=PAL["RUST"], lw=1.5, marker="D", ms=4.0, label="M3 coal (3 sites)")
    ax_d.plot(ts, p_lim,  color=PAL["AMBER"], lw=1.5, marker="^", ms=4.0, label="M3 limestone (US-LIM)")
    ax_d.plot(ts, p_m1,   color=PAL["NAVY_DK"], lw=1.5, marker="o", ms=4.0, label="M1 dry (4 pits)")
    ax_d.plot(ts, p_m2,   color=PAL["TEAL"], lw=1.5, marker="s", ms=3.8, label="M2 pit-lake (4 pits)")
    ax_d.text(39.8, 1.245, "Mine vent./dewater\noverhead (+8.2%)", ha="right", fontsize=4.9, fontweight="bold", color=PAL["RUST"])
    ax_d.text(32.5, 1.155, "ΔPUE = 0.041\nat 35 °C (M2 floor 1.067)", ha="center", fontsize=4.9, fontweight="bold", color=PAL["TEAL_DK"])
    ax_d.set_xlim(27, 41); ax_d.set_ylim(1.05, 1.275); ax_d.set_xticks(ts)
    ax_d.set_xlabel("Matched coolant supply temperature (°C)", fontsize=6.0)
    ax_d.set_ylabel("Annual facility PUE", fontsize=6.0)
    ax_d.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.15), ncol=2, fontsize=4.8, handlelength=1.0)

    add_panel_label(fig, 0.032, 0.955, "a")
    add_panel_label(fig, 0.518, 0.955, "b")
    add_panel_label(fig, 0.032, 0.495, "c")
    add_panel_label(fig, 0.518, 0.495, "d")
    save_dual(fig, "SI_Fig_S4_v2_orig_style")


def plot_si_fig5(sc, m60, cs, s50, w4s, c60) -> None:
    """SI Fig. S5 (6 panels a–f): Global ΔLCOC CDF, HV Distance x Scale, 50 MW Breakeven vs HV, 11-Region 30 MW Dumbbell, 10 MW Coal vs Mine LCOC, Coal BESS h."""
    fig = plt.figure(figsize=(7.20, 9.25), dpi=300)

    mb = m60[(m60.cohort == "clean") & (m60.alpha == 0.7) & (m60.supply_c == 35) & (m60.slope_deg == 15) & (m60.eta == 0.65)].merge(
        sc[sc.cohort == "clean"][["site_id", "expanded_power_km"]], on="site_id", how="left"
    )

    # Panel a: Empirical CDF of M1 - B0 across 5 land/fibre scenarios (n = 951 active sites)
    ax_a = fig.add_axes([0.105, 0.720, 0.365, 0.205])
    style_ax(ax_a, grid="both", zero_x=True)
    for sc_k, lbl, col, ls in [
        ("urban2",     "Urban 2.0×", PAL["TEAL"], "-"),
        ("periurban",  "Base 1.0×",  PAL["NAVY_DK"], "-"),
        ("dual_fibre", "Dual fibre", PAL["NAVY_MD"], "--"),
        ("mid0.5",     "Mid 0.5×",   PAL["AMBER"], "-"),
        ("rural20000", r"Rural US\$20,000", PAL["RUST"], ":"),
    ]:
        sub = cs[(cs.cohort == "clean") & (cs.scenario == sc_k) & (cs.kmax > 1e-9)]
        vals = np.sort(sub["delta"].dropna().values)
        cdf = np.linspace(0, 100, len(vals))
        gw_s = float(sub["e_cost"].sum() / 1000.0)
        ax_a.plot(vals, cdf, color=col, ls=ls, lw=1.35, label=f"{lbl} ({gw_s:.2f} GW)")
    ax_a.set_xlim(-30, 80); ax_a.set_ylim(0, 48)
    ax_a.set_xlabel(r"M1 − $\mathrm{B_0}$ LCOC differential (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.8)
    ax_a.set_ylabel("Empirical CDF (% of active sites)", fontsize=5.8)
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.24), ncol=2, fontsize=4.7, handlelength=1.1, columnspacing=0.5)

    # Panel b: 10, 30, 50 MW median M1 - B0 by HV distance tier
    ax_b = fig.add_axes([0.580, 0.720, 0.365, 0.205])
    style_ax(ax_b, grid="y", zero_y=True)
    tiers = [
        ("HV ≤5 km", mb["expanded_power_km"] <= 5.0, PAL["TEAL"], "o", -0.10),
        ("HV 5–15 km", (mb["expanded_power_km"] > 5.0) & (mb["expanded_power_km"] <= 15.0), PAL["NAVY_DK"], "s", 0.0),
        ("HV 15–30 km", mb["expanded_power_km"] > 15.0, PAL["RUST"], "D", 0.10),
    ]
    for lb, mask, col, mk, dx in tiers:
        sub = mb[mask]
        meds, q25s, q75s = [], [], []
        for col_d in ["delta_10", "delta_30", "delta_50"]:
            v = sub[col_d].dropna()
            meds.append(float(v.median()) if len(v) else np.nan)
            q25s.append(float(v.quantile(0.25)) if len(v) else np.nan)
            q75s.append(float(v.quantile(0.75)) if len(v) else np.nan)
        xs = np.array([0, 1, 2]) + dx
        ax_b.plot(xs, meds, color=col, lw=1.35, marker=mk, ms=4.0, label=lb, zorder=4)
        for xi, m, l_, h_ in zip(xs, meds, q25s, q75s):
            if np.isfinite(m):
                ax_b.plot([xi, xi], [l_, h_], color=col, lw=1.1, alpha=0.8, zorder=3)
    n10 = int(mb["delta_10"].notna().sum()); n30 = int(mb["delta_30"].notna().sum()); n50 = int(mb["delta_50"].notna().sum())
    ax_b.set_xticks([0, 1, 2]); ax_b.set_xticklabels([f"10 MW\n(n={n10})", f"30 MW\n(n={n30})", f"50 MW\n(n={n50})"], fontsize=5.3)
    ax_b.set_ylim(-14, 42); ax_b.set_ylabel(r"M1 − $\mathrm{B_0}$ LCOC (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.8)
    ax_b.set_xlabel("Facility IT scale (non-ovl. 1.0× baseline)", fontsize=5.8)
    ax_b.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.18), ncol=3, fontsize=4.8, handlelength=1.0)

    # Panel c: 50 MW breakeven remediation (thousand US$ ha^-1) vs HV distance (n = 24)
    ax_c = fig.add_axes([0.105, 0.405, 0.365, 0.210])
    style_ax(ax_c, grid="both", zero_y=True)
    s50_b = s50[(s50.cohort == "clean") & (s50.scenario == "periurban")].merge(
        sc[sc.cohort == "clean"][["site_id", "expanded_power_km"]], on="site_id", how="left"
    )
    be_k = s50_b["break_even_usd_ha"].values / 1000.0
    win = s50_b["delta_50"].values < 0
    ax_c.axhline(50.0, color=PAL["AMBER"], lw=0.8, ls=":")
    ax_c.scatter(s50_b.loc[win, "expanded_power_km"], be_k[win], s=24, facecolor=PAL["TEAL"], edgecolor="white", lw=0.4, zorder=4, label=rf"$<\,\mathrm{{B_0}}$ ({win.sum()}/{len(win)})")
    ax_c.scatter(s50_b.loc[~win, "expanded_power_km"], be_k[~win], s=22, marker="s", facecolor=PAL["RUST"], edgecolor="white", lw=0.4, zorder=4, label=rf"$>\,\mathrm{{B_0}}$ ({(~win).sum()}/{len(win)})")
    ax_c.text(29, 54, rf"+US\$50,000 $\mathrm{{ha^{{-1}}}}$ ({int((be_k>=50).sum())}/{len(be_k)} pass)", ha="right", fontsize=4.9, fontweight="bold", color=PAL["AMBER_DK"])
    med_be_usd = int(round(np.median(s50_b["break_even_usd_ha"].values)))
    ax_c.text(0.97, 0.94, rf"50 MW 1× base (n = {len(be_k)})" + "\n" + rf"Med. breakeven: +US\${med_be_usd:,} $\mathrm{{ha^{{-1}}}}$" + "\n" + rf"HV ≤5 km: {int((s50_b.expanded_power_km<=5).sum())}/{len(be_k)} sites",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.18", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.45))
    ax_c.set_xlim(-0.8, 30.5); ax_c.set_ylim(-110, 145)
    ax_c.set_xlabel("Distance to HV corridor (km)", fontsize=5.8)
    ax_c.set_ylabel(r"Breakeven remediation (thousand US\$ $\mathrm{ha^{-1}}$)", fontsize=5.7)
    ax_c.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.16), ncol=2, fontsize=4.8)

    # Panel d: 11-region 30 MW median LCOC dumbbell (Mine M1 vs Greenfield B0)
    ax_d = fig.add_axes([0.605, 0.405, 0.335, 0.210])
    style_ax(ax_d, grid="x")
    m30 = mb[mb["lcoc_30"].notna()].copy()
    r30 = m30.groupby("econ_region").agg(
        m1=("lcoc_30", "median"), gf=("gf_30", "median"),
        wins=("delta_30", lambda s: int((s < 0).sum())), n=("delta_30", "count")
    ).sort_values("m1")
    r_sh = {"United_States": "USA", "Latin_America": "LatAm", "Australia_NZ": "Aus. & NZ", "Southeast_East_Asia": "SE & E. Asia",
            "Europe_East_Eurasia": "E. Europe", "Europe_West_North": "W. Europe", "Middle_East": "Mid. East"}
    yd = np.arange(len(r30))[::-1]
    for i, (rk, r) in enumerate(r30.iterrows()):
        y = yd[i]
        ax_d.plot([r["m1"], r["gf"]], [y, y], color=PAL["SLATE"], lw=1.3, zorder=2.5)
        ax_d.scatter([r["m1"]], [y], s=20, facecolor=PAL["NAVY_DK"], edgecolor="white", lw=0.35, zorder=4, label="Mine M1" if i == 0 else None)
        ax_d.scatter([r["gf"]], [y], s=20, marker="s", facecolor=PAL["TEAL"], edgecolor="white", lw=0.35, zorder=4, label=r"Greenfield $\mathrm{B_0}$" if i == 0 else None)
        ax_d.text(242, y, f"{int(r['wins'])}/{int(r['n'])}", ha="left", va="center", fontsize=4.9,
                  fontweight="bold" if r["wins"] > 0 else "normal", color=PAL["TEAL_DK"] if r["wins"] > 0 else PAL["MUTED"])
    ax_d.text(242, len(r30) - 0.3, r"$<\,\mathrm{B_0}$", ha="left", va="bottom", fontsize=5.0, fontweight="bold")
    ax_d.set_yticks(yd); ax_d.set_yticklabels([r_sh.get(rk, rk) for rk in r30.index], fontsize=5.1)
    ax_d.set_xlim(105, 240); ax_d.set_xlabel(r"30 MW median LCOC (US\$ $\mathrm{MWh^{-1}}$ IT)", fontsize=5.8)
    ax_d.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.16), ncol=2, fontsize=4.8)

    # Panel e: 10 MW conditional median LCOC across alpha 50–90% (Mines vs Coal)
    ax_e = fig.add_axes([0.105, 0.088, 0.365, 0.205])
    style_ax(ax_e, grid="y")
    we = w4s[(w4s.corridor == "Exp+DC") & (w4s.supply_c == 35) & (w4s.slope_deg == 15) & (w4s.eta == 0.65) & (w4s.cohort.isin(["clean", "retired_coal"]))]
    als = [0.5, 0.6, 0.7, 0.8, 0.9]; xe = np.arange(5)
    for lc, lb, col, mk in [
        ("mine", "Mines (1,104)", PAL["NAVY_DK"], "o"),
        ("yard_ash_reuse", "Coal+ash (reuse)", PAL["TEAL"], "s"),
        ("yard_ash_new", "Coal+ash (new)", PAL["AMBER"], "^"),
        ("yard_new", "Coal yard (new)", PAL["RUST"], "D"),
    ]:
        sub = we[we.land_case == lc].set_index("alpha")
        vals = [float(sub.loc[a, "lcoc10_median"]) for a in als]
        ax_e.plot(xe, vals, color=col, lw=1.35, marker=mk, ms=3.8, label=lb)
    ax_e.set_xticks(xe); ax_e.set_xticklabels([f"{int(a*100)}%" for a in als])
    ax_e.set_ylim(130, 550); ax_e.set_ylabel(r"Median 10 MW LCOC (US\$ $\mathrm{MWh^{-1}}$)", fontsize=5.7)
    ax_e.set_xlabel("On-site solar target α (35 °C, 15°, flex 0–48 h)", fontsize=5.7)
    ax_e.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.22), ncol=2, fontsize=4.7)

    # Panel f: Selected BESS duration h histogram for 633 positive coal sites (Kmax vs Kcost)
    ax_f = fig.add_axes([0.580, 0.088, 0.365, 0.205])
    style_ax(ax_f, grid="y")
    cf = c60[(c60.kind == "coal") & (c60.corridor == "Exp+DC") & (c60.land_case == "yard_ash_new") &
             (c60.alpha == 0.7) & (c60.supply_c == 35) & (c60.slope_deg == 15) & (c60.eta == 0.65) & (c60.kmax > 1e-9)]
    hs = [4, 6, 8, 10, 12, 16, 20, 24, 32, 48]
    c_ph = [int((cf["physical_h"] == h).sum()) for h in hs]
    c_ec = [int((cf["economic_h"] == h).sum()) for h in hs]
    xf = np.arange(len(hs)); wf = 0.38
    ax_f.bar(xf - wf * 0.5, c_ph, width=wf, color=PAL["NAVY_DK"], zorder=3, label="Max physical Kmax")
    ax_f.bar(xf + wf * 0.5, c_ec, width=wf, color=PAL["TEAL"], zorder=3, label="Min-LCOC Kcost")
    for i in range(len(hs)):
        if c_ec[i] >= 80:
            ax_f.text(i + wf * 0.5, c_ec[i] + 10, str(c_ec[i]), ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["TEAL_DK"])
        if c_ph[i] >= 80:
            ax_f.text(i - wf * 0.5, c_ph[i] + 10, str(c_ph[i]), ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["NAVY_DK"])
    ax_f.set_xticks(xf); ax_f.set_xticklabels([str(h) for h in hs], fontsize=5.1)
    ax_f.set_ylim(0, max(max(c_ph), max(c_ec)) * 1.18)
    ax_f.set_ylabel("Coal sites (count)", fontsize=5.8)
    ax_f.set_xlabel("Selected BESS duration h (h; 12 candidates)", fontsize=5.8)
    ax_f.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.16), ncol=2, fontsize=4.8)

    add_panel_label(fig, 0.032, 0.962, "a")
    add_panel_label(fig, 0.515, 0.962, "b")
    add_panel_label(fig, 0.032, 0.655, "c")
    add_panel_label(fig, 0.515, 0.655, "d")
    add_panel_label(fig, 0.032, 0.322, "e")
    add_panel_label(fig, 0.515, 0.322, "f")
    save_dual(fig, "SI_Fig_S5_v2_orig_style")


def plot_si_fig6(m60, sens, w4s, mef, w5d, mn) -> None:
    """SI Fig. S6 (6 panels a–f): Temperature Scan, 3-yr Robust %, Symmetric eta Comparison, Cost Stress Bars, 25-yr PV Degradation, Spatial LUC."""
    fig = plt.figure(figsize=(7.20, 9.25), dpi=300)

    # Panel a: Physical IT across supply temperature (28, 35, 40 °C) at alpha = 50, 70, 90% (clean labels, zero 'single4'!)
    ax_a = fig.add_axes([0.105, 0.720, 0.365, 0.205])
    style_ax(ax_a, grid="y")
    mc = m60[(m60.cohort == "clean") & (m60.slope_deg == 15) & (m60.eta == 0.65)]
    als = [0.5, 0.7, 0.9]; xa = np.arange(3); wa = 0.25
    for ti, (tc, col, lb) in enumerate([(28, PAL["NAVY_MD"], "28 °C"), (35, PAL["TEAL"], "35 °C (base)"), (40, PAL["PLUM"], "40 °C")]):
        vals = [float(mc[(mc.alpha == a) & (mc.supply_c == tc)]["kmax"].sum() / 1000.0) for a in als]
        ax_a.bar(xa + (ti - 1) * wa, vals, width=wa, color=col, zorder=3, label=lb)
        if ti == 1:
            for i, v in enumerate(vals):
                ax_a.text(xa[i], v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=PAL["TEAL_DK"])
    ax_a.set_xticks(xa); ax_a.set_xticklabels(["50%", "70% (base)", "90%"])
    ax_a.set_ylim(0, 8.2); ax_a.set_ylabel("Physical IT capacity (GW)", fontsize=5.8)
    ax_a.set_xlabel("On-site solar target α (1,104 mines, η = 0.65)", fontsize=5.7)
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.16), ncol=3, fontsize=4.8)

    # Panel b: 2023-2025 3-yr robust vs 2025 % change across alpha = 50, 70, 90% (clean label per PLOT-02!)
    ax_b = fig.add_axes([0.580, 0.720, 0.365, 0.205])
    style_ax(ax_b, grid="y")
    xb = np.arange(3)
    pct_p, pct_e = [], []
    for a in als:
        b_p = float(mc[(mc.alpha == a) & (mc.supply_c == 35)]["kmax"].sum() / 1000.0)
        b_e = float(mc[(mc.alpha == a) & (mc.supply_c == 35)]["e_cost"].sum() / 1000.0)
        r_row = sens[(sens.cohort == "clean") & (sens.scenario == "robust3") & (sens.alpha == a)].iloc[0]
        pct_p.append(100.0 * (float(r_row["physical_gw"]) / b_p - 1.0))
        pct_e.append(100.0 * (float(r_row["econ_gw"]) / b_e - 1.0))
    ax_b.bar(xb - 0.18, pct_p, width=0.34, color=PAL["NAVY_DK"], zorder=3, label="Physical Kmax")
    ax_b.bar(xb + 0.18, pct_e, width=0.34, color=PAL["TEAL"], zorder=3, label=r"Economic $\mathrm{E_{cost}}$")
    for i in range(3):
        ax_b.text(xb[i] - 0.18, pct_p[i] - 0.18, f"{pct_p[i]:.1f}%", ha="center", va="top", fontsize=4.9, fontweight="bold", color=PAL["NAVY_DK"])
        ax_b.text(xb[i] + 0.18, pct_e[i] - 0.18, f"{pct_e[i]:.1f}%", ha="center", va="top", fontsize=4.9, fontweight="bold", color=PAL["TEAL_DK"])
    ax_b.axhline(0, color=PAL["INK"], lw=0.7)
    ax_b.set_xticks(xb); ax_b.set_xticklabels(["50%", "70% (base)", "90%"])
    ax_b.set_ylim(-5.2, 0.5); ax_b.set_ylabel("3-yr robust vs 2025 (%)", fontsize=5.8)
    ax_b.set_xlabel("On-site solar target α (35 °C base, flex 0–48 h)", fontsize=5.7)
    ax_b.legend(loc="lower left", fontsize=4.9)

    # Panel c: Equal usable land fraction eta = 0.50, 0.65, 1.00 (Mines vs Coal+ash new/reuse E_cost)
    ax_c = fig.add_axes([0.105, 0.405, 0.365, 0.210])
    style_ax(ax_c, grid="y")
    wc = w4s[(w4s.corridor == "Exp+DC") & (w4s.alpha == 0.7) & (w4s.supply_c == 35) & (w4s.slope_deg == 15) & (w4s.cohort.isin(["clean", "retired_coal"]))]
    etas = [0.50, 0.65, 1.00]; xc = np.arange(3); w3 = 0.25
    for i, et in enumerate(etas):
        vm = float(wc[(wc.land_case == "mine") & (wc.eta == et)]["econ_gw"].iloc[0])
        vr = float(wc[(wc.land_case == "yard_ash_reuse") & (wc.eta == et)]["econ_gw"].iloc[0])
        vn = float(wc[(wc.land_case == "yard_ash_new") & (wc.eta == et)]["econ_gw"].iloc[0])
        ax_c.bar(i - w3, vm, width=w3, color=PAL["TEAL"], zorder=3, label="Mines (1,104)" if i == 0 else None)
        ax_c.bar(i,      vr, width=w3, color=PAL["PLUM"], zorder=3, label="Coal+ash reuse (671)" if i == 0 else None)
        ax_c.bar(i + w3, vn, width=w3, color=PAL["AMBER"], zorder=3, label="Coal+ash new (671)" if i == 0 else None)
        ax_c.text(i - w3, vm + 0.08, f"{vm:.2f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=PAL["TEAL_DK"])
        ax_c.text(i,      vr + 0.08, f"{vr:.2f}", ha="center", va="bottom", fontsize=4.7, color=PAL["PLUM"])
        ax_c.text(i + w3, vn + 0.08, f"{vn:.2f}", ha="center", va="bottom", fontsize=4.7, color=PAL["AMBER_DK"])
    ax_c.set_xticks(xc); ax_c.set_xticklabels(["η = 0.50", "η = 0.65 (base)", "η = 1.00"])
    ax_c.set_ylim(0, 4.35); ax_c.set_ylabel(r"Lowest-cost $\mathrm{E_{cost}}$ (GW)", fontsize=5.8)
    ax_c.set_xlabel("Equal usable land fraction η (70%, 15°)", fontsize=5.8)
    ax_c.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.22), ncol=2, fontsize=4.7)

    # Panel d: Mine E_cost horizontal sensitivity bars across 9 economic scenarios (zero kUS$!)
    ax_d = fig.add_axes([0.658, 0.405, 0.288, 0.210])
    style_ax(ax_d, grid="x")
    mef_c = mef[mef.cohort == "clean"].set_index("scenario")["econ_gw"]
    rows_d = [
        ("Urban 2× land", "urban2", PAL["NAVY_DK"]),
        ("Base (η = 0.65)", "periurban", PAL["TEAL"]),
        ("Demand chg. 2×", "demand_2", PAL["TEAL_MD"]),
        ("Route 1.3×", "route_1.3", PAL["NAVY_MD"]),
        ("Dist. price proxy", "distance_price", PAL["SLATE"]),
        ("Route 1.6×", "route_1.6", PAL["PLUM"]),
        (r"Remed. +US\$50,000 $\mathrm{ha^{-1}}$", "remediation_50000", PAL["AMBER"]),
        (r"Remed. +US\$100,000 $\mathrm{ha^{-1}}$", "remediation_100000", PAL["RUST"]),
        (r"Rural US\$20,000 $\mathrm{ha^{-1}}$", "rural20000", PAL["RUST_DK"]),
    ]
    yd = np.arange(len(rows_d))[::-1]
    base_e = float(mef_c.loc["periurban"])
    ax_d.axvline(base_e, color=PAL["TEAL"], lw=0.75, ls=":", zorder=2)
    for y, (lb, k, col) in zip(yd, rows_d):
        v = float(mef_c.loc[k])
        ax_d.barh(y, v, height=0.58, color=col, zorder=3)
        ax_d.text(v + 0.08, y, f"{v:.2f}", ha="left", va="center", fontsize=4.8, fontweight="bold", color=col,
                  bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82), zorder=4)
    ax_d.set_yticks(yd); ax_d.set_yticklabels([r[0] for r in rows_d], fontsize=4.7)
    ax_d.set_xlim(0, 4.0); ax_d.set_xlabel(r"Mine $\mathrm{E_{cost}}$ at η = 0.65 (GW; n = 1,104)", fontsize=5.7)

    # Panel e: 25-yr PV degradation re-dispatch index vs Year 1 (comparable physical n=930 & economic n=68, zero 'single4'!)
    ax_e = fig.add_axes([0.105, 0.088, 0.365, 0.205])
    style_ax(ax_e, grid="y")
    p_d = w5d[(w5d.cohort == "clean") & (w5d.basis == "physical") & (w5d.scope == "it_le60") & (w5d.pv_degradation == 0.005)].sort_values("year")
    e_d = w5d[(w5d.cohort == "clean") & (w5d.basis == "economic") & (w5d.scope == "it_le60") & (w5d.pv_degradation == 0.005)].sort_values("year")
    yrs = p_d["year"].values
    idx_p = 100.0 * p_d["green_twh"].values / p_d["green_twh"].values[0]
    idx_e = 100.0 * e_d["green_twh"].values / e_d["green_twh"].values[0]
    idx_pv = 100.0 * ((1.0 - 0.005) ** (yrs - 1))
    ax_e.plot(yrs, idx_p, color=PAL["TEAL"], lw=1.6, label="Physical base green (n = 930)")
    ax_e.plot(yrs, idx_e, color=PAL["NAVY_DK"], lw=1.4, ls="-.", label="Economic base green (n = 68)")
    ax_e.plot(yrs, idx_pv, color=PAL["SLATE"], lw=1.1, ls="--", label=r"PV output (−0.5% $\mathrm{yr^{-1}}$)")
    ax_e.text(25.3, idx_p[-1], f"{idx_p[-1]:.1f}%", fontsize=4.9, fontweight="bold", color=PAL["TEAL_DK"], va="center")
    ax_e.text(25.3, idx_e[-1] + 0.6, f"{idx_e[-1]:.1f}%", fontsize=4.9, fontweight="bold", color=PAL["NAVY_DK"], va="center")
    ax_e.text(25.3, idx_pv[-1], f"{idx_pv[-1]:.1f}%", fontsize=4.8, color=PAL["SLATE"], va="center")
    ax_e.text(0.04, 0.08,
              "Yr 25 α: 65.7% (phys) / 66.3% (econ)\nYr 25 sites ≥70%: 0/930 & 0/68 (ENS = 0)\n25-yr net: 93.6 → 90.6 Mt (phys, −3.2%)",
              transform=ax_e.transAxes, ha="left", va="bottom", fontsize=4.7, fontweight="bold", color=PAL["NAVY_DK"],
              bbox=dict(boxstyle="round,pad=0.18", fc=PAL["NAVY_BG"], ec=PAL["NAVY_LT"], lw=0.45))
    ax_e.set_xlim(0.5, 28.5); ax_e.set_ylim(86, 101.5); ax_e.set_xticks([1, 5, 10, 15, 20, 25])
    ax_e.set_ylabel("Index vs Year 1 (%)", fontsize=5.8); ax_e.set_xlabel("Operating year (≤60 MW comparable sites)", fontsize=5.8)
    ax_e.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.24), ncol=1, fontsize=4.7)

    # Panel f: Spatial explicit avoided LUC carbon (P10–P90 range + mean from master_numbers.json)
    ax_f = fig.add_axes([0.580, 0.088, 0.365, 0.205])
    style_ax(ax_f, grid="x")
    luc_rows = [
        ("Physical all\n(n = 951)",      "physical", "all_positive", PAL["NAVY_DK"], PAL["NAVY_LT"]),
        ("Physical ≤60\n(n = 930)",      "physical", "it_le60",      PAL["TEAL"],    PAL["TEAL_LT"]),
        ("Economic all\n(n = 84)",       "economic", "all_positive", PAL["AMBER"],   PAL["AMBER_LT"]),
        ("Economic ≤60\n(n = 68)",       "economic", "it_le60",      PAL["RUST"],    PAL["RUST_LT"]),
    ]
    yf = np.arange(len(luc_rows))[::-1]
    for y, (lb, bas, scp, cl, cf) in zip(yf, luc_rows):
        rec = [r for r in mn["luc_global"] if r["basis"] == bas and r["scope"] == scp][0]
        p10, mean_v, p90 = rec["avoided_p10_mt"], rec["avoided_mean_mt"], rec["avoided_p90_mt"]
        ax_f.barh(y, p90 - p10, left=p10, height=0.46, color=cf, edgecolor=cl, lw=0.8, zorder=3)
        ax_f.scatter([mean_v], [y], s=26, facecolor=cl, edgecolor="white", lw=0.45, zorder=5)
        ax_f.text(p90 + 0.22, y, f"{mean_v:.2f} ({p10:.2f}–{p90:.2f})", ha="left", va="center", fontsize=4.8, fontweight="bold", color=cl)
    ax_f.set_yticks(yf); ax_f.set_yticklabels([r[0] for r in luc_rows], fontsize=5.1)
    ax_f.set_xlim(0, 14.2); ax_f.set_xlabel(r"Potential one-time avoided LUC ($\mathrm{MtCO_2e}$; P10–P90 + mean)", fontsize=5.5)
    ax_f.set_title("10–30 km annulus GEZ + SoilGrids 0–30 cm (separate from ops)", fontsize=5.0, fontweight="bold", color=PAL["SUBINK"], pad=4.0)

    add_panel_label(fig, 0.032, 0.962, "a")
    add_panel_label(fig, 0.515, 0.962, "b")
    add_panel_label(fig, 0.032, 0.655, "c")
    add_panel_label(fig, 0.515, 0.655, "d")
    add_panel_label(fig, 0.032, 0.322, "e")
    add_panel_label(fig, 0.515, 0.322, "f")
    save_dual(fig, "SI_Fig_S6_v2_orig_style")


def plot_si_fig7_tornado(w4s, pgp, sens) -> None:
    """NEW SI Fig. S7 (2 panels a–b): Structural Sensitivity Tornado & Capacity-Metric Decomposition (Supplementary Note S8)."""
    fig = plt.figure(figsize=(7.20, 4.95), dpi=300)

    # Pull every exact Gold v2 metric dynamically
    def get_w4(cor, et):
        return float(w4s[(w4s.kind == "mine") & (w4s.cohort == "clean") & (w4s.corridor == cor) &
                         (w4s.alpha == 0.7) & (w4s.supply_c == 35) & (w4s.slope_deg == 15) & (w4s.eta == et)]["econ_gw"].iloc[0])

    base_gw = get_w4("Exp+DC", 0.65)                                                       # 2.413
    f8_ec   = float(sens[(sens.cohort == "clean") & (sens.scenario == "fixed8_si")]["econ_gw"].iloc[0])  # 2.446
    em_flex = float(pgp[(pgp.cohort == "clean") & (pgp.storage == "flex")]["emax_si_mw"].sum() / 1000.0)  # 1.356
    em_f8   = float(pgp[(pgp.cohort == "clean") & (pgp.storage == "fixed8")]["emax_si_mw"].sum() / 1000.0)# 2.454
    sub_65  = get_w4("Sub+DC", 0.65)                                                       # 2.269
    sub_100 = get_w4("Sub+DC", 1.00)                                                       # 3.367
    exp_50  = get_w4("Exp+DC", 0.50)                                                       # 2.006
    exp_100 = get_w4("Exp+DC", 1.00)                                                       # 3.698
    pa_1km  = float(sens[(sens.cohort == "clean") & (sens.scenario == "pa_buffer_1km")]["econ_gw"].iloc[0])  # 2.386
    pa_5km  = float(sens[(sens.cohort == "clean") & (sens.scenario == "pa_buffer_5km")]["econ_gw"].iloc[0])  # 1.868
    rob_3yr = float(sens[(sens.cohort == "clean") & (sens.scenario == "robust3") & (sens.alpha == 0.7)]["econ_gw"].iloc[0])  # 2.389

    # Panel a: Centered Tornado Divergence Chart around Gold v2 Primary Baseline (2.413 GW)
    ax_a = fig.add_axes([0.245, 0.135, 0.415, 0.755])
    style_ax(ax_a, grid="x")

    bars = [
        ("Land packing η = 1.00 (Exp+DC)",    exp_100, PAL["TEAL"],    "Land packing"),
        ("Land packing η = 1.00 (Sub+DC)",    sub_100, PAL["TEAL_MD"], "Land packing"),
        (r"Physical-scale $\mathrm{E_{max}}$ (fixed 8 h)", em_f8, PAL["NAVY_MD"], "Metric / storage"),
        (r"Fixed 8 h storage ($\mathrm{E_{cost}}$)",       f8_ec, PAL["NAVY_MD"], "Metric / storage"),
        ("3-yr robust weather (2023–25)",     rob_3yr, PAL["SLATE"],   "Climate / WDPA"),
        ("WDPA 1 km ecological buffer",       pa_1km,  PAL["SLATE"],   "Climate / WDPA"),
        ("Strict corridor Sub+DC (n = 942)",  sub_65,  PAL["AMBER"],   "Corridor"),
        ("Land packing η = 0.50 (conserv.)",  exp_50,  PAL["AMBER_DK"],"Land packing"),
        ("WDPA 5 km ecological buffer",       pa_5km,  PAL["RUST"],    "Climate / WDPA"),
        (r"Physical-scale $\mathrm{E_{max}}$ (flex 0–48 h)", em_flex, PAL["RUST_DK"], "Metric / storage"),
    ]
    ya = np.arange(len(bars))[::-1]
    ax_a.axvline(base_gw, color=PAL["NAVY_DK"], lw=1.25, ls="-", zorder=4)
    ax_a.text(base_gw, len(bars) - 0.15, f"Symmetric baseline\n{base_gw:.2f} GW", ha="center", va="bottom",
              fontsize=5.4, fontweight="bold", color=PAL["NAVY_DK"], zorder=10,
              bbox=dict(boxstyle="round,pad=0.20", fc=PAL["NAVY_BG"], ec=PAL["NAVY_MD"], lw=0.6))

    for y, (lbl, val, col, _) in zip(ya, bars):
        delta = val - base_gw
        pct = 100.0 * delta / base_gw
        left = base_gw if delta >= 0 else val
        ax_a.barh(y, abs(delta), left=left, height=0.58, color=col, edgecolor="none", alpha=0.88, zorder=3)
        if delta >= 0:
            ax_a.text(val + 0.05, y, f"{val:.2f} ({pct:+.1f}%)", ha="left", va="center", fontsize=5.1, fontweight="bold", color=col)
        else:
            ax_a.text(val - 0.05, y, f"{val:.2f} ({pct:+.1f}%)", ha="right", va="center", fontsize=5.1, fontweight="bold", color=col)

    ax_a.set_yticks(ya); ax_a.set_yticklabels([b[0] for b in bars], fontsize=5.4)
    ax_a.set_xlim(0.45, 4.55); ax_a.set_ylim(-0.7, len(bars) + 0.45)
    ax_a.set_xticks([1.0, 1.5, 2.0, 2.41, 3.0, 3.5, 4.0])
    ax_a.set_xticklabels(["1.0", "1.5", "2.0", "2.41", "3.0", "3.5", "4.0"])
    ax_a.set_xlabel("Economically competitive IT capacity (GW; 35 °C, 15°, α = 70%)", fontsize=6.0)

    # Panel b: Orthogonal 2x2 Metric x Storage Decomposition + Physical-Maximisation Penalty
    ax_b = fig.add_axes([0.725, 0.135, 0.235, 0.755])
    style_ax(ax_b, grid="y")

    # Grouped bars comparing E_cost vs E_max under Fixed 8 h and Flex 0–48 h
    xb = np.array([0, 1]); wb = 0.32
    ax_b.bar(xb - wb * 0.5, [f8_ec, base_gw], width=wb, color=PAL["NAVY_DK"], zorder=3, label=r"$\mathrm{E_{cost}}$ (own min-LCOC)")
    ax_b.bar(xb + wb * 0.5, [em_f8, em_flex], width=wb, color=PAL["RUST"], zorder=3, label=r"$\mathrm{E_{max}}$ (physical scale)")

    for i, (vc, vm) in enumerate([(f8_ec, em_f8), (base_gw, em_flex)]):
        ax_b.text(i - wb * 0.5, vc + 0.06, f"{vc:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=PAL["NAVY_DK"])
        ax_b.text(i + wb * 0.5, vm + 0.06, f"{vm:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=PAL["RUST_DK"])

    # Annotate the -43.8% physical-maximisation penalty under flex 0–48 h
    ax_b.annotate(
        "Physical-max.\npenalty:\n−1.06 GW (−44%)",
        xy=(1 + wb * 0.5, em_flex + 0.18), xytext=(0.95, 2.95),
        fontsize=5.0, fontweight="bold", color=PAL["RUST_DK"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PAL["RUST"], lw=0.9, connectionstyle="arc3,rad=-0.18"),
        bbox=dict(boxstyle="round,pad=0.20", fc=PAL["RUST_BG"], ec=PAL["RUST_MD"], lw=0.5),
    )
    ax_b.text(0.50, 0.04,
              "Flex 0–48 h unlocks larger\n" + r"$\mathrm{K_{max}}$ via longer BESS, raising" + "\n" + r"marginal LCOC above $\mathrm{B_0}$.",
              transform=ax_b.transAxes, ha="center", va="bottom", fontsize=4.8, color=PAL["SUBINK"],
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["LIGHT"], lw=0.45))

    ax_b.set_xticks(xb); ax_b.set_xticklabels(["Fixed 8 h\nstorage", "Flex 0–48 h\n(baseline)"], fontsize=5.5)
    ax_b.set_xlim(-0.55, 1.55); ax_b.set_ylim(0, 3.65); ax_b.set_yticks([0, 1, 2, 3])
    ax_b.set_ylabel("Competitive IT capacity (GW)", fontsize=6.0)
    ax_b.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.07), ncol=1, fontsize=4.9, handlelength=0.9)

    add_panel_label(fig, 0.025, 0.962, "a")
    add_panel_label(fig, 0.675, 0.962, "b")
    save_dual(fig, "SI_Fig_S7_v2_tornado")


def main() -> None:
    init_style()
    mn = load_master_numbers()
    cn_coal_ids = load_cn_coal_ids()

    sc = pd.read_parquet(V2_ROOT / "spatial_corridor_sites.parquet")
    sc["site_id"] = sc["site_id"].astype(str)
    m60 = pd.read_parquet(V2_ROOT / "wp3_mines_60grid_gold.parquet")
    m60["site_id"] = m60["site_id"].astype(str)
    cs = pd.read_parquet(V2_ROOT / "wp3_cost_sensitivity_sites.parquet")
    cs["site_id"] = cs["site_id"].astype(str)
    ws = pd.read_parquet(V2_ROOT / "wp3_wp4_sensitivity_sites.parquet")
    ws["site_id"] = ws["site_id"].astype(str)
    c60 = pd.read_parquet(V2_ROOT / "wp4_coal_vs_mines_symmetric.parquet")
    c60["site_id"] = c60["site_id"].astype(str)
    wdpa_s = pd.read_parquet(V2_ROOT / "wp1_wdpa_audit_sites.parquet")
    wdpa_s["site_id"] = wdpa_s["site_id"].astype(str)
    at = pd.read_parquet(V2_ROOT / "wp2_archetypes_thermal_full.parquet")

    cb = pd.read_csv(V2_ROOT / "wp3_country_baseline.csv")
    m60_sum = pd.read_csv(V2_ROOT / "wp3_mines_60grid_summary.csv")
    ho = pd.read_csv(V2_ROOT / "wp2_holdout_27sites.csv")
    ho["site_id"] = ho["site_id"].astype(str)
    rs = pd.read_csv(V2_ROOT / "wp2_reserve_stress.csv")
    w4s = pd.read_csv(V2_ROOT / "wp4_coal_60grid_summary.csv")
    sens = pd.read_csv(V2_ROOT / "wp3_sensitivity_summary.csv")
    ev = pd.read_csv(V2_ROOT / "wp2_evap_sensitivity.csv")
    h19 = pd.read_csv(V2_ROOT / "wp2_continuous_hydrology_19yr.csv")
    si_th = pd.read_csv(V2_ROOT / "wp2_si_thermal.csv")
    ge = pd.read_csv(V2_ROOT / "figure_inputs/ground_envelope.csv")
    ut = pd.read_csv(V2_ROOT / "wp2_underground_thermal.csv")
    s50 = pd.read_csv(V2_ROOT / "wp3_50mw_sensitivity.csv")
    s50["site_id"] = s50["site_id"].astype(str)
    mef = pd.read_csv(V2_ROOT / "wp3_mines_econ_funnel.csv")
    w5d = pd.read_csv(V2_ROOT / "wp5_degradation_25yr.csv")
    pgp = pd.read_csv(V2_ROOT / "wp3_physical_greenfield_pair.csv")

    plot_si_fig1(cb, m60, m60_sum, wdpa_s, cn_coal_ids)
    plot_si_fig2(ho, m60, ws, rs, w4s, sens)
    plot_si_fig3(ev, at, h19, si_th)
    plot_si_fig4(ge, ut, at)
    plot_si_fig5(sc, m60, cs, s50, w4s, c60)
    plot_si_fig6(m60, sens, w4s, mef, w5d, mn)
    plot_si_fig7_tornado(w4s, pgp, sens)
    print("SI Figs S1–S7 completed.")


if __name__ == "__main__":
    main()
