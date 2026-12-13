#!/usr/bin/env python3
"""Cartography, styles and export paths shared by all 22 figures."""
from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle, FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2_ROOT = Path(os.environ.get("GOLD_RESULTS", ROOT / "outputs/gold"))
MODEL_SERIES = os.getenv("GOLD_MODEL_SERIES") == "1"
OUT_ROOT = ROOT / ("outputs/figures_model_series" if MODEL_SERIES else "outputs/figures")
ASSETS_ROOT = ROOT / "data/figures"
NE_GEOJSON = ASSETS_ROOT / "ne_50m_countries.geojson.gz"

# Exact study mineral-earth & marine Nature palette
PAL = {
    "NAVY": "#1B3A5C",
    "NAVY_DK": "#13294B",
    "NAVY_MD": "#33658A",
    "NAVY_LT": "#A8C4DC",
    "NAVY_BG": "#DDE8F2",
    "TEAL": "#197E78",
    "TEAL_DK": "#0E625D",
    "TEAL_MD": "#48A39D",
    "TEAL_LT": "#A9DBD6",
    "TEAL_BG": "#DFF2F0",
    "AMBER": "#D4842A",
    "AMBER_DK": "#B56A1B",
    "AMBER_LT": "#F2CFA0",
    "AMBER_BG": "#FBF0DE",
    "RUST": "#B84737",
    "RUST_DK": "#8F2F23",
    "RUST_MD": "#D17162",
    "RUST_LT": "#EABCB3",
    "RUST_BG": "#F8E6E2",
    "PLUM": "#734B85",
    "PLUM_LT": "#C6B0D1",
    "SAGE": "#2E8B57",
    "SAGE_LT": "#A8DEC0",
    "GOLD": "#E0AC48",
    "SLATE": "#3D4F63",
    "MUTED": "#7B8C9E",
    "LIGHT": "#C6D1DC",
    "GRID": "#E7ECF1",
    "LAND": "#ECEEE9",
    "LAND_LT": "#F3F4F0",
    "BORDER": "#B9C3CC",
    "OCEAN": "#FFFFFF",
    "RIM": "#94A7B8",
    "GRAT": "#D5E0EA",
    "INK": "#111827",
    "SUBINK": "#334155",
}

NE_TO_DATA_COUNTRY = {
    "United States of America": "United States",
    "Turkey": "Türkiye",
    "Czechia": "Czech Republic",
    "Republic of Serbia": "Serbia",
    "United Republic of Tanzania": "Tanzania",
    "eSwatini": "Eswatini",
    "Republic of the Congo": "Congo",
    "Democratic Republic of the Congo": "Democratic Republic of the Congo",
    "Ivory Coast": "Cote d'Ivoire",
    "The Bahamas": "Bahamas",
    "Macedonia": "North Macedonia",
    "Swaziland": "Eswatini",
    "Russian Federation": "Russia",
    "South Korea": "South Korea",
    "Korea, Rep.": "South Korea",
    "Vietnam": "Viet Nam",
}

_NE_CACHE = None


def init_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "font.size": 6.5,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.2,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "legend.fontsize": 6.0,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "axes.labelpad": 3.0,
        "legend.frameon": False,
        "axes.unicode_minus": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def style_ax(ax: plt.Axes, grid: str | None = "y", zero_y: bool = False, zero_x: bool = False) -> None:
    ax.set_axisbelow(True)
    if grid in ("x", "y", "both"):
        ax.grid(True, axis=grid, color=PAL["GRID"], lw=0.45, ls="-", zorder=0)
    else:
        ax.grid(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#475569")
        ax.spines[sp].set_linewidth(0.65)
    if zero_y:
        ax.axhline(0.0, color=PAL["SLATE"], lw=0.75, ls="--", zorder=2)
    if zero_x:
        ax.axvline(0.0, color=PAL["SLATE"], lw=0.75, ls="--", zorder=2)


def add_panel_label(fig: plt.Figure, x: float, y: float, letter: str, fontsize: float = 9.5) -> None:
    fig.text(
        x, y, letter,
        fontsize=fontsize, fontweight="bold", color=PAL["INK"],
        ha="left", va="top", transform=fig.transFigure,
    )


def equal_earth_project(lon_deg, lat_deg):
    a1, a2, a3, a4 = 1.340264, -0.081106, 0.000893, 0.003796
    lat = np.deg2rad(np.clip(np.asarray(lat_deg, dtype=float), -89.9, 89.9))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    theta = np.arcsin(np.clip(np.sqrt(3.0) / 2.0 * np.sin(lat), -1.0, 1.0))
    t2 = theta * theta
    t6 = t2 * t2 * t2
    t8 = t6 * t2
    x = (2.0 * np.sqrt(3.0) * lon * np.cos(theta)) / (
        3.0 * (a1 + 3.0 * a2 * t2 + 7.0 * a3 * t6 + 9.0 * a4 * t8)
    )
    y = theta * (a1 + a2 * t2 + a3 * t6 + a4 * t8)
    return x, y


def load_ne_features():
    global _NE_CACHE
    if _NE_CACHE is None:
        raw = json.loads(gzip.decompress(NE_GEOJSON.read_bytes()))
        feats = []
        for f in raw["features"]:
            props = f.get("properties", {})
            admin = props.get("ADMIN", "") or props.get("NAME", "")
            iso3 = props.get("ISO_A3", "")
            if iso3 == "ATA" or admin == "Antarctica":
                continue
            geom = f.get("geometry")
            if not geom:
                continue
            data_name = NE_TO_DATA_COUNTRY.get(admin, admin)
            polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
            rings = []
            for poly in polys:
                ring = np.asarray(poly[0], dtype=float)
                if len(ring) >= 4:
                    rings.append(ring)
            feats.append({"admin": admin, "country": data_name, "iso3": iso3, "rings": rings})
        _NE_CACHE = feats
    return _NE_CACHE


def draw_equal_earth_globe(
    ax: plt.Axes,
    *,
    lat_min: float = -56.0,
    lat_max: float = 75.0,
    country_colors: dict[str, str] | None = None,
    land_color: str = PAL["LAND"],
    border_color: str = PAL["BORDER"],
    ocean_color: str = PAL["OCEAN"],
    rim_color: str = PAL["RIM"],
    border_lw: float = 0.28,
    show_graticule: bool = True,
    show_lat_labels: bool = True,
    show_lon_labels: bool = False,
    max_pts: int = 220,
) -> Polygon:
    lats_edge = np.linspace(lat_min, lat_max, 90)
    lons_top = np.linspace(-180.0, 180.0, 120)
    lons_bot = np.linspace(180.0, -180.0, 120)
    x_l, y_l = equal_earth_project(np.full_like(lats_edge, -180.0), lats_edge)
    x_t, y_t = equal_earth_project(lons_top, np.full_like(lons_top, lat_max))
    x_r, y_r = equal_earth_project(np.full_like(lats_edge, 180.0), lats_edge[::-1])
    x_b, y_b = equal_earth_project(lons_bot, np.full_like(lons_bot, lat_min))
    oval_xy = np.column_stack([
        np.concatenate([x_l, x_t, x_r, x_b]),
        np.concatenate([y_l, y_t, y_r, y_b]),
    ])
    ocean_poly = Polygon(
        oval_xy, closed=True, facecolor=ocean_color, edgecolor=rim_color, lw=0.65, zorder=0
    )
    ax.add_patch(ocean_poly)

    if show_graticule:
        for lat_g in (-30.0, 0.0, 30.0, 60.0):
            if lat_min < lat_g < lat_max:
                lons_g = np.linspace(-180.0, 180.0, 140)
                xg, yg = equal_earth_project(lons_g, np.full_like(lons_g, lat_g))
                ax.plot(xg, yg, color=PAL["GRAT"], lw=0.45 if lat_g == 0 else 0.32,
                        ls="--" if lat_g == 0 else ":", zorder=0.5)
        for lon_g in (-120.0, -60.0, 0.0, 60.0, 120.0):
            lats_g = np.linspace(lat_min, lat_max, 90)
            xg, yg = equal_earth_project(np.full_like(lats_g, lon_g), lats_g)
            ax.plot(xg, yg, color=PAL["GRAT"], lw=0.32, ls=":", zorder=0.5)
        if show_lat_labels:
            for lat_g, txt in ((60.0, "60°N"), (30.0, "30°N"), (0.0, "0°"), (-30.0, "30°S")):
                if lat_min + 4 < lat_g < lat_max - 4:
                    xl, yl = equal_earth_project(-180.0, lat_g)
                    ax.text(float(xl) - 0.04, float(yl), txt, fontsize=5.6, color=PAL["MUTED"],
                            ha="right", va="center", zorder=5)
        if show_lon_labels:
            for lon_g, txt in ((-120, "120°W"), (-60, "60°W"), (0, "0°"), (60, "60°E"), (120, "120°E")):
                xt, yt = equal_earth_project(lon_g, lat_max)
                ax.text(float(xt), float(yt) + 0.035, txt, fontsize=5.6, color=PAL["MUTED"],
                        ha="center", va="bottom", zorder=5)

    feats = load_ne_features()
    patches, facecolors = [], []
    for feat in feats:
        fc = land_color
        if country_colors is not None:
            fc = country_colors.get(feat["country"], country_colors.get(feat["admin"], land_color))
        for ring in feat["rings"]:
            if np.max(ring[:, 1]) < lat_min or np.min(ring[:, 1]) > lat_max:
                continue
            step = max(1, len(ring) // max_pts)
            rsub = ring[::step].copy()
            rsub[:, 1] = np.clip(rsub[:, 1], lat_min, lat_max)
            x, y = equal_earth_project(rsub[:, 0], rsub[:, 1])
            patches.append(Polygon(np.column_stack([x, y]), closed=True))
            facecolors.append(fc)

    pc = PatchCollection(
        patches, facecolors=facecolors, edgecolors=border_color, linewidths=border_lw, zorder=1
    )
    pc.set_clip_path(ocean_poly)
    ax.add_collection(pc)

    ax.add_patch(Polygon(oval_xy, closed=True, facecolor="none", edgecolor=rim_color, lw=0.68, zorder=2.5))

    x_pad_l = 0.25 if show_lat_labels else 0.05
    y_pad_t = 0.14 if show_lon_labels else 0.04
    ax.set_xlim(float(np.min(oval_xy[:, 0])) - x_pad_l, float(np.max(oval_xy[:, 0])) + 0.05)
    ax.set_ylim(float(np.min(oval_xy[:, 1])) - 0.05, float(np.max(oval_xy[:, 1])) + y_pad_t)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    return ocean_poly


def load_cn_coal_ids() -> set[str]:
    table = pd.read_csv(ROOT/"data/screening/slope_30m.csv",dtype={"cheng_site_id":str})
    return set(table.loc[table.layer.eq("registered_china_coal_archive"),"cheng_site_id"])


def load_master_numbers() -> dict:
    return json.loads((V2_ROOT / "master_numbers.json").read_text(encoding="utf-8"))


def save_dual(fig: plt.Figure, stem: str, dpi: int = 300) -> tuple[Path, Path]:
    stem = stem.replace("_v2_orig_style", "").replace("_v2_tornado", "")
    if stem.startswith("ED_Fig"):
        stem = stem.replace("ED_Fig", "Extended_Data_Fig_")
    elif stem.startswith("SI_Fig_S"):
        stem = stem.replace("SI_Fig_S", "Supplementary_Fig_S")
    else:
        stem = stem.replace("Fig", "Fig_")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    png_path = OUT_ROOT / f"{stem}.png"
    pdf_path = OUT_ROOT / f"{stem}.pdf"
    svg_path = OUT_ROOT / f"{stem}.svg"
    fig.savefig(png_path, dpi=dpi, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    fig.savefig(svg_path, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}: {png_path} (+pdf, +svg)")
    return png_path, pdf_path
