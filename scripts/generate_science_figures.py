#!/usr/bin/env python3
"""Regenerate all 4 Main Figures and 8 Supplementary Figures for:
'Cascading delays across coupled hospital, ambulance, and urban fire networks'.

Design & rule-compliance contract:
- Cohesive PNAS clear scientific palette (Crimson / Cobalt / Emerald / Amber) on pure-white open canvas.
- Pure sans-serif typography (Arial / Helvetica / Nimbus Sans / DejaVu Sans).
- Regular (non-heavy) font weight across ALL panel tags (A, B, ...), subplot titles, and headers.
- Horizontal labels only (rotation=0); clean white-edged flat bars (no hatch fills).
- Editable TrueType vector text in PDF (pdf.fonttype = 42) and SVG (svg.fonttype = 'none').
- Thin 4-sided scientific box frames on quantitative panels; unboxed forest/dot-strip tables.
- Automated pixel-level bounding-box collision audit across texts, bar patches, and legend boxes.
- Runs single-threaded using portable repository-relative paths under data/ and results/.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

WORK = Path(__file__).resolve().parents[1]
GEO_DIR = WORK / "data" / "geo"
BASEMAP_SHP = GEO_DIR / "ne_50m_land" / "ne_50m_land.shp"

import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

RES = WORK / "results"
ORIG_RES = WORK / "results"
FIG_DIR = WORK / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Editorial Plum / Deep-Teal / Ochre Palette (colorblind-safe & grayscale-legible via shapes/dashes)
PLUM = "#8E2952"
PLUM_LT = "#F5E6EC"
PLUM_MID = "#B96B88"
PLUM_DARK = "#5A1A36"
TEAL = "#0E766E"
TEAL_LT = "#E3F2F0"
TEAL_MID = "#4D9A93"
OCHRE = "#B57614"
OCHRE_LT = "#FBF2E3"
INK = "#1F2429"
MUTED = "#586069"
SLATE = "#7C8590"
RULE = "#DDE2E7"
BAR_SEP = "#C5CDD4"
GRID = "#EAECEF"
LAND = "#EFEFED"
COAST = "#D3D7DC"
CONNECT = "#ABA1A8"

# PNAS Clear Scientific Palette (used uniformly across all 4 Main and 8 Supplementary Figures)
CRIMSON = "#CC333A"
CRIMSON_LT = "#FBE9EA"
CRIMSON_MID = "#E37D82"
CRIMSON_DARK = "#8F1E23"
COBALT = "#2458A6"
COBALT_LT = "#E8F0FA"
COBALT_MID = "#6F97D0"
EMERALD = "#238C56"
EMERALD_LT = "#E6F5EC"
EMERALD_MID = "#6BB990"
AMBER = "#DC8218"
AMBER_LT = "#FDF3E3"
AMBER_DARK = "#965307"

OFFSHORE_SF = {"06075990100", "06075990200", "06075980401"}


def pnas_box_frame(ax: plt.Axes, color: str = "#6A737D", lw: float = 0.55) -> None:
    """Apply crisp thin 4-sided scientific plot frame (PNAS quantitative panel style)."""
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(color)
        ax.spines[sp].set_linewidth(lw)
    ax.tick_params(which="both", direction="in", top=False, right=False, color=color, width=lw, length=2.4)


def set_science_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 6.4,
        "font.weight": "regular",
        "axes.labelsize": 6.4,
        "axes.labelweight": "regular",
        "axes.titlesize": 7.0,
        "axes.titleweight": "regular",
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.4,
        "axes.linewidth": 0.50,
        "axes.edgecolor": "#8C959F",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.50,
        "ytick.major.width": 0.50,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.unicode_minus": True,
        "savefig.dpi": 450,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def editorial_header(
    fig: plt.Figure,
    x: float,
    y: float,
    letter: str,
    title: str,
    right_text: str = "",
    right_x: float = 0.975,
    size_letter: float = 10.0,
    size_title: float = 8.4,
    size_right: float = 6.2,
    gap_bar: float = 0.021,
    gap_title: float = 0.012,
) -> None:
    """Place a regular-weight editorial header: plum letter | vertical rule | ink title."""
    fig.text(x, y, letter.upper(), fontsize=size_letter, fontweight="regular", color=PLUM, ha="left", va="baseline")
    fig.text(x + gap_bar, y + 0.0005, "|", fontsize=size_letter - 0.6, fontweight="regular", color=BAR_SEP, ha="left", va="baseline")
    fig.text(x + gap_bar + gap_title, y, title, fontsize=size_title, fontweight="regular", color=INK, ha="left", va="baseline")
    if right_text:
        fig.text(right_x, y + 0.0005, right_text, fontsize=size_right, fontweight="regular", color=MUTED, ha="right", va="baseline")


def hrule(fig: plt.Figure, y: float, x0: float = 0.025, x1: float = 0.975, color: str = RULE, lw: float = 0.65) -> None:
    fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure, color=color, lw=lw, clip_on=False))


def fmt_minus(s: str) -> str:
    return s.replace("-", "−")


def audit_label_overlaps(fig: plt.Figure, stem: str) -> list[tuple[str, str]]:
    """Pixel-level bounding-box collision check across texts, bar patches, and legend boxes."""
    renderer = fig.canvas.get_renderer()
    overlaps: list[tuple[str, str]] = []

    def shrink(bb: Bbox, sx: float = 0.94, sy: float = 0.90) -> Bbox:
        cx, cy = (bb.x0 + bb.x1) * 0.5, (bb.y0 + bb.y1) * 0.5
        hw, hh = max(bb.width * 0.5 * sx, 0.2), max(bb.height * 0.5 * sy, 0.2)
        return Bbox.from_extents(cx - hw, cy - hh, cx + hw, cy + hh)

    # 1. Per-axes checks: text x text, text x legend, text x bar patches
    for ai, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        tboxes: list[tuple[str, Bbox]] = []
        for t in ax.texts:
            if not t.get_visible():
                continue
            txt = t.get_text().strip()
            if not txt:
                continue
            bb = t.get_window_extent(renderer=renderer)
            if bb.width <= 0.5 or bb.height <= 0.5:
                continue
            tboxes.append((txt.replace("\n", " "), shrink(bb)))

        # text x text
        for i in range(len(tboxes)):
            for j in range(i + 1, len(tboxes)):
                if tboxes[i][1].overlaps(tboxes[j][1]):
                    overlaps.append((f"ax{ai}:txt({tboxes[i][0]})", f"ax{ai}:txt({tboxes[j][0]})"))

        # text x legend box
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            lbb = shrink(leg.get_window_extent(renderer=renderer), 0.96, 0.92)
            for lbl, tbb in tboxes:
                if tbb.overlaps(lbb):
                    overlaps.append((f"ax{ai}:txt({lbl})", f"ax{ai}:legend"))

        # text x bar rectangles (only true bar patches tagged via gid='databar')
        for p in ax.patches:
            if isinstance(p, Rectangle) and p.get_visible() and p.get_gid() == "databar":
                pbb = shrink(p.get_window_extent(renderer=renderer), 0.96, 0.96)
                for lbl, tbb in tboxes:
                    if tbb.overlaps(pbb):
                        overlaps.append((f"ax{ai}:txt({lbl})", f"ax{ai}:bar"))

    # 2. Figure-level text x text
    ftboxes: list[tuple[str, Bbox]] = []
    for t in fig.texts:
        if not t.get_visible():
            continue
        txt = t.get_text().strip()
        if not txt or txt == "|":
            continue
        bb = t.get_window_extent(renderer=renderer)
        if bb.width <= 0.5 or bb.height <= 0.5:
            continue
        ftboxes.append((txt.replace("\n", " "), shrink(bb)))
    for i in range(len(ftboxes)):
        for j in range(i + 1, len(ftboxes)):
            if ftboxes[i][1].overlaps(ftboxes[j][1]):
                overlaps.append((f"fig:txt({ftboxes[i][0]})", f"fig:txt({ftboxes[j][0]})"))

    print(f"  [OVERLAP] {stem}: {len(overlaps)} overlaps" + (f" -> {overlaps}" if overlaps else ""), flush=True)
    return overlaps


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.canvas.draw()
    ov = audit_label_overlaps(fig, stem)
    fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=450, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"  [FIG] Saved {stem}.pdf & .png (overlaps={len(ov)})", flush=True)


def half_violin(
    ax: plt.Axes,
    vals: np.ndarray,
    pos: float,
    side: str,
    color: str,
    width: float = 0.27,
    alpha: float = 0.30,
) -> None:
    vals = vals[np.isfinite(vals)]
    if len(vals) < 6:
        return
    kde = stats.gaussian_kde(vals, bw_method=0.40)
    grid = np.linspace(vals.min(), vals.max(), 120)
    dens = kde(grid)
    dens = dens / max(dens.max(), 1e-12) * width
    if side == "right":
        ax.fill_betweenx(grid, pos, pos + dens, color=color, alpha=alpha, lw=0, zorder=2)
        ax.plot(pos + dens, grid, color=color, lw=0.60, alpha=0.8, zorder=3)
    else:
        ax.fill_betweenx(grid, pos - dens, pos, color=color, alpha=alpha, lw=0, zorder=2)
        ax.plot(pos - dens, grid, color=color, lw=0.60, alpha=0.8, zorder=3)


def _draw_solid_station(ax: plt.Axes, cx: float, cy: float, w: float, h: float, fc: str) -> None:
    """Solid flat vector firehouse silhouette with crisp white garage bay."""
    roof = [[cx - w * 0.62, cy + h * 0.16], [cx, cy + h * 0.62], [cx + w * 0.62, cy + h * 0.16]]
    ax.add_patch(Polygon(roof, closed=True, fc=fc, ec="white", lw=0.6, zorder=6))
    ax.add_patch(Rectangle((cx - w * 0.50, cy - h * 0.45), w, h * 0.65, fc=fc, ec="white", lw=0.6, zorder=6))
    ax.add_patch(Rectangle((cx - w * 0.24, cy - h * 0.45), w * 0.48, h * 0.36, fc="white", ec="none", zorder=7))


def _draw_solid_hospital(ax: plt.Axes, cx: float, cy: float, w: float, h: float, fc: str) -> None:
    """Solid flat vector hospital silhouette with crisp white cross."""
    ax.add_patch(FancyBboxPatch((cx - w * 0.50, cy - h * 0.48), w, h * 0.96,
                                boxstyle="round,pad=0.02,rounding_size=0.35",
                                fc=fc, ec="white", lw=0.65, zorder=6))
    cw, ch = w * 0.14, h * 0.26
    ax.add_patch(Rectangle((cx - cw, cy - ch * 0.9), cw * 2, ch * 1.8, fc="white", ec="none", zorder=7))
    ax.add_patch(Rectangle((cx - ch * 0.9, cy - cw), ch * 1.8, cw * 2, fc="white", ec="none", zorder=7))


def _draw_solid_pin(ax: plt.Axes, cx: float, cy: float, r: float, fc: str, glyph: str = "cross") -> None:
    """High-contrast solid circular event marker with crisp white symbol."""
    ax.add_patch(Circle((cx, cy), r * 1.18, fc="white", ec="none", zorder=6))
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec="none", zorder=7))
    if glyph == "cross":
        t = r * 0.20
        L = r * 0.56
        ax.add_patch(Rectangle((cx - t, cy - L), t * 2, L * 2, fc="white", ec="none", zorder=8))
        ax.add_patch(Rectangle((cx - L, cy - t), L * 2, t * 2, fc="white", ec="none", zorder=8))
    else:
        # Flame / fire beacon diamond silhouette
        pts = [[cx, cy + r * 0.58], [cx + r * 0.42, cy - r * 0.08],
               [cx, cy - r * 0.56], [cx - r * 0.42, cy - r * 0.08]]
        ax.add_patch(Polygon(pts, closed=True, fc="white", ec="none", zorder=8))


def make_fig1() -> None:
    """Main Fig. 1 (A-D) — Cover-grade Science Art-Department redesign:
    Hero Panel A (spatial district conflict + high-contrast shared-clock timeline),
    Panel B (paired Before->After slope bridges with direct Δ callouts, zero spreadsheet tables),
    Panel C (4-12 min threshold profile with clean direct labels),
    Panel D (white-canvas editorial sensitivity forest plot)."""
    set_science_rc()
    df_na = pd.read_csv(RES / "sf_next_alarm_full.csv")
    df_cdf = pd.read_csv(RES / "sf_next_alarm_cdf.csv")

    def get_est(cohort: str, oc: str, exp: str, spec: str = "all") -> tuple[float, float, float]:
        r = df_na[(df_na["cohort"] == cohort) & (df_na["spec"] == spec) &
                  (df_na["outcome"] == oc) & (df_na["exposure"] == exp)].iloc[0]
        return float(r["b"]), float(r["lo95_twoway"]), float(r["hi95_twoway"])

    pre_sub, _, _ = get_est("fwd_2024_2025", "other", "pre")
    post_sub, _, _ = get_est("fwd_2024_2025", "other", "post")
    diff_sub, _, _ = get_est("fwd_2024_2025", "other", "pre_minus_post")
    diff_sec, _, _ = get_est("fwd_2024_2025", "secs", "pre_minus_post")

    fig = plt.figure(figsize=(7.3, 7.15), facecolor="white")

    # =========================================================================
    # HERO PANEL A: Spatial district conflict (left) + shared clock (right)
    # =========================================================================
    editorial_header(fig, 0.020, 0.962, "A", "How a medical call delays a district's next fire alarm",
                     right_text="San Francisco  ·  44 districts  ·  2024–25", right_x=0.980)

    # --- Left: Minimalist Urban District Map ---
    ax_map = fig.add_axes([0.022, 0.635, 0.468, 0.305])
    ax_map.set(xlim=(0, 100), ylim=(0, 63.8))
    ax_map.axis("off")

    # Clean architectural city blocks (pure white open canvas, crisp white streets)
    ax_map.add_patch(Rectangle((0, 0), 100, 63.8, fc="white", ec="none", zorder=0))
    xs = [1.5, 19.0, 36.5, 55.5, 73.0, 89.0]
    ws = [15.0, 15.0, 15.0, 15.0, 13.5, 9.5]
    ys = [2.0, 16.5, 31.0, 45.5]
    hs = [12.0, 12.0, 12.0, 14.0]
    for bx, bw in zip(xs, ws):
        for by, bh in zip(ys, hs):
            bg = "#F3F5F8" if bx < 53 else "#F7F8FA"
            ax_map.add_patch(Rectangle((bx, by), bw, bh, fc=bg, ec="none", zorder=1))

    # Crisp dashed district boundary dividing home district vs neighboring district
    ax_map.plot([53.5, 53.5], [1.5, 60.6], color="#8C959F", ls=(0, (4, 3)), lw=0.90, zorder=2)
    ax_map.text(26.5, 60.4, "HOME DISTRICT", fontsize=5.2, color=MUTED, ha="center", va="center")
    ax_map.text(76.5, 60.4, "NEIGHBORING DISTRICT", fontsize=5.2, color=MUTED, ha="center", va="center")

    # Key node coordinates
    hosp_xy = (13.0, 50.2)
    st1_xy = (14.5, 29.0)
    call1_xy = (39.5, 39.2)
    call2_xy = (34.5, 11.2)
    st2_xy = (80.5, 29.5)

    # Route 1: Hospital -> Call 1 (Delayed ambulance, dashed cobalt)
    ax_map.add_patch(FancyArrowPatch(
        (hosp_xy[0] + 4.9, hosp_xy[1] - 1.0), (call1_xy[0] - 3.9, call1_xy[1] + 2.8),
        connectionstyle="arc3,rad=-0.16", arrowstyle="-|>", mutation_scale=10.5,
        lw=1.65, ls=(0, (3.2, 2.2)), color=COBALT, zorder=4
    ))
    ax_map.text(33.2, 52.4, "Hospital delay slows\nambulance", fontsize=5.2, color=COBALT,
                ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.95), zorder=5)

    # Route 2: Home station -> Call 1 (Usual engine held, solid crimson)
    ax_map.add_patch(FancyArrowPatch(
        (st1_xy[0] + 4.4, st1_xy[1] + 1.8), (call1_xy[0] - 3.9, call1_xy[1] - 1.6),
        arrowstyle="-|>", mutation_scale=10.5, lw=1.9, color=CRIMSON, zorder=4
    ))
    ax_map.text(26.5, 29.4, "Engine held", fontsize=5.15, color=CRIMSON, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.95), zorder=5)

    # Route 3: Home station -> Call 2 (Blocked local path, faint grey dashed + clean ×)
    ax_map.plot([st1_xy[0] + 2.2, call2_xy[0] - 3.7], [st1_xy[1] - 4.6, call2_xy[1] + 2.6],
                color="#9AA3AD", ls=(0, (2.2, 2.2)), lw=1.05, zorder=3)
    mx_b, my_b = 24.4, 19.3
    ax_map.scatter([mx_b], [my_b], marker="x", s=26, color=MUTED, lw=1.25, zorder=5)
    ax_map.text(12.2, 16.5, "Unavailable\n(on Call 1)", fontsize=5.0, color=MUTED, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1.1, alpha=0.94), zorder=5)

    # Route 4: Neighboring station -> Call 2 (Substitute detour, bold amber curve)
    ax_map.add_patch(FancyArrowPatch(
        (st2_xy[0] - 3.8, st2_xy[1] - 3.6), (call2_xy[0] + 4.3, call2_xy[1] + 0.5),
        connectionstyle="arc3,rad=-0.22", arrowstyle="-|>", mutation_scale=12.0,
        lw=2.15, color=AMBER, zorder=5
    ))
    ax_map.text(70.5, 13.5, f"Substitute detour\n(+{diff_sec:.1f} s vs. after)", fontsize=5.3, color=AMBER_DARK,
                ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1.4, alpha=0.95), zorder=6)

    # Solid flat vector icons (drawn crisp on top)
    _draw_solid_hospital(ax_map, hosp_xy[0], hosp_xy[1], 8.6, 8.6, COBALT)
    ax_map.text(hosp_xy[0], hosp_xy[1] - 6.3, "Hospital", fontsize=5.25, color=COBALT, ha="center", va="top")

    _draw_solid_station(ax_map, st1_xy[0], st1_xy[1], 8.2, 8.2, INK)
    ax_map.text(st1_xy[0], st1_xy[1] + 6.4, "Home station", fontsize=5.05, color=INK, ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.7, alpha=0.92), zorder=7)

    _draw_solid_station(ax_map, st2_xy[0], st2_xy[1], 8.2, 8.2, INK)
    ax_map.text(st2_xy[0], st2_xy[1] + 6.8, "Neighboring\nstation", fontsize=5.05, color=INK, ha="center", va="bottom")

    _draw_solid_pin(ax_map, call1_xy[0], call1_xy[1], 3.7, CRIMSON, glyph="cross")
    ax_map.text(call1_xy[0] + 1.2, call1_xy[1] - 5.9, "Call 1 · Medical", fontsize=5.2, color=CRIMSON,
                ha="center", va="top", bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.92), zorder=7)

    _draw_solid_pin(ax_map, call2_xy[0], call2_xy[1], 3.7, AMBER, glyph="flame")
    ax_map.text(call2_xy[0], call2_xy[1] - 5.9, "Call 2 · Fire alarm", fontsize=5.2, color=AMBER_DARK,
                ha="center", va="top", bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.92), zorder=7)

    # Subtle frame dividing map and clock
    fig.add_artist(Line2D([0.506, 0.506], [0.648, 0.928], transform=fig.transFigure, color=RULE, lw=0.75))

    # --- Right: Clean High-Contrast Shared-Clock Timeline (pure white cards) ---
    ax_clk = fig.add_axes([0.525, 0.635, 0.455, 0.305])
    ax_clk.set(xlim=(0, 100), ylim=(0, 62))
    ax_clk.axis("off")

    ax_clk.text(2.0, 58.6, "SHARED DISTRICT CLOCK", fontsize=5.2, color=MUTED, ha="left", va="center")
    ax_clk.text(2.0, 48.2, "Call 1 · Usual engine state", fontsize=5.8, color=INK, ha="left", va="center")

    segs = [
        (2.0, 14.0, "#E4E8EC", "En route", MUTED),
        (16.0, 38.0, CRIMSON, "Waiting for ambulance", "white"),
        (54.0, 30.0, EMERALD, "After arrival", "white"),
        (84.0, 14.0, "#E4E8EC", "Clear", MUTED),
    ]
    for sx, sw, fc, lbl, tc in segs:
        ax_clk.add_patch(Rectangle((sx, 36.2), sw, 8.6, fc=fc, ec="white", lw=1.2, zorder=2))
        ax_clk.text(sx + sw * 0.5, 40.5, lbl, fontsize=5.45 if sw > 20 else 5.1, color=tc,
                    ha="center", va="center", zorder=3)

    for tx, tlbl, col in [
        (2.0, "Call 1\nreceived", MUTED),
        (16.0, "Engine\narrives", CRIMSON),
        (54.0, "Ambulance\narrives", EMERALD),
        (84.0, "Engine\nclears", MUTED),
    ]:
        ax_clk.plot([tx, tx], [35.0, 45.6], color=col if col != MUTED else "#9AA3AD", lw=0.8, zorder=4)
        if tx == 2.0:
            ax_clk.text(tx, 33.4, "t = 0", fontsize=4.8, color=MUTED, ha="left", va="top")
        elif tx == 16.0:
            ax_clk.text(tx, 33.4, "Engine\non scene", fontsize=4.7, color=CRIMSON, ha="center", va="top")
        elif tx == 54.0:
            ax_clk.text(tx, 33.4, "Ambulance\non scene", fontsize=4.7, color=EMERALD, ha="center", va="top")
        else:
            ax_clk.text(tx, 33.4, "Engine\nclears", fontsize=4.7, color=MUTED, ha="center", va="top")

    ax_clk.text(2.0, 22.8, "Call 2 · If next fire alarm arrives here", fontsize=5.8, color=INK, ha="left", va="center",
                bbox=dict(fc="white", ec="none", pad=1.0), zorder=4)

    ax_clk.plot([35.0, 35.0], [19.6, 36.0], color=CRIMSON, lw=0.95, ls=(0, (2.2, 2.0)), zorder=1)
    ax_clk.plot([69.0, 69.0], [19.6, 36.0], color=EMERALD, lw=0.95, ls=(0, (2.2, 2.0)), zorder=1)

    # Pure white hairline-framed callouts (zero pastel fill)
    ax_clk.add_patch(Rectangle((19.0, 10.6), 32.0, 9.0, fc="white", ec=CRIMSON, lw=0.80, zorder=3))
    ax_clk.text(35.0, 15.1, f"+{pre_sub:.1f} pp substitute", fontsize=5.95, color=CRIMSON,
                ha="center", va="center", zorder=4)

    ax_clk.add_patch(Rectangle((53.5, 10.6), 31.0, 9.0, fc="white", ec=EMERALD, lw=0.80, zorder=3))
    ax_clk.text(69.0, 15.1, f"+{post_sub:.1f} pp substitute", fontsize=5.95, color=EMERALD,
                ha="center", va="center", zorder=4)

    ax_clk.plot([35.0, 35.0, 69.0, 69.0], [8.8, 5.8, 5.8, 8.8], color=INK, lw=0.90, zorder=3)
    ax_clk.text(52.0, 2.6, f"Before − after = +{diff_sub:.1f} pp", fontsize=5.8, color=INK,
                ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1.2), zorder=4)

    # Bottom clean arrow cue on track 1 direction
    ax_clk.annotate("", xy=(98.5, 51.8), xytext=(79.0, 51.8),
                    arrowprops=dict(arrowstyle="-|>", lw=0.85, color=MUTED, mutation_scale=8))
    ax_clk.text(88.8, 53.6, "Time", fontsize=5.0, color=MUTED, ha="center", va="bottom")

    hrule(fig, 0.618, 0.020, 0.980, color=RULE, lw=0.70)

    # =========================================================================
    # PANEL B: Direct Before -> After slope bridges + Placebo (NO spreadsheet!)
    # =========================================================================
    editorial_header(fig, 0.020, 0.580, "B", "Dispatch and delay changes by alarm timing")

    # Crisp compact right-aligned inline legend
    leg_items_b = [
        (0.515, "D", CRIMSON, CRIMSON, "2024–25 (n = 64,489)"),
        (0.695, "o", COBALT, COBALT, "2022–23 (n = 57,457)"),
        (0.872, "o", MUTED, "white", "Placebo (t − 1 h)"),
    ]
    for lx, lmk, lc, lmfc, llbl in leg_items_b:
        fig.add_artist(Line2D([lx], [0.5855], marker=lmk, ms=4.0, color=lc, mfc=lmfc, mew=0.9,
                              ls="none", transform=fig.transFigure))
        fig.text(lx + 0.011, 0.5815, llbl, fontsize=5.65, color=INK if lc != MUTED else MUTED,
                 ha="left", va="baseline")

    outcomes = [
        ("other", "Substitute engine (pp)", (-12, 82), [0, 20, 40, 60], "pp"),
        ("secs", "Mean response delay (s)", (-16, 86), [0, 20, 40, 60], "s"),
        ("gt6", "Arrivals > 6 min (pp)", (-6, 29.5), [0, 5, 10, 15, 20], "pp"),
    ]
    cohorts_b = [
        ("fwd_2024_2025", -0.09, "D", CRIMSON, 4.1),
        ("rev_2022_2023", +0.09, "o", COBALT, 4.2),
    ]

    for idx, (oc, title_b, ylim_b, yticks_b, unit) in enumerate(outcomes):
        ax_x0 = 0.056 + idx * 0.326
        ax = fig.add_axes([ax_x0, 0.362, 0.268, 0.186])
        ax.set_title(title_b, fontsize=6.6, color=INK, pad=6.5, fontweight="regular")
        ax.axhline(0, color="#9AA3AD", ls="--", lw=0.60, zorder=1)
        ax.axvline(1.56, color=GRID, ls=":", lw=0.90, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.45, zorder=0)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=2.5, labelsize=5.8, colors=MUTED)
        ax.tick_params(axis="x", length=0, pad=4.2, labelsize=5.85, colors=INK)

        span_y = ylim_b[1] - ylim_b[0]
        deltas = {}
        for c_nm, dx, mk, col, ms in cohorts_b:
            b_pre, lo_pre, hi_pre = get_est(c_nm, oc, "pre")
            b_post, lo_post, hi_post = get_est(c_nm, oc, "post")
            b_dif, _, _ = get_est(c_nm, oc, "pre_minus_post")
            b_pl, lo_pl, hi_pl = get_est(c_nm, oc, "earlier")
            deltas[c_nm] = b_dif

            ax.plot([0.0 + dx, 1.0 + dx], [b_pre, b_post], color=col, lw=1.30, alpha=0.88, zorder=3)
            ax.errorbar([0.0 + dx, 1.0 + dx], [b_pre, b_post],
                        yerr=[[b_pre - lo_pre, b_post - lo_post], [hi_pre - b_pre, hi_post - b_post]],
                        fmt=mk, ms=ms, color=col, mfc=col, mec="white", mew=0.45,
                        ecolor=col, elinewidth=1.05, capsize=2.0, capthick=0.95, zorder=4)
            ax.errorbar([2.10 + dx], [b_pl], yerr=[[b_pl - lo_pl], [hi_pl - b_pl]],
                        fmt=mk, ms=ms - 0.1, color=col, mfc="white", mec=col, mew=0.95,
                        ecolor=col, elinewidth=0.95, capsize=1.9, capthick=0.85, zorder=4)

        y_top_delta = ylim_b[1] - span_y * 0.055
        y_bot_delta = ylim_b[1] - span_y * 0.145
        ax.text(0.50, y_top_delta, fmt_minus(f"Δ +{deltas['fwd_2024_2025']:.1f} {unit}"), fontsize=5.65, color=CRIMSON, ha="center", va="top")
        ax.text(0.50, y_bot_delta, fmt_minus(f"Δ +{deltas['rev_2022_2023']:.1f} {unit}"), fontsize=5.65, color=COBALT, ha="center", va="top")

        ax.set_xticks([0.0, 1.0, 2.10], ["Before", "After", "Placebo"])
        ax.set_yticks(yticks_b)
        ax.set(xlim=(-0.45, 2.55), ylim=ylim_b)

    hrule(fig, 0.312, 0.020, 0.980, color=RULE, lw=0.70)

    # =========================================================================
    # PANEL C: Threshold profile (4-12 min), PNAS thin 4-sided frame + slim arrow
    # =========================================================================
    editorial_header(fig, 0.020, 0.276, "C", "Response-time thresholds")
    ax_c = fig.add_axes([0.068, 0.064, 0.410, 0.184])
    thrs = [4, 5, 6, 7, 8, 9, 10, 12]
    ax_c.axhline(0, color="#9AA3AD", ls="--", lw=0.60, zorder=1)
    ax_c.axvline(6, color=CRIMSON_MID, ls=":", lw=0.75, zorder=1)
    ax_c.axvline(8, color=SLATE, ls=":", lw=0.70, zorder=1)
    ax_c.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    val8: dict[str, float] = {}
    val6_fwd = 0.0
    for c_nm, col, mk in [("fwd_2024_2025", CRIMSON, "D"), ("rev_2022_2023", COBALT, "o")]:
        bs, los, his = [], [], []
        for t in thrs:
            r = df_cdf[(df_cdf["cohort"] == c_nm) & (df_cdf["outcome"] == f"gt{t}") & (df_cdf["exposure"] == "pre_minus_post")].iloc[0]
            bs.append(float(r["b"]))
            los.append(float(r["lo95_twoway"]))
            his.append(float(r["hi95_twoway"]))
            if t == 8:
                val8[c_nm] = float(r["b"])
            if t == 6 and c_nm == "fwd_2024_2025":
                val6_fwd = float(r["b"])
        ax_c.fill_between(thrs, los, his, color=col, alpha=0.11, lw=0, zorder=2)
        ax_c.plot(thrs, bs, f"-{mk}", ms=3.5, lw=1.35, color=col, mec="white", mew=0.45, zorder=4)

    # Slim PNAS pointer arrow to peak
    ax_c.annotate("5–6 min peak", xy=(6.0, 11.4), xytext=(5.95, 16.0),
                  fontsize=5.25, color=CRIMSON, ha="center", va="top",
                  arrowprops=dict(arrowstyle="->", lw=0.65, color=CRIMSON, shrinkA=1, shrinkB=2), zorder=5)
    ax_c.text(8.22, 16.1, "At 8 min", fontsize=5.25, color=INK, ha="left", va="top")
    ax_c.text(8.22, 13.7, fmt_minus(f"2022–23: +{val8['rev_2022_2023']:.1f} pp"), fontsize=5.25, color=COBALT, ha="left", va="top")
    ax_c.text(8.22, 11.3, fmt_minus(f"2024–25: +{val8['fwd_2024_2025']:.1f} pp"), fontsize=5.25, color=CRIMSON, ha="left", va="top")

    ax_c.set_xticks(thrs)
    ax_c.set_yticks([0, 5, 10, 15])
    pnas_box_frame(ax_c)
    ax_c.set(xlim=(3.7, 12.35), ylim=(-3.6, 17.6), xlabel="Response-time threshold (min)", ylabel="Before − after (pp)")

    # =========================================================================
    # PANEL D: Pure-white sensitivity forest plot (zero bands!)
    # =========================================================================
    editorial_header(fig, 0.518, 0.276, "D", "Sensitivity of the six-minute contrast")
    ax_d = fig.add_axes([0.695, 0.064, 0.232, 0.184])
    specs_d = [
        ("fwd_2024_2025", "all", "2024–25 primary", CRIMSON, "D", True),
        ("fwd_2024_2025", "area_month", "District × month FE", CRIMSON, "D", False),
        ("fwd_2024_2025", "lag120s", "Status 2 min earlier", CRIMSON, "D", False),
        ("fwd_2024_2025", "engine_truck", "Engine or truck first", CRIMSON, "D", False),
        ("fwd_2024_2025", "2024", "2024 only", CRIMSON, "D", False),
        ("fwd_2024_2025", "2025", "2025 only", CRIMSON, "D", False),
        ("rev_2022_2023", "all", "2022–23 replication", COBALT, "o", True),
        ("rev_2022_2023", "2022", "2022 only", COBALT, "o", False),
        ("rev_2022_2023", "2023", "2023 only", COBALT, "o", False),
    ]
    # Delicate hairline cohort divider on pure white canvas (no heavy pastel blocks)
    ax_d.plot([-0.78, 1.22], [5.5, 5.5], transform=ax_d.get_yaxis_transform(), color=RULE, lw=0.75, clip_on=False, zorder=0)
    ax_d.axvline(0, color="#9AA3AD", ls="--", lw=0.60, zorder=1)
    for yi, (c_nm, sp, lbl, col, mk, hi_row) in enumerate(specs_d):
        b, lo, hi = get_est(c_nm, "gt6", "pre_minus_post", sp)
        ax_d.errorbar(b, yi, xerr=[[b - lo], [hi - b]], fmt=mk,
                      ms=4.1 if hi_row else 3.0, color=col, mec="white", mew=0.35,
                      ecolor=col, elinewidth=1.25 if hi_row else 0.85,
                      capsize=2.0 if hi_row else 1.5, capthick=0.95 if hi_row else 0.75, zorder=4)
        ax_d.text(-0.76, yi, lbl, transform=ax_d.get_yaxis_transform(), va="center", ha="left",
                  fontsize=5.65 if hi_row else 5.4, color=col if hi_row else INK)
        ax_d.text(1.22, yi, fmt_minus(f"{b:+.1f}"), transform=ax_d.get_yaxis_transform(), va="center", ha="right",
                  fontsize=5.65 if hi_row else 5.4, color=col if hi_row else MUTED)
    ax_d.set_yticks([])
    ax_d.set_xticks([0, 5, 10, 15, 20])
    ax_d.invert_yaxis()
    ax_d.spines["left"].set_visible(False)
    ax_d.set(xlim=(-1.5, 23.2), ylim=(len(specs_d) - 0.35, -0.65), xlabel="Before − after (pp)")

    save_fig(fig, "Fig1_NextAlarm_Conflict")


def make_fig2() -> None:
    """Main Fig. 2 (a-d): Turnaround lollipop + dual forest, clearance bars, 13-lag pooled curve,
    and 6-city forest table (plum / deep-teal editorial layout)."""
    set_science_rc()
    df_ps = pd.read_csv(RES / "sf_prior_stock_verified.csv")
    df_er = pd.read_csv(RES / "sf_early_release_allunits.csv")
    df_6p = pd.read_csv(RES / "six_city_pooled_13lag.csv")
    df_6c = pd.read_csv(RES / "six_city_13lag_full.csv")

    fig = plt.figure(figsize=(7.3, 5.45))

    # --- Panel a: Dual lollipop (ambulance delay) + dual forest (fire >6 min) ---
    editorial_header(fig, 0.020, 0.945, "A", "Hospital turnaround before each alarm")
    fig.text(0.050, 0.908, "San Francisco  ·  Change per additional ambulance in turnaround", fontsize=6.1, color=MUTED)

    fig.text(0.048, 0.872, "Elapsed", fontsize=5.8, color=MUTED, ha="left")
    fig.text(0.118, 0.872, "Ambulance delay (s)", fontsize=6.2, color=INK, ha="left")
    fig.text(0.315, 0.872, "Citywide fire >6 min (pp)", fontsize=6.2, color=INK, ha="left")

    ax_a1 = fig.add_axes([0.110, 0.606, 0.145, 0.246])
    ax_a2 = fig.add_axes([0.295, 0.606, 0.145, 0.246])
    clocks = [0, 30, 45]
    clbls = ["Any (>0 min)", ">30 min", ">45 min"]

    for ax in (ax_a1, ax_a2):
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3)
        for yd in (0.5, 1.5):
            ax.axhline(yd, color=RULE, lw=0.60, zorder=0)
    # Continuous subtle dividers spanning label + both mini-axes
    for yi_div in (0.5, 1.5):
        ax_a1.plot([-0.68, 2.38], [yi_div, yi_div], transform=ax_a1.get_yaxis_transform(), color=RULE, lw=0.6, clip_on=False, zorder=0)

    ax_a1.axvline(0, color=MUTED, ls="--", lw=0.60, zorder=1)
    ax_a2.axvline(0, color=MUTED, ls="--", lw=0.60, zorder=1)

    for yi, (ck, cl) in enumerate(zip(clocks, clbls)):
        ra = df_ps[(df_ps["scope"] == "ambulance") & (df_ps["outcome"] == "secs") & (df_ps["clock_min"] == ck)].iloc[0]
        b, lo, hi = float(ra["b"]), float(ra["lo95_twoway"]), float(ra["hi95_twoway"])
        ax_a1.plot([0, b], [yi, yi], color="#F2B8BB", lw=2.3, solid_capstyle="butt", zorder=2)
        ax_a1.errorbar(b, yi, xerr=[[b - lo], [hi - b]], fmt="o", ms=4.3, color=CRIMSON, mec="white", mew=0.45,
                       ecolor=CRIMSON, elinewidth=1.05, capsize=0, zorder=4)
        ax_a1.text(10.0, yi, f"+{b:.1f}", va="center", ha="left", fontsize=5.8, color=CRIMSON)

        re = df_ps[(df_ps["scope"] == "engine") & (df_ps["outcome"] == "late") & (df_ps["clock_min"] == ck)].iloc[0]
        rf = df_ps[(df_ps["scope"] == "all_fire_units") & (df_ps["outcome"] == "late") & (df_ps["clock_min"] == ck)].iloc[0]
        ax_a2.errorbar(float(re["b"]), yi - 0.17, xerr=[[float(re["b"]) - float(re["lo95_twoway"])], [float(re["hi95_twoway"]) - float(re["b"])]],
                       fmt="o", ms=3.7, color=COBALT, mec="white", mew=0.35, ecolor=COBALT, elinewidth=1.05, capsize=0, zorder=4)
        ax_a2.errorbar(float(rf["b"]), yi + 0.17, xerr=[[float(rf["b"]) - float(rf["lo95_twoway"])], [float(rf["hi95_twoway"]) - float(rf["b"])]],
                       fmt="s", ms=3.5, color=INK, mfc="white", ecolor=INK, elinewidth=1.05,
                       markeredgewidth=1.0, capsize=0, zorder=4)
        ax_a2.text(0.22, yi - 0.17, fmt_minus(f"{float(re['b']):+.2f}"), va="center", ha="left", fontsize=5.5, color=COBALT)
        ax_a2.text(0.22, yi + 0.17, fmt_minus(f"{float(rf['b']):+.2f}"), va="center", ha="left", fontsize=5.5, color=INK)

    ax_a1.set_yticks(range(3), clbls, fontsize=5.8, color=INK)
    ax_a1.set_xticks([0, 2, 4, 6, 8, 10])
    ax_a1.invert_yaxis()
    ax_a1.set(xlim=(-0.2, 10.6), ylim=(2.55, -0.55))

    ax_a2.set_yticks([])
    ax_a2.set_xticks([-0.3, -0.15, 0, 0.15], ["−0.3", "−0.15", "0", "0.15"])
    ax_a2.invert_yaxis()
    ax_a2.set(xlim=(-0.36, 0.21), ylim=(2.55, -0.55))

    fig.add_artist(Line2D([0.258], [0.544], marker="o", ms=3.5, color=COBALT, mec="white", mew=0.35, ls="none", transform=fig.transFigure))
    fig.text(0.270, 0.540, "Engine only", fontsize=5.6, color=INK, va="baseline")
    fig.add_artist(Line2D([0.365], [0.544], marker="s", ms=3.4, mfc="white", mec=INK, mew=1.0, ls="none", transform=fig.transFigure))
    fig.text(0.377, 0.540, "All fire units", fontsize=5.6, color=INK, va="baseline")

    # --- Panel b: Grouped flat white-edged bars in PNAS 4-sided frame ---
    editorial_header(fig, 0.518, 0.945, "B", "Clearance before ambulance arrival")
    fig.text(0.548, 0.908, "San Francisco  ·  161,246 calls with a fire unit on scene first", fontsize=6.1, color=MUTED)

    ax_b = fig.add_axes([0.566, 0.606, 0.408, 0.268])
    br_order = ["0_to_2", "2_to_5", "5_to_10", "10_to_15", "gt_15"]
    br_lbls = ["0–2", "2–5", "5–10", "10–15", ">15"]
    sub_er = df_er.set_index("bracket").loc[br_order]
    x = np.arange(len(br_order))
    w = 0.36
    b1 = ax_b.bar(x - w / 2 - 0.01, sub_er["first_cleared_pct"], width=w, color=CRIMSON, edgecolor="white", linewidth=0.55, zorder=3)
    b2 = ax_b.bar(x + w / 2 + 0.01, sub_er["all_cleared_pct"], width=w, color=COBALT, edgecolor="white", linewidth=0.55, zorder=3)
    for rect in list(b1) + list(b2):
        rect.set_gid("databar")
    for xi, (fv, av) in enumerate(zip(sub_er["first_cleared_pct"], sub_er["all_cleared_pct"])):
        ax_b.text(xi - w / 2 - 0.01, fv + 1.2, f"{fv:.1f}", ha="center", va="bottom", fontsize=5.4, color=CRIMSON)
        ax_b.text(xi + w / 2 + 0.01, av + 1.2, f"{av:.1f}", ha="center", va="bottom", fontsize=5.4, color=COBALT)

    ax_b.add_patch(Rectangle((0.032, 0.865), 0.042, 0.048, transform=ax_b.transAxes, fc=CRIMSON, ec="white", lw=0.4))
    ax_b.text(0.088, 0.890, "First fire unit cleared   5.3% overall", transform=ax_b.transAxes, fontsize=5.7, color=INK, va="center")
    ax_b.add_patch(Rectangle((0.032, 0.770), 0.042, 0.048, transform=ax_b.transAxes, fc=COBALT, ec="white", lw=0.4))
    ax_b.text(0.088, 0.795, "All fire units cleared     4.2% overall", transform=ax_b.transAxes, fontsize=5.7, color=INK, va="center")
    ax_b.text(0.032, 0.655, "Task time vs. arrival gap: 0.60 min/min", transform=ax_b.transAxes, fontsize=5.35, color=MUTED, va="center")
    # Slim PNAS pointer arrow calling out the >15 min bar (tip stops cleanly beside bar edge)
    ax_b.annotate("Nearly half clear early", xy=(3.57, 46.5), xytext=(2.62, 34.0),
                  fontsize=5.2, color=CRIMSON, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", lw=0.65, color=CRIMSON, shrinkA=2, shrinkB=2), zorder=5)

    ax_b.set_xticks(x, br_lbls, fontsize=5.9, color=INK)
    ax_b.set_yticks([0, 10, 20, 30, 40, 50])
    pnas_box_frame(ax_b)
    ax_b.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_b.set(xlim=(-0.55, 4.55), ylim=(0, 57), xlabel="Ambulance arrival minus fire unit arrival (min)", ylabel="Cleared before ambulance (%)")

    hrule(fig, 0.500, 0.020, 0.980)

    # --- Panel c: Complete 13-lag pooled curve in PNAS 4-sided frame ---
    editorial_header(fig, 0.020, 0.456, "C", "Medical calls and late fire responses in six cities")
    fig.add_artist(Line2D([0.048, 0.068], [0.418, 0.418], color=CRIMSON, lw=1.15, transform=fig.transFigure))
    fig.add_artist(Line2D([0.058], [0.418], marker="o", ms=3.4, color=CRIMSON, ls="none", transform=fig.transFigure))
    fig.text(0.074, 0.413, "Baseline (hour of week and year × month)", fontsize=5.7, color=INK)
    fig.add_artist(Rectangle((0.335, 0.411), 0.022, 0.014, fc="#F7D2D4", ec="none", transform=fig.transFigure))
    fig.text(0.362, 0.413, "Baseline 95% CI", fontsize=5.7, color=INK)
    fig.add_artist(Line2D([0.048, 0.068], [0.382, 0.382], color=COBALT, lw=1.05, ls="--", transform=fig.transFigure))
    fig.add_artist(Line2D([0.058], [0.382], marker="s", ms=3.4, mfc="white", mec=COBALT, mew=0.9, ls="none", transform=fig.transFigure))
    fig.text(0.074, 0.377, "Adjusted for ERA5 weather and US holidays", fontsize=5.7, color=INK)

    ax_c = fig.add_axes([0.074, 0.090, 0.412, 0.268])
    pb = df_6p[df_6p["spec"] == "baseline"].sort_values("lag")
    pw = df_6p[df_6p["spec"] == "weather_holiday"].sort_values("lag")
    lags = pb["lag"].to_numpy()
    ax_c.axhline(0, color=MUTED, ls="--", lw=0.60, zorder=1)
    ax_c.axvline(0, color=SLATE, ls=":", lw=0.75, zorder=1)
    ax_c.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_c.fill_between(lags, pb["ci95_low"], pb["ci95_high"], color="#F7D2D4", alpha=0.65, lw=0, zorder=2)
    ax_c.plot(lags, pb["beta_re"], "-o", ms=3.3, lw=1.20, color=CRIMSON, mec="white", mew=0.35, zorder=4)
    ax_c.plot(lags, pw["beta_re"], "--s", ms=3.0, lw=1.05, color=COBALT, mfc="white", mec=COBALT, mew=0.85, zorder=5)

    b0 = float(pb.loc[pb["lag"] == 0, "beta_re"].iloc[0])
    w0 = float(pw.loc[pw["lag"] == 0, "beta_re"].iloc[0])
    ax_c.annotate("Lag zero peak", xy=(0.15, w0 + 0.015), xytext=(2.45, 0.805),
                  fontsize=5.3, color=INK, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", lw=0.65, color=MUTED, shrinkA=2, shrinkB=2), zorder=5)
    ax_c.text(0.96, 0.77, "$I^2$ = 0%", transform=ax_c.transAxes, fontsize=5.35, color=MUTED, ha="right", va="top")
    ax_c.text(0.67, 0.65, "Baseline", transform=ax_c.transAxes, fontsize=5.55, color=CRIMSON, ha="left", va="top")
    ax_c.text(0.96, 0.65, f"+{b0:.2f} pp", transform=ax_c.transAxes, fontsize=5.55, color=CRIMSON, ha="right", va="top")
    ax_c.text(0.67, 0.53, "Adjusted", transform=ax_c.transAxes, fontsize=5.55, color=COBALT, ha="left", va="top")
    ax_c.text(0.96, 0.53, f"+{w0:.2f} pp", transform=ax_c.transAxes, fontsize=5.55, color=COBALT, ha="right", va="top")

    ax_c.set_xticks(lags, [f"{int(l):+d}" if l > 0 else (fmt_minus(f"{int(l)}") if l < 0 else "0") for l in lags], fontsize=5.6)
    ax_c.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    pnas_box_frame(ax_c)
    ax_c.set(xlim=(-6.4, 6.4), ylim=(-0.38, 0.90),
             xlabel="Lag in hours (fire call hour − medical call hour)",
             ylabel="Fire >6 min (pp per SD of medical calls)")

    # --- Panel d: City estimates and pooled checks forest table (pure white) ---
    editorial_header(fig, 0.518, 0.456, "D", "City estimates and pooled checks")
    fig.text(0.548, 0.415, "Six US cities at lag zero  ·  Estimates and 95% CIs", fontsize=5.8, color=MUTED)
    fig.text(0.548, 0.383, "Adjusted leads use medical calls 3 or 6 h after the fire alarm", fontsize=5.6, color=MUTED)

    ax_d = fig.add_axes([0.652, 0.090, 0.195, 0.268])
    c_order = ["Hartford", "Waterbury", "San Francisco", "New Haven", "Bridgeport", "Cincinnati"]
    c0 = df_6c[(df_6c["spec"] == "baseline") & (df_6c["lag"] == 0)].set_index("city")
    rows_d = [(c, float(c0.loc[c, "beta"]), float(c0.loc[c, "lo95"]), float(c0.loc[c, "hi95"]), "city") for c in c_order]
    p0 = pb[pb["lag"] == 0].iloc[0]
    pw0 = pw[pw["lag"] == 0].iloc[0]
    pl3 = pw[pw["lag"] == -3].iloc[0]
    pl6 = pw[pw["lag"] == -6].iloc[0]
    rows_d.extend([
        ("Pooled baseline", float(p0["beta_re"]), float(p0["ci95_low"]), float(p0["ci95_high"]), "pool"),
        ("Pooled adjusted", float(pw0["beta_re"]), float(pw0["ci95_low"]), float(pw0["ci95_high"]), "pool_w"),
        ("Lead at t + 3 h", float(pl3["beta_re"]), float(pl3["ci95_low"]), float(pl3["ci95_high"]), "lead"),
        ("Lead at t + 6 h", float(pl6["beta_re"]), float(pl6["ci95_low"]), float(pl6["ci95_high"]), "lead"),
    ])

    ax_d.axvline(0, color=MUTED, ls="--", lw=0.60, zorder=1)
    ax_d.plot([-0.68, 1.68], [5.5, 5.5], transform=ax_d.get_yaxis_transform(), color=RULE, lw=0.65, clip_on=False)
    for yi, (lbl, b, lo, hi, kind) in enumerate(rows_d):
        if kind == "city":
            col, mk, ms, mfc = INK, "o", 3.1, INK
        elif kind == "pool":
            col, mk, ms, mfc = CRIMSON, "D", 4.1, CRIMSON
        elif kind == "pool_w":
            col, mk, ms, mfc = COBALT, "D", 4.1, COBALT
        else:
            col, mk, ms, mfc = SLATE, "s", 3.2, "white"
        ax_d.errorbar(b, yi, xerr=[[b - lo], [hi - b]], fmt=mk, ms=ms, color=col, mfc=mfc,
                      ecolor=col, elinewidth=1.0, markeredgewidth=0.9 if kind == "lead" else 0.4, capsize=0, zorder=4)
        ax_d.text(-0.66, yi, lbl, transform=ax_d.get_yaxis_transform(), va="center", ha="left",
                  fontsize=5.7, color=col if kind in ("pool", "pool_w") else INK)
        ax_d.text(1.26, yi, fmt_minus(f"{b:+.2f}"), transform=ax_d.get_yaxis_transform(), va="center", ha="right",
                  fontsize=5.6, color=col)
        ax_d.text(1.66, yi, fmt_minus(f"[{lo:.2f}, {hi:.2f}]"), transform=ax_d.get_yaxis_transform(), va="center", ha="right",
                  fontsize=5.4, color=col if kind in ("pool", "pool_w") else MUTED)

    ax_d.set_yticks([])
    ax_d.set_xticks([-0.3, 0.0, 0.3, 0.6, 0.9, 1.2], ["−0.3", "0", "0.3", "0.6", "0.9", "1.2"], fontsize=5.6)
    ax_d.invert_yaxis()
    ax_d.spines["left"].set_visible(False)
    ax_d.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    ax_d.set(xlim=(-0.42, 1.38), ylim=(len(rows_d) - 0.35, -0.65),
             xlabel="Fire >6 min per SD in medical call volume (pp)")

    save_fig(fig, "Fig2_Empirical_Boundary")


def make_fig3() -> None:
    """Main Fig. 3 (a-d): C3 capacity collapse, dumbbell R2, 3-column factorial forest grid,
    and full-range 8-city stress trajectories (with explicit grey background legend)."""
    set_science_rc()
    df128 = pd.read_csv(ORIG_RES / "step4_128network_atlas.csv")
    d4 = json.loads((ORIG_RES / "step4_atlas_policies_summary.json").read_text())
    df_at = pd.read_csv(RES / "atlas_ref/atlas.csv")
    df_fac = pd.read_csv(RES / "factorial_extended.csv")

    fig = plt.figure(figsize=(7.3, 5.55))

    # --- Panel a: Capacity ratio C3 collapse in PNAS 4-sided frame ---
    editorial_header(fig, 0.020, 0.950, "A", "Capacity ratio and station occupancy")
    fig.add_artist(Line2D([0.056], [0.903], marker="o", ms=3.5, color="#8D96A0", ls="none", transform=fig.transFigure))
    fig.text(0.068, 0.904, "120 synthetic networks\n720 states", fontsize=5.5, color=INK, va="center", linespacing=1.18)
    fig.add_artist(Line2D([0.232], [0.903], marker="D", ms=3.8, color=CRIMSON, ls="none", transform=fig.transFigure))
    fig.text(0.244, 0.904, "8 city models\n48 states", fontsize=5.5, color=INK, va="center", linespacing=1.18)
    fig.add_artist(Line2D([0.348, 0.365], [0.903, 0.903], color=EMERALD, lw=1.35, transform=fig.transFigure))
    p = d4["atlas_fit"]["hill_rho_f"]
    c50, h = float(p["c50"]), float(p["h"])
    fig.text(0.371, 0.904, f"Hill fit\n$c_{{50}}$ = {c50:.2f}, $h$ = {h:.2f}", fontsize=5.5, color=INK, va="center", linespacing=1.18)

    ax_a = fig.add_axes([0.072, 0.595, 0.415, 0.268])
    syn = df128[~df128["is_real_city"]]
    real = df128[df128["is_real_city"]]
    ax_a.scatter(syn["contagion_c3"], syn["delta_rho_rel"], s=7.5, color="#8D96A0", alpha=0.45, lw=0, zorder=2)
    ax_a.scatter(real["contagion_c3"], real["delta_rho_rel"], s=14.0, marker="D", color=CRIMSON, alpha=0.92, ec="white", lw=0.28, zorder=4)
    c_inf = c50 * ((h - 1.0) / (h + 1.0)) ** (1.0 / h)
    c_real_max = float(real["contagion_c3"].max())
    y_inf = (c_inf ** h) / (c50 ** h + c_inf ** h)
    y_rmax = float(real.loc[real["contagion_c3"].idxmax(), "delta_rho_rel"])
    xx = np.linspace(0.002, 0.57, 300)
    yy = (xx ** h) / (c50 ** h + xx ** h)
    ax_a.plot(xx, yy, color=EMERALD, lw=1.40, zorder=5)
    ax_a.axvline(c_inf, color=EMERALD, ls="--", lw=0.75, zorder=3)
    ax_a.axvline(c_real_max, color=CRIMSON, ls="--", lw=0.75, zorder=3)
    ax_a.scatter([c_inf], [y_inf], s=28, fc="white", ec=EMERALD, lw=1.15, zorder=6)
    ax_a.scatter([c_real_max], [y_rmax], s=28, marker="D", fc="white", ec=CRIMSON, lw=1.15, zorder=6)

    ax_a.text(c_inf - 0.010, 0.585, "Maximum slope", fontsize=5.55, color=EMERALD, ha="right", va="bottom")
    ax_a.text(c_inf - 0.010, 0.525, f"$C_3$ = {c_inf:.2f}", fontsize=5.55, color=EMERALD, ha="right", va="bottom")
    ax_a.text(c_real_max + 0.010, 0.625, "City maximum", fontsize=5.55, color=CRIMSON, ha="left", va="bottom")
    ax_a.text(c_real_max + 0.010, 0.565, f"$C_3$ = {c_real_max:.2f}", fontsize=5.55, color=CRIMSON, ha="left", va="bottom")

    ax_a.text(0.58, 0.19, "Mean-field fit $R^2$", transform=ax_a.transAxes, fontsize=5.6, color=MUTED, ha="left")
    ax_a.text(0.96, 0.19, f"{p['R2']:.3f}", transform=ax_a.transAxes, fontsize=5.7, color=INK, ha="right")
    ax_a.text(0.58, 0.07, "Held-out cities $R^2$", transform=ax_a.transAxes, fontsize=5.6, color=MUTED, ha="left")
    ax_a.text(0.96, 0.07, "0.672", transform=ax_a.transAxes, fontsize=5.7, color=INK, ha="right")

    ax_a.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6])
    pnas_box_frame(ax_a)
    ax_a.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_a.set(xlim=(-0.01, 0.56), ylim=(-0.02, 0.70),
             xlabel="Capacity ratio $C_3$ (medical co-dispatch load / spare fire capacity)",
             ylabel="Normalized rise in occupancy")

    # --- Panel b: Horizontal dumbbell (Static C1 vs Dynamic C3, pure white) ---
    editorial_header(fig, 0.518, 0.950, "B", "Model fit and out-of-sample performance")
    fig.add_artist(Line2D([0.556], [0.903], marker="o", ms=3.8, mfc="white", mec=INK, mew=0.95, ls="none", transform=fig.transFigure))
    fig.text(0.568, 0.898, "Static $C_1$ (no waiting)", fontsize=5.8, color=INK)
    fig.add_artist(Line2D([0.742], [0.903], marker="D", ms=4.0, color=COBALT, ls="none", transform=fig.transFigure))
    fig.text(0.754, 0.898, "Dynamic $C_3$", fontsize=5.8, color=INK)

    ax_b = fig.add_axes([0.675, 0.595, 0.295, 0.268])
    cats = [
        ("Occupancy", "In-sample mean-field fit", "occupancy", "all HMF", "all HMF"),
        ("Occupancy", "Held-out city simulations", "occupancy", "synthetic DES", "real DES"),
        ("Fire >6 min", "In-sample mean-field fit", "tail", "all HMF", "all HMF"),
        ("Fire >6 min", "Held-out city simulations", "tail", "synthetic DES", "real DES"),
    ]
    ax_b.axvline(0, color=MUTED, ls="--", lw=0.60, zorder=1)
    ax_b.plot([-0.54, 1.0], [1.5, 1.5], transform=ax_b.get_yaxis_transform(), color=RULE, lw=0.65, clip_on=False)
    for yi, (grp, sub_lbl, out, ft, te) in enumerate(cats):
        v1 = float(df_at[(df_at["outcome"] == out) & (df_at["var"] == "C1") & (df_at["fit"] == ft) & (df_at["test"] == te)]["r2"].iloc[0])
        v3 = float(df_at[(df_at["outcome"] == out) & (df_at["var"] == "C3") & (df_at["fit"] == ft) & (df_at["test"] == te)]["r2"].iloc[0])
        ax_b.plot([v1, v3], [yi, yi], color=COBALT_MID, lw=1.75, zorder=2)
        ax_b.scatter([v1], [yi], s=23, fc="white", ec=INK, lw=0.95, zorder=4)
        ax_b.scatter([v3], [yi], s=25, marker="D", fc=COBALT, ec="white", lw=0.35, zorder=5)
        ax_b.text(min(v1, v3) - 0.045, yi, fmt_minus(f"{v1:.3f}"), ha="right", va="center", fontsize=5.5, color=INK)
        ax_b.text(max(v1, v3) + 0.045, yi, fmt_minus(f"{v3:.3f}"), ha="left", va="center", fontsize=5.5, color=COBALT)
        if yi == 1:
            ax_b.text((v1 + v3) * 0.5, yi - 0.25, f"+{v3 - v1:.3f}", ha="center", va="bottom",
                      fontsize=4.9, color=COBALT)
        ax_b.text(-0.54, yi - 0.14, grp, transform=ax_b.get_yaxis_transform(), ha="left", va="center", fontsize=5.7, color=INK)
        ax_b.text(-0.54, yi + 0.16, sub_lbl, transform=ax_b.get_yaxis_transform(), ha="left", va="center", fontsize=5.4, color=MUTED)

    ax_b.set_yticks([])
    ax_b.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0], ["−0.2", "0.0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=5.6)
    ax_b.invert_yaxis()
    ax_b.spines["left"].set_visible(False)
    ax_b.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    ax_b.set(xlim=(-0.48, 1.24), ylim=(3.55, -0.55), xlabel="Coefficient of determination ($R^2$)")

    hrule(fig, 0.500, 0.020, 0.980)

    # --- Panel c: Pure-white 3-column factorial forest grid ---
    editorial_header(fig, 0.020, 0.456, "C", "Added hospital load and late fire responses")
    fig.text(0.050, 0.415, "Change in fire responses >6 min (pp, 95% CI)  ·  6 paired seeds", fontsize=5.8, color=MUTED)

    col_specs = [
        (1.00, "all_8", "1.00×", "8 cities"),
        (1.05, "all_8", "1.05×", "8 cities"),
        (1.05, "excl_LA", "1.05×", "Without LA"),
    ]
    arm_rows = [
        ("Full", "Full FR", CRIMSON, "o", False),
        ("FullNoLock", "Full FR (no lock)", CRIMSON_DARK, "o", True),
        ("PartialRes", "Partial + reserve", AMBER, "^", False),
        ("SCOR", "Coupled-SCOR", EMERALD, "s", False),
    ]
    fig.text(0.020, 0.377, "Medical demand", fontsize=5.6, color=INK, ha="left")
    fig.text(0.020, 0.354, "Cities included", fontsize=5.6, color=MUTED, ha="left")

    col_x0s = [0.160, 0.275, 0.390]
    col_w = 0.095
    for ci, (ml, sc, h1, h2) in enumerate(col_specs):
        ax_f = fig.add_axes([col_x0s[ci], 0.145, col_w, 0.195])
        fig.text(col_x0s[ci] + col_w * 0.5, 0.377, h1, fontsize=5.8, color=INK, ha="center")
        fig.text(col_x0s[ci] + col_w * 0.5, 0.354, h2, fontsize=5.5, color=MUTED, ha="center")
        ax_f.axvline(0, color=MUTED, ls="--", lw=0.60, zorder=1)
        ax_f.spines["left"].set_visible(False)
        ax_f.spines["bottom"].set_linewidth(0.45)
        for yd in (0.5, 1.5, 2.5):
            ax_f.axhline(yd, color=RULE, lw=0.50, zorder=0)
        sub = df_fac[(df_fac["outcome"] == "late6") & (df_fac["medical_load"] == ml) & (df_fac["scope"] == sc)].set_index("contrast")
        for yi, (ak, albl, col, mk, hollow) in enumerate(arm_rows):
            r = sub.loc[ak]
            b, lo, hi = float(r["mean"]), float(r["lo95"]), float(r["hi95"])
            ax_f.errorbar(b, yi, xerr=[[b - lo], [hi - b]], fmt=mk, ms=3.5, color=col,
                          mfc="white" if hollow else col, ecolor=col, elinewidth=1.05,
                          markeredgewidth=0.9 if hollow else 0.35, capsize=0, zorder=4)
            if ci == 0:
                fig.text(0.020, 0.312 - yi * 0.049, albl, fontsize=5.7,
                         color=col if ak in ("Full", "PartialRes", "SCOR") else MUTED, ha="left", va="center")
        ax_f.set_yticks([])
        ax_f.set_xticks([-0.3, 0.0, 0.6], ["−0.3", "0", "0.6"], fontsize=5.2)
        ax_f.tick_params(axis="x", length=0, pad=3)
        ax_f.invert_yaxis()
        ax_f.set(xlim=(-0.42, 0.98), ylim=(3.55, -0.55))

        # Bottom summary strip: clean hairline underline accent (no heavy tinted box)
        rd = sub.loc["Full-SCOR"]
        is_sig = (float(rd["lo95"]) > 0.0) or (float(rd["hi95"]) < 0.0)
        if is_sig:
            fig.add_artist(Line2D([col_x0s[ci], col_x0s[ci] + col_w], [0.052, 0.052],
                                  color=CRIMSON, lw=1.15, transform=fig.transFigure))
        fig.text(col_x0s[ci] + col_w * 0.5, 0.088, fmt_minus(f"{float(rd['mean']):+.3f}"),
                 fontsize=5.8, color=CRIMSON if is_sig else INK, ha="center", zorder=3)
        fig.text(col_x0s[ci] + col_w * 0.5, 0.062, fmt_minus(f"[{float(rd['lo95']):.3f}, {float(rd['hi95']):.3f}]"),
                 fontsize=5.2, color=CRIMSON_DARK if is_sig else MUTED, ha="center", zorder=3)

    hrule(fig, 0.114, 0.020, 0.486, color=SLATE, lw=0.55)
    fig.text(0.020, 0.088, "Full − SCOR", fontsize=5.8, color=INK, ha="left")
    fig.text(0.020, 0.062, "pp [95% CI]", fontsize=5.4, color=MUTED, ha="left")

    # --- Panel d: Full-range trajectories in PNAS 4-sided frame ---
    editorial_header(fig, 0.518, 0.456, "D", "Eight cities at 1.0× to 2.2× medical demand")
    fig.text(0.530, 0.415, "8-city means", fontsize=5.5, color=INK, ha="left")
    fig.add_artist(Line2D([0.630, 0.652], [0.419, 0.419], color=CRIMSON, lw=1.20, transform=fig.transFigure))
    fig.add_artist(Line2D([0.641], [0.419], marker="o", ms=3.5, mfc="white", mec=CRIMSON, mew=0.9, ls="none", transform=fig.transFigure))
    fig.text(0.658, 0.415, "Full FR", fontsize=5.5, color=INK)
    fig.add_artist(Line2D([0.720, 0.742], [0.419, 0.419], color=EMERALD, lw=1.20, transform=fig.transFigure))
    fig.add_artist(Line2D([0.731], [0.419], marker="s", ms=3.4, mfc="white", mec=EMERALD, mew=0.9, ls="none", transform=fig.transFigure))
    fig.text(0.748, 0.415, "SCOR", fontsize=5.5, color=INK)
    fig.add_artist(Line2D([0.805, 0.827], [0.419, 0.419], color=COBALT, lw=1.05, ls=":", transform=fig.transFigure))
    fig.add_artist(Line2D([0.816], [0.419], marker="^", ms=3.6, mfc="white", mec=COBALT, mew=0.9, ls="none", transform=fig.transFigure))
    fig.text(0.833, 0.415, "Separate", fontsize=5.5, color=INK)
    fig.add_artist(Line2D([0.630, 0.652], [0.391, 0.391], color="#A8B0B8", lw=0.9, transform=fig.transFigure))
    fig.text(0.658, 0.387, "Other cities (Full FR)", fontsize=5.4, color=MUTED)

    ax_d = fig.add_axes([0.568, 0.085, 0.352, 0.285])
    ax_d.axvline(1.0, color=MUTED, ls=":", lw=0.75, zorder=1)
    la_full_xy, la_scor_xy = None, None
    for net, sub in real.groupby("network_id"):
        sub = sub.sort_values("rho_ed")
        nm = net.lower()
        if "los" in nm:
            ax_d.plot(sub["rho_ed"], sub["des_gt6m_full_pct"], color=CRIMSON, lw=1.45, zorder=4)
            ax_d.scatter([sub["rho_ed"].iloc[-1]], [sub["des_gt6m_full_pct"].iloc[-1]], s=16, color=CRIMSON, zorder=5)
            ax_d.plot(sub["rho_ed"], sub["des_gt6m_scor_pct"], color=EMERALD, lw=1.30, ls="--", zorder=4)
            ax_d.scatter([sub["rho_ed"].iloc[-1]], [sub["des_gt6m_scor_pct"].iloc[-1]], s=15, marker="s", color=EMERALD, zorder=5)
            la_full_xy = (float(sub["rho_ed"].iloc[-1]), float(sub["des_gt6m_full_pct"].iloc[-1]))
            la_scor_xy = (float(sub["rho_ed"].iloc[-1]), float(sub["des_gt6m_scor_pct"].iloc[-1]))
            ax_d.text(la_full_xy[0] + 0.03, la_full_xy[1] + 0.5,
                      f"LA Full\n{la_full_xy[1]:.1f}%", fontsize=5.5, color=CRIMSON, va="center", ha="left", clip_on=False)
            ax_d.text(la_scor_xy[0] + 0.03, la_scor_xy[1] - 0.5,
                      f"LA SCOR\n{la_scor_xy[1]:.1f}%", fontsize=5.5, color=EMERALD, va="center", ha="left", clip_on=False)
        elif "san" in nm:
            ax_d.plot(sub["rho_ed"], sub["des_gt6m_full_pct"], color="#3B4252", lw=1.15, zorder=3)
            ax_d.scatter([sub["rho_ed"].iloc[-1]], [sub["des_gt6m_full_pct"].iloc[-1]], s=14, color="#3B4252", zorder=5)
            ax_d.text(float(sub["rho_ed"].iloc[-1]) + 0.03, float(sub["des_gt6m_full_pct"].iloc[-1]) + 0.5,
                      f"SF Full\n{float(sub['des_gt6m_full_pct'].iloc[-1]):.1f}%", fontsize=5.5, color="#3B4252", va="center", ha="left", clip_on=False)
        else:
            ax_d.plot(sub["rho_ed"], sub["des_gt6m_full_pct"], color="#C0C7CF", lw=0.75, alpha=0.85, zorder=1)

    if la_full_xy is not None and la_scor_xy is not None:
        bx = la_full_xy[0] - 0.045
        gap = la_scor_xy[1] - la_full_xy[1]
        ax_d.annotate("", xy=(bx, la_scor_xy[1] + 1.5), xytext=(bx, la_full_xy[1] - 1.5),
                      arrowprops=dict(arrowstyle="<->", lw=0.85, color=EMERALD, mutation_scale=7.5), zorder=6)
        ax_d.text(bx - 0.03, 0.5 * (la_full_xy[1] + la_scor_xy[1]) + 8.0,
                  fmt_minus(f"{gap:.1f} pp"), fontsize=5.0, color=EMERALD, ha="right", va="center",
                  bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.92), zorder=7)

    rm = real.groupby("ed_step")[["rho_ed", "des_gt6m_full_pct", "des_gt6m_scor_pct", "des_gt6m_sep_pct"]].mean().sort_values("rho_ed")
    ax_d.plot(rm["rho_ed"], rm["des_gt6m_full_pct"], "-o", ms=3.5, lw=1.25, color=CRIMSON, mfc="white", mec=CRIMSON, mew=0.95, zorder=5)
    ax_d.plot(rm["rho_ed"], rm["des_gt6m_scor_pct"], "-s", ms=3.3, lw=1.20, color=EMERALD, mfc="white", mec=EMERALD, mew=0.95, zorder=5)
    ax_d.plot(rm["rho_ed"], rm["des_gt6m_sep_pct"], ":^", ms=3.3, lw=1.05, color=COBALT, mfc="white", mec=COBALT, mew=0.90, zorder=5)
    ax_d.text(0.985, 76.5, r"$\rho_{\mathrm{ED}} = 1$", fontsize=5.6, color=MUTED, ha="right", va="top")

    ax_d.set_xticks([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
    ax_d.set_yticks([0, 20, 40, 60, 80])
    pnas_box_frame(ax_d)
    ax_d.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_d.set(xlim=(-0.02, 1.90), ylim=(0, 88),
             xlabel=r"Offered hospital ED load $\rho_{\mathrm{ED}}$",
             ylabel="Fire responses >6 min (%)")

    save_fig(fig, "Fig3_Capacity_And_Factorial")


def make_fig4() -> None:
    """Main Fig. 4 (a-e): 4-outcome Cleveland dot-strip table, clean SF maps with sidebars,
    227-station raincloud, and 7-city Q4 vs Q1 equity dumbbells ('-2.4' clear of x=0!)."""
    set_science_rc()
    p4_pool = pd.read_csv(RES / "policy_4outcome_pooled.csv").set_index("arm")
    fes = pd.read_csv(RES / "factorial_extended_seeds.csv")
    df_eq = pd.read_csv(RES / "equity_7city_decomp.csv")
    st = pd.read_csv(ORIG_RES / "step4_station_svi_shadow.csv")
    sfm = pd.read_csv(ORIG_RES / "step4_sf_tract_map.csv")
    d4 = json.loads((ORIG_RES / "step4_atlas_policies_summary.json").read_text())

    # Compute exact paired 6-seed CIs for SCOR - PartialRes in the acute-surge regime (stress=1.05, ed=1)
    def paired_ci(col: str) -> tuple[float, float, float]:
        sub = fes[(fes["stress"] == 1.05) & (fes["ed"] == 1)]
        sc = sub[sub["arm"] == "SCOR"].groupby("seed")[col].mean()
        pr = sub[sub["arm"] == "PartialRes"].groupby("seed")[col].mean()
        diff = (sc - pr).to_numpy()
        mu = float(diff.mean())
        se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
        tcrit = float(stats.t.ppf(0.975, df=len(diff) - 1))
        return mu, mu - tcrit * se, mu + tcrit * se

    ci_late6 = paired_ci("late6")
    ci_als1 = paired_ci("als_first")
    ci_alsa = paired_ci("als_amb")
    ci_bls1 = paired_ci("bls_first")

    fig = plt.figure(figsize=(7.3, 7.65))

    # --- Panel a: Cleveland dot-strip table with 6 paired-seed replicate dots (pure white) ---
    editorial_header(fig, 0.020, 0.960, "A", "Dispatch outcomes under acute surge",
                     right_text="Eight-city means & 6 paired seeds  ·  Lower values indicate faster responses", right_x=0.980)

    fes_surge = fes[(fes["stress"] == 1.05) & (fes["ed"] == 1)].copy()
    seed_means = fes_surge.groupby(["arm", "seed"])[["late6", "als_first", "als_amb", "bls_first"]].mean().reset_index()
    seed_order = sorted(seed_means["seed"].unique())
    seed_dy = {sd: jt for sd, jt in zip(seed_order, np.linspace(-0.14, 0.14, len(seed_order)))}

    arm_list = [
        ("Separate", "Separate", SLATE, "o", True),
        ("Full", "Full FR", CRIMSON, "o", False),
        ("PartialRes", "Partial + reserve", AMBER, "^", False),
        ("SCOR", "Coupled-SCOR", EMERALD, "s", False),
        ("Synergy", "SCOR + ED relief", COBALT, "D", False),
    ]
    panels_a = [
        ("late6", "Fire >6 min (%)", (22.5, 34.5), [24, 28, 32], f"{p4_pool.loc['Separate','late6']:.1f}", ci_late6, 2),
        ("als_first", "ALS first unit (min)", (3.7, 9.5), [4, 5, 6, 7, 8, 9], "", ci_als1, 3),
        ("als_amb", "ALS ambulance (min)", (3.7, 9.5), [4, 5, 6, 7, 8, 9], "", ci_alsa, 3),
        ("bls_first", "BLS first unit (min)", (2.5, 22.0), [4, 8, 12, 16, 20], "", ci_bls1, 2),
    ]
    p_x0s = [0.180, 0.382, 0.584, 0.786]
    p_w = 0.145
    val_rx = [0.362, 0.564, 0.766, 0.968]

    y0_a, h_a = 0.738, 0.172
    for j, (colk, ttxt, xlim, xticks, _, ci_t, ndec) in enumerate(panels_a):
        ax = fig.add_axes([p_x0s[j], y0_a, p_w, h_a])
        fig.text(p_x0s[j] + p_w * 0.5 + 0.015, 0.927, ttxt, fontsize=6.0, color=INK, ha="center")
        if j == 0:
            ry_scor = y0_a + h_a * ((4.45 - 3.0) / 4.95)
            rh_scor = h_a * (0.86 / 4.95)
            fig.add_artist(Rectangle((0.020, ry_scor - rh_scor * 0.5), 0.960, rh_scor,
                                     transform=fig.transFigure, fc="#EEF8F2", ec="none", alpha=0.85, zorder=0))
        ax.axhspan(2.57, 3.43, color="#EEF8F2", alpha=0.85, zorder=0)
        for i, (ak, albl, col, mk, hollow) in enumerate(arm_list):
            v = float(p4_pool.loc[ak, colk])
            ax.axhline(i, color=RULE, lw=0.60, zorder=1)
            sub_s = seed_means[seed_means["arm"] == ak]
            sv = sub_s[colk].to_numpy()
            if len(sv) > 1:
                ax.plot([sv.min(), sv.max()], [i, i], color=col, lw=1.05, alpha=0.35, zorder=2.5)
                dys = np.array([seed_dy[sd] for sd in sub_s["seed"]])
                ax.scatter(sv, i + dys, s=8.5, marker="o", fc=col, ec="white", lw=0.25, alpha=0.58, zorder=3)
            ax.scatter([v], [i], s=27, marker=mk, fc="white" if hollow else col, ec=col,
                       lw=0.95 if hollow else 0.45, zorder=4)
            vstr = f"{v:.1f}" if colk == "late6" else f"{v:.2f}"
            ry = y0_a + h_a * ((4.45 - i) / 4.95)
            fig.text(val_rx[j], ry, vstr, fontsize=5.6, color=EMERALD if ak == "SCOR" else INK, ha="right", va="center")
            if j == 0:
                fig.add_artist(Line2D([0.032], [ry], marker=mk, ms=3.5,
                                      mfc="white" if hollow else col, mec=col, mew=0.9 if hollow else 0.4,
                                      ls="none", transform=fig.transFigure, zorder=5))
                fig.text(0.046, ry, albl, fontsize=5.8,
                         color=EMERALD if ak == "SCOR" else (CRIMSON if ak == "Full" else (AMBER if ak == "PartialRes" else (COBALT if ak == "Synergy" else MUTED))),
                         ha="left", va="center")
        ax.set_yticks([])
        ax.set_xticks(xticks)
        ax.invert_yaxis()
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.45)
        ax.tick_params(axis="x", length=0, pad=2.5, labelsize=5.4)
        ax.grid(axis="x", color=GRID, lw=0.45, zorder=0)
        ax.set(xlim=xlim, ylim=(4.45, -0.50))

        mu, lo, hi = ci_t
        cistr = fmt_minus(f"{mu:+.{ndec}f} [{lo:+.{ndec}f}, {hi:+.{ndec}f}]")
        fig.text(val_rx[j] - 0.012, 0.684, cistr, fontsize=5.35,
                 color=EMERALD if (colk == "bls_first" and hi < 0.0) else INK, ha="right", va="baseline")

    hrule(fig, 0.708, 0.020, 0.980, color=SLATE, lw=0.55)
    fig.text(0.025, 0.684, "SCOR − Partial", fontsize=5.8, color=INK, ha="left", va="baseline")

    hrule(fig, 0.654, 0.020, 0.980)

    # --- Panels b & c: Bright PNAS-inspired SF peninsula choropleths + pure white sidebars ---
    sf_gj = gpd.read_file(GEO_DIR / "sf_census_tracts_2020.geojson")
    sf_gj["GEOID"] = sf_gj["GEOID"].astype(str).str.strip().str.zfill(11)
    sfm = sfm.copy()
    sfm["geoid"] = pd.to_numeric(sfm["geoid"], errors="coerce").fillna(0).astype(np.int64).astype(str).str.zfill(11)
    sf_m = sf_gj.merge(sfm, left_on="GEOID", right_on="geoid", how="left")
    sf_land = sf_m[~sf_m["GEOID"].isin(OFFSHORE_SF)].copy()
    sf_st = st[st["city"] == "San Francisco"]

    cmap_svi = LinearSegmentedColormap.from_list("svi_pnas", [(0.0, "#FDF8EC"), (0.35, "#F2B56B"), (0.70, "#DF5A42"), (1.0, "#9E1B24")])
    cmap_rho = LinearSegmentedColormap.from_list("rho_pnas", [(0.0, "#EEF8F3"), (0.35, "#7FD0B5"), (0.70, "#238C56"), (1.0, "#0D4D33")])
    vmax_rho = 0.52

    sf_pop = sf_m.dropna(subset=["svi"]).copy()
    sf_pop["q"] = pd.qcut(sf_pop["svi"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    d_q1 = float(sf_pop.loc[sf_pop["q"] == "Q1", "dist_station_km"].mean())
    d_q4 = float(sf_pop.loc[sf_pop["q"] == "Q4", "dist_station_km"].mean())
    r_q1 = float(sf_pop.loc[sf_pop["q"] == "Q1", "station_rho_f"].mean())
    r_q4 = float(sf_pop.loc[sf_pop["q"] == "Q4", "station_rho_f"].mean())

    editorial_header(fig, 0.020, 0.620, "B", "San Francisco social vulnerability")
    editorial_header(fig, 0.518, 0.620, "C", "Primary fire station occupancy")

    ax_b = fig.add_axes([0.022, 0.376, 0.305, 0.228])
    sf_land.plot(column="svi", cmap=cmap_svi, vmin=0, vmax=1.0, linewidth=0.22, edgecolor="white",
                 missing_kwds={"color": "#E2E5E9"}, legend=False, ax=ax_b)
    ax_b.set(xlim=(-122.522, -122.352), ylim=(37.705, 37.835))
    ax_b.set_aspect(1.0 / math.cos(math.radians(37.76)))
    ax_b.axis("off")

    # Right sidebar for Panel b
    fig.text(0.344, 0.568, "2022 CDC SVI", fontsize=5.8, color=INK, ha="left")
    cb_b = fig.add_axes([0.344, 0.550, 0.130, 0.011])
    cb1 = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap_svi, norm=colors.Normalize(0, 1)), cax=cb_b, orientation="horizontal")
    cb1.outline.set_visible(False)
    cb1.set_ticks([0, 0.5, 1])
    cb1.set_ticklabels(["0", "0.5", "1"])
    cb1.ax.tick_params(size=0, labelsize=5.3, pad=2, colors=MUTED)
    fig.add_artist(Rectangle((0.344, 0.512), 0.013, 0.012, fc="#E2E5E9", ec="none", transform=fig.transFigure))
    fig.text(0.362, 0.514, "No data", fontsize=5.4, color=MUTED)
    hrule(fig, 0.497, 0.344, 0.474, color=RULE, lw=0.55)
    fig.text(0.344, 0.475, "Mean distance", fontsize=5.7, color=INK)
    fig.text(0.344, 0.456, "to nearest station", fontsize=5.3, color=MUTED)
    fig.text(0.344, 0.433, "Q1", fontsize=5.5, color=MUTED)
    fig.text(0.468, 0.433, f"{d_q1:.2f} km", fontsize=5.7, color=INK, ha="right")
    fig.text(0.344, 0.410, "Q4", fontsize=5.5, color=MUTED)
    fig.text(0.468, 0.410, f"{d_q4:.2f} km", fontsize=5.7, color=INK, ha="right")
    # 2 km scale bar + legend note
    fig.add_artist(Line2D([0.344, 0.382], [0.391, 0.391], color=INK, lw=0.95, transform=fig.transFigure))
    fig.add_artist(Line2D([0.344, 0.344], [0.391, 0.395], color=INK, lw=0.95, transform=fig.transFigure))
    fig.add_artist(Line2D([0.382, 0.382], [0.391, 0.395], color=INK, lw=0.95, transform=fig.transFigure))
    fig.text(0.388, 0.388, "2 km", fontsize=5.3, color=MUTED)
    fig.text(0.344, 0.369, "Tracts by SVI quartile\nQ1 low  ·  Q4 high", fontsize=5.0, color=MUTED, va="top", linespacing=1.25)

    # Panel c map
    ax_c = fig.add_axes([0.520, 0.376, 0.305, 0.228])
    sf_land.plot(column="station_rho_f", cmap=cmap_rho, vmin=0, vmax=vmax_rho, linewidth=0.22, edgecolor="white",
                 missing_kwds={"color": "#E2E5E9"}, legend=False, ax=ax_c)
    ax_c.scatter(sf_st["lon"], sf_st["lat"], s=9.5, color="#3A4048", ec="white", lw=0.45, zorder=5)
    ax_c.annotate("Tenderloin / SoMa", xy=(-122.411, 37.781), xytext=(-122.448, 37.826),
                  fontsize=5.5, color=INK, ha="center", va="bottom",
                  arrowprops=dict(arrowstyle="->", lw=0.65, color=INK, connectionstyle="arc3,rad=-0.15"))
    ax_c.set(xlim=(-122.522, -122.352), ylim=(37.705, 37.835))
    ax_c.set_aspect(1.0 / math.cos(math.radians(37.76)))
    ax_c.axis("off")

    # Right sidebar for Panel c
    fig.text(0.840, 0.568, "Occupancy (%)", fontsize=5.8, color=INK, ha="left")
    cb_c = fig.add_axes([0.840, 0.550, 0.132, 0.011])
    cb2 = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap_rho, norm=colors.Normalize(0, 52)), cax=cb_c, orientation="horizontal")
    cb2.outline.set_visible(False)
    cb2.set_ticks([0, 26, 52])
    cb2.set_ticklabels(["0", "26", "52"])
    cb2.ax.tick_params(size=0, labelsize=5.3, pad=2, colors=MUTED)
    fig.add_artist(Line2D([0.846], [0.518], marker="o", ms=3.0, color="#3A4048", ls="none", transform=fig.transFigure))
    fig.text(0.858, 0.514, "45 stations", fontsize=5.4, color=MUTED)
    hrule(fig, 0.497, 0.840, 0.972, color=RULE, lw=0.55)
    fig.text(0.840, 0.475, "Mean occupancy", fontsize=5.7, color=INK)
    fig.text(0.840, 0.448, "Q1", fontsize=5.5, color=MUTED)
    fig.text(0.968, 0.448, f"{r_q1 * 100:.1f}%", fontsize=5.7, color=INK, ha="right")
    fig.text(0.840, 0.425, "Q4", fontsize=5.5, color=MUTED)
    fig.text(0.968, 0.425, f"{r_q4 * 100:.1f}%", fontsize=5.7, color=INK, ha="right")
    fig.text(0.840, 0.391, f"{r_q4 / r_q1:.2f}-fold", fontsize=9.2, color=EMERALD, ha="left", va="baseline")
    fig.text(0.840, 0.371, "Q4 relative to Q1\nP = 0.010", fontsize=5.2, color=MUTED, va="top", linespacing=1.25)

    hrule(fig, 0.336, 0.020, 0.980)

    # --- Panel d: Raincloud occupancy at 227 US stations in PNAS 4-sided frame ---
    editorial_header(fig, 0.020, 0.300, "D", "Occupancy at 227 US stations")
    us = st[st["city"] != "Edmonton"].copy()
    us["rho_c_pp"] = (us["station_rho_f"] - us.groupby("city")["station_rho_f"].transform("mean")) * 100.0
    us["q"] = pd.qcut(us["svi"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    r_rho, _ = stats.pearsonr(us["svi"], us["rho_c_pp"])
    svi_res = d4["us_7city_svi_deserts"]

    fig.text(0.025, 0.264, "SVI and occupancy", fontsize=5.6, color=INK)
    fig.text(0.185, 0.264, fmt_minus(f"$r$ = {r_rho:+.2f}    $P_{{\\mathrm{{perm}}}}$ = $10^{{-4}}$"), fontsize=5.5, color=INK)
    fig.text(0.025, 0.241, "SVI and shadow price", fontsize=5.6, color=MUTED)
    fig.text(0.185, 0.241, fmt_minus(f"$r$ = {svi_res['within_city_pearson_r']:+.2f}    $P_{{\\mathrm{{adj}}}}$ = {svi_res['demand_adjusted_svi_p']:.2f}"), fontsize=5.5, color=MUTED)

    ax_d = fig.add_axes([0.072, 0.072, 0.292, 0.148])
    ax_d.axhline(0, color=MUTED, ls="--", lw=0.60, zorder=1)
    rng = np.random.default_rng(7)
    qcols = [EMERALD, COBALT, AMBER, CRIMSON]
    q_xs, q_mus = [], []
    for i, ql in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        vals = us.loc[us["q"] == ql, "rho_c_pp"].to_numpy()
        half_violin(ax_d, vals, i + 0.12, "right", qcols[i], width=0.28, alpha=0.35)
        ax_d.scatter(i - 0.14 + rng.uniform(-0.08, 0.08, size=len(vals)), vals, s=5.5, color=qcols[i], alpha=0.45, lw=0, zorder=3)
        mu, se = vals.mean(), vals.std(ddof=1) / math.sqrt(len(vals))
        q_xs.append(i + 0.01)
        q_mus.append(mu)
        ax_d.errorbar([i + 0.01], [mu], yerr=[1.96 * se], fmt="D", ms=3.8, color=qcols[i],
                      mec="white", mew=0.45, ecolor=INK, elinewidth=0.95, capsize=1.9, zorder=5)
    ax_d.plot(q_xs, q_mus, ls="--", lw=0.85, color=INK, alpha=0.55, zorder=4)
    ax_d.set_xticks(range(4), ["Q1 (low)", "Q2", "Q3", "Q4 (high)"], fontsize=5.5, color=INK)
    ax_d.set_yticks([-10, 0, 10, 20, 30, 40])
    pnas_box_frame(ax_d)
    ax_d.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_d.set(xlim=(-0.45, 3.60), ylim=(-15, 42), xlabel="Social vulnerability quartile", ylabel="Occupancy vs. city mean (pp)")
    fig.add_artist(Line2D([0.140], [0.021], marker="D", ms=3.5, color=INK, ls="none", transform=fig.transFigure))
    fig.text(0.153, 0.017, "Mean and 95% CI", fontsize=5.4, color=MUTED)

    # --- Panel e: Pure-white equity dumbbells (7 US cities) ---
    editorial_header(fig, 0.415, 0.300, "E", "Late fire responses by vulnerability",
                     right_text="7 US cities", right_x=0.980)
    fig.add_artist(Line2D([0.448], [0.268], marker="o", ms=3.8, color=CRIMSON, ls="none", transform=fig.transFigure))
    fig.text(0.460, 0.264, "Q4  Higher vulnerability", fontsize=5.6, color=INK)
    fig.add_artist(Line2D([0.665], [0.268], marker="s", ms=3.6, color=EMERALD, ls="none", transform=fig.transFigure))
    fig.text(0.677, 0.264, "Q1  Lower vulnerability", fontsize=5.6, color=INK)

    fig.text(0.445, 0.232, "Arrivals over 6 min (%)", fontsize=5.9, color=INK)
    fig.text(0.752, 0.232, "Change in late responses (pp)", fontsize=5.9, color=INK)

    ax_e1 = fig.add_axes([0.505, 0.072, 0.205, 0.140])
    ax_e2 = fig.add_axes([0.818, 0.072, 0.156, 0.140])

    em = df_eq.drop(columns=["city"]).mean()
    q4_abs = [em["q4_sep_f6"], em["q4_full_f6"], em["q4_pres_f6"], em["q4_scor_f6"]]
    q1_abs = [em["q1_sep_f6"], em["q1_full_f6"], em["q1_pres_f6"], em["q1_scor_f6"]]
    for yi, (v4, v1) in enumerate(zip(q4_abs, q1_abs)):
        ax_e1.plot([v4, v1], [yi, yi], color="#B0B7C0", lw=1.6, zorder=2)
        ax_e1.scatter([v4], [yi], s=22, marker="o", fc=CRIMSON, ec="white", lw=0.35, zorder=4)
        ax_e1.scatter([v1], [yi], s=20, marker="s", fc=EMERALD, ec="white", lw=0.35, zorder=4)
        ax_e1.text(v4 - 1.3, yi, f"{v4:.1f}", ha="right", va="center", fontsize=5.4, color=CRIMSON)
        ax_e1.text(v1 + 1.3, yi, f"{v1:.1f}", ha="left", va="center", fontsize=5.4, color=EMERALD)
    ax_e1.set_yticks(range(4), ["Separate", "Full", "Partial + res.", "SCOR"], fontsize=5.5, color=INK)
    ax_e1.set_xticks([10, 20, 30, 40])
    ax_e1.invert_yaxis()
    ax_e1.spines["left"].set_visible(False)
    ax_e1.tick_params(axis="y", length=0, pad=3)
    ax_e1.tick_params(axis="x", length=0, pad=3)
    ax_e1.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    ax_e1.set(xlim=(7.0, 47.0), ylim=(3.55, -0.55))

    q4_dl = [em["q4_full_minus_sep"], em["q4_scor_minus_sep"], em["q4_scor_minus_full"]]
    q1_dl = [em["q1_full_minus_sep"], em["q1_scor_minus_sep"], em["q1_scor_minus_full"]]
    ax_e2.axvline(0, color=MUTED, ls="--", lw=0.60, zorder=1)
    for yi, (v4, v1) in enumerate(zip(q4_dl, q1_dl)):
        ax_e2.plot([v4, v1], [yi, yi], color="#B0B7C0", lw=1.6, zorder=2)
        ax_e2.scatter([v4], [yi], s=22, marker="o", fc=CRIMSON, ec="white", lw=0.35, zorder=4)
        ax_e2.scatter([v1], [yi], s=20, marker="s", fc=EMERALD, ec="white", lw=0.35, zorder=4)
        s4 = fmt_minus(f"{v4:+.1f}")
        s1 = fmt_minus(f"{v1:+.1f}")
        if yi < 2:
            ax_e2.text(v4 + 0.55, yi, s4, ha="left", va="center", fontsize=5.4, color=CRIMSON)
            ax_e2.text(v1 - 0.55, yi, s1, ha="right", va="center", fontsize=5.4, color=EMERALD)
        else:
            ax_e2.text(v4 - 0.65, yi, s4, ha="right", va="center", fontsize=5.4, color=CRIMSON)
            ax_e2.text(v1, yi - 0.30, s1, ha="center", va="bottom", fontsize=5.4, color=EMERALD,
                       bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.92))
    ax_e2.set_yticks(range(3), ["Full − Sep.", "SCOR − Sep.", "SCOR − Full"], fontsize=5.5, color=INK)
    ax_e2.set_xticks([-5, 0, 5, 10], ["−5", "0", "5", "10"])
    ax_e2.invert_yaxis()
    ax_e2.spines["left"].set_visible(False)
    ax_e2.tick_params(axis="y", length=0, pad=3)
    ax_e2.tick_params(axis="x", length=0, pad=3)
    ax_e2.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    ax_e2.set(xlim=(-7.4, 13.0), ylim=(2.55, -0.68))

    save_fig(fig, "Fig4_Policy_Tradeoffs_Equity")


def make_supp_figs() -> None:
    """Supplementary Figs. S1–S8 (PNAS clear scientific palette, regular sans-serif, zero overlaps)."""
    set_science_rc()
    mc = json.loads((ORIG_RES / "fig_microdata_cache.json").read_text())
    df128 = pd.read_csv(ORIG_RES / "step4_128network_atlas.csv")
    dfp = pd.read_csv(ORIG_RES / "step4_8city_policies.csv")
    dfc = pd.read_csv(ORIG_RES / "step4_8city_celf.csv")
    d4 = json.loads((ORIG_RES / "step4_atlas_policies_summary.json").read_text())
    st = pd.read_csv(ORIG_RES / "step4_station_svi_shadow.csv")
    lafd = json.loads((RES / "lafd_fullfile_verified.json").read_text())
    edm = json.loads((RES / "edmonton_benchmark_verified.json").read_text())
    df_hold = pd.read_csv(RES / "atlas_ref/holdout.csv")
    df_cad = pd.read_csv(ORIG_RES / "step3b_station_occ_validation.csv")
    df_6c = pd.read_csv(RES / "six_city_13lag_full.csv")
    df_cr = pd.read_csv(ORIG_RES / "step6_sf_crisis_10days.csv")
    s6 = json.loads((ORIG_RES / "step6_robustness_crisis_summary.json").read_text())

    # =========================================================================
    # Fig. S1: North America map + embedded summary table + 2 plum KDE panels
    # =========================================================================
    fig = plt.figure(figsize=(7.3, 4.15))
    editorial_header(fig, 0.020, 0.940, "A", "Eight-city dispatch cohort",
                     right_text="12,322,902 records", right_x=0.505)
    ax_map = fig.add_axes([0.020, 0.375, 0.485, 0.540])
    land = gpd.read_file(BASEMAP_SHP)
    land.cx[-148:-56, 18:62].plot(ax=ax_map, color=LAND, edgecolor=COAST, linewidth=0.40)
    pts = [
        ("Edmonton", -113.49, 53.54, "D", AMBER, (-109.0, 55.2), "left"),
        ("San Francisco", -122.42, 37.77, "o", CRIMSON, (-117.5, 43.2), "left"),
        ("Los Angeles", -118.24, 34.05, "s", COBALT, (-121.8, 28.0), "right"),
        ("Cincinnati", -84.51, 39.10, "^", "#2B3138", (-87.5, 31.4), "right"),
        ("Connecticut", -72.92, 41.45, "^", "#2B3138", (-75.2, 47.2), "right"),
    ]
    for lbl, lon, lat, mk, col, (lx, ly), ha_a in pts:
        ax_map.plot([lon, lx], [lat, ly], color=col, lw=0.75, zorder=4)
        ax_map.scatter([lon], [lat], s=28, marker=mk, color=col, ec="white", lw=0.6, zorder=5)
        ax_map.text(lx + (0.7 if ha_a == "left" else -0.7), ly, lbl, fontsize=5.8, color=col, ha=ha_a, va="center")
    ax_map.set(xlim=(-140, -58), ylim=(22, 58))
    ax_map.axis("off")

    # Jurisdiction summary table underneath map
    fig.text(0.045, 0.330, "Jurisdiction", fontsize=5.7, color=INK)
    fig.text(0.275, 0.330, "Records", fontsize=5.7, color=INK, ha="right")
    fig.text(0.300, 0.330, "Data used", fontsize=5.7, color=INK)
    hrule(fig, 0.314, 0.020, 0.505, color=SLATE, lw=0.55)
    trows = [
        ("San Francisco", "1,429,172", "Turnaround and unit IDs", "o", CRIMSON),
        ("Los Angeles", "9,218,156", "Matched arrivals, full file", "s", COBALT),
        ("Edmonton", "976,232", "Event duration", "D", AMBER),
        ("Cincinnati", "291,177", "Hourly panel", "^", "#2B3138"),
        ("Connecticut", "408,165", "Four hourly panels", "^", "#2B3138"),
    ]
    for ri, (jn, rec, du, mk, col) in enumerate(trows):
        ry = 0.276 - ri * 0.046
        fig.add_artist(Line2D([0.029], [ry + 0.005], marker=mk, ms=3.5, color=col, ls="none", transform=fig.transFigure))
        fig.text(0.045, ry, jn, fontsize=5.7, color=INK)
        fig.text(0.275, ry, rec, fontsize=5.7, color=INK, ha="right")
        fig.text(0.300, ry, du, fontsize=5.6, color=MUTED)
        if ri < 4:
            hrule(fig, ry - 0.017, 0.020, 0.505, color=RULE, lw=0.45)
    hrule(fig, 0.072, 0.020, 0.505, color=COAST, lw=0.50)
    fig.text(0.020, 0.036, "Connecticut includes Bridgeport, Hartford, New Haven and Waterbury.", fontsize=5.4, color=MUTED)

    # Panel b: SF hospital turnaround KDE
    editorial_header(fig, 0.530, 0.940, "B", "Ambulance hospital turnaround")
    fig.text(0.562, 0.896, "San Francisco  ·  325,155 transports", fontsize=5.8, color=MUTED)
    ax_s1b = fig.add_axes([0.585, 0.608, 0.388, 0.250])
    ek = mc["sf_ed_kde"]
    xk, yk = np.array(ek["x"]), np.array(ek["density"])
    ax_s1b.fill_between(xk, 0, yk, color=CRIMSON_LT, alpha=0.85, lw=0)
    ax_s1b.fill_between(xk[xk >= ek["p90"]], 0, yk[xk >= ek["p90"]], color=CRIMSON, alpha=0.42, lw=0)
    ax_s1b.plot(xk, yk, color=CRIMSON, lw=1.25)
    ax_s1b.axvline(ek["mean"], color=INK, ls="--", lw=0.80)
    ax_s1b.axvline(ek["p90"], color=CRIMSON, ls="--", lw=0.80)
    ax_s1b.text(ek["mean"] + 2.5, yk.max() * 0.96, f"Mean\n{ek['mean']:.1f} min", fontsize=5.6, color=INK, va="top")
    ax_s1b.text(ek["p90"] + 2.5, yk.max() * 0.56, f"90th percentile\n{ek['p90']:.1f} min", fontsize=5.6, color=CRIMSON, va="top")
    ax_s1b.set_yticks([0.00, 0.01, 0.02, 0.03], ["0", "0.01", "0.02", "0.03"])
    ax_s1b.set_xticks([0, 20, 40, 60, 80, 100, 120])
    pnas_box_frame(ax_s1b)
    ax_s1b.tick_params(axis="y", pad=3)
    ax_s1b.grid(axis="y", color=GRID, lw=0.50, zorder=0)
    ax_s1b.set(xlim=(0, 120), ylim=(0, yk.max() * 1.15), xlabel="Hospital arrival to ambulance availability (min)", ylabel="Density")

    # Panel c: Fire and ambulance arrival gap KDE
    editorial_header(fig, 0.530, 0.440, "C", "Fire and ambulance arrival gap")
    fig.text(0.562, 0.396, "San Francisco  ·  199,296 paired arrivals", fontsize=5.8, color=MUTED)
    ax_s1c = fig.add_axes([0.585, 0.112, 0.388, 0.250])
    sg = mc["sf_gap_kde"]
    xg, ysg = np.array(sg["x"]), np.array(sg["density"])
    ax_s1c.axvline(0, color=SLATE, ls=":", lw=0.70)
    ax_s1c.fill_between(xg, 0, ysg, color=CRIMSON_LT, alpha=0.85, lw=0)
    ax_s1c.plot(xg, ysg, color=CRIMSON, lw=1.25)
    ax_s1c.axvline(sg["mean"], color=CRIMSON, ls="--", lw=0.95)
    ax_s1c.axvline(lafd["paired_all_gap_mean_min"], color=COBALT, ls=":", lw=1.10)
    # Clean right-side legend table (kept clear of right spine at x=25)
    ax_s1c.plot([6.2, 8.2], [ysg.max() * 0.94, ysg.max() * 0.94], color=CRIMSON, ls="--", lw=0.95)
    ax_s1c.text(8.7, ysg.max() * 0.94, "San Francisco mean", fontsize=5.5, color=INK, va="center")
    ax_s1c.text(24.2, ysg.max() * 0.94, f"{sg['mean']:.2f} min", fontsize=5.5, color=CRIMSON, va="center", ha="right")
    ax_s1c.plot([6.2, 8.2], [ysg.max() * 0.80, ysg.max() * 0.80], color=COBALT, ls=":", lw=1.10)
    ax_s1c.text(8.7, ysg.max() * 0.80, "Los Angeles full-file mean", fontsize=5.5, color=INK, va="center")
    ax_s1c.text(24.2, ysg.max() * 0.80, f"{lafd['paired_all_gap_mean_min']:.2f} min", fontsize=5.5, color=COBALT, va="center", ha="right")
    ax_s1c.text(7.2, ysg.max() * 0.44, "Fire crews arrived >30 s earlier\nin 73.5% of San Francisco pairs.",
                fontsize=5.4, color=MUTED, va="center", ha="left")
    ax_s1c.set_yticks([0.00, 0.05, 0.10, 0.15], ["0", "0.05", "0.10", "0.15"])
    ax_s1c.set_xticks([-5, 0, 5, 10, 15, 20, 25], ["−5", "0", "5", "10", "15", "20", "25"])
    pnas_box_frame(ax_s1c)
    ax_s1c.tick_params(axis="y", pad=3)
    ax_s1c.grid(axis="y", color=GRID, lw=0.50, zorder=0)
    ax_s1c.set(xlim=(-5, 25), ylim=(0, ysg.max() * 1.15), xlabel="Ambulance arrival minus fire unit arrival (min)", ylabel="Density")
    save_fig(fig, "Fig_S1_Cohort_Overview")

    # =========================================================================
    # Fig. S2: Integrated holdout dumbbell + error bars + station occupancy
    # =========================================================================
    fig = plt.figure(figsize=(7.3, 3.75))
    editorial_header(fig, 0.020, 0.930, "A", "Fire responses over six minutes")
    editorial_header(fig, 0.388, 0.930, "B", "Absolute error")
    editorial_header(fig, 0.632, 0.930, "C", "Station occupancy")

    fig.add_artist(Line2D([0.030], [0.870], marker="o", ms=3.5, color=INK, ls="none", transform=fig.transFigure))
    fig.text(0.042, 0.865, "Observed test year", fontsize=5.6, color=INK)
    fig.add_artist(Line2D([0.210], [0.870], marker="s", ms=3.5, color=EMERALD, ls="none", transform=fig.transFigure))
    fig.text(0.222, 0.865, "Conditional DES", fontsize=5.6, color=INK)
    fig.add_artist(Line2D([0.398], [0.870], marker="^", ms=3.8, color=CRIMSON, ls="none", transform=fig.transFigure))
    fig.text(0.410, 0.865, "Prior-year persistence", fontsize=5.6, color=INK)
    fig.text(0.642, 0.865, "Model and dispatch records at matched stations", fontsize=5.5, color=MUTED)

    fig.text(0.020, 0.808, "City", fontsize=5.6, color=MUTED)
    fig.text(0.118, 0.808, "Year", fontsize=5.6, color=MUTED)
    fig.text(0.262, 0.808, "Share of fire calls (%)", fontsize=5.6, color=MUTED, ha="center")
    fig.text(0.498, 0.808, "Error (percentage points)", fontsize=5.6, color=MUTED, ha="center")
    hrule(fig, 0.788, 0.020, 0.605, color=COAST, lw=0.60)

    ax_s2a = fig.add_axes([0.160, 0.258, 0.200, 0.515])
    ax_s2b = fig.add_axes([0.395, 0.258, 0.200, 0.515])
    n_c = len(df_hold)
    for ax in (ax_s2a, ax_s2b):
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for i in range(n_c - 1):
            ax.axhline(i + 0.5, color=RULE, lw=0.55, zorder=0)
    # Continuous row dividers across labels + a + b
    for i in range(n_c - 1):
        ax_s2a.plot([-0.70, 2.22], [i + 0.5, i + 0.5], transform=ax_s2a.get_yaxis_transform(), color=RULE, lw=0.55, clip_on=False)

    w = 0.28
    for i, r in df_hold.iterrows():
        fig.text(0.020, 0.740 - i * 0.085, r["city"], fontsize=5.7, color=INK, va="center")
        fig.text(0.118, 0.740 - i * 0.085, str(int(r["test_year"])), fontsize=5.6, color=MUTED, va="center")
        obs, des, prv = float(r["obs_fire_gt6m_pct"]), float(r["des_fire_gt6m_pct"]), float(r["prev_year_pct"])
        # L-shaped connector lines (vertical + horizontal) for crystal-clear reading
        ax_s2a.plot([obs, obs, des], [i, i - 0.16, i - 0.16], color=EMERALD_MID, lw=0.95, zorder=2)
        ax_s2a.plot([obs, obs, prv], [i, i + 0.16, i + 0.16], color=CRIMSON_MID, lw=0.95, zorder=2)
        ax_s2a.scatter([obs], [i], s=18, color=INK, ec="white", lw=0.35, zorder=5)
        ax_s2a.scatter([des], [i - 0.16], s=17, marker="s", color=EMERALD, ec="white", lw=0.3, zorder=4)
        ax_s2a.scatter([prv], [i + 0.16], s=18, marker="^", color=CRIMSON, ec="white", lw=0.3, zorder=4)

        me, pe = float(r["model_err_pp"]), float(r["prev_year_err_pp"])
        rb1 = ax_s2b.barh(i - 0.16, me, height=w, color=EMERALD, edgecolor="white", linewidth=0.45, zorder=3)
        rb2 = ax_s2b.barh(i + 0.16, pe, height=w, color=CRIMSON, edgecolor="white", linewidth=0.45, zorder=3)
        rb1[0].set_gid("databar")
        rb2[0].set_gid("databar")
        ax_s2b.text(me + 0.65, i - 0.16, f"{me:.2f}", va="center", ha="left", fontsize=5.3, color=EMERALD)
        ax_s2b.text(pe + 0.65, i + 0.16, f"{pe:.2f}", va="center", ha="left", fontsize=5.3, color=CRIMSON)

    ax_s2a.set_yticks([])
    ax_s2a.set_xticks([0, 20, 40, 60, 80])
    ax_s2a.invert_yaxis()
    ax_s2a.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    ax_s2a.set(xlim=(-2, 82), ylim=(n_c - 0.45, -0.55))

    ax_s2b.set_yticks([])
    ax_s2b.set_xticks([0, 10, 20, 30])
    ax_s2b.invert_yaxis()
    ax_s2b.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    ax_s2b.set(xlim=(0, 34), ylim=(n_c - 0.45, -0.55))

    hrule(fig, 0.195, 0.020, 0.605, color=COAST, lw=0.55)
    fig.text(0.020, 0.138, "Mean absolute error", fontsize=5.9, color=INK)
    fig.text(0.020, 0.095, "Equal weight per city", fontsize=5.3, color=MUTED)
    fig.add_artist(Line2D([0.236], [0.145], marker="s", ms=3.5, color=EMERALD, ls="none", transform=fig.transFigure))
    fig.text(0.248, 0.139, "Conditional DES", fontsize=5.5, color=INK)
    fig.text(0.248, 0.095, f"{df_hold['model_err_pp'].mean():.2f} pp", fontsize=6.6, color=EMERALD)
    fig.add_artist(Line2D([0.422], [0.145], marker="^", ms=3.8, color=CRIMSON, ls="none", transform=fig.transFigure))
    fig.text(0.434, 0.139, "Prior-year persistence", fontsize=5.5, color=INK)
    fig.text(0.434, 0.095, f"{df_hold['prev_year_err_pp'].mean():.2f} pp", fontsize=6.6, color=CRIMSON)
    fig.text(0.020, 0.042, "DES = discrete-event simulation   ·   pp = percentage points", fontsize=5.3, color=MUTED)

    # Panel c: Station occupancy scatter (x=Simulated, y=Observed CAD -> exact 1:1 45-deg diagonal)
    ax_s2c = fig.add_axes([0.700, 0.275, 0.268, 0.522])
    sub_eng = df_cad[(df_cad["city"] == "San Francisco") & (df_cad["validation_type"] == "direct_unit_level_engine")]
    sub_et = df_cad[(df_cad["city"] == "San Francisco") & (df_cad["validation_type"] == "direct_unit_level_et64")]
    sub_cin = df_cad[df_cad["city"] == "Cincinnati"]
    ax_s2c.plot([0, 0.36], [0, 0.36], color="#6A737D", ls="--", lw=0.80, zorder=1)
    ax_s2c.text(0.275, 0.320, "1:1", fontsize=5.4, color=MUTED, ha="center")
    ax_s2c.scatter(sub_eng["des_rho_f"], sub_eng["emp_cad_rho_f"], s=15, color=EMERALD, alpha=0.88, ec="white", lw=0.25, zorder=4)
    ax_s2c.scatter(sub_et["des_rho_f"], sub_et["emp_cad_rho_f"], s=16, marker="s", fc="none", ec=CRIMSON, lw=0.75, zorder=3)
    ax_s2c.scatter(sub_cin["des_p0_rho_f"], sub_cin["emp_cad_rho_f"], s=13, marker="^", color=INK, ec="white", lw=0.25, zorder=3)
    sl, ic, r_eng, _, _ = stats.linregress(sub_eng["des_rho_f"], sub_eng["emp_cad_rho_f"])
    _, r_et = stats.pearsonr(sub_et["des_rho_f"], sub_et["emp_cad_rho_f"])[0], stats.pearsonr(sub_et["des_rho_f"], sub_et["emp_cad_rho_f"])[0]
    r_cin = float(stats.pearsonr(sub_cin["des_p0_rho_f"], sub_cin["emp_cad_rho_f"])[0])
    xx = np.linspace(0.01, float(sub_eng["des_rho_f"].max()), 60)
    ax_s2c.plot(xx, sl * xx + ic, color=EMERALD, lw=1.15, zorder=5)
    ax_s2c.text(0.05, 0.94, "SF engine fit", transform=ax_s2c.transAxes, fontsize=5.6, color=EMERALD, va="top")
    ax_s2c.text(0.05, 0.85, f"Slope = {sl:.3f}", transform=ax_s2c.transAxes, fontsize=5.5, color=MUTED, va="top")
    ax_s2c.set_xticks([0.0, 0.1, 0.2, 0.3], ["0", "0.10", "0.20", "0.30"])
    ax_s2c.set_yticks([0.0, 0.1, 0.2, 0.3], ["0", "0.10", "0.20", "0.30"])
    pnas_box_frame(ax_s2c)
    ax_s2c.tick_params(axis="y", pad=3)
    ax_s2c.grid(color=GRID, lw=0.45, zorder=0)
    ax_s2c.set(xlim=(0, 0.365), ylim=(0, 0.365), xlabel="Simulated occupancy", ylabel="Observed CAD occupancy")

    # Aligned bottom legend under Panel c
    leg_c = [
        ("o", EMERALD, EMERALD, "SF engines (42 permanent units)", f"$r$ = {r_eng:.3f}"),
        ("s", "none", CRIMSON, "SF engines and trucks (64 units)", f"$r$ = {r_et:.3f}"),
        ("^", INK, INK, "Cincinnati proxy (26 stations)", f"$r$ = {r_cin:.3f}"),
    ]
    for li, (mk, mfc, mec, txt, rtxt) in enumerate(leg_c):
        ly = 0.135 - li * 0.045
        fig.add_artist(Line2D([0.650], [ly + 0.005], marker=mk, ms=3.5, mfc=mfc, mec=mec, mew=0.8, ls="none", transform=fig.transFigure))
        fig.text(0.664, ly, txt, fontsize=5.4, color=INK)
        fig.text(0.972, ly, rtxt, fontsize=5.4, color=EMERALD if li == 0 else (CRIMSON if li == 1 else INK), ha="right")
    save_fig(fig, "Fig_S3_Holdout_And_Occupancy")

    # =========================================================================
    # Fig. S3: 2x3 six US cities (plum) + Edmonton (teal) + structured note block
    # =========================================================================
    fig = plt.figure(figsize=(7.3, 5.75))
    c_list = ["San Francisco", "Cincinnati", "New Haven", "Hartford", "Waterbury", "Bridgeport"]
    x_cols = [0.068, 0.398, 0.728]
    y_rows = [0.715, 0.432]
    pw, ph = 0.246, 0.168
    for i, ck in enumerate(c_list):
        ri, ci = divmod(i, 3)
        ax = fig.add_axes([x_cols[ci], y_rows[ri], pw, ph])
        editorial_header(fig, x_cols[ci] - 0.045 if ci == 0 else x_cols[ci] - 0.022, y_rows[ri] + ph + 0.056,
                         chr(ord("A") + i), ck, size_letter=9.2, size_title=7.8)
        sub = df_6c[(df_6c["spec"] == "baseline") & (df_6c["city"] == ck)].sort_values("lag")
        wp = float(sub["pre_wald_p_6df"].iloc[0])
        l0 = float(sub.loc[sub["lag"] == 0, "beta"].iloc[0])
        ax.text(0.0, 1.13, f"Lag 0   {l0:+.2f} pp", transform=ax.transAxes, fontsize=5.5, color=CRIMSON, ha="left")
        ax.text(1.0, 1.13, f"Lead test  P = {wp:.2f}", transform=ax.transAxes, fontsize=5.4, color=MUTED, ha="right")
        ax.axhline(0, color=MUTED, ls="--", lw=0.55, zorder=1)
        ax.axvline(0, color=SLATE, ls=":", lw=0.70, zorder=1)
        ax.fill_between(sub["lag"], sub["lo95"], sub["hi95"], color=CRIMSON_LT, alpha=0.95, lw=0, zorder=2)
        ax.plot(sub["lag"], sub["beta"], "-o", ms=2.4, lw=1.05, color=CRIMSON, mec="white", mew=0.25, zorder=4)
        ax.set_xticks([-6, -3, 0, 3, 6], ["−6", "−3", "0", "+3", "+6"], fontsize=5.5)
        ax.set_yticks([-1, 0, 1], ["−1", "0", "1"], fontsize=5.5)
        pnas_box_frame(ax)
        ax.tick_params(axis="y", pad=2.5)
        ax.grid(axis="y", color=GRID, lw=0.45, zorder=0)
        ax.set(xlim=(-6.4, 6.4), ylim=(-1.45, 1.50))
        if ci == 0:
            ax.set_ylabel("Fire >6 min (pp)", fontsize=5.8)
    fig.text(0.520, 0.368, "Lag in hours (fire call hour − medical call hour)", fontsize=6.0, color=INK, ha="center")

    hrule(fig, 0.338, 0.020, 0.980)

    # Panel g: Edmonton event duration (open square at reference -1 h)
    editorial_header(fig, 0.023, 0.296, "G", "Edmonton event duration", size_letter=9.2, size_title=7.8)
    ax_g = fig.add_axes([0.072, 0.075, 0.338, 0.165])
    ed_es = edm["event_study_med_surge_to_fire_dur_min"]
    elags = np.arange(-6, 7)
    eb = np.array([float(ed_es["lags"][str(int(l))]["beta"]) for l in elags])
    ese = np.array([float(ed_es["lags"][str(int(l))]["se"]) for l in elags])
    ax_g.text(0.0, 1.13, f"Lag 0   +{float(ed_es['lag0']['beta']):.3f} min", transform=ax_g.transAxes, fontsize=5.5, color=COBALT, ha="left")
    ax_g.text(1.0, 1.13, f"Lag 0 test  P = {float(ed_es['lag0']['p']):.3f}", transform=ax_g.transAxes, fontsize=5.4, color=MUTED, ha="right")
    ax_g.axhline(0, color=MUTED, ls="--", lw=0.55, zorder=1)
    ax_g.axvline(0, color=SLATE, ls=":", lw=0.70, zorder=1)
    left_m = elags <= -2
    right_m = elags >= 0
    ax_g.fill_between(elags[left_m], eb[left_m] - 1.96 * ese[left_m], eb[left_m] + 1.96 * ese[left_m], color=COBALT_LT, alpha=0.95, lw=0)
    ax_g.fill_between(elags[right_m], eb[right_m] - 1.96 * ese[right_m], eb[right_m] + 1.96 * ese[right_m], color=COBALT_LT, alpha=0.95, lw=0)
    ax_g.plot(elags[left_m], eb[left_m], "-s", ms=2.5, lw=1.05, color=COBALT, mec="white", mew=0.25, zorder=4)
    ax_g.plot(elags[right_m], eb[right_m], "-s", ms=2.5, lw=1.05, color=COBALT, mec="white", mew=0.25, zorder=4)
    ax_g.scatter([-1], [0.0], s=18, marker="s", fc="white", ec=COBALT, lw=1.0, zorder=5)
    ax_g.set_xticks([-6, -3, 0, 3, 6], ["−6", "−3", "0", "+3", "+6"], fontsize=5.5)
    ax_g.set_yticks([-0.1, 0.0, 0.1, 0.2], ["−0.1", "0", "0.1", "0.2"], fontsize=5.5)
    pnas_box_frame(ax_g)
    ax_g.tick_params(axis="y", pad=2.5)
    ax_g.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_g.set(xlim=(-6.4, 6.4), ylim=(-0.15, 0.22), xlabel="Lag (h)", ylabel="Event duration (min)")

    # Bottom-right structured explanatory notes
    fig.add_artist(Line2D([0.448, 0.468], [0.300, 0.300], color=CRIMSON, lw=1.1, transform=fig.transFigure))
    fig.add_artist(Line2D([0.458], [0.300], marker="o", ms=3.2, color=CRIMSON, ls="none", transform=fig.transFigure))
    fig.text(0.474, 0.295, "Six US cities", fontsize=5.8, color=INK)
    fig.add_artist(Line2D([0.625, 0.645], [0.300, 0.300], color=COBALT, lw=1.1, transform=fig.transFigure))
    fig.add_artist(Line2D([0.635], [0.300], marker="s", ms=3.2, color=COBALT, ls="none", transform=fig.transFigure))
    fig.text(0.651, 0.295, "Edmonton", fontsize=5.8, color=INK)
    fig.add_artist(Rectangle((0.802, 0.292), 0.022, 0.015, fc="#DDE1E5", ec="none", transform=fig.transFigure))
    fig.text(0.830, 0.295, "95% CI bands", fontsize=5.8, color=INK)

    fig.text(0.448, 0.245, "US cities (A–F)", fontsize=5.7, color=CRIMSON)
    fig.text(0.448, 0.218, "Change in the share of fire arrivals over 6 min per SD of medical calls.\nAll 13 lags enter jointly. The lead test covers hours −6 to −1.",
             fontsize=5.4, color=MUTED, va="top", linespacing=1.35)
    fig.text(0.448, 0.148, "Edmonton (G)", fontsize=5.7, color=COBALT)
    fig.text(0.448, 0.121, "The outcome is event duration. The open square marks the reference\nhour (−1 h). The lag-zero estimate is relative to that hour.",
             fontsize=5.4, color=MUTED, va="top", linespacing=1.35)
    fig.text(0.448, 0.056, "Model", fontsize=5.7, color=INK)
    fig.text(0.448, 0.029, "Fixed effects for hour of week and year × month. Standard errors\nare clustered by calendar day.",
             fontsize=5.4, color=MUTED, va="top", linespacing=1.35)
    save_fig(fig, "Fig_S2_SixCity_13Lag_Curves")

    # =========================================================================
    # Fig. S4: Horizontal residual boxplots + network occupancy + log runtime
    # =========================================================================
    fig = plt.figure(figsize=(7.3, 4.75))
    p = d4["atlas_fit"]["hill_rho_f"]
    c50, h = float(p["c50"]), float(p["h"])
    df128["pred"] = (df128["contagion_c3"] ** h) / (c50 ** h + df128["contagion_c3"] ** h)
    df128["resid"] = df128["delta_rho_rel"] - df128["pred"]
    rmse = float(np.sqrt(np.mean(df128["resid"] ** 2)))

    editorial_header(fig, 0.020, 0.945, "A", "Hill-fit residuals by network family")
    fig.text(0.052, 0.902, "768 states across 128 networks", fontsize=5.8, color=MUTED)
    fig.text(0.578, 0.902, f"$R^2$ = {p['R2']:.3f}    RMSE = {rmse:.3f}", fontsize=5.7, color=INK, ha="right")

    ax_s4a = fig.add_axes([0.130, 0.455, 0.450, 0.420])
    fams = ["Monocentric", "Polycentric", "Grid", "SmallWorld", "ScaleFree", "Sprawl", "Real_City"]
    flbls = ["Monocentric", "Polycentric", "Grid", "Small-world", "Scale-free", "Sprawl", "City models"]
    data_r = [df128[df128["family"] == f]["resid"].to_numpy() for f in fams]
    ax_s4a.axvline(0, color=MUTED, ls="--", lw=0.60, zorder=1)
    ax_s4a.axhline(5.5, color=RULE, lw=0.65, zorder=0)
    bp_kw = {"tick_labels": [""] * len(flbls)} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 9) else {"labels": [""] * len(flbls)}
    bp = ax_s4a.boxplot(
        data_r, vert=False, patch_artist=True, showfliers=True, widths=0.45,
        medianprops=dict(color=INK, lw=1.0), whiskerprops=dict(lw=0.75, color=COBALT),
        capprops=dict(lw=0.75, color=COBALT), flierprops=dict(marker="o", markersize=2.8, markerfacecolor="none", markeredgecolor=CRIMSON, mew=0.7),
        **bp_kw,
    )
    for bi, box in enumerate(bp["boxes"]):
        if bi < 6:
            box.set(facecolor="#BDD4F0", edgecolor=COBALT, linewidth=0.75)
        else:
            box.set(facecolor="#F2B8BC", edgecolor=CRIMSON, linewidth=0.75)
            for wi in (2 * bi, 2 * bi + 1):
                bp["whiskers"][wi].set_color(CRIMSON)
                bp["caps"][wi].set_color(CRIMSON)
    # Highlight LA's three largest positive outliers with diamonds + labels
    la_top = df128[df128["family"] == "Real_City"].nlargest(3, "resid").sort_values("resid")
    for _, row_o in la_top.iterrows():
        rv = float(row_o["resid"])
        ax_s4a.scatter([rv], [7], s=18, marker="D", color=CRIMSON, ec="white", lw=0.3, zorder=5)
        ax_s4a.text(rv, 6.58, f"+{rv:.3f}", fontsize=5.3, color=CRIMSON, ha="center", va="bottom")
    ax_s4a.text(0.124, 5.95, "Los Angeles  ·  three largest residuals", fontsize=5.4, color=CRIMSON, ha="center", va="center")

    for yi, fl in enumerate(flbls):
        ax_s4a.text(-0.04, yi + 1, fl, transform=ax_s4a.get_yaxis_transform(), ha="right", va="center",
                    fontsize=5.8, color=CRIMSON if yi == 6 else INK)
    ax_s4a.text(0.078, 2.35, "Synthetic networks", fontsize=5.6, color=COBALT, ha="left")
    ax_s4a.text(0.078, 2.95, "120 states per family (20 networks)", fontsize=5.3, color=MUTED, ha="left")
    ax_s4a.text(0.078, 3.95, "City models", fontsize=5.6, color=CRIMSON, ha="left")
    ax_s4a.text(0.078, 4.55, "48 states across 8 cities", fontsize=5.3, color=MUTED, ha="left")

    ax_s4a.invert_yaxis()
    ax_s4a.set_yticks([])
    ax_s4a.set_xticks([-0.03, 0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18],
                      ["−0.03", "0", "0.03", "0.06", "0.09", "0.12", "0.15", "0.18"], fontsize=5.5)
    pnas_box_frame(ax_s4a)
    ax_s4a.tick_params(axis="y", length=0)
    ax_s4a.tick_params(axis="x", pad=3)
    ax_s4a.set(xlim=(-0.035, 0.200), ylim=(7.55, 0.45), xlabel="Normalized occupancy rise minus Hill prediction")

    # Panel b: Network occupancy parity
    editorial_header(fig, 0.625, 0.945, "B", "Network occupancy")
    sub_p = df128.dropna(subset=["des_rho_f_full"])
    r_par = float(stats.pearsonr(sub_p["rho_f_full"], sub_p["des_rho_f_full"])[0])
    fig.text(0.658, 0.902, "228 paired states", fontsize=5.8, color=MUTED)
    fig.text(0.972, 0.902, f"$r$ = {r_par:.3f}", fontsize=5.8, color=INK, ha="right")

    ax_s4b = fig.add_axes([0.695, 0.455, 0.275, 0.420])
    ax_s4b.plot([0, 0.8], [0, 0.8], color="#6A737D", ls="--", lw=0.80, zorder=1)
    syn_p = sub_p[~sub_p["is_real_city"]]
    real_p = sub_p[sub_p["is_real_city"]]
    ax_s4b.scatter(syn_p["rho_f_full"], syn_p["des_rho_f_full"], s=11, color=COBALT, alpha=0.82, ec="white", lw=0.25, label="Synthetic", zorder=3)
    ax_s4b.scatter(real_p["rho_f_full"], real_p["des_rho_f_full"], s=14, marker="D", color=CRIMSON, alpha=0.90, ec="white", lw=0.25, label="City model", zorder=4)
    la_pt = real_p.nlargest(1, "des_rho_f_full").iloc[0]
    ax_s4b.text(float(la_pt["rho_f_full"]), float(la_pt["des_rho_f_full"]) - 0.045, "Los Angeles", fontsize=5.4, color=CRIMSON, ha="center", va="top")
    ax_s4b.text(0.67, 0.62, "Equality", fontsize=5.4, color=MUTED, rotation=40, ha="center", va="center")
    ax_s4b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_s4b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    pnas_box_frame(ax_s4b)
    ax_s4b.tick_params(axis="y", pad=2.5)
    ax_s4b.grid(color=GRID, lw=0.45, zorder=0)
    ax_s4b.legend(frameon=False, loc="upper left", fontsize=5.5, handletextpad=0.25, borderaxespad=0.6)
    ax_s4b.set(xlim=(0, 0.82), ylim=(0, 0.82), xlabel="SC-HMF network occupancy", ylabel="DES network occupancy")

    hrule(fig, 0.340, 0.020, 0.980)

    # Panel c: Full-width log-scale runtime dumbbell table
    editorial_header(fig, 0.020, 0.296, "C", "Single-thread runtime",
                     right_text="Annual evaluation with 10 simulation seeds", right_x=0.980)
    fig.text(0.020, 0.252, "City", fontsize=5.7, color=INK)
    fig.text(0.185, 0.252, "Stations", fontsize=5.7, color=INK, ha="right")
    fig.text(0.450, 0.252, "Wall time (ms, log scale)", fontsize=5.7, color=MUTED, ha="center")
    fig.add_artist(Line2D([0.728], [0.257], marker="s", ms=3.5, color=EMERALD, ls="none", transform=fig.transFigure))
    fig.text(0.740, 0.252, "SC-HMF", fontsize=5.7, color=INK)
    fig.add_artist(Line2D([0.840], [0.257], marker="o", ms=3.5, color=CRIMSON, ls="none", transform=fig.transFigure))
    fig.text(0.852, 0.252, "DES", fontsize=5.7, color=INK)
    fig.text(0.978, 0.252, "Speedup", fontsize=5.7, color=INK, ha="right")
    hrule(fig, 0.236, 0.020, 0.980, color=COAST, lw=0.55)

    ax_s4c = fig.add_axes([0.215, 0.068, 0.470, 0.155])
    rt_rows = [
        ("Cincinnati", 26, 3.9, 195.5),
        ("San Francisco", 45, 13.4, 586.6),
        ("Los Angeles", 106, 16.4, 1637.3),
    ]
    for ri, (cn, nst, hm, dm) in enumerate(rt_rows):
        ax_s4c.plot([hm, dm], [ri, ri], color="#B0B7C0", lw=1.7, zorder=2)
        ax_s4c.scatter([hm], [ri], s=26, marker="s", color=EMERALD, ec="white", lw=0.35, zorder=4)
        ax_s4c.scatter([dm], [ri], s=26, marker="o", color=CRIMSON, ec="white", lw=0.35, zorder=4)
        ry = 0.068 + 0.155 * ((2.45 - ri) / 2.95)
        fig.text(0.020, ry, cn, fontsize=5.8, color=INK, va="center")
        fig.text(0.180, ry, str(nst), fontsize=5.8, color=INK, ha="right", va="center")
        fig.text(0.790, ry, f"{hm:.1f}", fontsize=5.8, color=EMERALD, ha="right", va="center")
        fig.text(0.888, ry, f"{dm:,.1f}", fontsize=5.8, color=CRIMSON, ha="right", va="center")
        fig.text(0.978, ry, f"{dm / hm:.0f}×", fontsize=5.9, color=INK, ha="right", va="center")
        if ri < 2:
            hrule(fig, ry - 0.026, 0.020, 0.980, color=RULE, lw=0.45)

    ax_s4c.set_xscale("log")
    ax_s4c.set_yticks([])
    ax_s4c.set_xticks([2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000],
                      ["2", "5", "10", "20", "50", "100", "200", "500", "1,000", "2,000"], fontsize=5.4)
    ax_s4c.invert_yaxis()
    ax_s4c.spines["left"].set_visible(False)
    ax_s4c.spines["bottom"].set_visible(False)
    ax_s4c.tick_params(axis="x", length=0, pad=2)
    ax_s4c.grid(axis="x", which="major", color=GRID, lw=0.50, zorder=0)
    ax_s4c.set(xlim=(1.6, 2600), ylim=(2.45, -0.50))
    save_fig(fig, "Fig_S4_Atlas_Residuals_Speedup")

    # =========================================================================
    # Fig. S5: CELF rollout + SF priority map + ALS first arrival surge table
    # =========================================================================
    fig = plt.figure(figsize=(7.3, 4.95))
    editorial_header(fig, 0.020, 0.945, "A", "Submodular CELF rollout")
    fig.add_artist(Line2D([0.048, 0.068], [0.900, 0.900], color=EMERALD, lw=1.15, transform=fig.transFigure))
    fig.add_artist(Line2D([0.058], [0.900], marker="o", ms=3.2, color=EMERALD, ls="none", transform=fig.transFigure))
    fig.text(0.074, 0.895, "Eight-city mean", fontsize=5.5, color=INK)
    fig.add_artist(Line2D([0.188, 0.208], [0.900, 0.900], color="#A8B0B8", lw=0.9, transform=fig.transFigure))
    fig.text(0.214, 0.895, "Individual cities", fontsize=5.5, color=INK)
    fig.add_artist(Rectangle((0.320, 0.893), 0.020, 0.013, fc=EMERALD_LT, ec="none", transform=fig.transFigure))
    fig.text(0.346, 0.895, "Interquartile range", fontsize=5.5, color=INK)

    ax_s5a = fig.add_axes([0.070, 0.495, 0.405, 0.365])
    for _, sub in dfc.groupby("city"):
        ax_s5a.plot(sub["pct_stations"], sub["cum_celf_share"] * 100.0, color="#B8BFC7", lw=0.75, zorder=1)
    cm = dfc.groupby("pct_stations")["cum_celf_share"].mean() * 100.0
    cq25 = dfc.groupby("pct_stations")["cum_celf_share"].quantile(0.25) * 100.0
    cq75 = dfc.groupby("pct_stations")["cum_celf_share"].quantile(0.75) * 100.0
    ax_s5a.fill_between(cm.index, cq25, cq75, color=EMERALD_LT, alpha=0.90, lw=0, zorder=2)
    ax_s5a.plot(cm.index, cm.values, "-o", color=EMERALD, lw=1.45, ms=3.5, mec="white", mew=0.4, zorder=4)
    ax_s5a.axvline(50, color=MUTED, ls=":", lw=0.80, zorder=3)
    ax_s5a.scatter([50], [float(cm.loc[50])], s=38, fc="white", ec=EMERALD, lw=1.35, zorder=6)
    ax_s5a.text(55, 62, "At 50% coverage", fontsize=5.8, color=INK)
    ax_s5a.text(55, 52, f"{float(cm.loc[50]):.1f}% mean gain", fontsize=6.2, color=EMERALD)
    ax_s5a.text(55, 42, "71.0–96.7% across cities", fontsize=5.5, color=MUTED)
    ax_s5a.set_xticks([10, 20, 30, 40, 50, 75, 100])
    ax_s5a.set_yticks([20, 40, 60, 80, 100])
    pnas_box_frame(ax_s5a)
    ax_s5a.tick_params(axis="y", pad=2.5)
    ax_s5a.grid(axis="y", color=GRID, lw=0.50, zorder=0)
    ax_s5a.set(xlim=(8, 102), ylim=(15, 105), xlabel="Stations equipped (%)", ylabel="Time-utility gain (%)")

    # Panel b: SF CELF priority stations
    editorial_header(fig, 0.518, 0.945, "B", "Priority stations in San Francisco")
    ax_s5b = fig.add_axes([0.512, 0.455, 0.315, 0.455])
    sf_gj = gpd.read_file(GEO_DIR / "sf_census_tracts_2020.geojson")
    sf_gj["GEOID"] = sf_gj["GEOID"].astype(str).str.strip().str.zfill(11)
    sf_land = sf_gj[~sf_gj["GEOID"].isin(OFFSHORE_SF)]
    sf_land.plot(ax=ax_s5b, color="#EAECEF", edgecolor="white", linewidth=0.22)
    celf_d = mc["sf_celf"]
    top_set = set(celf_d["top50_indices"])
    slat, slon = np.array(celf_d["station_lat"]), np.array(celf_d["station_lon"])
    oth = [i for i in range(len(slat)) if i not in top_set]
    top = list(celf_d["top50_indices"])
    ax_s5b.scatter(slon[oth], slat[oth], s=22, fc="white", ec="#4A545E", lw=0.85, zorder=4)
    ax_s5b.scatter(slon[top], slat[top], s=25, fc=EMERALD, ec="white", lw=0.45, zorder=5)
    ax_s5b.set(xlim=(-122.522, -122.352), ylim=(37.705, 37.836))
    ax_s5b.set_aspect(1.0 / math.cos(math.radians(37.76)))
    ax_s5b.axis("off")

    # Sidebar legend
    fig.text(0.840, 0.840, "45 fire stations", fontsize=5.9, color=INK)
    hrule(fig, 0.822, 0.840, 0.978, color=RULE, lw=0.55)
    fig.add_artist(Line2D([0.846], [0.778], marker="o", ms=3.8, color=EMERALD, ls="none", transform=fig.transFigure))
    fig.text(0.858, 0.773, "CELF priority", fontsize=5.6, color=EMERALD)
    fig.text(0.976, 0.773, str(len(top)), fontsize=5.8, color=EMERALD, ha="right")
    fig.add_artist(Line2D([0.846], [0.720], marker="o", ms=3.8, mfc="white", mec="#4A545E", mew=0.85, ls="none", transform=fig.transFigure))
    fig.text(0.858, 0.715, "Deferred", fontsize=5.6, color=MUTED)
    fig.text(0.976, 0.715, str(len(oth)), fontsize=5.8, color=MUTED, ha="right")
    hrule(fig, 0.688, 0.840, 0.978, color=RULE, lw=0.55)
    fig.text(0.840, 0.648, "Top half selected\nby rollout rank", fontsize=5.4, color=INK, va="top", linespacing=1.30)
    fig.add_artist(Line2D([0.840, 0.878], [0.552, 0.552], color=INK, lw=0.95, transform=fig.transFigure))
    fig.add_artist(Line2D([0.840, 0.840], [0.552, 0.558], color=INK, lw=0.95, transform=fig.transFigure))
    fig.add_artist(Line2D([0.878, 0.878], [0.552, 0.558], color=INK, lw=0.95, transform=fig.transFigure))
    fig.text(0.885, 0.548, "2 km", fontsize=5.3, color=MUTED)

    hrule(fig, 0.412, 0.020, 0.980)

    # Panel c: Full-width ALS first arrival dumbbell table
    editorial_header(fig, 0.020, 0.366, "C", "ALS first arrival under acute surge",
                     right_text="Eight-city means in minutes", right_x=0.980)
    fig.text(0.020, 0.320, "Dispatch strategy", fontsize=5.7, color=INK)
    fig.text(0.228, 0.320, "Time to first arrival (min)", fontsize=5.7, color=INK)
    fig.add_artist(Line2D([0.688], [0.325], marker="o", ms=3.5, mfc="white", mec=INK, mew=0.9, ls="none", transform=fig.transFigure))
    fig.text(0.700, 0.320, "Baseline", fontsize=5.7, color=INK)
    fig.add_artist(Line2D([0.785], [0.325], marker="s", ms=3.5, color=CRIMSON, ls="none", transform=fig.transFigure))
    fig.text(0.797, 0.320, "Acute surge", fontsize=5.7, color=INK)
    fig.text(0.978, 0.320, "Change", fontsize=5.7, color=INK, ha="right")
    hrule(fig, 0.304, 0.020, 0.980, color=COAST, lw=0.55)

    ax_s5c = fig.add_axes([0.225, 0.088, 0.440, 0.205])
    sec_arms = [
        ("Separate (P0)", "Separate"),
        ("ED relief + P0", "Separate + ED relief"),
        ("+20% Amb + P0", "Separate + 20% ambulances"),
        ("Coupled-SCOR ($0 HW)", "Coupled-SCOR"),
        ("Synergy (SCOR + ED)", "SCOR + ED relief (Synergy)"),
    ]
    ba = dfp[dfp["regime"] == "Baseline"].groupby("arm")["als_first_resp_min"].mean()
    sa = dfp[dfp["regime"] == "ED_Surge"].groupby("arm")["als_first_resp_min"].mean()
    for i, (ak, lbl) in enumerate(sec_arms):
        vb, vs = float(ba.loc[ak]), float(sa.loc[ak])
        dv = vs - vb
        ax_s5c.plot([vb, vs], [i, i], color="#B0B7C0", lw=1.6, zorder=2)
        ax_s5c.scatter([vb], [i], s=23, fc="white", ec=INK, lw=0.95, zorder=4)
        ax_s5c.scatter([vs], [i], s=21, marker="s", fc=CRIMSON, ec="white", lw=0.35, zorder=5)
        ry = 0.088 + 0.205 * ((4.45 - i) / 4.95)
        fig.text(0.020, ry, lbl, fontsize=5.7, color=EMERALD if "Coupled" in lbl else INK, va="center")
        fig.text(0.768, ry, f"{vb:.2f}", fontsize=5.7, color=INK, ha="right", va="center")
        fig.text(0.878, ry, f"{vs:.2f}", fontsize=5.7, color=INK, ha="right", va="center")
        fig.text(0.978, ry, f"+{dv:.2f}", fontsize=5.7, color=CRIMSON if dv >= 1.0 else EMERALD, ha="right", va="center")
        if i < 4:
            hrule(fig, ry - 0.021, 0.020, 0.980, color=RULE, lw=0.45)

    ax_s5c.set_yticks([])
    ax_s5c.set_xticks([4, 5, 6, 7, 8])
    ax_s5c.invert_yaxis()
    ax_s5c.spines["left"].set_visible(False)
    ax_s5c.spines["bottom"].set_visible(False)
    ax_s5c.tick_params(axis="x", length=0, pad=2)
    ax_s5c.grid(axis="x", color=GRID, lw=0.50, zorder=0)
    ax_s5c.set(xlim=(3.8, 8.8), ylim=(4.45, -0.50))
    fig.text(0.020, 0.028, "Changes use unrounded means. Increases of at least one minute appear in crimson in the final column.",
             fontsize=5.3, color=MUTED)
    save_fig(fig, "Fig_S6_CELF_And_SurgeAmp")

    # =========================================================================
    # Fig. S6: Plum 5x5 heatmap (alpha_loc!) + ALS decay + Surge Pareto frontier
    # =========================================================================
    fig = plt.figure(figsize=(7.3, 2.70))
    editorial_header(fig, 0.020, 0.922, "A", "Shadow-price sensitivity")
    editorial_header(fig, 0.348, 0.922, "B", "ALS time-utility decay")
    editorial_header(fig, 0.672, 0.922, "C", "Surge Pareto frontier")
    fig.text(0.052, 0.858, "San Francisco  ·  Fire responses >6 min (%)", fontsize=5.6, color=MUTED)
    fig.text(0.380, 0.858, "San Francisco  ·  Five decay rates", fontsize=5.6, color=MUTED)
    fig.text(0.704, 0.858, "Eight-city means  ·  Acute ED surge", fontsize=5.6, color=MUTED)

    ax_s6a = fig.add_axes([0.072, 0.175, 0.238, 0.644])
    hp = pd.DataFrame(d4["sensitivity"]["hyperparam_5x5"])
    piv = hp.pivot(index="scor_local_alpha", columns="scor_shadow_scale", values="fire_gt6m_pct")
    cmap_hm = LinearSegmentedColormap.from_list("crimson_hm", [(0.0, "#FDF6F0"), (0.38, "#F4C2B8"), (0.72, "#D85A5E"), (1.0, "#8F1E23")])
    arr = piv.to_numpy()
    ax_s6a.imshow(arr, cmap=cmap_hm, aspect="equal", vmin=33.3, vmax=37.0)
    # White cell borders
    for k in range(piv.shape[0] + 1):
        ax_s6a.axhline(k - 0.5, color="white", lw=1.2)
    for k in range(piv.shape[1] + 1):
        ax_s6a.axvline(k - 0.5, color="white", lw=1.2)
    for ri in range(piv.shape[0]):
        for ci in range(piv.shape[1]):
            val = float(arr[ri, ci])
            ax_s6a.text(ci, ri, f"{val:.1f}", ha="center", va="center", fontsize=5.8,
                        color="white" if val >= 35.6 else INK)
    ax_s6a.set_xticks(range(len(piv.columns)), [f"{x:.3f}" for x in piv.columns], fontsize=5.3, rotation=0)
    ax_s6a.set_yticks(range(len(piv.index)), [f"{x:.1f}" for x in piv.index], fontsize=5.5)
    for sp in ax_s6a.spines.values():
        sp.set_visible(False)
    ax_s6a.tick_params(length=0, pad=3)
    # FIX: distinguish alpha_loc from Panel b's clinical alpha!
    ax_s6a.set(xlabel="Shadow scale", ylabel=r"Local feedback $\alpha_{\mathrm{loc}}$")

    ax_s6b = fig.add_axes([0.398, 0.175, 0.238, 0.644])
    al = pd.DataFrame(d4["sensitivity"]["clinical_alpha_sweep"])
    for arm_key, mk, col, lbl, ls in [
        ("Coupled-SCOR", "s", EMERALD, "Coupled-SCOR", "-"),
        ("Full FR", "o", CRIMSON, "Full FR", "-"),
        ("Separate", "^", "#374151", "Separate", "--"),
    ]:
        sa = al[al["arm"].str.contains(arm_key.split()[0], case=False, na=False)].sort_values("alpha_als_per_min")
        if len(sa) > 0:
            ax_s6b.plot(sa["alpha_als_per_min"], sa["als_survival"], f"{ls}{mk}", ms=3.2, lw=1.2, color=col,
                        mec="white", mew=0.35, label=lbl, zorder=4)
    ax_s6b.set_xticks([0.07, 0.10, 0.14, 0.18, 0.22])
    ax_s6b.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    pnas_box_frame(ax_s6b)
    ax_s6b.tick_params(axis="y", pad=2.5)
    ax_s6b.grid(axis="y", color=GRID, lw=0.50, zorder=0)
    ax_s6b.set(xlabel=r"ALS decay rate $\alpha$ (min$^{-1}$)", ylabel="Mean ALS time utility")
    ax_s6b.legend(frameon=False, fontsize=5.6, loc="upper right", handletextpad=0.35)

    ax_s6c = fig.add_axes([0.728, 0.175, 0.242, 0.644])
    fr = pd.read_csv(ORIG_RES / "step4_scor_ablation_frontier.csv")
    fr_m = fr.groupby(["controller", "scor_shadow_scale"], as_index=False)[["fire_gt6m_pct", "als_survival"]].mean()
    ax_s6c.scatter(fr_m["fire_gt6m_pct"], fr_m["als_survival"], s=14, color="#9AA3AE", ec="white", lw=0.3, alpha=0.85, label="Ablation sweep", zorder=3)
    for arm_n, col, mk, txt, dx, dy, ha_a in [
        ("Partial FR + Res2", AMBER, "^", "Partial FR + reserve", 0.0, -0.0012, "center"),
        ("Coupled-SCOR ($0 HW)", EMERALD, "s", "Coupled-SCOR", 0.0, 0.0014, "center"),
        ("Full FR (P2)", CRIMSON, "o", "Full FR", -0.18, 0.0, "right"),
    ]:
        row = dfp[(dfp["regime"] == "ED_Surge") & (dfp["arm"] == arm_n)]
        xv, yv = float(row["fire_gt6m_pct"].mean()), float(row["als_survival"].mean())
        ax_s6c.scatter([xv], [yv], s=32, color=col, marker=mk, ec="white", lw=0.45, zorder=5)
        ax_s6c.text(xv + dx, yv + dy, txt, fontsize=5.4, color=col, ha=ha_a, va="top" if dy < 0 else ("bottom" if dy > 0 else "center"))
    ax_s6c.set_xticks([28, 29, 30, 31, 32])
    ax_s6c.set_yticks([0.645, 0.650, 0.655, 0.660])
    pnas_box_frame(ax_s6c)
    ax_s6c.tick_params(axis="y", pad=2.5)
    ax_s6c.grid(axis="y", color=GRID, lw=0.50, zorder=0)
    ax_s6c.set(xlim=(27.9, 32.5), ylim=(0.643, 0.6645), xlabel="Fire responses >6 min (%)", ylabel="Mean ALS time utility")
    ax_s6c.legend(frameon=False, fontsize=5.4, loc="upper right", handletextpad=0.25)
    save_fig(fig, "Fig_S7_SCOR_Sensitivity_Pareto")

    # =========================================================================
    # Fig. S7: 3 clean scatters (occupancy, shadow price, DES validation)
    # =========================================================================
    fig = plt.figure(figsize=(7.3, 2.85))
    us = st[st["city"] != "Edmonton"].copy()
    us["rho_c_pp"] = (us["station_rho_f"] - us.groupby("city")["station_rho_f"].transform("mean")) * 100.0
    us["pi_c"] = us["shadow_pi_f"] - us.groupby("city")["shadow_pi_f"].transform("mean")
    svi_res = d4["us_7city_svi_deserts"]

    editorial_header(fig, 0.020, 0.928, "A", "Fire station occupancy")
    editorial_header(fig, 0.348, 0.928, "B", "Conditional shadow price")
    editorial_header(fig, 0.672, 0.928, "C", "Shadow price validation")
    fig.text(0.052, 0.866, "227 stations in seven US cities", fontsize=5.6, color=MUTED)
    fig.text(0.380, 0.866, "227 stations in seven US cities", fontsize=5.6, color=MUTED)
    fig.text(0.704, 0.866, "45 stations in San Francisco", fontsize=5.6, color=MUTED)

    ax_s7a = fig.add_axes([0.072, 0.165, 0.238, 0.608])
    sl, ic, rv, _, _ = stats.linregress(us["svi"], us["rho_c_pp"])
    xx = np.linspace(0, 1, 50)
    ax_s7a.axhline(0, color=MUTED, ls="--", lw=0.55, zorder=1)
    ax_s7a.scatter(us["svi"], us["rho_c_pp"], s=11, color=CRIMSON_MID, alpha=0.60, ec="white", lw=0.2, zorder=3)
    ax_s7a.plot(xx, sl * xx + ic, color=CRIMSON, lw=1.35, zorder=4)
    fig.text(0.052, 0.812, fmt_minus(f"$r$ = {rv:+.2f}           $P_{{\\mathrm{{perm}}}}$ = $10^{{-4}}$"), fontsize=5.7, color=CRIMSON)
    ax_s7a.set_xticks([0, 0.25, 0.50, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    ax_s7a.set_yticks([-10, 0, 10, 20, 30, 40])
    pnas_box_frame(ax_s7a)
    ax_s7a.tick_params(axis="y", pad=2.5)
    ax_s7a.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_s7a.set(xlim=(-0.03, 1.03), ylim=(-16, 41), xlabel="2022 CDC SVI", ylabel="Occupancy vs. city mean (pp)")

    ax_s7b = fig.add_axes([0.398, 0.165, 0.238, 0.608])
    sl2, ic2, _, _, _ = stats.linregress(us["svi"], us["pi_c"])
    ax_s7b.axhline(0, color=MUTED, ls="--", lw=0.55, zorder=1)
    ax_s7b.scatter(us["svi"], us["pi_c"], s=11, color=COBALT_MID, alpha=0.60, ec="white", lw=0.2, zorder=3)
    ax_s7b.plot(xx, sl2 * xx + ic2, color=COBALT, lw=1.35, zorder=4)
    fig.text(0.380, 0.812, fmt_minus(f"$r_{{\\mathrm{{within}}}}$ = {svi_res['within_city_pearson_r']:+.2f}        $P_{{\\mathrm{{adj}}}}$ = {svi_res['demand_adjusted_svi_p']:.2f}"),
             fontsize=5.7, color=COBALT)
    ax_s7b.set_xticks([0, 0.25, 0.50, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    ax_s7b.set_yticks([-4, -2, 0, 2, 4])
    pnas_box_frame(ax_s7b)
    ax_s7b.tick_params(axis="y", pad=2.5)
    ax_s7b.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_s7b.set(xlim=(-0.03, 1.03), ylim=(-5.1, 4.1), xlabel="2022 CDC SVI", ylabel=r"Shadow price vs. city mean ($\Delta\Pi_f$)")

    ax_s7c = fig.add_axes([0.728, 0.165, 0.242, 0.608])
    spv = pd.read_csv(ORIG_RES / "shadow_price_des_validation.csv")
    xcol, ycol = "hmf_full_pi_f", "des_pi_gt6m_mean"
    mv = 3.25
    ax_s7c.plot([0, mv], [0, mv], color="#6A737D", ls="--", lw=0.80, zorder=1)
    ax_s7c.scatter(spv[xcol], spv[ycol], s=18, marker="D", color=EMERALD, alpha=0.88, ec="white", lw=0.3, zorder=4)
    r_sp = float(stats.pearsonr(spv[xcol], spv[ycol])[0])
    fig.text(0.704, 0.812, f"$r$ = {r_sp:.3f}", fontsize=5.8, color=EMERALD)
    fig.add_artist(Line2D([0.822, 0.848], [0.820, 0.820], color="#6A737D", ls="--", lw=0.85, transform=fig.transFigure))
    fig.text(0.854, 0.812, "Equality", fontsize=5.5, color=MUTED)
    ax_s7c.set_xticks([0, 1, 2, 3])
    ax_s7c.set_yticks([0, 1, 2, 3])
    pnas_box_frame(ax_s7c)
    ax_s7c.tick_params(axis="y", pad=2.5)
    ax_s7c.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_s7c.set(xlim=(-0.12, mv), ylim=(-0.55, mv), xlabel="Analytical shadow price", ylabel="Paired DES shadow price")

    save_fig(fig, "Fig_S5_SVI_Shadow_Perturbation")

    # =========================================================================
    # Fig. S8: Forest table + vertical delta waterfall + broken-axis trade-off
    # =========================================================================
    fig = plt.figure(figsize=(7.3, 5.45))
    df_6p = pd.read_csv(RES / "six_city_pooled_13lag.csv")
    editorial_header(fig, 0.020, 0.945, "A", "Weather, holiday and lead checks across six US cities",
                     right_text="Pooled random-effects estimates from the 13-lag model", right_x=0.980)

    fig.text(0.020, 0.896, "Specification", fontsize=5.7, color=INK)
    fig.text(0.478, 0.896, "Change in fire responses >6 min (pp per SD of medical calls)", fontsize=5.7, color=INK, ha="center")
    fig.text(0.790, 0.896, "Estimate", fontsize=5.7, color=INK, ha="right")
    fig.text(0.978, 0.896, "95% CI", fontsize=5.7, color=INK, ha="right")
    hrule(fig, 0.878, 0.020, 0.980, color=COAST, lw=0.55)

    pb0 = df_6p[(df_6p["spec"] == "baseline") & (df_6p["lag"] == 0)].iloc[0]
    pw0 = df_6p[(df_6p["spec"] == "weather_holiday") & (df_6p["lag"] == 0)].iloc[0]
    pl3 = df_6p[(df_6p["spec"] == "weather_holiday") & (df_6p["lag"] == -3)].iloc[0]
    pl6 = df_6p[(df_6p["spec"] == "weather_holiday") & (df_6p["lag"] == -6)].iloc[0]
    rr = [
        ("Baseline at lag zero", float(pb0["beta_re"]), float(pb0["ci95_low"]), float(pb0["ci95_high"]), CRIMSON, "D", False),
        ("Weather and holidays at lag zero", float(pw0["beta_re"]), float(pw0["ci95_low"]), float(pw0["ci95_high"]), COBALT, "D", False),
        ("Adjusted lead at t + 3 h", float(pl3["beta_re"]), float(pl3["ci95_low"]), float(pl3["ci95_high"]), "#374151", "s", True),
        ("Adjusted lead at t + 6 h", float(pl6["beta_re"]), float(pl6["ci95_low"]), float(pl6["ci95_high"]), "#374151", "s", True),
    ]
    ax_s8a = fig.add_axes([0.268, 0.650, 0.425, 0.208])
    ax_s8a.axvline(0, color=MUTED, ls="--", lw=0.65, zorder=1)
    for i, (nm, b, lo, hi, col, mk, is_l) in enumerate(rr):
        ax_s8a.errorbar(b, i, xerr=[[b - lo], [hi - b]], fmt=mk, ms=3.8, color=col,
                        mfc="white" if is_l else col, ecolor=col, elinewidth=1.1,
                        markeredgewidth=0.95 if is_l else 0.4, capsize=2.0, zorder=4)
        ry = 0.650 + 0.208 * ((3.45 - i) / 3.95)
        fig.text(0.020, ry, nm, fontsize=5.7, color=col if not is_l else INK, va="center")
        fig.text(0.790, ry, fmt_minus(f"{b:+.2f}"), fontsize=5.7, color=col, ha="right", va="center")
        fig.text(0.978, ry, fmt_minus(f"[{lo:.2f}, {hi:.2f}]"), fontsize=5.6, color=col if not is_l else MUTED, ha="right", va="center")
        if i == 1:
            hrule(fig, ry - 0.026, 0.020, 0.980, color=COAST, lw=0.50)
        elif i in (0, 2):
            hrule(fig, ry - 0.026, 0.020, 0.980, color=RULE, lw=0.45)

    ax_s8a.set_yticks([])
    ax_s8a.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8], ["−0.2", "0", "0.2", "0.4", "0.6", "0.8"], fontsize=5.5)
    ax_s8a.invert_yaxis()
    ax_s8a.spines["left"].set_visible(False)
    ax_s8a.tick_params(axis="x", length=0, pad=2)
    ax_s8a.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    ax_s8a.set(xlim=(-0.36, 0.86), ylim=(3.45, -0.50))

    hrule(fig, 0.592, 0.020, 0.980)

    # Panel b: High-load SF vertical delta waterfall
    editorial_header(fig, 0.020, 0.548, "B", "High-load scenarios in San Francisco")
    fig.add_artist(Line2D([0.026], [0.505], marker="o", ms=3.5, mfc="white", mec=CRIMSON, mew=0.9, ls="none", transform=fig.transFigure))
    fig.text(0.038, 0.500, "Full FR", fontsize=5.6, color=CRIMSON)
    fig.add_artist(Line2D([0.122], [0.505], marker="s", ms=3.5, color=EMERALD, ls="none", transform=fig.transFigure))
    fig.text(0.134, 0.500, "Coupled-SCOR", fontsize=5.6, color=EMERALD)
    fig.add_artist(Rectangle((0.260, 0.498), 0.020, 0.015, fc=EMERALD_LT, ec="none", transform=fig.transFigure))
    fig.add_artist(Line2D([0.260, 0.280], [0.513, 0.513], color=CRIMSON, lw=0.8, transform=fig.transFigure))
    fig.add_artist(Line2D([0.260, 0.280], [0.498, 0.498], color=EMERALD, lw=0.8, transform=fig.transFigure))
    fig.text(0.286, 0.500, "Δ (pp)", fontsize=5.6, color=EMERALD)
    fig.text(0.578, 0.500, "Simulated fire responses >6 min (%)", fontsize=5.4, color=MUTED, ha="right")

    ax_s8b = fig.add_axes([0.062, 0.148, 0.516, 0.304])
    df_cr = df_cr.copy().reset_index(drop=True)
    df_cr["year"] = df_cr["date"].str[:4]
    month_map = {"01": "Jan", "02": "Feb", "10": "Oct", "12": "Dec"}
    dlbls = [f"{month_map.get(d[5:7], d[5:7])} {int(d[8:10])}" for d in df_cr["date"]]

    # Year bracket headers across top
    year_groups = []
    for yr, grp in df_cr.groupby("year", sort=False):
        i0, i1 = int(grp.index.min()), int(grp.index.max())
        year_groups.append((yr, i0, i1))
        ax_s8b.plot([i0 - 0.35, i1 + 0.35], [50.7, 50.7], color=COAST, lw=0.75, clip_on=False)
        ax_s8b.text((i0 + i1) * 0.5, 51.1, yr, fontsize=5.6, color=INK, ha="center", va="bottom", clip_on=False)
        if i0 > 0:
            ax_s8b.axvline(i0 - 0.5, color=RULE, ls=":", lw=0.65, zorder=0)

    for i, r in df_cr.iterrows():
        fv, sv = float(r["full_fire_gt6m"]), float(r["scor_fire_gt6m"])
        dv = sv - fv
        ax_s8b.add_patch(Rectangle((i - 0.38, sv), 0.76, fv - sv, fc=EMERALD_LT, ec="none", alpha=0.90, zorder=1))
        ax_s8b.plot([i - 0.38, i + 0.38], [fv, fv], color=CRIMSON, lw=0.85, zorder=2)
        ax_s8b.plot([i - 0.38, i + 0.38], [sv, sv], color=EMERALD, lw=0.85, zorder=2)
        ax_s8b.scatter([i], [fv], s=22, fc="white", ec=CRIMSON, lw=1.0, zorder=4)
        ax_s8b.scatter([i], [sv], s=18, marker="s", fc=EMERALD, ec="white", lw=0.35, zorder=4)
        ax_s8b.text(i, fv + 0.65, f"{fv:.1f}", ha="center", va="bottom", fontsize=5.1, color=CRIMSON)
        ax_s8b.text(i, sv - 0.65, f"{sv:.1f}", ha="center", va="top", fontsize=5.1, color=EMERALD)
        ax_s8b.text(i, (fv + sv) * 0.5, fmt_minus(f"{dv:+.2f}"), ha="center", va="center", fontsize=5.0, color=EMERALD)

    ax_s8b.set_xticks(range(len(df_cr)), dlbls, fontsize=5.1, color=INK)
    ax_s8b.set_yticks([35, 40, 45, 50])
    ax_s8b.spines["left"].set_visible(False)
    ax_s8b.tick_params(axis="y", length=0, pad=3)
    ax_s8b.tick_params(axis="x", length=0, pad=4)
    ax_s8b.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_s8b.set(xlim=(-0.55, len(df_cr) - 0.45), ylim=(34.0, 50.2))

    # ED turnaround numeric row + Mean summary strip
    hrule(fig, 0.100, 0.020, 0.578, color=RULE, lw=0.50)
    fig.text(0.020, 0.074, "ED", fontsize=5.4, color=MUTED)
    for i, r in df_cr.iterrows():
        fx = 0.062 + ((i + 0.55) / (len(df_cr) - 0.10)) * 0.516
        fig.text(fx, 0.074, f"{float(r['obs_ed_mean_min']):.1f}", fontsize=5.1, color=MUTED, ha="center")
    hrule(fig, 0.054, 0.020, 0.578, color=COAST, lw=0.50)
    ca = s6["sf_worst10_crisis_agg"]
    fig.text(0.020, 0.026, "Mean", fontsize=5.5, color=INK)
    fig.text(0.090, 0.026, f"ED  {ca['mean_obs_ed_mean_min']:.1f} min", fontsize=5.4, color=MUTED)
    fig.text(0.228, 0.026, f"Full FR  {ca['mean_full_fire_gt6m']:.2f}%", fontsize=5.4, color=CRIMSON)
    fig.text(0.362, 0.026, f"Coupled-SCOR  {ca['mean_scor_fire_gt6m']:.2f}%", fontsize=5.4, color=EMERALD)
    fig.text(0.578, 0.026, fmt_minus(f"Δ  −{ca['scor_vs_full_fire_drop_pp']:.2f} pp"), fontsize=5.4, color=EMERALD, ha="right")

    # Panel c: Broken y-axis means across 10 scenarios
    editorial_header(fig, 0.610, 0.548, "C", "Means across ten scenarios")

    ax_top = fig.add_axes([0.678, 0.244, 0.295, 0.242])
    ax_bot = fig.add_axes([0.678, 0.084, 0.295, 0.126])

    # Top segment (0.48 - 0.59)
    ax_top.scatter([ca["mean_full_fire_gt6m"]], [ca["mean_full_als_surv"]], s=28, fc="white", ec=CRIMSON, lw=1.05, zorder=5)
    ax_top.scatter([ca["mean_scor_fire_gt6m"]], [ca["mean_scor_als_surv"]], s=28, marker="s", fc=EMERALD, ec="white", lw=0.35, zorder=5)
    ax_top.scatter([ca["mean_syn_fire_gt6m"]], [ca["mean_syn_als_surv"]], s=30, marker="D", fc=COBALT, ec="white", lw=0.35, zorder=5)
    ax_top.annotate("", xy=(ca["mean_scor_fire_gt6m"] + 0.5, ca["mean_scor_als_surv"] - 0.002),
                    xytext=(ca["mean_full_fire_gt6m"] - 0.5, ca["mean_full_als_surv"] + 0.002),
                    arrowprops=dict(arrowstyle="-|>", lw=1.1, color=EMERALD, mutation_scale=8))
    ax_top.text(ca["mean_syn_fire_gt6m"] + 0.9, ca["mean_syn_als_surv"] + 0.003,
                f"SCOR + ED relief\n{ca['mean_syn_fire_gt6m']:.2f}%  ·  {ca['mean_syn_als_surv']:.3f}",
                fontsize=5.2, color=COBALT, va="center", ha="left")
    ax_top.text(ca["mean_scor_fire_gt6m"] - 0.8, ca["mean_scor_als_surv"] - 0.002,
                f"Coupled-SCOR\n{ca['mean_scor_fire_gt6m']:.2f}%  ·  {ca['mean_scor_als_surv']:.3f}",
                fontsize=5.2, color=EMERALD, va="center", ha="right")
    ax_top.text(ca["mean_full_fire_gt6m"], ca["mean_full_als_surv"] - 0.009,
                f"Full FR\n{ca['mean_full_fire_gt6m']:.2f}%  ·  {ca['mean_full_als_surv']:.3f}",
                fontsize=5.2, color=CRIMSON, va="top", ha="center")

    ax_top.set(xlim=(27.5, 49.0), ylim=(0.482, 0.592))
    ax_top.set_yticks([0.48, 0.50, 0.52, 0.54, 0.56, 0.58])
    ax_top.set_xticks([])
    pnas_box_frame(ax_top)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", length=0)
    ax_top.tick_params(axis="y", pad=2.5, labelsize=5.4)
    ax_top.grid(axis="y", color=GRID, lw=0.45, zorder=0)

    # Bottom segment (0.10 - 0.145)
    ax_bot.scatter([ca["mean_sep_fire_gt6m"]], [ca["mean_sep_als_surv"]], s=26, fc="white", ec="#374151", lw=1.0, zorder=5)
    ax_bot.text(ca["mean_sep_fire_gt6m"] + 1.0, ca["mean_sep_als_surv"] - 0.001,
                f"Separate\n{ca['mean_sep_fire_gt6m']:.2f}%  ·  {ca['mean_sep_als_surv']:.3f}",
                fontsize=5.2, color="#374151", va="center", ha="left")
    ax_bot.set(xlim=(27.5, 49.0), ylim=(0.10, 0.148))
    ax_bot.set_yticks([0.10, 0.12, 0.14])
    ax_bot.set_xticks([30, 35, 40, 45])
    pnas_box_frame(ax_bot)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.tick_params(axis="y", pad=2.5, labelsize=5.4)
    ax_bot.tick_params(axis="x", pad=3, labelsize=5.4)
    ax_bot.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax_bot.set_xlabel("Fire responses >6 min (%)", fontsize=5.9)

    # Shared y-axis label & clean break slashes on both left and right spines
    ax_top.set_ylabel("Mean ALS utility", fontsize=5.9, color=INK)
    ax_top.yaxis.set_label_coords(-0.19, -0.10)
    for dy_b in (0.244, 0.210):
        fig.add_artist(Line2D([0.672, 0.684], [dy_b - 0.004, dy_b + 0.004], color="#6A737D", lw=0.75, transform=fig.transFigure))
        fig.add_artist(Line2D([0.967, 0.979], [dy_b - 0.004, dy_b + 0.004], color="#6A737D", lw=0.75, transform=fig.transFigure))
    save_fig(fig, "Fig_S8_Weather_Placebo_HighLoadSF")


def main() -> None:
    print("[FIGURES] Generating 4 main + 8 supplementary figures (PNAS clear scientific style, regular sans-serif)...", flush=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_supp_figs()
    print("[FIGURES] ALL 12 FIGURES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
