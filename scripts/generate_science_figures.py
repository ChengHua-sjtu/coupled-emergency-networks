#!/usr/bin/env python3
"""Regenerate all 4 Main Figures and 8 Supplementary Figures for:
'Cascading delays across coupled hospital, ambulance, and urban fire networks'.

Runs single-threaded using portable repository-relative paths under data/ and results/.
Design standards:
- Regular (non-bold) font weight for ALL panel letters (a, b, ...) and subplot titles.
- Cohesive restrained editorial palette; zero synthetic gradients; grayscale-legible shapes/styles.
- American English ('Centered', 'modeled', 'neighborhood').
- Zero overlapping text (verified via pixel-level bounding-box audit), full-range trajectories (Fig. 3d).
- Clean SF peninsula maps in Fig. 4b,c.
- Exact 4-outcome policy comparison in Fig. 4a and 3-part equity decomposition in Fig. 4e.
"""
from __future__ import annotations

import json
import math
import os
import sys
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, stats  # noqa: E402

RES = WORK / "results"
ORIG_RES = WORK / "results"
RAW = WORK / "data" / "raw"
FIG_DIR = WORK / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Restrained Editorial Palette
VERMILION = "#C44536"
VERM_LT = "#F4DFDC"
TEAL = "#1B7A78"
TEAL_LT = "#D7ECEB"
MIDNIGHT = "#283845"
MID_LT = "#E7ECF0"
AMBER = "#D48C3B"
AMBER_LT = "#F7EBDD"
SLATE = "#7F8C99"
PARCHMENT = "#EDE9E0"
COAST = "#C9C1B4"
PARK_STONE = "#ECEAE4"
INK = "#1D2228"
MUTED = "#5A636E"
GUIDE = "#E6EBEF"


def set_science_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 6.4,
        "font.weight": "regular",
        "axes.labelsize": 6.4,
        "axes.labelweight": "regular",
        "axes.titlesize": 6.9,
        "axes.titleweight": "regular",
        "xtick.labelsize": 5.7,
        "ytick.labelsize": 5.7,
        "legend.fontsize": 5.3,
        "axes.linewidth": 0.48,
        "axes.edgecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.48,
        "ytick.major.width": 0.48,
        "xtick.major.size": 2.1,
        "ytick.major.size": 2.1,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.unicode_minus": True,
        "savefig.dpi": 450,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def ptag(ax: plt.Axes, letter: str, title: str = "", x_off: float = -0.16, y_off: float = 1.045, pad: float = 4.0) -> None:
    ax.text(x_off, y_off, letter, transform=ax.transAxes, fontsize=8.4, fontweight="regular", va="bottom", ha="left", color=INK)
    if title:
        ax.set_title(title, loc="left", pad=pad, fontsize=6.8, fontweight="regular", color=INK)


def audit_label_overlaps(fig: plt.Figure, stem: str) -> list[tuple[str, str]]:
    """Pixel-level bounding-box collision check across visible in-axes text annotations."""
    renderer = fig.canvas.get_renderer()
    overlaps: list[tuple[str, str]] = []
    for ai, ax in enumerate(fig.axes):
        boxes = []
        for t in ax.texts:
            if not t.get_visible():
                continue
            txt = t.get_text().strip()
            if not txt:
                continue
            bb = t.get_window_extent(renderer=renderer)
            if bb.width <= 0 or bb.height <= 0:
                continue
            # Shrink by 1 px tolerance so kissing edges don't false-alarm
            boxes.append((txt.replace("\n", " "), bb.expanded(0.96, 0.92)))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    overlaps.append((f"ax{ai}:{boxes[i][0]}", f"ax{ai}:{boxes[j][0]}"))
    print(f"  [OVERLAP] {stem}: {len(overlaps)} text overlaps" + (f" -> {overlaps}" if overlaps else ""), flush=True)
    return overlaps


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.canvas.draw()
    audit_label_overlaps(fig, stem)
    fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=450, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"  [FIG] Saved {stem}.pdf & .png", flush=True)


def half_violin(ax: plt.Axes, vals: np.ndarray, pos: float, side: str, color: str, width: float = 0.27, alpha: float = 0.30) -> None:
    vals = vals[np.isfinite(vals)]
    if len(vals) < 6:
        return
    kde = stats.gaussian_kde(vals, bw_method=0.35)
    grid = np.linspace(vals.min(), vals.max(), 120)
    dens = kde(grid)
    dens = dens / max(dens.max(), 1e-12) * width
    if side == "right":
        ax.fill_betweenx(grid, pos, pos + dens, color=color, alpha=alpha, lw=0, zorder=2)
        ax.plot(pos + dens, grid, color=color, lw=0.65, zorder=3)
    else:
        ax.fill_betweenx(grid, pos - dens, pos, color=color, alpha=alpha, lw=0, zorder=2)
        ax.plot(pos - dens, grid, color=color, lw=0.65, zorder=3)


def make_fig1() -> None:
    """Main Fig. 1 (a-d): How one medical call delays the next fire response in San Francisco."""
    set_science_rc()
    df_na = pd.read_csv(RES / "sf_next_alarm_full.csv")
    df_cdf = pd.read_csv(RES / "sf_next_alarm_cdf.csv")

    fig = plt.figure(figsize=(7.2, 6.2))

    # --- Panel a: Shared-clock two-call timeline schematic ---
    ax_a = fig.add_axes([0.04, 0.72, 0.92, 0.23])
    ax_a.set(xlim=(0, 100), ylim=(0, 10))
    ax_a.axis("off")
    ax_a.text(0.0, 1.00, "a", transform=ax_a.transAxes, fontsize=8.4, fontweight="regular", color=INK, va="bottom")
    ax_a.text(0.025, 1.00, "Same-district timeline of two overlapping calls (San Francisco, 44 districts)", transform=ax_a.transAxes, fontsize=6.8, fontweight="regular", color=INK, va="bottom")

    # Shared clock axis
    ax_a.plot([17, 96], [1.4, 1.4], color=INK, lw=0.75)
    for tx, tlbl in [(19, "Call 1 received"), (34, "Engine arrives"), (64, "Ambulance arrives"), (84, "Engine clears")]:
        ax_a.plot([tx, tx], [1.15, 1.65], color=INK, lw=0.75)
        ax_a.text(tx, 0.65, tlbl, ha="center", va="center", fontsize=5.2, color=MUTED)
    ax_a.text(96.5, 1.4, "Time", ha="left", va="center", fontsize=5.2, color=INK)

    # Track 1: Usual first-due engine on Call 1 (medical)
    ax_a.text(1.5, 7.6, "Call 1\n(medical call)", ha="left", va="center", fontsize=5.7, color=INK)
    # Pre-ambulance bar
    ax_a.add_patch(FancyBboxPatch((34, 6.8), 29.8, 1.55, boxstyle="round,pad=0.05,rounding_size=0.2", fc=VERMILION, alpha=0.88, ec="white", lw=0.6))
    ax_a.text(48.9, 7.58, "Waiting for ambulance", ha="center", va="center", fontsize=5.2, color="white")
    # Post-ambulance bar
    ax_a.add_patch(FancyBboxPatch((64.2, 6.8), 19.6, 1.55, boxstyle="round,pad=0.05,rounding_size=0.2", fc=AMBER, alpha=0.85, ec="white", lw=0.6))
    ax_a.text(74.0, 7.58, "Post-arrival task", ha="center", va="center", fontsize=5.2, color="white")
    # En route bar
    ax_a.add_patch(FancyBboxPatch((19, 7.05), 14.8, 1.05, boxstyle="round,pad=0.04,rounding_size=0.15", fc=PARCHMENT, ec=SLATE, lw=0.5))
    ax_a.text(26.4, 7.58, "En route", ha="center", va="center", fontsize=4.8, color=MUTED)
    # Free after clear
    ax_a.plot([84.2, 95], [7.58, 7.58], color=TEAL, lw=1.2, ls="--")
    ax_a.text(89.6, 8.2, "Available", ha="center", va="bottom", fontsize=4.8, color=TEAL)

    # Track 2: New non-medical alarm arriving pre- vs post-ambulance
    ax_a.text(1.5, 4.1, "Call 2\n(next fire alarm)", ha="left", va="center", fontsize=5.7, color=INK)
    # Pre-ambulance Call 2 marker
    ax_a.plot([49, 49], [1.4, 6.7], color=VERMILION, lw=0.8, ls=":")
    ax_a.scatter([49], [4.1], s=42, color=VERMILION, ec="white", lw=0.6, zorder=5)
    ax_a.add_patch(FancyBboxPatch((37.5, 2.75), 23.0, 0.98, boxstyle="round,pad=0.04,rounding_size=0.15", fc=VERM_LT, ec=VERMILION, lw=0.5))
    ax_a.text(49.0, 3.24, "Pre-amb.: substitute +56 pp", ha="center", va="center", fontsize=4.7, color=VERMILION)

    # Post-ambulance Call 2 marker
    ax_a.plot([74, 74], [1.4, 6.7], color=AMBER, lw=0.8, ls=":")
    ax_a.scatter([74], [4.1], s=42, color=AMBER, ec="white", lw=0.6, zorder=5)
    ax_a.add_patch(FancyBboxPatch((62.8, 2.75), 22.4, 0.98, boxstyle="round,pad=0.04,rounding_size=0.15", fc=AMBER_LT, ec=AMBER, lw=0.5))
    ax_a.text(74.0, 3.24, "Post-amb.: substitute +34 pp", ha="center", va="center", fontsize=4.7, color="#8C5619")

    # Small annotation connecting to primary contrast
    ax_a.annotate("", xy=(51.2, 5.25), xytext=(71.8, 5.25), arrowprops=dict(arrowstyle="<|-|>", lw=0.7, color=MIDNIGHT))
    ax_a.text(61.5, 5.65, "Pre minus post difference: +22.3 pp substitute, +24.7 s, +8.3 pp >6 min", ha="center", va="bottom", fontsize=4.9, color=MIDNIGHT)

    # --- Panel b: Three-outcome side-by-side cohort replication (2024-25 & 2022-23) ---
    outcomes = [
        ("other", "Substitute engine (+pp)", (-14, 72)),
        ("secs", "Mean response delay (+s)", (-14, 79)),
        ("gt6", "Exceeds 6 min (+pp)", (-5.5, 27)),
    ]
    exp_order = [("pre", "Pre-amb."), ("post", "Post-amb."), ("pre_minus_post", "Pre minus post"), ("earlier", "1 h earlier\n(placebo)")]
    for idx, (oc, xlab, xlim) in enumerate(outcomes):
        ax = fig.add_axes([0.115 + idx * 0.295, 0.405, 0.235, 0.245])
        if idx == 0:
            ptag(ax, "b", xlab, x_off=-0.46, y_off=1.055)
        else:
            ax.set_title(xlab, loc="left", pad=4.0, fontsize=6.6, fontweight="regular", color=INK)
        ax.axhspan(1.55, 2.45, color=VERM_LT, alpha=0.45, zorder=0)
        ax.axvline(0, color=MUTED, ls="--", lw=0.55)
        for yi, (ek, elbl) in enumerate(exp_order):
            for c_nm, dy, mk, col, lbl in [
                ("fwd_2024_2025", -0.15, "o", VERMILION, "2024–2025 (n = 64,489)"),
                ("rev_2022_2023", +0.15, "s", TEAL, "2022–2023 (n = 57,457)"),
            ]:
                sub = df_na[(df_na["cohort"] == c_nm) & (df_na["spec"] == "all") & (df_na["outcome"] == oc) & (df_na["exposure"] == ek)]
                if len(sub) == 0:
                    continue
                r = sub.iloc[0]
                b = float(r["b"])
                lo, hi = float(r["lo95_twoway"]), float(r["hi95_twoway"])
                ax.errorbar(b, yi + dy, xerr=[[b - lo], [hi - b]], fmt=mk, ms=3.8, color=col,
                            mfc="white" if ek == "earlier" else col, ecolor=col, elinewidth=1.0, capsize=1.9,
                            label=lbl if (idx == 0 and yi == 0) else "", zorder=4)
                if ek == "pre_minus_post":
                    pad_x = (xlim[1] - xlim[0]) * 0.025
                    ax.text(hi + pad_x, yi + dy, f"{b:+.1f}", va="center", ha="left", fontsize=4.5, color=col, zorder=5)
                elif ek == "earlier" and oc == "other":
                    pad_x = (xlim[1] - xlim[0]) * 0.022
                    ax.text(lo - pad_x, yi + dy, f"{b:+.1f}", va="center", ha="right", fontsize=4.2, color=col, zorder=5)
        ax.set_yticks(range(len(exp_order)), [e[1] for e in exp_order] if idx == 0 else [], fontsize=5.5)
        ax.invert_yaxis()
        ax.set(xlim=xlim, ylim=(3.55, -0.55))
        ax.grid(axis="x", color=GUIDE, lw=0.45, zorder=0)
        if idx == 0:
            ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=4.4,
                      loc="lower right", handletextpad=0.2, borderpad=0.2)
        if idx == 2:
            ax.text(0.97, 0.05, "Bars: two-way\n(day + district)\n95% CIs", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=4.4, color=MUTED)

    # --- Panel c: Full 4-to-12-minute exceedance profile (Pre minus Post) ---
    ax_c = fig.add_axes([0.095, 0.085, 0.39, 0.235])
    ptag(ax_c, "c", "Threshold profile: pre minus post (4 to 12 min)", x_off=-0.16, y_off=1.055)
    thrs = [4, 5, 6, 7, 8, 9, 10, 12]
    ax_c.axhline(0, color=MUTED, ls="--", lw=0.55)
    for c_nm, col, mk, lbl in [
        ("fwd_2024_2025", VERMILION, "o", "2024–2025 cohort"),
        ("rev_2022_2023", TEAL, "s", "2022–2023 replication"),
    ]:
        bs, los, his = [], [], []
        for t in thrs:
            r = df_cdf[(df_cdf["cohort"] == c_nm) & (df_cdf["outcome"] == f"gt{t}") & (df_cdf["exposure"] == "pre_minus_post")].iloc[0]
            bs.append(float(r["b"]))
            los.append(float(r["lo95_twoway"]))
            his.append(float(r["hi95_twoway"]))
        ax_c.fill_between(thrs, los, his, color=col, alpha=0.13, lw=0)
        ax_c.plot(thrs, bs, f"-{mk}", ms=3.1, lw=1.05, color=col, mec="white", mew=0.35, label=lbl, zorder=4)
    ax_c.annotate("8 min:\n+0.8 pp (24–25)\n+7.9 pp (22–23)", xy=(8, 0.8), xytext=(8.65, -4.6),
                  fontsize=4.5, color=MUTED, arrowprops=dict(arrowstyle="->", lw=0.55, color=SLATE))
    ax_c.set_xticks(thrs)
    ax_c.set(xlim=(3.7, 12.3), ylim=(-6.2, 17.5), xlabel="Response-time threshold (min)", ylabel="Pre minus post (pp)")
    ax_c.grid(axis="y", color=GUIDE, lw=0.45)
    ax_c.legend(frameon=False, fontsize=4.9, loc="upper right", handletextpad=0.3)

    # --- Panel d: Specification & subgroup robustness strip (gt6, pre minus post) ---
    ax_d = fig.add_axes([0.625, 0.085, 0.34, 0.235])
    ptag(ax_d, "d", "Specification checks: exceeds 6 min (pp)", x_off=-0.34, y_off=1.055)
    specs_d = [
        ("fwd_2024_2025", "all", "2024–2025 baseline", VERMILION, "o"),
        ("fwd_2024_2025", "area_month", "District x month FE", VERMILION, "o"),
        ("fwd_2024_2025", "lag120s", "2 min earlier status", VERMILION, "o"),
        ("fwd_2024_2025", "engine_truck", "Engine or truck first", VERMILION, "o"),
        ("fwd_2024_2025", "2024", "2024 only", MIDNIGHT, "^"),
        ("fwd_2024_2025", "2025", "2025 only", MIDNIGHT, "^"),
        ("rev_2022_2023", "all", "2022–2023 replication", TEAL, "s"),
        ("rev_2022_2023", "2022", "2022 only", TEAL, "s"),
        ("rev_2022_2023", "2023", "2023 only", TEAL, "s"),
    ]
    ax_d.axhspan(-0.45, 0.45, color=VERM_LT, alpha=0.5, zorder=0)
    ax_d.axhspan(5.55, 6.45, color=TEAL_LT, alpha=0.5, zorder=0)
    ax_d.axvline(0, color=MUTED, ls="--", lw=0.55)
    for yi, (c_nm, sp, lbl, col, mk) in enumerate(specs_d):
        r = df_na[(df_na["cohort"] == c_nm) & (df_na["spec"] == sp) & (df_na["outcome"] == "gt6") & (df_na["exposure"] == "pre_minus_post")].iloc[0]
        b, lo, hi = float(r["b"]), float(r["lo95_twoway"]), float(r["hi95_twoway"])
        ax_d.errorbar(b, yi, xerr=[[b - lo], [hi - b]], fmt=mk, ms=3.4, color=col, ecolor=col, elinewidth=0.9, capsize=1.7, zorder=4)
        ax_d.text(hi + 0.65, yi, f"{b:+.1f}", va="center", ha="left", fontsize=4.6, color=col)
    ax_d.set_yticks(range(len(specs_d)), [x[2] for x in specs_d], fontsize=5.0)
    ax_d.invert_yaxis()
    ax_d.set(xlim=(-2.5, 27.0), ylim=(len(specs_d) - 0.35, -0.65), xlabel="Pre minus post, >6 min (pp)")
    ax_d.grid(axis="x", color=GUIDE, lw=0.45)

    save_fig(fig, "Fig1_NextAlarm_Conflict")


def make_fig2() -> None:
    """Main Fig. 2 (a-d): Empirical boundary at the hospital end, co-dispatch gap, and 6-city association."""
    set_science_rc()
    df_ps = pd.read_csv(RES / "sf_prior_stock_verified.csv")
    df_er = pd.read_csv(RES / "sf_early_release_allunits.csv")
    df_6p = pd.read_csv(RES / "six_city_pooled_13lag.csv")
    df_6c = pd.read_csv(RES / "six_city_13lag_full.csv")
    edm = json.loads((RES / "edmonton_benchmark_verified.json").read_text())
    mc = json.loads((ORIG_RES / "fig_microdata_cache.json").read_text())

    fig = plt.figure(figsize=(7.2, 5.45))

    # --- Panel a: Pre-alarm hospital turnaround stock (strong amb delay vs NULL direct fire jump) ---
    ax_a1 = fig.add_axes([0.13, 0.60, 0.165, 0.31])
    ptag(ax_a1, "a", "Ambulance delay", x_off=-0.62, y_off=1.06)
    ax_a2 = fig.add_axes([0.325, 0.60, 0.195, 0.31])
    ax_a2.set_title("Citywide fire >6 min", loc="left", pad=4.0, fontsize=6.6, fontweight="regular", color=INK)

    clocks = [0, 30, 45]
    clbls = ["Any (>0 min)", "Elapsed >30 min", "Elapsed >45 min"]
    for ydiv in (0.5, 1.5):
        ax_a1.axhline(ydiv, color=GUIDE, lw=0.65, zorder=0)
        ax_a2.axhline(ydiv, color=GUIDE, lw=0.65, zorder=0)
    ax_a1.axvline(0, color=MUTED, ls="--", lw=0.55)
    ax_a2.axvline(0, color=MUTED, ls="--", lw=0.55)
    for yi, (ck, cl) in enumerate(zip(clocks, clbls)):
        ra = df_ps[(df_ps["scope"] == "ambulance") & (df_ps["outcome"] == "secs") & (df_ps["clock_min"] == ck)].iloc[0]
        ax_a1.errorbar(ra["b"], yi, xerr=[[ra["b"] - ra["lo95_twoway"]], [ra["hi95_twoway"] - ra["b"]]],
                       fmt="o", ms=4.0, color=AMBER, ecolor=AMBER, elinewidth=1.1, capsize=2.0)
        ax_a1.text(ra["hi95_twoway"] + 0.3, yi, f"+{ra['b']:.1f} s", va="center", fontsize=4.8, color=AMBER)

        re = df_ps[(df_ps["scope"] == "engine") & (df_ps["outcome"] == "late") & (df_ps["clock_min"] == ck)].iloc[0]
        rf = df_ps[(df_ps["scope"] == "all_fire_units") & (df_ps["outcome"] == "late") & (df_ps["clock_min"] == ck)].iloc[0]
        ax_a2.errorbar(re["b"], yi - 0.14, xerr=[[re["b"] - re["lo95_twoway"]], [re["hi95_twoway"] - re["b"]]],
                       fmt="o", ms=3.5, color=VERMILION, ecolor=VERMILION, elinewidth=1.0, capsize=1.8, label="Engine only" if yi == 0 else "")
        ax_a2.errorbar(rf["b"], yi + 0.14, xerr=[[rf["b"] - rf["lo95_twoway"]], [rf["hi95_twoway"] - rf["b"]]],
                       fmt="s", ms=3.2, color=MIDNIGHT, ecolor=MIDNIGHT, elinewidth=0.95, capsize=1.7, label="All fire units" if yi == 0 else "")
        ax_a2.text(0.365, yi - 0.14, f"{float(re['b']):+.2f}", va="center", ha="right", fontsize=4.4, color=VERMILION)
        ax_a2.text(0.365, yi + 0.14, f"{float(rf['b']):+.2f}", va="center", ha="right", fontsize=4.4, color=MIDNIGHT)
    ax_a1.set_yticks(range(3), clbls, fontsize=5.3)
    ax_a1.invert_yaxis()
    ax_a1.set(xlim=(-0.8, 12.8), ylim=(3.15, -0.85), xlabel="Delay per amb. record (s)")
    ax_a1.grid(axis="x", color=GUIDE, lw=0.45)

    ax_a2.set_yticks(range(3), [])
    ax_a2.invert_yaxis()
    ax_a2.set(xlim=(-0.42, 0.39), ylim=(3.15, -0.85), xlabel="Shift per amb. record (pp)")
    ax_a2.grid(axis="x", color=GUIDE, lw=0.45)
    ax_a2.legend(frameon=False, fontsize=4.5, loc="lower left", ncol=2, columnspacing=0.5, handletextpad=0.2)
    ax_a2.text(0.97, 0.97, "Null direct\nconcurrent shift", transform=ax_a2.transAxes, ha="right", va="top", fontsize=4.4, color=MUTED)

    # --- Panel b: SF co-dispatch arrival gap vs early-release fraction (first unit vs all fire units) ---
    ax_b = fig.add_axes([0.605, 0.60, 0.355, 0.31])
    ptag(ax_b, "b", "SF early release before ambulance arrival", x_off=-0.16, y_off=1.06)
    br_order = ["0_to_2", "2_to_5", "5_to_10", "10_to_15", "gt_15"]
    br_lbls = ["0–2", "2–5", "5–10", "10–15", ">15"]
    sub_er = df_er.set_index("bracket").loc[br_order]
    x = np.arange(len(br_order))
    w = 0.36
    ax_b.bar(x - w / 2, sub_er["first_cleared_pct"], width=w, color=VERMILION, alpha=0.88, edgecolor="white", linewidth=0.55, label="First fire unit cleared")
    ax_b.bar(x + w / 2, sub_er["all_cleared_pct"], width=w, color=MIDNIGHT, alpha=0.84, edgecolor="white", linewidth=0.55, label="All fire units cleared")
    for xi, (fv, av) in enumerate(zip(sub_er["first_cleared_pct"], sub_er["all_cleared_pct"])):
        ax_b.text(xi - w / 2, fv + 1.1, f"{fv:.1f}", ha="center", va="bottom", fontsize=4.6, color=VERMILION)
        ax_b.text(xi + w / 2, av + 1.1, f"{av:.1f}", ha="center", va="bottom", fontsize=4.6, color=MIDNIGHT)
    ax_b.set_xticks(x, br_lbls, fontsize=5.5)
    ax_b.set(ylim=(0, 58), xlabel="Ambulance minus fire arrival gap (min)", ylabel="Cleared before ambulance (%)")
    ax_b.grid(axis="y", color=GUIDE, lw=0.45, zorder=0)
    ax_b.legend(frameon=False, fontsize=4.8, loc="upper left", handletextpad=0.25)
    ax_b.text(0.03, 0.72, "Overall (n = 161,246):\n5.3% first unit, 4.2% all units\nTask-vs-gap slope: 0.60 min/min",
              transform=ax_b.transAxes, fontsize=4.5, color=MUTED, va="top")

    # --- Panel c: Complete 13-lag distributed-lag curve (all 13 lags estimated!) ---
    ax_c = fig.add_axes([0.085, 0.11, 0.415, 0.35])
    ptag(ax_c, "c", "Six-city distributed-lag association (all 13 lags)", x_off=-0.16, y_off=1.055)
    pb = df_6p[df_6p["spec"] == "baseline"].sort_values("lag")
    pw = df_6p[df_6p["spec"] == "weather_holiday"].sort_values("lag")
    lags = pb["lag"].to_numpy()
    ax_c.axhline(0, color=MUTED, ls="--", lw=0.55)
    ax_c.axvline(0, color=VERMILION, ls=":", lw=0.65, alpha=0.7)
    ax_c.fill_between(lags, pb["ci95_low"], pb["ci95_high"], color=MIDNIGHT, alpha=0.14, lw=0)
    ax_c.plot(lags, pb["beta_re"], "-o", ms=3.2, lw=1.15, color=MIDNIGHT, mec="white", mew=0.35, label="Baseline (hour-of-week + yr x mo)")
    ax_c.plot(lags, pw["beta_re"], "--s", ms=2.6, lw=0.95, color=TEAL, mec="white", mew=0.25, label="+ERA5 weather & US holidays")
    ax_c.annotate(f"Lag 0: +{pb.loc[pb['lag']==0, 'beta_re'].iloc[0]:.2f} pp\n(I² = 0%)",
                  xy=(0, pb.loc[pb["lag"] == 0, "beta_re"].iloc[0]), xytext=(1.2, 0.69),
                  fontsize=4.9, color=INK, arrowprops=dict(arrowstyle="->", lw=0.6, color=INK))
    ax_c.set_xticks(lags)
    ax_c.set(xlim=(-6.4, 6.4), ylim=(-0.42, 0.92), xlabel="Lag relative to medical call surge (h)", ylabel="Fire >6 min shift per s.d. (pp)")
    ax_c.grid(axis="y", color=GUIDE, lw=0.45)
    ax_c.legend(frameon=False, fontsize=4.8, loc="lower left", handletextpad=0.3)

    # --- Panel d: Forest plot across 6 US cities + pooled weather & forward leads ---
    ax_d = fig.add_axes([0.625, 0.11, 0.345, 0.35])
    ptag(ax_d, "d", "City lag-0 estimates and pooled checks", x_off=-0.36, y_off=1.055)
    c_order = ["Hartford", "Waterbury", "San Francisco", "New Haven", "Bridgeport", "Cincinnati"]
    c0 = df_6c[(df_6c["spec"] == "baseline") & (df_6c["lag"] == 0)].set_index("city")
    rows_d = []
    for c in c_order:
        r = c0.loc[c]
        rows_d.append((c, float(r["beta"]), float(r["lo95"]), float(r["hi95"]), "city"))
    p0 = pb[pb["lag"] == 0].iloc[0]
    pw0 = pw[pw["lag"] == 0].iloc[0]
    pl3 = pw[pw["lag"] == -3].iloc[0]
    pl6 = pw[pw["lag"] == -6].iloc[0]
    rows_d.extend([
        ("Pooled (baseline)", float(p0["beta_re"]), float(p0["ci95_low"]), float(p0["ci95_high"]), "pool"),
        ("Pooled (+weather)", float(pw0["beta_re"]), float(pw0["ci95_low"]), float(pw0["ci95_high"]), "pool_w"),
        ("Lead t + 3 h", float(pl3["beta_re"]), float(pl3["ci95_low"]), float(pl3["ci95_high"]), "lead"),
        ("Lead t + 6 h", float(pl6["beta_re"]), float(pl6["ci95_low"]), float(pl6["ci95_high"]), "lead"),
    ])
    ax_d.axvline(0, color=MUTED, ls="--", lw=0.55)
    ax_d.axhline(5.5, color=COAST, lw=0.55)
    for yi, (lbl, b, lo, hi, kind) in enumerate(rows_d):
        if kind == "city":
            col, mk, ms = MIDNIGHT, "o", 3.2
        elif kind == "pool":
            col, mk, ms = VERMILION, "D", 4.0
        elif kind == "pool_w":
            col, mk, ms = TEAL, "D", 4.0
        else:
            col, mk, ms = SLATE, "o", 3.0
        ax_d.errorbar(b, yi, xerr=[[b - lo], [hi - b]], fmt=mk, ms=ms, color=col,
                      mfc="white" if kind == "lead" else col, ecolor=col, elinewidth=0.95, capsize=1.7)
        ax_d.text(2.38, yi, f"{b:+.2f} [{lo:.2f}, {hi:.2f}]", va="center", ha="right", fontsize=4.15, color=col)
    ax_d.set_yticks(range(len(rows_d)), [r[0] for r in rows_d], fontsize=5.1)
    ax_d.set_xticks([-0.3, 0.0, 0.3, 0.6, 0.9, 1.2])
    ax_d.invert_yaxis()
    ax_d.set(xlim=(-0.45, 2.45), ylim=(len(rows_d) - 0.35, -0.65), xlabel="Fire >6 min shift per s.d. (pp)")
    ax_d.grid(axis="x", color=GUIDE, lw=0.45)

    save_fig(fig, "Fig2_Empirical_Boundary")


def make_fig3() -> None:
    """Main Fig. 3 (a-d): C3 capacity accounting, out-of-sample tail boundary, factorial & unclipped trajectories."""
    set_science_rc()
    df128 = pd.read_csv(ORIG_RES / "step4_128network_atlas.csv")
    d4 = json.loads((ORIG_RES / "step4_atlas_policies_summary.json").read_text())
    df_at = pd.read_csv(RES / "atlas_ref/atlas.csv")
    df_fac = pd.read_csv(RES / "factorial_extended.csv")
    df_loco = pd.read_csv(RES / "factorial_loco_105.csv")

    fig = plt.figure(figsize=(7.2, 5.75))

    # --- Panel a: C3 collapse of fire-station utilization (clean zero-overlap labels!) ---
    ax_a = fig.add_axes([0.085, 0.57, 0.40, 0.34])
    ptag(ax_a, "a", "Capacity-ratio collapse of station utilization", x_off=-0.16, y_off=1.055)
    syn = df128[~df128["is_real_city"]]
    real = df128[df128["is_real_city"]]
    ax_a.scatter(syn["contagion_c3"], syn["delta_rho_rel"], s=7.5, color=SLATE, alpha=0.35, lw=0, label="120 synthetic nets (720 states)", zorder=2)
    ax_a.scatter(real["contagion_c3"], real["delta_rho_rel"], s=14, color=VERMILION, alpha=0.88, ec="white", lw=0.25, label="8 real-city models (48 states)", zorder=4)
    p = d4["atlas_fit"]["hill_rho_f"]
    c50, h = float(p["c50"]), float(p["h"])
    c_inf = c50 * ((h - 1.0) / (h + 1.0)) ** (1.0 / h)
    c_real_max = float(real["contagion_c3"].max())
    xx = np.linspace(0.002, 0.62, 300)
    yy = (xx ** h) / (c50 ** h + xx ** h)
    ax_a.plot(xx, yy, color=INK, lw=1.25, zorder=5, label=f"Hill fit (c50={c50:.2f}, h={h:.2f})")
    ax_a.axvline(c_inf, color=TEAL, ls="--", lw=0.75, zorder=3)
    ax_a.axvline(c_real_max, color=VERMILION, ls=":", lw=0.75, zorder=3)
    y_inf = (c_inf ** h) / (c50 ** h + c_inf ** h)
    ax_a.scatter([c_inf], [y_inf], s=26, facecolor="white", edgecolor=TEAL, linewidth=1.1, zorder=6)
    ax_a.text(c_inf + 0.008, 0.67, f"Maximum slope\nC3 = {c_inf:.2f}", fontsize=4.7, color=TEAL, va="top")
    ax_a.text(c_real_max + 0.008, 0.81, f"Real-city max\nC3 = {c_real_max:.2f}", fontsize=4.7, color=VERMILION, va="top")
    ax_a.text(0.97, 0.06, f"Mean-field fit R² = {p['R2']:.3f}\nReal-city sim. OOS R² = 0.672",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=4.7, color=INK,
              bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.8))
    ax_a.set(xlim=(-0.01, 0.60), ylim=(-0.02, 0.89), xlabel="Capacity ratio $C_3$ (FR load / fire headroom)", ylabel="Normalized fire occupancy rise")
    ax_a.grid(color=GUIDE, lw=0.45, zorder=0)
    ax_a.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=4.5, loc="upper left", handletextpad=0.25)

    # --- Panel b: Horizontal dumbbell comparison (Static C1 vs Dynamic C3, 3 decimals) ---
    ax_b = fig.add_axes([0.655, 0.57, 0.305, 0.34])
    ptag(ax_b, "b", "Model fit and out-of-sample performance", x_off=-0.38, y_off=1.055)
    cats = [
        ("Occupancy\nIn-sample mean-field", "occupancy", "all HMF", "all HMF"),
        ("Occupancy\nHeld-out city sim.", "occupancy", "synthetic DES", "real DES"),
        ("Fire >6 min\nIn-sample mean-field", "tail", "all HMF", "all HMF"),
        ("Fire >6 min\nHeld-out city sim.", "tail", "synthetic DES", "real DES"),
    ]
    yb = np.arange(len(cats))
    r_c1, r_c3 = [], []
    for _, out, ft, te in cats:
        r_c1.append(float(df_at[(df_at["outcome"] == out) & (df_at["var"] == "C1") & (df_at["fit"] == ft) & (df_at["test"] == te)]["r2"].iloc[0]))
        r_c3.append(float(df_at[(df_at["outcome"] == out) & (df_at["var"] == "C3") & (df_at["fit"] == ft) & (df_at["test"] == te)]["r2"].iloc[0]))
    ax_b.axvline(0, color=MUTED, ls="--", lw=0.55, zorder=1)
    ax_b.axhline(1.5, color=GUIDE, lw=0.75, zorder=0)
    for yi, (v1, v3) in enumerate(zip(r_c1, r_c3)):
        ax_b.plot([v1, v3], [yi, yi], color=COAST, lw=1.6, zorder=2)
        ax_b.scatter([v1], [yi], s=24, fc="white", ec=MIDNIGHT, lw=0.95, zorder=4,
                     label="Static $C_1$ (no waiting)" if yi == 0 else "")
        ax_b.scatter([v3], [yi], s=26, marker="D", fc=TEAL, ec="white", lw=0.35, zorder=5,
                     label="Dynamic $C_3$" if yi == 0 else "")
        lo_x, hi_x = min(v1, v3), max(v1, v3)
        if v1 <= v3:
            ax_b.text(lo_x - 0.045, yi, f"{v1:.3f}".replace("-", "−"), ha="right", va="center", fontsize=4.5, color=MUTED)
            ax_b.text(hi_x + 0.045, yi, f"{v3:.3f}".replace("-", "−"), ha="left", va="center", fontsize=4.5, color=TEAL)
        else:
            ax_b.text(hi_x + 0.045, yi, f"{v1:.3f}".replace("-", "−"), ha="left", va="center", fontsize=4.5, color=MUTED)
            ax_b.text(lo_x - 0.045, yi, f"{v3:.3f}".replace("-", "−"), ha="right", va="center", fontsize=4.5, color=TEAL)
    ax_b.set_yticks(yb, [c[0] for c in cats], fontsize=4.9)
    ax_b.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.invert_yaxis()
    ax_b.set(xlim=(-0.47, 1.24), ylim=(3.55, -0.65), xlabel="Coefficient of determination ($R^2$)")
    ax_b.grid(axis="x", color=GUIDE, lw=0.45, zorder=0)
    ax_b.legend(frameon=False, fontsize=4.5, loc="upper left", bbox_to_anchor=(-0.02, 1.01), ncol=2, handletextpad=0.2, columnspacing=0.6)

    # --- Panel c: Hospital x Medical Demand factorial (ED ON minus ED OFF, late6 pp) ---
    ax_c = fig.add_axes([0.085, 0.095, 0.40, 0.34])
    ptag(ax_c, "c", "Added late fires from hospital load alone", x_off=-0.16, y_off=1.055)
    arms_c = [("Full", "Full FR"), ("FullNoLock", "Full\n(no lock)"), ("PartialRes", "Partial\n+ res."), ("SCOR", "Coupled-\nSCOR")]
    xc = np.arange(len(arms_c))
    ax_c.axhline(0, color=MUTED, ls="--", lw=0.55)
    series_c = [
        (1.00, "all_8", -0.22, "o", SLATE, "1.00× demand (8 cities)"),
        (1.05, "all_8", 0.00, "s", VERMILION, "1.05× demand (8 cities)"),
        (1.05, "excl_LA", +0.22, "^", TEAL, "1.05× demand (excl. LA)"),
    ]
    for ml, sc, dx, mk, col, lbl in series_c:
        sub = df_fac[(df_fac["outcome"] == "late6") & (df_fac["medical_load"] == ml) & (df_fac["scope"] == sc)].set_index("contrast")
        for xi, (ak, _) in enumerate(arms_c):
            r = sub.loc[ak]
            b, lo, hi = float(r["mean"]), float(r["lo95"]), float(r["hi95"])
            ax_c.errorbar(xi + dx, b, yerr=[[b - lo], [hi - b]], fmt=mk, ms=3.8, color=col,
                          ecolor=col, elinewidth=0.95, capsize=1.8, label=lbl if xi == 0 else "", zorder=4)
    ax_c.set_xticks(xc, [a[1] for a in arms_c], fontsize=5.3)
    ax_c.set(xlim=(-0.55, 3.55), ylim=(-0.45, 1.05), ylabel="Hospital-load shift, >6 min (pp)")
    ax_c.grid(axis="y", color=GUIDE, lw=0.45)
    ax_c.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=4.5, loc="upper right", handletextpad=0.25)
    ax_c.text(0.03, 0.05, "Full − SCOR:\n1.00× (8 cities): +0.010 [−0.143, 0.162]\n1.05× (8 cities): +0.539 [0.245, 0.834]\n1.05× (excl. LA): +0.226 [−0.023, 0.474]",
              transform=ax_c.transAxes, fontsize=4.2, color=INK, va="bottom")

    # --- Panel d: UNCLIPPED real-city trajectories (LA 82.7% visible!) ---
    ax_d = fig.add_axes([0.59, 0.095, 0.37, 0.34])
    ptag(ax_d, "d", "Full-range 8-city stress trajectories (1.0× to 2.2×)", x_off=-0.16, y_off=1.055)
    ax_d.axvline(1.0, color=MUTED, ls=":", lw=0.7)
    other_labelled = False
    for net, sub in real.groupby("network_id"):
        sub = sub.sort_values("rho_ed")
        is_la = "los" in net.lower()
        is_sf = "san" in net.lower()
        if is_la:
            ax_d.plot(sub["rho_ed"], sub["des_gt6m_full_pct"], color=VERMILION, lw=1.25, zorder=4)
            ax_d.plot(sub["rho_ed"], sub["des_gt6m_scor_pct"], color=TEAL, lw=1.1, ls="--", zorder=4)
            ax_d.text(min(1.515, float(sub["rho_ed"].iloc[-1]) + 0.015), float(sub["des_gt6m_full_pct"].iloc[-1]),
                      f"LA Full\n{float(sub['des_gt6m_full_pct'].iloc[-1]):.1f}%", fontsize=4.3, color=VERMILION, va="center")
            ax_d.text(min(1.515, float(sub["rho_ed"].iloc[-1]) + 0.015), float(sub["des_gt6m_scor_pct"].iloc[-1]) - 1.0,
                      f"LA SCOR\n{float(sub['des_gt6m_scor_pct'].iloc[-1]):.1f}%", fontsize=4.3, color=TEAL, va="center")
        elif is_sf:
            ax_d.plot(sub["rho_ed"], sub["des_gt6m_full_pct"], color=AMBER, lw=1.05, zorder=3)
            ax_d.text(min(1.515, float(sub["rho_ed"].iloc[-1]) + 0.015), float(sub["des_gt6m_full_pct"].iloc[-1]) + 1.0,
                      f"SF Full\n{float(sub['des_gt6m_full_pct'].iloc[-1]):.1f}%", fontsize=4.3, color=AMBER, va="center")
        else:
            ax_d.plot(sub["rho_ed"], sub["des_gt6m_full_pct"], color=COAST, lw=0.75, alpha=0.9, zorder=1,
                      label="Other 6 cities (Full FR)" if not other_labelled else "")
            other_labelled = True
    # 8-city means
    rm = real.groupby("ed_step")[["rho_ed", "des_gt6m_full_pct", "des_gt6m_scor_pct", "des_gt6m_sep_pct"]].mean().sort_values("rho_ed")
    ax_d.plot(rm["rho_ed"], rm["des_gt6m_full_pct"], "-o", ms=2.6, lw=1.35, color=INK, label="8-city mean: Full FR", zorder=5)
    ax_d.plot(rm["rho_ed"], rm["des_gt6m_scor_pct"], "-s", ms=2.4, lw=1.25, color=TEAL, label="8-city mean: SCOR", zorder=5)
    ax_d.plot(rm["rho_ed"], rm["des_gt6m_sep_pct"], ":^", ms=2.2, lw=1.0, color=SLATE, label="8-city mean: Separate", zorder=5)
    ax_d.text(1.015, 84.5, "$\\rho_{\\mathrm{ED}} = 1$", fontsize=4.4, color=MUTED, va="top")
    ax_d.set(xlim=(0.20, 1.78), ylim=(0, 88), xlabel="Offered hospital ED load $\\rho_{\\mathrm{ED}}$", ylabel="Late fire responses >6 min (%)")
    ax_d.grid(axis="y", color=GUIDE, lw=0.45)
    ax_d.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=4.3, loc="upper left", handletextpad=0.25)

    save_fig(fig, "Fig3_Capacity_And_Factorial")


def make_fig4() -> None:
    """Main Fig. 4 (a-e): 4-outcome fair policy comparison, clean SF maps (no duplicate rings!),
    US 227-station Centered occupancy gradient, and 3-part 7-city neighborhood equity decomposition."""
    set_science_rc()
    p4_pool = pd.read_csv(RES / "policy_4outcome_pooled.csv").set_index("arm")
    p4_city = pd.read_csv(RES / "policy_4outcome_by_city.csv")
    df_eq = pd.read_csv(RES / "equity_7city_decomp.csv")
    st = pd.read_csv(ORIG_RES / "step4_station_svi_shadow.csv")
    sfm = pd.read_csv(ORIG_RES / "step4_sf_tract_map.csv")
    d4 = json.loads((ORIG_RES / "step4_atlas_policies_summary.json").read_text())

    fig = plt.figure(figsize=(7.2, 6.95))

    # --- Panel a: 4-Outcome Cleveland dot-strip comparison (Fire >6m, ALS 1st, ALS Amb, BLS 1st) ---
    arm_list = [
        ("Separate", "Separate", SLATE, "o", True),
        ("Full", "Full FR", VERMILION, "o", False),
        ("PartialRes", "Partial FR + res.", AMBER, "^", False),
        ("SCOR", "Coupled-SCOR", TEAL, "s", False),
        ("Synergy", "SCOR + ED relief", MIDNIGHT, "D", False),
    ]
    panels_a = [
        ("late6", "Fire >6 min (%)", (21.5, 36.2), [24, 28, 32]),
        ("als_first", "ALS first unit (min)", (3.4, 10.6), [4, 6, 8]),
        ("als_amb", "ALS ambulance (min)", (5.4, 10.4), [6, 7, 8, 9]),
        ("bls_first", "BLS first unit (min)", (2.8, 25.0), [4, 8, 12, 16, 20]),
    ]
    for j, (colk, ttxt, xlim, xticks) in enumerate(panels_a):
        ax = fig.add_axes([0.16 + j * 0.205, 0.72, 0.18, 0.21])
        if j == 0:
            ptag(ax, "a", ttxt, x_off=-0.80, y_off=1.06)
        else:
            ax.set_title(ttxt, loc="left", pad=4.0, fontsize=6.2, fontweight="regular", color=INK)
        ax.axhspan(2.55, 3.45, color=TEAL_LT, alpha=0.55, zorder=0)
        for i, (ak, albl, col, mk, hollow) in enumerate(arm_list):
            v = float(p4_pool.loc[ak, colk])
            ax.axhline(i, color=GUIDE, lw=0.7, zorder=1)
            ax.scatter([v], [i], s=26, marker=mk, fc="white" if hollow else col, ec=col, lw=0.95 if hollow else 0.4, zorder=4)
            ax.text(xlim[1] - (xlim[1] - xlim[0]) * 0.02, i, f"{v:.2f}" if colk != "late6" else f"{v:.1f}%",
                    va="center", ha="right", fontsize=4.6, color=TEAL if ak == "SCOR" else INK, zorder=5)
        ax.set_yticks(range(len(arm_list)), [x[1] for x in arm_list] if j == 0 else [], fontsize=5.3)
        ax.set_xticks(xticks)
        ax.invert_yaxis()
        ax.set(xlim=xlim, ylim=(len(arm_list) - 0.35, -0.65))
        ax.grid(axis="x", color=GUIDE, lw=0.45, zorder=0)
    # Compact footnote comparing SCOR vs PartialRes
    fig.text(0.16, 0.684, "SCOR minus Partial + res. [95% CI]:  Fire >6 min −0.26 [−0.63, +0.10] pp (LA +4.91 pp higher under SCOR)  ·  ALS first +0.18 min  ·  ALS amb. +0.02 min  ·  BLS first −2.53 [−3.76, −1.31] min.",
             fontsize=4.35, color=MUTED, va="center", linespacing=1.25)

    # --- Panels b & c: Clean Pure-White SF Peninsula Choropleths (NO redundant ocean donut rings!) ---
    sf_gj = gpd.read_file(GEO_DIR / "sf_census_tracts_2020.geojson")
    sf_gj["GEOID"] = sf_gj["GEOID"].astype(str).str.strip().str.zfill(11)
    sfm = sfm.copy()
    sfm["geoid"] = pd.to_numeric(sfm["geoid"], errors="coerce").fillna(0).astype(np.int64).astype(str).str.zfill(11)
    sf_m = sf_gj.merge(sfm, left_on="GEOID", right_on="geoid", how="left")
    offshore_drop = {"06075990100", "06075990200", "06075980401", "06075017903"}
    sf_land = sf_m[~sf_m["GEOID"].isin(offshore_drop)].copy()
    sf_st = st[st["city"] == "San Francisco"]
    cmap_svi = LinearSegmentedColormap.from_list("svi_warm", [(0.0, "#FBF7F0"), (0.35, "#E4B883"), (0.70, "#C4573D"), (1.0, "#7E1F16")])
    cmap_rho = LinearSegmentedColormap.from_list("rho_teal", [(0.0, "#F6F9F9"), (0.18, "#C4DFDF"), (0.45, "#4E9899"), (0.75, "#195D60"), (1.0, "#0D3035")])
    vmax_rho = float(max(0.38, np.nanpercentile(sf_m["station_rho_f"], 97)))
    sf_pop = sf_m.dropna(subset=["svi"]).copy()
    sf_pop["q"] = pd.qcut(sf_pop["svi"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    d_q1 = float(sf_pop.loc[sf_pop["q"] == "Q1", "dist_station_km"].mean())
    d_q4 = float(sf_pop.loc[sf_pop["q"] == "Q4", "dist_station_km"].mean())
    r_q1 = float(sf_pop.loc[sf_pop["q"] == "Q1", "station_rho_f"].mean())
    r_q4 = float(sf_pop.loc[sf_pop["q"] == "Q4", "station_rho_f"].mean())

    for idx, (col, cmap, vmax_v, cbar_lbl, ttxt, note_txt, cpos) in enumerate([
        ("svi", cmap_svi, 1.0, "CDC SVI 2022 percentile", "San Francisco CDC SVI",
         f"Q4 dist: {d_q4:.2f} km\nQ1 dist: {d_q1:.2f} km", [0.09, 0.375, 0.33, 0.011]),
        ("station_rho_f", cmap_rho, vmax_rho, "Primary station occupancy $\\rho_f$", "Fire-station occupancy $\\rho_f$",
         f"Q4 occ: {r_q4*100:.1f}%\nQ1 occ: {r_q1*100:.1f}%\n{r_q4/r_q1:.2f}-fold, P = 0.010", [0.57, 0.375, 0.33, 0.011]),
    ]):
        ax = fig.add_axes([0.04 + idx * 0.48, 0.405, 0.43, 0.24])
        sf_land.plot(column=col, cmap=cmap, vmin=0, vmax=vmax_v, linewidth=0.20, edgecolor="white",
                     missing_kwds={"color": PARK_STONE}, legend=False, ax=ax)
        ax.text(0.02, 0.90, note_txt, transform=ax.transAxes, fontsize=4.8, color=INK, va="top", ha="left",
                bbox=dict(fc="white", ec=COAST, lw=0.35, alpha=0.92, pad=2.0))
        if idx == 1:
            ax.scatter(sf_st["lon"], sf_st["lat"], s=11, color=AMBER, ec="white", lw=0.4, zorder=5, label="45 fire stations")
            ax.annotate("Tenderloin / SoMa", (-122.411, 37.783), xytext=(-122.444, 37.810),
                        fontsize=4.9, color=INK, ha="center", arrowprops=dict(arrowstyle="->", lw=0.55, color=INK))
            ax.plot([-122.515, -122.515 + 0.0226], [37.716, 37.716], color=INK, lw=1.1)
            ax.text(-122.5037, 37.721, "2 km", ha="center", fontsize=4.7, color=INK)
            ax.legend(frameon=False, loc="lower right", fontsize=4.8, handletextpad=0.2)
        ax.set(xlim=(-122.535, -122.352), ylim=(37.706, 37.818), xlabel="", ylabel="")
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.set_aspect(1.0 / math.cos(math.radians(37.76)))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.0, 1.02, chr(ord("b") + idx), transform=ax.transAxes, fontsize=8.4, fontweight="regular", color=INK)
        ax.text(0.06, 1.02, ttxt, transform=ax.transAxes, fontsize=6.8, fontweight="regular", color=INK)
        cb_ax = fig.add_axes(cpos)
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=colors.Normalize(0, vmax_v)), cax=cb_ax, orientation="horizontal")
        cb.set_label(cbar_lbl, fontsize=5.3)
        cb.ax.tick_params(labelsize=5.0)

    # --- Panel d: US 227-station Centered occupancy gradient (US spelling!) ---
    ax_d = fig.add_axes([0.085, 0.075, 0.275, 0.23])
    ptag(ax_d, "d", "US station occupancy (N = 227)", x_off=-0.23, y_off=1.06)
    us = st[st["city"] != "Edmonton"].copy()
    us["rho_c"] = us["station_rho_f"] - us.groupby("city")["station_rho_f"].transform("mean")
    us["q"] = pd.qcut(us["svi"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    r_rho, _ = stats.pearsonr(us["svi"], us["rho_c"])
    svi_res = d4["us_7city_svi_deserts"]
    ax_d.axhline(0, color=MUTED, ls="--", lw=0.5)
    rng = np.random.default_rng(7)
    qcols = [MIDNIGHT, SLATE, AMBER, VERMILION]
    for i, ql in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        vals = us.loc[us["q"] == ql, "rho_c"].to_numpy()
        half_violin(ax_d, vals, i + 0.06, "right", qcols[i], width=0.28, alpha=0.25)
        ax_d.scatter(i - 0.14 + rng.uniform(-0.08, 0.08, size=len(vals)), vals, s=6, color=qcols[i], alpha=0.35, lw=0)
        mu, se = vals.mean(), vals.std(ddof=1) / math.sqrt(len(vals))
        ax_d.errorbar([i - 0.03], [mu], yerr=[1.96 * se], fmt="D", ms=3.6, color=qcols[i], mec="white", mew=0.4, ecolor=qcols[i], elinewidth=1.1, capsize=2.0, zorder=5)
    ax_d.set_xticks(range(4), ["Q1\nLow", "Q2", "Q3", "Q4\nHigh"], fontsize=5.3)
    ax_d.set(xlim=(-0.45, 3.55), ylim=(-0.10, 0.255), ylabel="Centered occupancy $\\Delta\\rho_f$")
    ax_d.text(0.03, 0.96, f"$\\rho_f$: $r = {r_rho:+.2f}$, $P_{{\\mathrm{{perm}}}} = 10^{{-4}}$\n$\\Pi_f$: $r = {svi_res['within_city_pearson_r']:+.2f}$, $P_{{\\mathrm{{adj}}}} = {svi_res['demand_adjusted_svi_p']:.2f}$",
              transform=ax_d.transAxes, fontsize=4.5, color=INK, va="top")

    # --- Panel e: Horizontal paired dumbbells for 7-city Q4 vs Q1 equity (zero overlap on -2.4!) ---
    ax_e1 = fig.add_axes([0.465, 0.075, 0.22, 0.23])
    ptag(ax_e1, "e", "7-city Q4 vs Q1: late fires (%)", x_off=-0.26, y_off=1.06)
    ax_e2 = fig.add_axes([0.745, 0.075, 0.22, 0.23])
    ax_e2.set_title("Change in late fires (pp)", loc="left", pad=4.0, fontsize=6.2, fontweight="regular", color=INK)

    em = df_eq.drop(columns=["city"]).mean()
    y_abs = np.arange(4)
    q4_abs = [em["q4_sep_f6"], em["q4_full_f6"], em["q4_pres_f6"], em["q4_scor_f6"]]
    q1_abs = [em["q1_sep_f6"], em["q1_full_f6"], em["q1_pres_f6"], em["q1_scor_f6"]]
    for yi, (v4, v1) in enumerate(zip(q4_abs, q1_abs)):
        ax_e1.plot([v4, v1], [yi, yi], color=COAST, lw=1.6, zorder=2)
        ax_e1.scatter([v4], [yi], s=24, marker="o", fc=VERMILION, ec="white", lw=0.35, zorder=4,
                      label="Q4 (high vuln.)" if yi == 0 else "")
        ax_e1.scatter([v1], [yi], s=22, marker="s", fc=MIDNIGHT, ec="white", lw=0.35, zorder=4,
                      label="Q1 (low vuln.)" if yi == 0 else "")
        ax_e1.text(v4 - 1.2, yi, f"{v4:.1f}", ha="right", va="center", fontsize=4.4, color=VERMILION)
        ax_e1.text(v1 + 1.2, yi, f"{v1:.1f}", ha="left", va="center", fontsize=4.4, color=MIDNIGHT)
    ax_e1.set_yticks(y_abs, ["Separate", "Full", "Part. + res.", "SCOR"], fontsize=5.0)
    ax_e1.set_xticks([10, 20, 30, 40])
    ax_e1.invert_yaxis()
    ax_e1.set(xlim=(7.5, 47.0), ylim=(3.55, -0.75), xlabel="Arrivals over 6 min (%)")
    ax_e1.grid(axis="x", color=GUIDE, lw=0.45, zorder=0)
    ax_e1.legend(frameon=False, fontsize=4.3, loc="upper center", bbox_to_anchor=(0.48, 1.03), ncol=2, handletextpad=0.2, columnspacing=0.6)

    # Right subpanel: horizontal paired dumbbells (SCOR - Full placed clearly off x=0 dashed line!)
    y_d = np.arange(3)
    q4_dl = [em["q4_full_minus_sep"], em["q4_scor_minus_sep"], em["q4_scor_minus_full"]]
    q1_dl = [em["q1_full_minus_sep"], em["q1_scor_minus_sep"], em["q1_scor_minus_full"]]
    ax_e2.axvline(0, color=MUTED, ls="--", lw=0.55, zorder=1)
    for yi, (v4, v1) in enumerate(zip(q4_dl, q1_dl)):
        ax_e2.plot([v4, v1], [yi, yi], color=COAST, lw=1.6, zorder=2)
        ax_e2.scatter([v4], [yi], s=24, marker="o", fc=VERMILION, ec="white", lw=0.35, zorder=4)
        ax_e2.scatter([v1], [yi], s=22, marker="s", fc=MIDNIGHT, ec="white", lw=0.35, zorder=4)
        s4 = f"{v4:+.1f}".replace("-", "−")
        s1 = f"{v1:+.1f}".replace("-", "−")
        if yi < 2:
            ax_e2.text(v4 + 0.45, yi, s4, ha="left", va="center", fontsize=4.4, color=VERMILION)
            ax_e2.text(v1 - 0.45, yi, s1, ha="right", va="center", fontsize=4.4, color=MIDNIGHT)
        else:
            # Place -3.6 left of dot and -2.4 cleanly ABOVE square (far from x=0 dashed line!)
            ax_e2.text(v4 - 0.45, yi, s4, ha="right", va="center", fontsize=4.4, color=VERMILION)
            ax_e2.text(v1, yi - 0.30, s1, ha="center", va="bottom", fontsize=4.4, color=MIDNIGHT)
    ax_e2.set_yticks(y_d, ["Full − Sep.", "SCOR − Sep.", "SCOR − Full"], fontsize=5.0)
    ax_e2.set_xticks([-5, 0, 5, 10])
    ax_e2.invert_yaxis()
    ax_e2.set(xlim=(-6.8, 12.6), ylim=(2.55, -0.65), xlabel="Change in fire >6 min (pp)")
    ax_e2.grid(axis="x", color=GUIDE, lw=0.45, zorder=0)

    save_fig(fig, "Fig4_Policy_Tradeoffs_Equity")


def make_supp_figs() -> None:
    """Supplementary Figs. S1–S8 (updated, regular-weight labels, American English, verified data)."""
    set_science_rc()
    mc = json.loads((ORIG_RES / "fig_microdata_cache.json").read_text())
    d2 = json.loads((ORIG_RES / "step2_causality_summary.json").read_text())
    df128 = pd.read_csv(ORIG_RES / "step4_128network_atlas.csv")
    dfp = pd.read_csv(ORIG_RES / "step4_8city_policies.csv")
    dfc = pd.read_csv(ORIG_RES / "step4_8city_celf.csv")
    d4 = json.loads((ORIG_RES / "step4_atlas_policies_summary.json").read_text())
    st = pd.read_csv(ORIG_RES / "step4_station_svi_shadow.csv")
    lafd = json.loads((RES / "lafd_fullfile_verified.json").read_text())
    edm = json.loads((RES / "edmonton_benchmark_verified.json").read_text())
    df_hold = pd.read_csv(RES / "atlas_ref/holdout.csv")
    df_cad = pd.read_csv(ORIG_RES / "step3b_station_occ_validation.csv")
    s3b = json.loads((ORIG_RES / "step3b_6city_tail_and_occ_audit.json").read_text())
    df_6c = pd.read_csv(RES / "six_city_13lag_full.csv")
    df_cr = pd.read_csv(ORIG_RES / "step6_sf_crisis_10days.csv")
    s6 = json.loads((ORIG_RES / "step6_robustness_crisis_summary.json").read_text())
    df_6p = pd.read_csv(RES / "six_city_pooled_13lag.csv")

    # --- Fig. S1: Eight-city North America cohort + SF turnaround KDE + SF gap KDE ---
    fig = plt.figure(figsize=(7.2, 3.25))
    ax = fig.add_axes([0.02, 0.08, 0.54, 0.82])
    ax.text(0.01, 1.02, "a", transform=ax.transAxes, fontsize=8.4, fontweight="regular", color=INK)
    ax.text(0.05, 1.02, "Eight-city North American dispatch cohort", transform=ax.transAxes, fontsize=6.8, fontweight="regular", color=INK)
    land = gpd.read_file(BASEMAP_SHP)
    land.cx[-148:-58, 19:62].plot(ax=ax, color=PARCHMENT, edgecolor=COAST, linewidth=0.38)
    pts = [
        ("San Francisco\n1.43M (turnaround + unit ID)", -122.42, 37.77, 1.43, MIDNIGHT, (-115.0, 41.2)),
        ("Los Angeles\n9.22M (full-file pairs)", -118.24, 34.05, 9.22, VERMILION, (-123.5, 29.0)),
        ("Edmonton\n976k (event duration)", -113.49, 53.54, 0.98, TEAL, (-104.0, 52.8)),
        ("Cincinnati\n291k (hourly panel)", -84.51, 39.10, 0.29, AMBER, (-88.0, 30.8)),
        ("CT 4 cities\n408k (hourly panel)", -72.92, 41.45, 0.41, SLATE, (-77.0, 46.8)),
    ]
    for lbl, lon, lat, mrows, col, (lx, ly) in pts:
        sz = 20 + 18 * math.log10(mrows * 8 + 1)
        ax.scatter(lon, lat, s=sz, color=col, ec="white", lw=0.65, zorder=5)
        ax.plot([lon, lx], [lat, ly], color=SLATE, lw=0.45, zorder=4)
        ha_a = "right" if lx < lon else "left"
        ax.text(lx + (0.7 if ha_a == "left" else -0.7), ly, lbl, fontsize=4.7, color=INK, ha=ha_a, va="center")
    ax.set(xlim=(-142, -59), ylim=(22, 58), xlabel="", ylabel="")
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

    ax1 = fig.add_axes([0.62, 0.61, 0.34, 0.29])
    ptag(ax1, "b", "SF ambulance hospital turnaround", x_off=-0.16, y_off=1.06)
    ek = mc["sf_ed_kde"]
    xk, yk = np.array(ek["x"]), np.array(ek["density"])
    ax1.fill_between(xk, 0, yk, color=AMBER, alpha=0.22)
    ax1.fill_between(xk[xk >= ek["p90"]], 0, yk[xk >= ek["p90"]], color=VERMILION, alpha=0.30)
    ax1.plot(xk, yk, color=AMBER, lw=1.0)
    ax1.axvline(ek["mean"], color=INK, ls="--", lw=0.7)
    ax1.text(ek["mean"] + 2.5, yk.max() * 0.85, f"Mean {ek['mean']:.1f} min", fontsize=4.9, color=INK)
    ax1.text(ek["p90"] + 2.5, yk.max() * 0.45, f"P90 {ek['p90']:.1f} min", fontsize=4.8, color=VERMILION)
    ax1.set(xlim=(0, 120), ylim=(0, yk.max() * 1.15), yticks=[], xlabel="Hospital to available (min)")

    ax2 = fig.add_axes([0.62, 0.11, 0.34, 0.29])
    ptag(ax2, "c", "SF scene handoff gap (n = 199,296)", x_off=-0.16, y_off=1.06)
    sg = mc["sf_gap_kde"]
    xg, ysg = np.array(sg["x"]), np.array(sg["density"])
    ax2.axvline(0, color=MUTED, ls=":", lw=0.65)
    ax2.fill_between(xg, 0, ysg, color=MIDNIGHT, alpha=0.18)
    ax2.plot(xg, ysg, color=MIDNIGHT, lw=1.0, label="SF mean 3.42 min (73.5% >30 s)")
    ax2.axvline(lafd["paired_all_gap_mean_min"], color=VERMILION, ls="--", lw=0.85, label=f"LA full-file mean {lafd['paired_all_gap_mean_min']:.2f} min")
    ax2.set(xlim=(-5, 22), ylim=(0, ysg.max() * 1.22), yticks=[], xlabel="Ambulance minus fire arrival (min)")
    ax2.legend(frameon=False, fontsize=4.5, loc="upper right")
    save_fig(fig, "Fig_S1_Cohort_Overview")

    # --- Fig. S2: Conditional hold-out vs naive prior-year persistence + CAD occupancy ---
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.40})
    y = np.arange(len(df_hold))
    ptag(axes[0], "a", "6-city fire >6 min: model vs prior year", x_off=-0.30)
    for i, r in df_hold.iterrows():
        axes[0].plot([r["obs_fire_gt6m_pct"], r["des_fire_gt6m_pct"]], [i - 0.12, i - 0.12], color=TEAL, alpha=0.4, lw=1.0)
        axes[0].plot([r["obs_fire_gt6m_pct"], r["prev_year_pct"]], [i + 0.12, i + 0.12], color=AMBER, alpha=0.4, lw=1.0)
    axes[0].scatter(df_hold["obs_fire_gt6m_pct"], y, s=22, color=INK, ec="white", lw=0.4, zorder=5, label="Observed test yr")
    axes[0].scatter(df_hold["des_fire_gt6m_pct"], y - 0.12, s=20, marker="s", color=TEAL, ec="white", lw=0.35, label="Model (MAE 11.8 pp)")
    axes[0].scatter(df_hold["prev_year_pct"], y + 0.12, s=20, marker="^", color=AMBER, ec="white", lw=0.35, label="Prior yr (MAE 8.2 pp)")
    axes[0].set_yticks(y, df_hold["city"].tolist(), fontsize=5.3)
    axes[0].invert_yaxis()
    axes[0].set(xlim=(6, 79), xlabel="Fire >6 min (%)")
    axes[0].legend(frameon=False, fontsize=4.3, loc="lower right")

    ptag(axes[1], "b", "Absolute error by city (pp)", x_off=-0.18)
    w = 0.35
    axes[1].barh(y - w / 2, df_hold["model_err_pp"], height=w, color=TEAL, alpha=0.88, edgecolor="white", linewidth=0.55, label="Conditional DES")
    axes[1].barh(y + w / 2, df_hold["prev_year_err_pp"], height=w, color=AMBER, alpha=0.88, edgecolor="white", linewidth=0.55, label="Naive prior year")
    for i, r in df_hold.iterrows():
        axes[1].text(float(r["model_err_pp"]) + 0.5, i - w / 2, f"{float(r['model_err_pp']):.2f}", va="center", ha="left", fontsize=4.2, color=TEAL)
        axes[1].text(float(r["prev_year_err_pp"]) + 0.5, i + w / 2, f"{float(r['prev_year_err_pp']):.2f}", va="center", ha="left", fontsize=4.2, color="#8C5619")
    axes[1].set_yticks(y, [])
    axes[1].invert_yaxis()
    axes[1].set(xlim=(0, 33.5), xlabel="Absolute error (pp)")
    axes[1].text(0.97, 0.04, f"MAE: DES {df_hold['model_err_pp'].mean():.2f} pp\nPrior yr {df_hold['prev_year_err_pp'].mean():.2f} pp",
                 transform=axes[1].transAxes, ha="right", va="bottom", fontsize=4.15, color=MUTED)
    axes[1].legend(frameon=False, fontsize=4.3, loc="upper right", bbox_to_anchor=(0.99, 0.80))

    ptag(axes[2], "c", "Station occupancy: CAD vs model", x_off=-0.20)
    sub_eng = df_cad[(df_cad["city"] == "San Francisco") & (df_cad["validation_type"] == "direct_unit_level_engine")]
    sub_et = df_cad[(df_cad["city"] == "San Francisco") & (df_cad["validation_type"] == "direct_unit_level_et64")]
    sub_cin = df_cad[df_cad["city"] == "Cincinnati"]
    axes[2].scatter(sub_eng["emp_cad_rho_f"], sub_eng["des_rho_f"], s=15, color=TEAL, alpha=0.85, ec="white", lw=0.25, label="SF engine (42 stn, r = 0.93)")
    axes[2].scatter(sub_et["emp_cad_rho_f"], sub_et["des_rho_f"], s=12, fc="none", ec=VERMILION, lw=0.7, label="SF E/T (64 unit, r = 0.91)")
    axes[2].scatter(sub_cin["emp_cad_rho_f"], sub_cin["des_p0_rho_f"], s=12, color=MIDNIGHT, marker="^", alpha=0.8, label="Cinc. proxy (26 stn, r = 0.86)")
    xy_m = 0.34
    axes[2].plot([0, xy_m], [0, xy_m], color=MUTED, ls="--", lw=0.75, label="1:1 line")
    sl, ic, _, _, _ = stats.linregress(sub_eng["emp_cad_rho_f"], sub_eng["des_rho_f"])
    xx = np.linspace(0.01, float(sub_eng["emp_cad_rho_f"].max()), 50)
    axes[2].plot(xx, sl * xx + ic, color=TEAL, lw=0.95)
    axes[2].set(xlim=(0, xy_m), ylim=(0, xy_m), xlabel="Observed CAD occupancy", ylabel="DES station occupancy")
    axes[2].legend(frameon=False, fontsize=4.1, loc="lower right")
    save_fig(fig, "Fig_S2_Holdout_And_Occupancy")

    # --- Fig. S3: Complete 13-lag distributed-lag curves (6 US cities + Edmonton duration) ---
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.1), gridspec_kw={"hspace": 0.56, "wspace": 0.42})
    c_list = ["San Francisco", "Cincinnati", "New Haven", "Hartford", "Waterbury", "Bridgeport"]
    for i, ck in enumerate(c_list):
        ax = axes.flat[i]
        sub = df_6c[(df_6c["spec"] == "baseline") & (df_6c["city"] == ck)].sort_values("lag")
        ax.axhline(0, color=MUTED, ls="--", lw=0.45)
        ax.axvline(0, color=VERMILION, ls=":", lw=0.6)
        ax.fill_between(sub["lag"], sub["lo95"], sub["hi95"], color=MIDNIGHT, alpha=0.14)
        ax.plot(sub["lag"], sub["beta"], "-o", ms=1.9, lw=0.95, color=MIDNIGHT)
        wp = float(sub["pre_wald_p_6df"].iloc[0])
        l0 = float(sub.loc[sub["lag"] == 0, "beta"].iloc[0])
        ax.set_title(f"{ck} ({l0:+.2f} pp, pre P = {wp:.2f})", fontsize=4.7, loc="left", pad=3.5, fontweight="regular", color=INK)
        ax.text(-0.22, 1.05, chr(ord("a") + i), transform=ax.transAxes, fontsize=8.0, fontweight="regular", color=INK)
        if i in (0, 4):
            ax.set_ylabel("Fire >6 min (pp)")
        if i >= 4:
            ax.set_xlabel("Lag (h)")
        ax.set_xticks([-6, -3, 0, 3, 6])
    # Edmonton duration benchmark
    ax = axes.flat[6]
    ed_es = edm["event_study_med_surge_to_fire_dur_min"]
    elags = np.arange(-6, 7)
    eb = [ed_es["lags"][str(int(l))]["beta"] for l in elags]
    ese = [ed_es["lags"][str(int(l))]["se"] for l in elags]
    ax.axhline(0, color=MUTED, ls="--", lw=0.45)
    ax.fill_between(elags, np.array(eb) - 1.96 * np.array(ese), np.array(eb) + 1.96 * np.array(ese), color=TEAL, alpha=0.18)
    ax.plot(elags, eb, "-s", ms=1.9, lw=0.95, color=TEAL)
    ax.set_title("Edmonton duration (P = 0.94)", fontsize=5.2, loc="left", pad=3.5, fontweight="regular", color=TEAL)
    ax.text(-0.22, 1.05, "g", transform=ax.transAxes, fontsize=8.0, fontweight="regular", color=INK)
    ax.set_xlabel("Lag (h)"); ax.set_ylabel("Event duration (min)"); ax.set_xticks([-6, -3, 0, 3, 6])
    axes.flat[7].axis("off")
    axes.flat[7].text(0.05, 0.55, "All 13 lags (-6 to +6 h)\nestimated simultaneously\nwith no omitted lag -1.\n\nHour-of-week & year-month\nabsorbed; calendar-day\n(~24 h block) clustered SEs.\n\nEdmonton logs event\nduration (not arrival time).",
                      fontsize=4.9, color=MUTED, va="center", ha="left")
    save_fig(fig, "Fig_S3_SixCity_13Lag_Curves")

    # --- Fig. S4: 128-network residuals, 228-state NETWORK-LEVEL SC-HMF vs DES parity & speedup ---
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.42})
    p = d4["atlas_fit"]["hill_rho_f"]
    c50, h = float(p["c50"]), float(p["h"])
    df128["pred"] = (df128["contagion_c3"] ** h) / (c50 ** h + df128["contagion_c3"] ** h)
    df128["resid"] = df128["delta_rho_rel"] - df128["pred"]
    fams = ["Monocentric", "Polycentric", "Grid", "SmallWorld", "ScaleFree", "Sprawl", "Real_City"]
    flbls = ["Mono", "Poly", "Grid", "SW", "SF", "Sprawl", "Real"]
    data_r = [df128[df128["family"] == f]["resid"].to_numpy() for f in fams]
    ptag(axes[0], "a", "Hill-fit residuals (768 states)", x_off=-0.22)
    axes[0].axhline(0, color=MUTED, ls="--", lw=0.6)
    _bp_kw = {"tick_labels": flbls} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 9) else {"labels": flbls}
    axes[0].boxplot(data_r, showfliers=True, flierprops=dict(markersize=2.0, markeredgecolor=SLATE),
                    medianprops=dict(color=VERMILION, lw=1.0), boxprops=dict(lw=0.65, color=MIDNIGHT), **_bp_kw)
    axes[0].set_ylabel("Observed minus fit (rel. occ.)")
    axes[0].tick_params(axis="x", labelsize=4.5, rotation=0)

    ptag(axes[1], "b", "Network-level parity (228 states)", x_off=-0.22)
    sub_p = df128.dropna(subset=["des_rho_f_full"])
    axes[1].scatter(sub_p["rho_f_full"], sub_p["des_rho_f_full"], s=11, color=TEAL, alpha=0.72, ec="white", lw=0.2)
    mx = float(max(sub_p["rho_f_full"].max(), sub_p["des_rho_f_full"].max())) * 1.06
    axes[1].plot([0, mx], [0, mx], color=MUTED, ls="--", lw=0.75)
    r_par, _ = stats.pearsonr(sub_p["rho_f_full"], sub_p["des_rho_f_full"])
    axes[1].text(0.05, 0.94, f"r = {r_par:.3f}\n(aggregate network\noccupancy)", transform=axes[1].transAxes, va="top", fontsize=4.6, color=INK)
    axes[1].set(xlim=(0, mx), ylim=(0, mx), xlabel="SC-HMF network occ.", ylabel="DES network occ.")

    ptag(axes[2], "c", "Single-thread runtime (10-seed yr)", x_off=-0.22)
    sp_cities = ["Cincinnati\n(26 stn)", "San Francisco\n(45 stn)", "Los Angeles\n(106 stn)"]
    hmf_ms = [3.9, 13.4, 16.4]
    des_ms = [195.5, 586.6, 1637.3]
    xs = np.arange(3)
    axes[2].bar(xs - 0.18, hmf_ms, width=0.34, color=TEAL, edgecolor="white", linewidth=0.55, label="SC-HMF")
    axes[2].bar(xs + 0.18, des_ms, width=0.34, color=MIDNIGHT, edgecolor="white", linewidth=0.55, label="DES")
    axes[2].set_yscale("log")
    for xi, (hm, dm) in enumerate(zip(hmf_ms, des_ms)):
        axes[2].text(xi, dm * 1.25, f"{dm/hm:.0f}×", ha="center", va="bottom", fontsize=4.7, color=VERMILION)
    axes[2].set_xticks(xs, sp_cities, fontsize=4.9)
    axes[2].set(ylim=(1, 5000), ylabel="Wall time (ms, log scale)")
    axes[2].legend(frameon=False, fontsize=4.5, loc="upper left")
    save_fig(fig, "Fig_S4_Atlas_Residuals_Speedup")

    # --- Fig. S5: Submodular CELF rollout + SF top-50% station map + surge amplification ---
    fig = plt.figure(figsize=(7.2, 2.75))
    ax = fig.add_axes([0.075, 0.17, 0.27, 0.70])
    ptag(ax, "a", "Submodular CELF rollout", x_off=-0.22)
    for _, sub in dfc.groupby("city"):
        ax.plot(sub["pct_stations"], sub["cum_celf_share"] * 100.0, color=COAST, lw=0.75)
    cm = dfc.groupby("pct_stations")["cum_celf_share"].mean() * 100.0
    cq25 = dfc.groupby("pct_stations")["cum_celf_share"].quantile(0.25) * 100.0
    cq75 = dfc.groupby("pct_stations")["cum_celf_share"].quantile(0.75) * 100.0
    ax.fill_between(cm.index, cq25, cq75, color=MIDNIGHT, alpha=0.14)
    ax.plot(cm.index, cm.values, "-o", color=MIDNIGHT, lw=1.25, ms=2.6, mec="white", mew=0.3)
    ax.axvline(50, color=SLATE, ls=":", lw=0.7)
    ax.text(54, 60, f"50% stations:\n{float(cm.loc[50]):.1f}% mean\n(71.0–96.7%)", fontsize=4.6, color=MIDNIGHT)
    ax.set(xlim=(8, 102), ylim=(15, 105), xlabel="Stations equipped (%)", ylabel="Time-utility gain (%)")

    ax_m = fig.add_axes([0.39, 0.14, 0.22, 0.75])
    ptag(ax_m, "b", "SF CELF top-50% stations", x_off=-0.06, y_off=1.03)
    sf_gj = gpd.read_file(GEO_DIR / "sf_census_tracts_2020.geojson")
    sf_gj["GEOID"] = sf_gj["GEOID"].astype(str).str.strip().str.zfill(11)
    sf_land = sf_gj[~sf_gj["GEOID"].isin({"06075990100", "06075990200", "06075980401", "06075017903"})]
    sf_land.plot(ax=ax_m, color=PARCHMENT, edgecolor="white", linewidth=0.2)
    celf_d = mc["sf_celf"]
    top_set = set(celf_d["top50_indices"])
    slat, slon = np.array(celf_d["station_lat"]), np.array(celf_d["station_lon"])
    oth = [i for i in range(len(slat)) if i not in top_set]
    top = list(celf_d["top50_indices"])
    ax_m.scatter(slon[oth], slat[oth], s=13, color="white", ec=SLATE, lw=0.65, label="23 deferred")
    ax_m.scatter(slon[top], slat[top], s=21, color=TEAL, ec="white", lw=0.4, label="22 CELF top-50%")
    ax_m.set(xlim=(-122.52, -122.352), ylim=(37.69, 37.813), xlabel="", ylabel="")
    ax_m.set_xlabel(""); ax_m.set_ylabel("")
    ax_m.set_aspect(1.0 / math.cos(math.radians(37.76)))
    ax_m.set_xticks([]); ax_m.set_yticks([])
    for sp in ax_m.spines.values(): sp.set_visible(False)
    ax_m.legend(frameon=False, fontsize=4.6, loc="lower right")

    ax_r = fig.add_axes([0.70, 0.17, 0.27, 0.70])
    ptag(ax_r, "c", "Surge amplification (+min)", x_off=-0.30)
    sec_arms = [("Separate (P0)", "Separate"), ("ED relief + P0", "ED relief"), ("+20% Amb + P0", "+20% amb."), ("Coupled-SCOR ($0 HW)", "SCOR"), ("Synergy (SCOR + ED)", "Synergy")]
    ba = dfp[dfp["regime"] == "Baseline"].groupby("arm")["als_first_resp_min"].mean()
    sa = dfp[dfp["regime"] == "ED_Surge"].groupby("arm")["als_first_resp_min"].mean()
    for i, (ak, lbl) in enumerate(sec_arms):
        vb, vs = float(ba.loc[ak]), float(sa.loc[ak])
        dv = vs - vb
        col = VERMILION if dv >= 1.0 else TEAL
        ax_r.plot([vb, vs], [i, i], color=COAST, lw=1.4)
        ax_r.scatter([vb], [i], s=22, fc="white", ec=MIDNIGHT, lw=0.85, zorder=4)
        ax_r.scatter([vs], [i], s=24, fc=col, ec="white", lw=0.35, zorder=5)
        ax_r.text(12.2, i, f"+{dv:.2f}", va="center", ha="right", fontsize=4.8, color=col)
    ax_r.set_yticks(range(len(sec_arms)), [x[1] for x in sec_arms], fontsize=5.1)
    ax_r.invert_yaxis()
    ax_r.set(xlim=(2.5, 12.6), xlabel="ALS first arrival (min)")
    save_fig(fig, "Fig_S5_CELF_And_SurgeAmp")

    # --- Fig. S6: SCOR hyperparameter grid, alpha sweep & sub-30% Pareto frontier ---
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.42})
    hp = pd.DataFrame(d4["sensitivity"]["hyperparam_5x5"])
    piv = hp.pivot(index="scor_local_alpha", columns="scor_shadow_scale", values="fire_gt6m_pct")
    ptag(axes[0], "a", "SF shadow-price 5x5 grid", x_off=-0.22)
    axes[0].imshow(piv.to_numpy(), cmap="YlOrRd", aspect="auto", vmin=32.5, vmax=37.5)
    axes[0].set_xticks(range(len(piv.columns)), [f"{x:.3f}" for x in piv.columns], fontsize=4.3, rotation=0)
    axes[0].set_yticks(range(len(piv.index)), [f"{x:.1f}" for x in piv.index], fontsize=4.8)
    axes[0].set(xlabel="Shadow scale", ylabel="Local feedback $\\alpha_{\\mathrm{loc}}$")
    for r_i in range(piv.shape[0]):
        for c_i in range(piv.shape[1]):
            val = float(piv.iloc[r_i, c_i])
            axes[0].text(c_i, r_i, f"{val:.1f}", ha="center", va="center", fontsize=4.2,
                         color="white" if val >= 35.9 else INK)

    al = pd.DataFrame(d4["sensitivity"]["clinical_alpha_sweep"])
    ptag(axes[1], "b", "Clinical decay α sweep (SF)", x_off=-0.22)
    for arm_key, mk, col, lbl, ls in [
        ("Coupled-SCOR", "D", TEAL, "SCOR", "-"),
        ("Full FR", "o", VERMILION, "Full FR", "-"),
        ("Separate", "^", SLATE, "Separate", "--"),
    ]:
        sa = al[al["arm"].str.contains(arm_key.split()[0], case=False, na=False)].sort_values("alpha_als_per_min")
        if len(sa) > 0:
            axes[1].plot(sa["alpha_als_per_min"], sa["als_survival"], f"{ls}{mk}", ms=2.6, color=col, label=lbl)
    axes[1].set(xlabel="ALS decay $\\alpha$ ($\\mathrm{min}^{-1}$)", ylabel="Mean time utility")
    axes[1].legend(frameon=False, fontsize=4.5, loc="upper right")

    ptag(axes[2], "c", "ED surge Pareto frontier", x_off=-0.22)
    fr = pd.read_csv(ORIG_RES / "step4_scor_ablation_frontier.csv")
    fr_m = fr.groupby(["controller", "scor_shadow_scale"], as_index=False)[["fire_gt6m_pct", "als_survival"]].mean()
    for arm_n, col, mk in [("Full FR (P2)", VERMILION, "o"), ("Partial FR + Res2", AMBER, "^"), ("Coupled-SCOR ($0 HW)", TEAL, "D")]:
        row = dfp[(dfp["regime"] == "ED_Surge") & (dfp["arm"] == arm_n)]
        axes[2].scatter([row["fire_gt6m_pct"].mean()], [row["als_survival"].mean()], s=28, color=col, marker=mk, ec="white", lw=0.4, label=arm_n.replace(" ($0 HW)", ""), zorder=5)
    axes[2].scatter(fr_m["fire_gt6m_pct"], fr_m["als_survival"], s=10, color=SLATE, alpha=0.5, label="Ablation sweep")
    axes[2].set(xlabel="Fire >6 min (%)", ylabel="Mean ALS time utility")
    axes[2].legend(frameon=False, fontsize=4.2, loc="lower left")
    save_fig(fig, "Fig_S6_SCOR_Sensitivity_Pareto")

    # --- Fig. S7: 227-station SVI occupancy & shadow-price scatters + DES perturbation ---
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), gridspec_kw={"wspace": 0.40})
    us = st[st["city"] != "Edmonton"].copy()
    us["rho_c"] = us["station_rho_f"] - us.groupby("city")["station_rho_f"].transform("mean")
    us["pi_c"] = us["shadow_pi_f"] - us.groupby("city")["shadow_pi_f"].transform("mean")
    ptag(axes[0], "a", "Centered occupancy vs SVI", x_off=-0.22)
    axes[0].scatter(us["svi"], us["rho_c"], s=7.5, color=VERMILION, alpha=0.45, lw=0)
    sl, ic, rv, _, _ = stats.linregress(us["svi"], us["rho_c"])
    xx = np.linspace(0, 1, 50)
    axes[0].plot(xx, sl * xx + ic, color=INK, lw=1.0)
    axes[0].text(0.05, 0.94, f"$r = {rv:+.2f}$\n$P_{{\\mathrm{{perm}}}} = 10^{{-4}}$", transform=axes[0].transAxes, va="top", fontsize=4.6)
    axes[0].set(xlabel="2022 CDC SVI", ylabel="Centered occupancy $\\Delta\\rho_f$")

    ptag(axes[1], "b", "Centered shadow price vs SVI", x_off=-0.22)
    axes[1].scatter(us["svi"], us["pi_c"], s=7.5, color=MIDNIGHT, alpha=0.45, lw=0)
    sl2, ic2, rv2, _, _ = stats.linregress(us["svi"], us["pi_c"])
    axes[1].plot(xx, sl2 * xx + ic2, color=INK, lw=1.0)
    svi_res = d4["us_7city_svi_deserts"]
    axes[1].text(0.05, 0.94, f"$r = {svi_res['within_city_pearson_r']:+.2f}$\n$P_{{\\mathrm{{adj}}}} = {svi_res['demand_adjusted_svi_p']:.2f}$", transform=axes[1].transAxes, va="top", fontsize=4.6)
    axes[1].set(xlabel="2022 CDC SVI", ylabel="Centered shadow price $\\Delta\\Pi_f$")

    ptag(axes[2], "c", "SF analytical vs DES perturbation", x_off=-0.22)
    spv = pd.read_csv(ORIG_RES / "shadow_price_des_validation.csv")
    xcol = "hmf_full_pi_f"
    ycol = "des_pi_gt6m_mean"
    axes[2].scatter(spv[xcol], spv[ycol], s=14, color=TEAL, alpha=0.82, ec="white", lw=0.25)
    mv = float(max(spv[xcol].max(), spv[ycol].max())) * 1.1
    axes[2].plot([0, mv], [0, mv], color=MUTED, ls="--", lw=0.75)
    r_sp, _ = stats.pearsonr(spv[xcol], spv[ycol])
    axes[2].text(0.05, 0.94, f"r = {r_sp:.3f}\n45 SF stations", transform=axes[2].transAxes, va="top", fontsize=4.6)
    axes[2].set(xlabel="Analytical shadow price", ylabel="Paired DES shadow price")
    save_fig(fig, "Fig_S7_SVI_Shadow_Perturbation")

    # --- Fig. S8: Weather/holiday robustness, lead checks & parameterized high-load SF daily scenarios ---
    fig = plt.figure(figsize=(7.2, 2.8))
    ax_a = fig.add_axes([0.15, 0.17, 0.24, 0.70])
    ptag(ax_a, "a", "Weather, holiday & lead checks", x_off=-0.55)
    pb0 = df_6p[(df_6p["spec"] == "baseline") & (df_6p["lag"] == 0)].iloc[0]
    pw0 = df_6p[(df_6p["spec"] == "weather_holiday") & (df_6p["lag"] == 0)].iloc[0]
    pl3 = df_6p[(df_6p["spec"] == "weather_holiday") & (df_6p["lag"] == -3)].iloc[0]
    pl6 = df_6p[(df_6p["spec"] == "weather_holiday") & (df_6p["lag"] == -6)].iloc[0]
    rr = [
        ("Baseline (13-lag)", float(pb0["beta_re"]), float(pb0["ci95_low"]), float(pb0["ci95_high"]), VERMILION, False),
        ("+Weather & holiday", float(pw0["beta_re"]), float(pw0["ci95_low"]), float(pw0["ci95_high"]), TEAL, False),
        ("Lead t + 3 h", float(pl3["beta_re"]), float(pl3["ci95_low"]), float(pl3["ci95_high"]), SLATE, True),
        ("Lead t + 6 h", float(pl6["beta_re"]), float(pl6["ci95_low"]), float(pl6["ci95_high"]), SLATE, True),
    ]
    ax_a.axvline(0, color=MUTED, ls="--", lw=0.55)
    for i, (nm, b, lo, hi, col, is_l) in enumerate(rr):
        ax_a.errorbar(b, i, xerr=[[b - lo], [hi - b]], fmt="o" if is_l else "D", ms=3.8, color=col, mfc="white" if is_l else col, ecolor=col, elinewidth=1.0, capsize=1.8)
        ax_a.text(hi + 0.03, i, f"{b:+.2f}", va="center", fontsize=4.8, color=col)
    ax_a.set_yticks(range(len(rr)), [x[0] for x in rr], fontsize=5.1)
    ax_a.invert_yaxis()
    ax_a.set(xlim=(-0.38, 1.00), xlabel="Pooled RE shift (pp)")

    ax_b = fig.add_axes([0.48, 0.17, 0.25, 0.70])
    ptag(ax_b, "b", "SF high-load daily scenarios", x_off=-0.34)
    for i, r in df_cr.iterrows():
        fv, sv = float(r["full_fire_gt6m"]), float(r["scor_fire_gt6m"])
        ax_b.plot([sv, fv], [i, i], color=COAST, lw=1.15)
        ax_b.scatter([fv], [i], s=20, fc="white", ec=VERMILION, lw=0.9, label="Full FR" if i == 0 else "")
        ax_b.scatter([sv], [i], s=20, fc=TEAL, ec="white", lw=0.35, label="Coupled-SCOR" if i == 0 else "")
        ax_b.text(fv + 0.55, i, f"{sv - fv:+.2f}".replace("-", "−"), va="center", ha="left", fontsize=4.1, color=TEAL)
    ax_b.set_yticks(range(len(df_cr)), [f"{r['date']} ({r['obs_ed_mean_min']:.0f} m)" for _, r in df_cr.iterrows()], fontsize=4.7)
    ax_b.invert_yaxis()
    ax_b.set(xlim=(33.5, 55.0), xlabel="Fire >6 min (%)")
    ax_b.legend(frameon=False, fontsize=4.4, loc="lower left")

    ax_c = fig.add_axes([0.80, 0.17, 0.17, 0.70])
    ptag(ax_c, "c", "10-scenario mean", x_off=-0.28)
    ca = s6["sf_worst10_crisis_agg"]
    for nm, xv, yv, mk, col, off in [
        ("Sep", ca["mean_sep_fire_gt6m"], ca["mean_sep_als_surv"], "o", SLATE, (5, 2)),
        ("Full", ca["mean_full_fire_gt6m"], ca["mean_full_als_surv"], "o", VERMILION, (-18, -11)),
        ("SCOR", ca["mean_scor_fire_gt6m"], ca["mean_scor_als_surv"], "D", TEAL, (5, -8)),
        ("Syn.", ca["mean_syn_fire_gt6m"], ca["mean_syn_als_surv"], "D", MIDNIGHT, (5, 4)),
    ]:
        ax_c.scatter([xv], [yv], s=28, marker=mk, fc=col, ec="white", lw=0.4, zorder=5)
        ax_c.annotate(nm, (xv, yv), xytext=off, textcoords="offset points", fontsize=4.8, color=col)
    ax_c.annotate("", xy=(ca["mean_scor_fire_gt6m"], ca["mean_scor_als_surv"]),
                  xytext=(ca["mean_full_fire_gt6m"], ca["mean_full_als_surv"]),
                  arrowprops=dict(arrowstyle="-|>", lw=0.95, color=TEAL))
    ax_c.set(xlim=(27.5, 48.5), ylim=(0.06, 0.64), xlabel="Fire >6 min (%)", ylabel="Mean ALS utility")
    save_fig(fig, "Fig_S8_Weather_Placebo_HighLoadSF")


def main() -> None:
    print("[FIGURES] Generating 4 main + 8 supplementary figures...", flush=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_supp_figs()
    print("[FIGURES] ALL 12 FIGURES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
