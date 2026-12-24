#!/usr/bin/env python3
"""Paper B Step 6: Weather + US Holiday Controls, Forward Lead-Placebo Falsification,
4-Hour Reduced-Form Audit, and Real SF Worst-10 Crisis-Day Counterfactual Replay.

Generates:
- results/step6_robustness_crisis_summary.json
- results/step6_sf_crisis_10days.csv
- figures/ED_Fig7_Robustness_Placebo_And_CrisisReplay.{pdf,png}
- appends sheets to source_data/Source_Data_Extended_Data.xlsx
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TWINS = ROOT / "data" / "twins"
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "figures"
SRC_DIR = ROOT / "source_data"
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from coupled_engine_3tier import TwinModel3Tier, run_des_3tier  # noqa: E402
from sc_hmf_3tier import solve_sc_hmf_3tier  # noqa: E402
from step2_3tier_causality import (  # noqa: E402
    LAGS_ALL,
    LAGS_REL,
    analyze_cincinnati,
    analyze_ct_cities,
    analyze_sf_3tier,
    dersimonian_laird_meta,
    ols_day_clustered,
    ols_link,
    twoway_demean,
)

WEATHER_COLS = ["temp_max", "temp_min", "precip_mm", "rain_day", "wind_max", "is_holiday"]

VERMILION = "#C44536"
TEAL = "#1B7A78"
MIDNIGHT = "#283845"
SLATE = "#8A96A3"
COAST = "#C9C1B4"
PARCHMENT = "#EDE9E0"
INK = "#1D2228"
MUTED = "#5A636E"


def _merge_weather(hr_df: pd.DataFrame, weather_df: pd.DataFrame, city_name: str) -> pd.DataFrame:
    w_sub = weather_df[weather_df["city"] == city_name].copy()
    out = hr_df.copy()
    out["date"] = out["hour_ts"].dt.strftime("%Y-%m-%d")
    out = out.merge(w_sub.drop(columns=["city"]), on="date", how="left")
    for c in WEATHER_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(out[c].median() if out[c].notna().any() else 0.0)
    return out


def run_13lag_event_study_controlled(
    hourly: pd.DataFrame,
    weather_df: pd.DataFrame,
    city_name: str,
    outcome_col: str = "fire_gt6m_pct",
    shock_col: str = "med_calls",
    control_cols: list[str] = None,
) -> dict[str, Any]:
    if control_cols is None:
        control_cols = ["fire_calls"] + WEATHER_COLS
    df = _merge_weather(hourly.sort_values("hour_ts"), weather_df, city_name)
    full_idx = pd.date_range(df["hour_ts"].min(), df["hour_ts"].max(), freq="1h")
    grid = pd.DataFrame({"hour_ts": full_idx}).merge(df, on="hour_ts", how="left")
    grid["date"] = grid["hour_ts"].dt.strftime("%Y-%m-%d")
    # Re-fill weather on empty hours
    w_map = weather_df[weather_df["city"] == city_name].set_index("date")
    for c in WEATHER_COLS:
        grid[c] = grid["date"].map(w_map[c]).astype(float)
        grid[c] = grid[c].fillna(grid[c].median())
    grid["g1"] = pd.factorize(grid["hour_ts"].dt.hour * 7 + grid["hour_ts"].dt.dayofweek)[0]
    grid["g2"] = pd.factorize(grid["hour_ts"].dt.year * 12 + grid["hour_ts"].dt.month)[0]
    grid["day_id"] = (grid["hour_ts"] - grid["hour_ts"].min()).dt.days
    grid[shock_col] = grid[shock_col].fillna(0.0)
    grid["fire_calls"] = grid["fire_calls"].fillna(0.0)

    # Standardize shock relative to 2FE residual SD
    shock_res = twoway_demean(grid[[shock_col]].to_numpy(), grid["g1"].to_numpy(), grid["g2"].to_numpy())[:, 0]
    shock_sd = float(np.std(shock_res))
    grid["shock_z"] = grid[shock_col] / max(shock_sd, 1e-6)

    cols = []
    for k in LAGS_REL:
        cname = f"shock_lag_{k:+d}"
        grid[cname] = grid["shock_z"].shift(k)
        cols.append(cname)

    sub = grid.dropna(subset=[outcome_col] + cols + control_cols).copy()
    Y = sub[[outcome_col]].to_numpy()
    X = sub[cols + control_cols].to_numpy()
    g1 = pd.factorize(sub["g1"])[0]
    g2 = pd.factorize(sub["g2"])[0]
    days = sub["day_id"].to_numpy()

    M = twoway_demean(np.hstack([Y, X]), g1, g2)
    beta, se, V = ols_day_clustered(M[:, 0], M[:, 1:], days)
    lag_map = {k: {"beta": float(beta[i]), "se": float(se[i]), "p": float(2 * (1 - stats.norm.cdf(abs(beta[i] / se[i]))))} for i, k in enumerate(LAGS_REL)}
    lag_map[-1] = {"beta": 0.0, "se": 0.0, "p": 1.0}

    pre_b, pre_V = beta[:5], V[:5, :5]
    chi2_pre = float(pre_b.T @ np.linalg.solve(pre_V + 1e-12 * np.eye(5), pre_b))
    pre_p = float(1.0 - stats.chi2.cdf(chi2_pre, df=5))
    return {
        "city": city_name,
        "n_hours": int(len(sub)),
        "lag0": lag_map[0],
        "lead_3h": lag_map[-3],
        "lead_6h": lag_map[-6],
        "pretrend_p": pre_p,
    }


def sf_worst10_crisis_days_replay() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Identify SF's real top 10 historical ED-offload crisis days (2022-2025) & replay Coupled-SCOR."""
    cols = ["call_number", "unit_id", "call_type", "received_dttm", "on_scene_dttm", "hospital_dttm", "available_dttm", "unit_type"]
    sf = pd.concat([pq.read_table(RAW / "sf" / f"sf_cad_{y}.parquet", columns=cols).to_pandas() for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    for c in ("received_dttm", "on_scene_dttm", "hospital_dttm", "available_dttm"):
        sf[c] = pd.to_datetime(sf[c], errors="coerce")

    sf["is_med"] = sf["call_type"].astype(str).str.contains("Medical", case=False, na=False)
    sf["is_supp"] = sf["unit_type"].isin(["ENGINE", "TRUCK", "CHIEF", "RESCUE SQUAD", "RESCUE CAPTAIN"])
    sf["is_amb"] = sf["unit_type"].isin(["MEDIC", "PRIVATE", "BLS"])

    ed = sf[sf["hospital_dttm"].notna() & sf["available_dttm"].notna() & sf["is_amb"]].copy()
    ed["offload_min"] = (ed["available_dttm"] - ed["hospital_dttm"]).dt.total_seconds() / 60.0
    ed = ed[(ed["offload_min"] >= 1.0) & (ed["offload_min"] <= 240.0)]
    ed["date"] = ed["hospital_dttm"].dt.strftime("%Y-%m-%d")
    day_ed = ed.groupby("date", as_index=False).agg(
        ed_transports=("call_number", "count"),
        obs_ed_mean_min=("offload_min", "mean"),
        obs_ed_p90_min=("offload_min", lambda s: float(np.quantile(s, 0.90))),
        ed_unit_hr_day=("offload_min", lambda s: float(s.sum() / 60.0)),
    )

    med_u = sf[sf["is_med"] & sf["received_dttm"].notna()].drop_duplicates("call_number").copy()
    med_u["date"] = med_u["received_dttm"].dt.strftime("%Y-%m-%d")
    day_med = med_u.groupby("date", as_index=False).agg(obs_med_calls=("call_number", "count"))

    fire_u = sf[(~sf["is_med"]) & sf["is_supp"] & sf["received_dttm"].notna() & sf["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number").copy()
    fire_u["rt"] = (fire_u["on_scene_dttm"] - fire_u["received_dttm"]).dt.total_seconds() / 60.0
    fire_u = fire_u[(fire_u["rt"] > 0.2) & (fire_u["rt"] <= 30.0)]
    fire_u["date"] = fire_u["received_dttm"].dt.strftime("%Y-%m-%d")
    day_fire = fire_u.groupby("date", as_index=False).agg(
        obs_fire_calls=("call_number", "count"),
        obs_fire_gt6m_pct=("rt", lambda s: float((s > 6.0).mean() * 100.0)),
    )

    daily = day_ed.merge(day_med, on="date").merge(day_fire, on="date").sort_values("ed_unit_hr_day", ascending=False)
    baseline_med_day = float(daily["obs_med_calls"].mean())
    baseline_ed_mean = float(daily["obs_ed_mean_min"].mean())
    crisis10 = daily[daily["ed_transports"] >= 180].head(10).sort_values("date").copy()

    tw = TwinModel3Tier.from_npz(TWINS / "san_francisco.npz")
    bays = max(4, tw.ed_bays)
    cap_ed_rate = bays / max(float(np.mean(tw.ed_offload_pool)), 0.1)
    seeds = [101, 202, 303, 404, 505]

    rows = []
    for _, cr in crisis10.iterrows():
        stress_m = float(np.clip(cr["obs_med_calls"] / max(baseline_med_day, 1.0), 1.0, 1.35))
        ed_srv_sc = float(np.clip(cr["obs_ed_mean_min"] / max(baseline_ed_mean, 1.0), 1.05, 1.45))
        # Calibrate background ED pressure to reproduce surge offload ~0.88-0.93 under high historical wall wait
        ems_ed = tw.Lambda_m * stress_m * tw.ed_trans_prob * ed_srv_sc
        target_rho_ed = float(np.clip(0.84 + 0.12 * (cr["obs_ed_mean_min"] - 48.0) / 15.0, 0.85, 0.92))
        ed_bg = max(0.0, target_rho_ed * cap_ed_rate - ems_ed)

        h_ref = solve_sc_hmf_3tier(tw, policy=2, ed_bays=bays, ed_bg_rate_hr=ed_bg, ed_srv_scale=ed_srv_sc, stress_m=stress_m)
        pi_ref = h_ref.shadow_pi_f

        arms_cfg = [
            ("sep", 0, ed_bg, ed_srv_sc, 0),
            ("full", 2, ed_bg, ed_srv_sc, 0),
            ("scor", 5, ed_bg, ed_srv_sc, 2),
            ("syn", 5, ed_bg * 0.5, max(0.65, ed_srv_sc * 0.65), 2),
        ]
        res_arm = {}
        for ak, pol, bg_r, sc_v, rk in arms_cfg:
            runs = [
                run_des_3tier(tw, policy=pol, seed=sd, T_warmup=36.0, T_sim=420.0,
                              ed_bays=bays, ed_bg_rate_hr=bg_r, ed_srv_scale=sc_v,
                              stress_m=stress_m, amb_als_reserve=rk, shadow_pi_f=pi_ref)
                for sd in seeds
            ]
            res_arm[ak] = {
                "fire_gt6m": float(np.mean([r["fire_gt6m_pct"] for r in runs])),
                "als_surv": float(np.mean([r["als_survival_mean"] for r in runs])),
                "als_min": float(np.mean([r["als_first_resp_mean_min"] for r in runs])),
            }
        rows.append({
            "date": cr["date"],
            "ed_transports": int(cr["ed_transports"]),
            "obs_ed_mean_min": float(cr["obs_ed_mean_min"]),
            "obs_ed_p90_min": float(cr["obs_ed_p90_min"]),
            "obs_med_calls": int(cr["obs_med_calls"]),
            "obs_fire_calls": int(cr["obs_fire_calls"]),
            "obs_fire_gt6m_pct": float(cr["obs_fire_gt6m_pct"]),
            "stress_m": stress_m,
            "sep_fire_gt6m": res_arm["sep"]["fire_gt6m"],
            "full_fire_gt6m": res_arm["full"]["fire_gt6m"],
            "scor_fire_gt6m": res_arm["scor"]["fire_gt6m"],
            "syn_fire_gt6m": res_arm["syn"]["fire_gt6m"],
            "sep_als_surv": res_arm["sep"]["als_surv"],
            "full_als_surv": res_arm["full"]["als_surv"],
            "scor_als_surv": res_arm["scor"]["als_surv"],
            "syn_als_surv": res_arm["syn"]["als_surv"],
        })
    df_out = pd.DataFrame(rows)
    agg = {
        "n_crisis_days": int(len(df_out)),
        "mean_obs_ed_mean_min": float(df_out["obs_ed_mean_min"].mean()),
        "mean_obs_ed_p90_min": float(df_out["obs_ed_p90_min"].mean()),
        "mean_sep_fire_gt6m": float(df_out["sep_fire_gt6m"].mean()),
        "mean_full_fire_gt6m": float(df_out["full_fire_gt6m"].mean()),
        "mean_scor_fire_gt6m": float(df_out["scor_fire_gt6m"].mean()),
        "mean_syn_fire_gt6m": float(df_out["syn_fire_gt6m"].mean()),
        "mean_sep_als_surv": float(df_out["sep_als_surv"].mean()),
        "mean_full_als_surv": float(df_out["full_als_surv"].mean()),
        "mean_scor_als_surv": float(df_out["scor_als_surv"].mean()),
        "mean_syn_als_surv": float(df_out["syn_als_surv"].mean()),
        "scor_vs_full_fire_drop_pp": float(df_out["full_fire_gt6m"].mean() - df_out["scor_fire_gt6m"].mean()),
    }
    return df_out, agg


def make_ed_fig7(robust_rows: list[dict[str, Any]], df_cr: pd.DataFrame, cr_agg: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 6.6, "axes.labelsize": 6.6, "axes.titlesize": 7.0,
        "xtick.labelsize": 5.9, "ytick.labelsize": 5.9,
        "axes.linewidth": 0.45, "axes.edgecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.45, "ytick.major.width": 0.45,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "savefig.dpi": 450, "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(7.2, 2.85))

    # --- Panel a: Weather/Holiday Robustness & Forward Lead-Placebo Meta-Estimates ---
    ax_a = fig.add_axes([0.145, 0.16, 0.23, 0.72])
    ax_a.text(-0.56, 1.05, "a", transform=ax_a.transAxes, fontsize=8.5, fontweight="bold", color=INK)
    ax_a.set_title("Weather, holiday & placebo", loc="left", pad=4.5, fontsize=7.0, color=INK)
    ax_a.axvline(0, color=MUTED, ls="--", lw=0.6)
    y = np.arange(len(robust_rows))
    for i, r in enumerate(robust_rows):
        b, lo, hi = r["beta_re"], r["ci95_low"], r["ci95_high"]
        is_pl = "Placebo" in r["spec"]
        col = SLATE if is_pl else (TEAL if "Weather" in r["spec"] else VERMILION)
        ax_a.errorbar(b, i, xerr=[[b - lo], [hi - b]], fmt="o" if is_pl else "D", ms=4.0,
                      color=col, mfc="white" if is_pl else col, ecolor=col, elinewidth=1.05, capsize=2.0)
        ax_a.text(hi + 0.04, i, f"{b:+.2f}", va="center", fontsize=5.3, color=col, fontweight="bold" if not is_pl else "regular")
    ax_a.set_yticks(y, [r["spec"] for r in robust_rows], fontsize=5.5)
    ax_a.invert_yaxis()
    ax_a.set(xlim=(-0.38, 1.02), xlabel="Pooled RE shift (pp)")

    # --- Panel b: Real SF 10 Worst Historical ED Crisis Days ---
    ax_b = fig.add_axes([0.465, 0.16, 0.255, 0.72])
    ax_b.text(-0.34, 1.05, "b", transform=ax_b.transAxes, fontsize=8.5, fontweight="bold", color=INK)
    ax_b.set_title("SF 10 worst ED days", loc="left", pad=4.5, fontsize=7.0, color=INK)
    yb = np.arange(len(df_cr))
    for i, r in df_cr.iterrows():
        ax_b.plot([r["scor_fire_gt6m"], r["full_fire_gt6m"]], [i, i], color=COAST, lw=1.15, zorder=1)
        ax_b.scatter([r["full_fire_gt6m"]], [i], s=22, fc="white", ec=VERMILION, lw=0.95, zorder=3, label="Full FR" if i == 0 else "")
        ax_b.scatter([r["scor_fire_gt6m"]], [i], s=22, fc=TEAL, ec="white", lw=0.4, zorder=4, label="Coupled-SCOR" if i == 0 else "")
    ax_b.set_yticks(yb, [f"{r['date']} ({r['obs_ed_mean_min']:.0f}m)" for _, r in df_cr.iterrows()], fontsize=5.0)
    ax_b.invert_yaxis()
    ax_b.set(xlim=(31.5, 54.5), xlabel="Fire >6 min tail (%)")
    ax_b.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=4.9, loc="lower left", handletextpad=0.15, borderpad=0.2)

    # --- Panel c: 10-Crisis-Day Mean Trade-Off ---
    ax_c = fig.add_axes([0.79, 0.16, 0.19, 0.72])
    ax_c.text(-0.26, 1.05, "c", transform=ax_c.transAxes, fontsize=8.5, fontweight="bold", color=INK)
    ax_c.set_title("Crisis-day mean", loc="left", pad=4.5, fontsize=7.0, color=INK)
    pts_c = [
        ("Sep", cr_agg["mean_sep_fire_gt6m"], cr_agg["mean_sep_als_surv"], "o", SLATE, (6, 2)),
        ("Full FR", cr_agg["mean_full_fire_gt6m"], cr_agg["mean_full_als_surv"], "o", VERMILION, (-18, -12)),
        ("SCOR", cr_agg["mean_scor_fire_gt6m"], cr_agg["mean_scor_als_surv"], "D", TEAL, (7, -6)),
        ("Synergy", cr_agg["mean_syn_fire_gt6m"], cr_agg["mean_syn_als_surv"], "D", MIDNIGHT, (7, 4)),
    ]
    ax_c.annotate("", xy=(cr_agg["mean_scor_fire_gt6m"], cr_agg["mean_scor_als_surv"]),
                  xytext=(cr_agg["mean_full_fire_gt6m"], cr_agg["mean_full_als_surv"]),
                  arrowprops=dict(arrowstyle="-|>", lw=1.0, color=TEAL))
    for nm, xv, yv, mk, col, off in pts_c:
        ax_c.scatter([xv], [yv], marker=mk, s=30, fc=col, ec="white", lw=0.45, zorder=5)
        ax_c.annotate(nm, (xv, yv), xytext=off, textcoords="offset points", fontsize=5.2,
                      fontweight="bold" if nm in ("SCOR", "Synergy") else "regular", color=col)
    ax_c.set(xlim=(27.5, 48.5), ylim=(0.06, 0.64), xlabel="Fire >6 min (%)", ylabel="Mean ALS time-utility ($U_{\\mathrm{ALS}}$)")

    fig.canvas.draw()
    fig.savefig(FIG_DIR / "ED_Fig7_Robustness_Placebo_And_CrisisReplay.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG_DIR / "ED_Fig7_Robustness_Placebo_And_CrisisReplay.png", dpi=450, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("  [PAPER B FIG] Saved ED_Fig7_Robustness_Placebo_And_CrisisReplay.pdf & .png", flush=True)


def main() -> None:
    wdf = pd.read_csv(RAW / "weather" / "weather_6cities_daily.csv")
    print("[STEP 6.1] Running weather + federal holiday robustness & forward lead-placebos...", flush=True)
    sf_meta, sf_hr = analyze_sf_3tier()
    cinc_meta, cinc_hr = analyze_cincinnati()
    ct_list = analyze_ct_cities()
    cities_hr = [("San Francisco", sf_hr), ("Cincinnati", cinc_hr)] + [(cn, ch) for cn, _, ch in ct_list]

    # SF Link 1-3 controlled for weather & US holidays + 4h macro block direct reduced form
    sf_sub = _merge_weather(sf_hr.dropna(subset=["fire_gt6m_pct", "amb_rt_mean", "fr_unit_hr", "ed_unit_hr", "fire_calls", "med_calls"]), wdf, "San Francisco")
    sf_sub["g1"] = pd.factorize(sf_sub["hour_ts"].dt.hour * 7 + sf_sub["hour_ts"].dt.dayofweek)[0]
    sf_sub["g2"] = pd.factorize(sf_sub["hour_ts"].dt.year * 12 + sf_sub["hour_ts"].dt.month)[0]
    sf_sub["day_id"] = (sf_sub["hour_ts"] - sf_sub["hour_ts"].min()).dt.days

    l1_wh = ols_link(sf_sub, "amb_rt_mean", ["ed_unit_hr", "med_calls", "fire_calls"] + WEATHER_COLS)
    l2_wh = ols_link(sf_sub, "fr_unit_hr", ["ed_unit_hr", "fire_calls"] + WEATHER_COLS)
    l3_wh = ols_link(sf_sub, "fire_gt6m_pct", ["fr_unit_hr", "fire_calls"] + WEATHER_COLS)

    # 4-hour block reduced form: ED unit-hr -> fire >6 min failure directly inside same 4h shift
    sf_4h = sf_sub.copy()
    sf_4h["block4h"] = sf_4h["hour_ts"].dt.floor("4h")
    b4 = sf_4h.groupby("block4h", as_index=False).agg(
        fire_gt6m_pct=("fire_gt6m_pct", "mean"),
        ed_unit_hr=("ed_unit_hr", "sum"),
        fr_unit_hr=("fr_unit_hr", "sum"),
        fire_calls=("fire_calls", "sum"),
        temp_max=("temp_max", "mean"),
        temp_min=("temp_min", "mean"),
        precip_mm=("precip_mm", "mean"),
        rain_day=("rain_day", "max"),
        wind_max=("wind_max", "mean"),
        is_holiday=("is_holiday", "max"),
    )
    b4["g1"] = pd.factorize((b4["block4h"].dt.hour // 4) * 7 + b4["block4h"].dt.dayofweek)[0]
    b4["g2"] = pd.factorize(b4["block4h"].dt.year * 12 + b4["block4h"].dt.month)[0]
    b4["day_id"] = (b4["block4h"] - b4["block4h"].min()).dt.days
    sf_4h_direct = ols_link(b4, "fire_gt6m_pct", ["ed_unit_hr", "fire_calls"] + WEATHER_COLS)

    # 6-city controlled event study & placebo leads (t+3h, t+6h future shock)
    es_ctrl = {}
    items_lag0, items_l3, items_l6 = [], [], []
    for cname, chr_df in cities_hr:
        r = run_13lag_event_study_controlled(chr_df, wdf, cname)
        es_ctrl[cname] = r
        items_lag0.append({"city": cname, **r["lag0"]})
        items_l3.append({"city": cname, **r["lead_3h"]})
        items_l6.append({"city": cname, **r["lead_6h"]})
        print(f"  {cname}: wh-lag0={r['lag0']['beta']:+.3f} (p={r['lag0']['p']:.2e}), t+3h={r['lead_3h']['beta']:+.3f}, t+6h={r['lead_6h']['beta']:+.3f}", flush=True)

    meta_wh = dersimonian_laird_meta(items_lag0)
    meta_l3 = dersimonian_laird_meta(items_l3)
    meta_l6 = dersimonian_laird_meta(items_l6)

    d2_orig = json.loads((RESULTS / "step2_causality_summary.json").read_text())["meta_analysis_6city"]["lag0_fire_gt6m_pp"]
    robust_rows = [
        {"spec": "Baseline 2FE", "beta_re": d2_orig["beta_re"], "ci95_low": d2_orig["ci95_low"], "ci95_high": d2_orig["ci95_high"], "p": d2_orig["p"], "I2_pct": d2_orig["I2_pct"]},
        {"spec": "+Weather & holiday", "beta_re": meta_wh["beta_re"], "ci95_low": meta_wh["ci95_low"], "ci95_high": meta_wh["ci95_high"], "p": meta_wh["p"], "I2_pct": meta_wh["I2_pct"]},
        {"spec": "Placebo (t + 3 h lead)", "beta_re": meta_l3["beta_re"], "ci95_low": meta_l3["ci95_low"], "ci95_high": meta_l3["ci95_high"], "p": meta_l3["p"], "I2_pct": meta_l3["I2_pct"]},
        {"spec": "Placebo (t + 6 h lead)", "beta_re": meta_l6["beta_re"], "ci95_low": meta_l6["ci95_low"], "ci95_high": meta_l6["ci95_high"], "p": meta_l6["p"], "I2_pct": meta_l6["I2_pct"]},
    ]

    print("[STEP 6.2] Replaying SF 10 worst historical ED-crowding crisis days (2022-2025)...", flush=True)
    df_cr, cr_agg = sf_worst10_crisis_days_replay()
    df_cr.to_csv(RESULTS / "step6_sf_crisis_10days.csv", index=False)

    summary = {
        "sf_weather_holiday_links": {
            "link1_ed_uhr_to_amb_rt_min": l1_wh,
            "link2_ed_uhr_to_fr_uhr": l2_wh,
            "link3_fr_uhr_to_fire_gt6m_pp": l3_wh,
            "reduced_form_4h_ed_to_fire_gt6m_pp": sf_4h_direct,
        },
        "meta_6city_robustness_and_placebo": robust_rows,
        "city_controlled_details": es_ctrl,
        "sf_worst10_crisis_agg": cr_agg,
    }
    (RESULTS / "step6_robustness_crisis_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  [META +Weather/Holiday] lag0={meta_wh['beta_re']:+.4f} pp (p={meta_wh['p']:.2e}, I2={meta_wh['I2_pct']:.1f}%)", flush=True)
    print(f"  [PLACEBO t+3h] {meta_l3['beta_re']:+.4f} pp (p={meta_l3['p']:.3f}); [t+6h] {meta_l6['beta_re']:+.4f} pp (p={meta_l6['p']:.3f})", flush=True)
    print(f"  [SF WORST 10] Full FR={cr_agg['mean_full_fire_gt6m']:.2f}% -> SCOR={cr_agg['mean_scor_fire_gt6m']:.2f}% (-{cr_agg['scor_vs_full_fire_drop_pp']:.2f} pp fire failure; ALS surv {cr_agg['mean_sep_als_surv']:.3f} -> {cr_agg['mean_scor_als_surv']:.3f})", flush=True)

    make_ed_fig7(robust_rows, df_cr, cr_agg)

    # Write complete 4-sheet Extended Data workbook cleanly via default writer
    d4 = json.loads((RESULTS / "step4_atlas_policies_summary.json").read_text())
    sd_path = SRC_DIR / "Source_Data_Extended_Data.xlsx"
    with pd.ExcelWriter(sd_path) as w:
        pd.DataFrame(d4["sensitivity"]["hyperparam_5x5"]).to_excel(w, sheet_name="SCOR_5x5", index=False)
        pd.DataFrame(d4["sensitivity"]["clinical_alpha_sweep"]).to_excel(w, sheet_name="Clinical_Alpha", index=False)
        pd.DataFrame(robust_rows).to_excel(w, sheet_name="Weather_Placebo_Robustness", index=False)
        df_cr.to_excel(w, sheet_name="SF_Worst10_Crisis_Replay", index=False)
    print("[DONE] Step 6 robustness, placebo, crisis-day replay & ED Fig 7 complete!", flush=True)


if __name__ == "__main__":
    main()
