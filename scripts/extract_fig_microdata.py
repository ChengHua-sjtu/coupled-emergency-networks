#!/usr/bin/env python3
"""Extract real empirical CAD micro-distributions, quantile-binned two-way FE curves,
SF CELF station rankings, and spatial network graph snapshots into results/fig_microdata_cache.json.

Runs single-threaded reading raw CAD data under data/raw/ & calibrated models under data/twins/.
"""
from __future__ import annotations

import json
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
RESULTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

from coupled_engine_3tier import TwinModel3Tier  # noqa: E402
from sc_hmf_3tier import celf_select_stations  # noqa: E402
from step2_3tier_causality import ols_day_clustered, twoway_demean  # noqa: E402
from step4_atlas_and_policies import make_network_twin  # noqa: E402


def _quantile_bins(x: np.ndarray, y: np.ndarray, n_bins: int = 12) -> dict[str, list[float]]:
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    df["q"] = pd.qcut(df["x"], q=n_bins, labels=False, duplicates="drop")
    g = df.groupby("q", as_index=False).agg(
        x_mean=("x", "mean"),
        y_mean=("y", "mean"),
        y_sd=("y", "std"),
        n=("y", "count"),
    )
    g["y_se"] = g["y_sd"] / np.sqrt(np.maximum(g["n"], 1))
    return {
        "x_mean": [float(v) for v in g["x_mean"]],
        "y_mean": [float(v) for v in g["y_mean"]],
        "y_se": [float(v) for v in g["y_se"]],
        "n_per_bin": [int(v) for v in g["n"]],
    }


def _partial_resid(df: pd.DataFrame, y_col: str, x_col: str, ctrl_cols: list[str]) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Frisch-Waugh residualized (x, y) after two-way FE and linear controls."""
    cols = [y_col, x_col] + ctrl_cols
    M = twoway_demean(df[cols].to_numpy(), df["g1"].to_numpy(), df["g2"].to_numpy())
    y, x, C = M[:, 0], M[:, 1], M[:, 2:]
    if C.shape[1] > 0:
        b_yc, *_ = np.linalg.lstsq(C, y, rcond=None)
        b_xc, *_ = np.linalg.lstsq(C, x, rcond=None)
        yr = y - C @ b_yc
        xr = x - C @ b_xc
    else:
        yr, xr = y, x
    b, se, _ = ols_day_clustered(M[:, 0], M[:, 1:], df["day_id"].to_numpy())
    beta = float(b[0])
    se0 = float(se[0])
    tval = beta / max(se0, 1e-16)
    return xr, yr, beta, se0, tval


def extract_sf_microdata() -> dict[str, Any]:
    cols = [
        "call_number", "unit_id", "call_type",
        "received_dttm", "on_scene_dttm", "hospital_dttm", "available_dttm", "unit_type",
    ]
    sf = pd.concat(
        [pq.read_table(RAW / "sf" / f"sf_cad_{y}.parquet", columns=cols).to_pandas() for y in (2022, 2023, 2024, 2025)],
        ignore_index=True,
    )
    for c in ("received_dttm", "on_scene_dttm", "hospital_dttm", "available_dttm"):
        sf[c] = pd.to_datetime(sf[c], errors="coerce")

    sf["is_med_call"] = sf["call_type"].astype(str).str.contains("Medical", case=False, na=False)
    sf["is_supp_unit"] = sf["unit_type"].isin(["ENGINE", "TRUCK", "CHIEF", "RESCUE SQUAD", "RESCUE CAPTAIN"])
    sf["is_amb_unit"] = sf["unit_type"].isin(["MEDIC", "PRIVATE", "BLS"])

    # 1. ED offload dwell KDE (0..120 min)
    ed = sf[sf["hospital_dttm"].notna() & sf["available_dttm"].notna() & sf["is_amb_unit"]].copy()
    ed["offload_min"] = (ed["available_dttm"] - ed["hospital_dttm"]).dt.total_seconds() / 60.0
    ed = ed[(ed["offload_min"] >= 1.0) & (ed["offload_min"] <= 240.0)]
    ed_vals = ed["offload_min"].to_numpy(dtype=np.float64)
    kde_ed = stats.gaussian_kde(ed_vals[ed_vals <= 125.0], bw_method=0.14)
    x_ed = np.linspace(0.0, 120.0, 240)
    y_ed = kde_ed(x_ed)

    ed["hour_ts"] = ed["hospital_dttm"].dt.floor("1h")
    hr_ed = ed.groupby("hour_ts", as_index=False).agg(ed_unit_hr=("offload_min", lambda s: float(s.sum() / 60.0)))

    # 2. Ambulance RT
    amb_med = sf[sf["is_med_call"] & sf["is_amb_unit"] & sf["received_dttm"].notna() & sf["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number").copy()
    amb_med["amb_rt_min"] = (amb_med["on_scene_dttm"] - amb_med["received_dttm"]).dt.total_seconds() / 60.0
    amb_med = amb_med[(amb_med["amb_rt_min"] > 0.2) & (amb_med["amb_rt_min"] <= 60.0)]
    amb_med["hour_ts"] = amb_med["received_dttm"].dt.floor("1h")
    hr_amb = amb_med.groupby("hour_ts", as_index=False).agg(amb_rt_mean=("amb_rt_min", "mean"))

    med_calls = sf[sf["is_med_call"] & sf["received_dttm"].notna()].drop_duplicates("call_number").copy()
    med_calls["hour_ts"] = med_calls["received_dttm"].dt.floor("1h")
    hr_med = med_calls.groupby("hour_ts", as_index=False).agg(med_calls=("call_number", "count"))

    # 3. Fire FR lock-in & paired arrival gap KDE
    med_fire = sf[sf["is_med_call"] & sf["is_supp_unit"] & sf["on_scene_dttm"].notna() & sf["available_dttm"].notna()].copy()
    med_fire["lock_min"] = (med_fire["available_dttm"] - med_fire["on_scene_dttm"]).dt.total_seconds() / 60.0
    med_fire = med_fire[(med_fire["lock_min"] > 0.5) & (med_fire["lock_min"] <= 180.0)]
    med_fire["hour_ts"] = med_fire["received_dttm"].dt.floor("1h")
    hr_fr = med_fire.groupby("hour_ts", as_index=False).agg(fr_unit_hr=("lock_min", lambda s: float(s.sum() / 60.0)))

    fr_first = med_fire.sort_values("on_scene_dttm").drop_duplicates("call_number")[["call_number", "on_scene_dttm", "lock_min"]].rename(columns={"on_scene_dttm": "f_scene"})
    paired = fr_first.merge(amb_med[["call_number", "on_scene_dttm"]].rename(columns={"on_scene_dttm": "a_scene"}), on="call_number")
    paired["gap_min"] = (paired["a_scene"] - paired["f_scene"]).dt.total_seconds() / 60.0
    pv = paired[(paired["gap_min"] > -15.0) & (paired["gap_min"] < 60.0)]
    gaps_sf = pv["gap_min"].to_numpy(dtype=np.float64)
    kde_sf_gap = stats.gaussian_kde(gaps_sf[(gaps_sf >= -5.5) & (gaps_sf <= 25.5)], bw_method=0.18)
    x_gap = np.linspace(-5.0, 25.0, 200)
    y_sf_gap = kde_sf_gap(x_gap)

    # Link 2 call-level quantile bins on positive gap (capped cleanly at 25 min for clean regression display)
    pv_pos = pv[(pv["gap_min"] > 0.0) & (pv["gap_min"] <= 25.0)]
    sl2, ic2, r2, p2, se2 = stats.linregress(pv["gap_min"][pv["gap_min"] > 0.0], pv["lock_min"][pv["gap_min"] > 0.0])
    link2_bins = _quantile_bins(pv_pos["gap_min"].to_numpy(), pv_pos["lock_min"].to_numpy(), n_bins=12)
    link2_bins.update({"slope": float(sl2), "intercept": float(ic2), "r": float(r2), "se": float(se2), "n": int((pv["gap_min"] > 0.0).sum())})

    # 4. Fire non-medical suppression & hourly merge for Link 1 and Link 3 binned residual regressions
    fire_calls = sf[(~sf["is_med_call"]) & sf["is_supp_unit"] & sf["received_dttm"].notna() & sf["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number").copy()
    fire_calls["fire_resp_min"] = (fire_calls["on_scene_dttm"] - fire_calls["received_dttm"]).dt.total_seconds() / 60.0
    fire_calls = fire_calls[(fire_calls["fire_resp_min"] > 0.2) & (fire_calls["fire_resp_min"] <= 30.0)]
    fire_calls["hour_ts"] = fire_calls["received_dttm"].dt.floor("1h")
    hr_fire = fire_calls.groupby("hour_ts", as_index=False).agg(
        fire_calls=("call_number", "count"),
        fire_gt6m_pct=("fire_resp_min", lambda s: float((s > 6.0).mean() * 100.0)),
    )

    hr = (
        hr_fire.merge(hr_med, on="hour_ts", how="outer")
        .merge(hr_ed, on="hour_ts", how="left")
        .merge(hr_amb, on="hour_ts", how="left")
        .merge(hr_fr, on="hour_ts", how="left")
        .sort_values("hour_ts")
    )
    hr["ed_unit_hr_lag1"] = hr["ed_unit_hr"].shift(1)
    sub = hr.dropna(subset=["fire_gt6m_pct", "amb_rt_mean", "fr_unit_hr", "ed_unit_hr", "ed_unit_hr_lag1", "fire_calls", "med_calls"]).copy()
    sub["g1"] = pd.factorize(sub["hour_ts"].dt.hour * 7 + sub["hour_ts"].dt.dayofweek)[0]
    sub["g2"] = pd.factorize(sub["hour_ts"].dt.year * 12 + sub["hour_ts"].dt.month)[0]
    sub["day_id"] = (sub["hour_ts"] - sub["hour_ts"].min()).dt.days

    x1, y1, b1, se1, t1 = _partial_resid(sub, "amb_rt_mean", "ed_unit_hr", ["med_calls", "fire_calls"])
    link1_bins = _quantile_bins(x1, y1, n_bins=12)
    link1_bins.update({"beta": b1, "se": se1, "t": t1, "n_hours": int(len(sub))})

    x3, y3, b3, se3, t3 = _partial_resid(sub, "fire_gt6m_pct", "fr_unit_hr", ["fire_calls"])
    link3_bins = _quantile_bins(x3, y3, n_bins=12)
    link3_bins.update({"beta": b3, "se": se3, "t": t3, "n_hours": int(len(sub))})

    return {
        "sf_ed_kde": {
            "x": [float(v) for v in x_ed],
            "density": [float(v) for v in y_ed],
            "mean": float(ed_vals.mean()),
            "p50": float(np.median(ed_vals)),
            "p90": float(np.quantile(ed_vals, 0.90)),
            "n": int(len(ed_vals)),
        },
        "sf_gap_kde": {
            "x": [float(v) for v in x_gap],
            "density": [float(v) for v in y_sf_gap],
            "mean": float(gaps_sf.mean()),
            "fire_first_pct": float((gaps_sf > 0.5).mean() * 100.0),
            "n": int(len(gaps_sf)),
        },
        "sf_link1_bins": link1_bins,
        "sf_link2_bins": link2_bins,
        "sf_link3_bins": link3_bins,
    }


def extract_lafd_gap_kde() -> dict[str, Any]:
    lafd_pq = RAW / "lafd" / "lafd_response_raw.parquet"
    pf = pq.ParquetFile(lafd_pq)
    names = pf.schema.names
    inc_col = next((c for c in names if "randomized" in c.lower() and "incident" in c.lower()), None)
    type_col = next((c for c in names if "unit type" in c.lower() or "unit_type" in c.lower()), None)
    scene_col = next((c for c in names if "on scene" in c.lower() or "on_scene" in c.lower()), None)
    gaps = []
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=[inc_col, type_col, scene_col]).to_pandas()
        df = df[df[scene_col].astype(str).str.len() >= 7]
        if len(df) == 0:
            continue
        td_scene = pd.to_timedelta(df[scene_col].astype(str).str.slice(0, 15), errors="coerce").dt.total_seconds()
        df = df.assign(sec=td_scene).dropna(subset=["sec"])
        ut = df[type_col].astype(str).str.upper()
        is_amb = ut.str.startswith("RA") | ut.str.contains("RESCUE AMBULANCE|PARAMEDIC AMBULANCE|\\bAMBU", regex=True)
        is_fire = (~is_amb) & (ut.str.startswith("E ") | ut.str.startswith("E-") | ut.str.startswith("T ") | ut.str.startswith("LF") | ut.str.contains("ENGINE|TRUCK|LIGHT FORCE", regex=True))
        df = df.assign(is_amb=is_amb, is_fire=is_fire)
        amb_m = df[df["is_amb"]].groupby(inc_col)["sec"].min()
        fir_m = df[df["is_fire"]].groupby(inc_col)["sec"].min()
        both = pd.concat([fir_m.rename("f"), amb_m.rename("a")], axis=1).dropna()
        if len(both) > 0:
            diff = (both["a"] - both["f"]) / 60.0
            diff = np.where(diff < -720.0, diff + 1440.0, np.where(diff > 720.0, diff - 1440.0, diff))
            valid = diff[(diff >= -15.0) & (diff <= 60.0)]
            if len(valid) > 0:
                gaps.append(valid)
        if sum(len(g) for g in gaps) >= 250000:
            break
    all_gaps = np.concatenate(gaps)
    kde = stats.gaussian_kde(all_gaps[(all_gaps >= -5.5) & (all_gaps <= 25.5)], bw_method=0.18)
    x_gap = np.linspace(-5.0, 25.0, 200)
    return {
        "x": [float(v) for v in x_gap],
        "density": [float(v) for v in kde(x_gap)],
        "mean": float(all_gaps.mean()),
        "fire_first_pct": float((all_gaps > 0.5).mean() * 100.0),
        "n_sampled": int(len(all_gaps)),
    }


def extract_sf_celf_and_topologies() -> dict[str, Any]:
    tw_sf = TwinModel3Tier.from_npz(TWINS / "san_francisco.npz")
    bays = max(4, tw_sf.ed_bays)
    cap_ed_rate = bays / max(float(np.mean(tw_sf.ed_offload_pool)), 0.1)
    ed_bg = max(0.0, 0.88 * cap_ed_rate - tw_sf.Lambda_m * tw_sf.ed_trans_prob * 1.05)
    celf = celf_select_stations(tw_sf, max_k=tw_sf.S_f, ed_bg_rate_hr=ed_bg, ed_srv_scale=1.0, stress_m=1.05, fire_penalty_weight=0.008)
    order = [int(x) for x in celf["selected_order"]]
    sf_celf = {
        "station_lat": [float(v) for v in tw_sf.station_f_lat],
        "station_lon": [float(v) for v in tw_sf.station_f_lon],
        "selected_order": order,
        "top50_indices": order[: max(1, int(round(tw_sf.S_f * 0.50)))],
    }

    graphs = {}
    specs = [
        ("Monocentric", make_network_twin("Monocentric", 0)),
        ("Polycentric", make_network_twin("Polycentric", 0)),
        ("Grid", make_network_twin("Grid", 0)),
        ("SmallWorld", make_network_twin("SmallWorld", 0)),
        ("ScaleFree", make_network_twin("ScaleFree", 0)),
        ("Sprawl", make_network_twin("Sprawl", 0)),
        ("SanFrancisco", tw_sf),
    ]
    for name, tw in specs:
        # Normalize coordinates jointly into [-1, 1] centered around median bbox
        all_lon = np.concatenate([tw.station_f_lon, tw.zone_lon])
        all_lat = np.concatenate([tw.station_f_lat, tw.zone_lat])
        c_lon = 0.5 * (all_lon.min() + all_lon.max())
        c_lat = 0.5 * (all_lat.min() + all_lat.max())
        scale_lon = (all_lon.max() - all_lon.min()) * 0.5
        scale_lat = (all_lat.max() - all_lat.min()) * 0.5
        scale = max(scale_lon, scale_lat, 1e-6)
        sx = (tw.station_f_lon - c_lon) / scale
        sy = (tw.station_f_lat - c_lat) / scale
        zx = (tw.zone_lon - c_lon) / scale
        zy = (tw.zone_lat - c_lat) / scale
        # Voronoi top-1 edges zone -> nearest station; plus secondary co-coverage edge where close
        e1 = [[int(tw.pref_sf[z, 0]), int(z)] for z in range(tw.K)]
        e2 = []
        if name == "SmallWorld":
            # Add long-range fast connections linking top stations across hubs
            rng = np.random.default_rng(42)
            for z in rng.choice(tw.K, size=min(12, tw.K), replace=False):
                e2.append([int(tw.pref_sf[z, 2]), int(z)])
        deg = np.bincount(tw.pref_sf[:, 0], minlength=tw.S_f)
        graphs[name] = {
            "sf_x": [float(v) for v in sx],
            "sf_y": [float(v) for v in sy],
            "z_x": [float(v) for v in zx],
            "z_y": [float(v) for v in zy],
            "sf_deg": [int(v) for v in deg],
            "edges": e1,
            "extra_edges": e2,
        }

    return {"sf_celf": sf_celf, "topology_graphs": graphs}


def main() -> None:
    print("[MICRODATA] Extracting SF empirical KDEs and quantile-binned FE regressions...", flush=True)
    sf_micro = extract_sf_microdata()
    print("[MICRODATA] Extracting LAFD empirical co-dispatch arrival gap KDE...", flush=True)
    lafd_gap = extract_lafd_gap_kde()
    print("[MICRODATA] Computing SF CELF priority and 7 topology graphs...", flush=True)
    topo = extract_sf_celf_and_topologies()

    out = {**sf_micro, "lafd_gap_kde": lafd_gap, **topo}
    out_path = RESULTS / "fig_microdata_cache.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
