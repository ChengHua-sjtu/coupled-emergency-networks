#!/usr/bin/env python3
"""Paper B Step 4: 128-Network 3-Tier Collapse Atlas, 3-Sector Interventions, & 7-City SVI Shadow-Price Deserts."""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from coupled_engine_3tier import TwinModel3Tier, run_des_3tier
from sc_hmf_3tier import celf_select_stations, solve_sc_hmf_3tier

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TWINS_DIR = ROOT / "data" / "twins"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def make_network_twin(family: str, rep_idx: int) -> TwinModel3Tier:
    """Construct synthetic urban topology across 6 complex-network families (K=48, Sf=16, Sm=10)."""
    rng = np.random.default_rng(10000 + rep_idx + 100 * ["Monocentric", "Polycentric", "Grid", "SmallWorld", "ScaleFree", "Sprawl"].index(family))
    K, Sf, Sm = 48, 16, 10
    z_lat, z_lon = np.zeros(K), np.zeros(K)
    sf_lat, sf_lon = np.zeros(Sf), np.zeros(Sf)
    sm_lat, sm_lon = np.zeros(Sm), np.zeros(Sm)

    # Coordinate generators centered around (38.0, -95.0)
    base_lat, base_lon = 38.0, -95.0
    km2lat, km2lon = 1.0 / 111.0, 1.0 / 88.0

    if family == "Monocentric":
        r_z = rng.exponential(2.2, K).clip(0.2, 7.5)
        th_z = rng.uniform(0, 2 * math.pi, K)
        r_f = rng.exponential(2.4, Sf).clip(0.3, 7.5)
        th_f = np.linspace(0, 2 * math.pi, Sf, endpoint=False) + rng.normal(0, 0.25, Sf)
    elif family == "Polycentric":
        hubs = np.array([[-3.0, -2.5], [3.2, -1.8], [0.2, 3.3]])
        h_z = rng.integers(0, 3, K)
        z_xy = hubs[h_z] + rng.normal(0, 1.35, (K, 2))
        h_f = np.arange(Sf) % 3
        f_xy = hubs[h_f] + rng.normal(0, 1.5, (Sf, 2))
        r_z, th_z = np.hypot(z_xy[:, 0], z_xy[:, 1]), np.arctan2(z_xy[:, 1], z_xy[:, 0])
        r_f, th_f = np.hypot(f_xy[:, 0], f_xy[:, 1]), np.arctan2(f_xy[:, 1], f_xy[:, 0])
    elif family == "Grid":
        gx, gy = np.meshgrid(np.linspace(-4.5, 4.5, 8), np.linspace(-3.5, 3.5, 6))
        z_xy = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 0.15, (K, 2))
        fx, fy = np.meshgrid(np.linspace(-3.5, 3.5, 4), np.linspace(-2.8, 2.8, 4))
        f_xy = np.column_stack([fx.ravel(), fy.ravel()]) + rng.normal(0, 0.20, (Sf, 2))
        r_z, th_z = np.hypot(z_xy[:, 0], z_xy[:, 1]), np.arctan2(z_xy[:, 1], z_xy[:, 0])
        r_f, th_f = np.hypot(f_xy[:, 0], f_xy[:, 1]), np.arctan2(f_xy[:, 1], f_xy[:, 0])
    elif family == "Sprawl":
        z_xy = rng.uniform(-6.8, 6.8, (K, 2))
        f_xy = rng.uniform(-6.2, 6.2, (Sf, 2))
        r_z, th_z = np.hypot(z_xy[:, 0], z_xy[:, 1]), np.arctan2(z_xy[:, 1], z_xy[:, 0])
        r_f, th_f = np.hypot(f_xy[:, 0], f_xy[:, 1]), np.arctan2(f_xy[:, 1], f_xy[:, 0])
    else:
        r_z = rng.uniform(0.5, 5.8, K)
        th_z = rng.uniform(0, 2 * math.pi, K)
        r_f = np.linspace(0.8, 5.2, Sf)
        th_f = np.linspace(0, 2 * math.pi, Sf, endpoint=False) + rng.normal(0, 0.3, Sf)

    z_lat = base_lat + (r_z * np.sin(th_z)) * km2lat
    z_lon = base_lon + (r_z * np.cos(th_z)) * km2lon
    sf_lat = base_lat + (r_f * np.sin(th_f)) * km2lat
    sf_lon = base_lon + (r_f * np.cos(th_f)) * km2lon

    ang_m = np.linspace(0, 2 * math.pi, Sm, endpoint=False) + rng.uniform(0, 0.5)
    r_m = rng.uniform(1.2, 4.2, Sm)
    sm_lat = base_lat + (r_m * np.sin(ang_m)) * km2lat
    sm_lon = base_lon + (r_m * np.cos(ang_m)) * km2lon

    # Distance & travel time matrices with network-family specific structure
    d_sf = np.hypot((sf_lat[:, None] - z_lat[None, :]) * 111.0, (sf_lon[:, None] - z_lon[None, :]) * 88.0) * 1.25
    d_sm = np.hypot((sm_lat[:, None] - z_lat[None, :]) * 111.0, (sm_lon[:, None] - z_lon[None, :]) * 88.0) * 1.25

    if family == "Grid":
        d_sf = (np.abs(sf_lat[:, None] - z_lat[None, :]) * 111.0 + np.abs(sf_lon[:, None] - z_lon[None, :]) * 88.0)
        d_sm = (np.abs(sm_lat[:, None] - z_lat[None, :]) * 111.0 + np.abs(sm_lon[:, None] - z_lon[None, :]) * 88.0)
    elif family == "SmallWorld":
        # Watts-Strogatz shortcuts compress travel across 15% random arterial pairs
        mask = rng.random(d_sf.shape) < 0.15
        d_sf = np.where(mask, d_sf * 0.45, d_sf)
    elif family == "ScaleFree":
        # Hub stations (first 3) act as fast express arterial hubs (heterogeneous degree weights)
        hub_bonus = np.ones(Sf)[:, None]
        hub_bonus[:3] = 0.52
        d_sf = d_sf * hub_bonus

    speed_f = float(rng.uniform(25.0, 38.0))
    speed_m = float(rng.uniform(23.0, 35.0))
    t_sf = (d_sf / speed_f + 0.012).astype(np.float32)
    t_sm = (d_sm / speed_m + 0.015).astype(np.float32)

    pref_sf = np.ascontiguousarray(np.argsort(t_sf, axis=0).T, dtype=np.int32)
    pref_sm = np.ascontiguousarray(np.argsort(t_sm, axis=0).T, dtype=np.int32)

    zw = rng.dirichlet(np.full(K, 1.8 if family != "ScaleFree" else 0.7)).astype(np.float32)
    svi = np.clip(rng.beta(1.5, 1.5, K) + 0.15 * (r_z / max(r_z.max(), 1.0) - 0.5), 0.02, 0.98).astype(np.float32)
    s_svi = svi[np.argmin(d_sf, axis=1)]

    # Distinct baseline utilization & ED bay budgets spanning weak-to-strong coupling
    lam_f = float(rng.uniform(2.5, 6.2))
    lam_m = float(rng.uniform(8.0, 17.5))
    als_frac = float(rng.uniform(0.35, 0.55))
    ed_bays = int(rng.integers(8, 16))

    return TwinModel3Tier(
        city=f"{family}_{rep_idx:02d}",
        K=K, S_f=Sf, S_m=Sm,
        cap_f=np.ones(Sf, dtype=np.int32),
        cap_m=np.full(Sm, 2, dtype=np.int32),
        t_sf_zone=t_sf, t_sm_zone=t_sm,
        pref_sf=pref_sf, pref_sm=pref_sm,
        diurnal_f=np.ones(24, dtype=np.float32),
        diurnal_m=np.ones(24, dtype=np.float32),
        frac_j_f=zw, frac_j_ma=zw, frac_j_mb=zw, frac_j_m=zw,
        fire_engine_pmf=np.array([0.85, 0.12, 0.03, 0.0, 0.0, 0.0], dtype=np.float32),
        zone_svi=svi, station_svi=s_svi,
        Lambda_f=lam_f, Lambda_ma=lam_m * als_frac, Lambda_mb=lam_m * (1.0 - als_frac), Lambda_m=lam_m,
        t_turnout_f=1.2 / 60.0, t_turnout_m=1.4 / 60.0,
        handoff_lockin_sec=300.0, recall_cancel_prob=0.80,
        ed_bays=ed_bays, ed_trans_prob=0.68,
        turn_pool_f=np.array([], dtype=np.float32), turn_pool_m=np.array([], dtype=np.float32),
        srv_pool_ff=rng.exponential(0.34, 4096).astype(np.float32),
        srv_pool_fm=rng.exponential(0.22, 4096).astype(np.float32),
        srv_pool_ma_pre=rng.exponential(0.52, 4096).astype(np.float32),
        srv_pool_mb_pre=rng.exponential(0.48, 4096).astype(np.float32),
        ed_offload_pool=rng.exponential(0.75, 4096).astype(np.float32),
        station_f_lat=sf_lat, station_f_lon=sf_lon, zone_lat=z_lat, zone_lon=z_lon,
    )


def _atlas_worker(args: tuple[str, str, str | None, int]) -> list[dict[str, Any]]:
    """Run SC-HMF sweep across ED stress regimes (plus DES verification on real & sample nets)."""
    net_id, family, twin_path, des_sample = args
    if twin_path is not None:
        tw = TwinModel3Tier.from_npz(Path(twin_path))
    else:
        tw = make_network_twin(family, int(net_id.split("_")[-1]))

    bays = max(4, tw.ed_bays)
    cap_ed_rate = bays / max(float(np.mean(tw.ed_offload_pool)), 0.1)
    # Sweep ED background arrival so rho_ed spans ~0.20 to ~1.05
    bg_multipliers = [0.0, 0.20, 0.40, 0.60, 0.78, 0.92]
    stress_real = [1.0, 1.0, 1.2, 1.5, 1.8, 2.2]
    rows = []
    for k_idx, m_bg in enumerate(bg_multipliers):
        sm_mult = stress_real[k_idx] if twin_path is not None else 1.0
        ems_ed_rate = tw.Lambda_m * sm_mult * tw.ed_trans_prob
        bg_rate = max(0.0, m_bg * cap_ed_rate - ems_ed_rate * 0.5)
        h_sep = solve_sc_hmf_3tier(tw, policy=0, ed_bays=bays, ed_bg_rate_hr=bg_rate, stress_m=sm_mult, compute_shadow_price=False)
        h_full = solve_sc_hmf_3tier(tw, policy=2, ed_bays=bays, ed_bg_rate_hr=bg_rate, stress_m=sm_mult, compute_shadow_price=False)
        h_scor = solve_sc_hmf_3tier(tw, policy=5, ed_bays=bays, ed_bg_rate_hr=bg_rate, stress_m=sm_mult, compute_shadow_price=False)

        # Normalized fire collapse & rho_f escalation metrics
        base_rho = max(0.02, h_sep.rho_f)
        delta_rho_rel = (h_full.rho_f - h_sep.rho_f) / max(0.05, 1.0 - base_rho)
        delta_gt6m = (h_full.fire_gt6m_frac - h_sep.fire_gt6m_frac) * 100.0
        norm_gt6_collapse = max(0.0, min(1.0, (h_full.fire_gt6m_frac - h_sep.fire_gt6m_frac) / max(0.03, 1.0 - h_sep.fire_gt6m_frac)))

        row = {
            "network_id": net_id,
            "family": family,
            "is_real_city": twin_path is not None,
            "ed_step": k_idx,
            "ed_bg_rate_hr": float(bg_rate),
            "rho_ed": float(h_full.rho_ed),
            "ed_wall_wait_min": float(h_full.ed_wall_wait_min),
            "rho_m": float(h_full.rho_m),
            "rho_f_sep": float(h_sep.rho_f),
            "rho_f_full": float(h_full.rho_f),
            "rho_f_scor": float(h_scor.rho_f),
            "delta_rho_rel": float(delta_rho_rel),
            "fire_gt6m_sep_pct": float(h_sep.fire_gt6m_frac * 100.0),
            "fire_gt6m_full_pct": float(h_full.fire_gt6m_frac * 100.0),
            "fire_gt6m_scor_pct": float(h_scor.fire_gt6m_frac * 100.0),
            "delta_gt6m_pp": float(delta_gt6m),
            "norm_gt6_collapse": float(norm_gt6_collapse),
            "contagion_c3": float(h_full.contagion_number_c3),
            "contagion_c1_static": float(h_full.contagion_number_c1_static),
            "hmf_ms": float(h_full.solve_ms),
        }
        if des_sample:
            if twin_path is not None:
                h_pi = solve_sc_hmf_3tier(tw, policy=2, ed_bays=bays, ed_bg_rate_hr=bg_rate, stress_m=sm_mult, compute_shadow_price=True, re_solve_fd=True)
                des_seeds = [101, 202, 303]
                rs = [run_des_3tier(tw, policy=0, seed=sd, T_warmup=36.0, T_sim=480.0, ed_bays=bays, ed_bg_rate_hr=bg_rate, stress_m=sm_mult) for sd in des_seeds]
                rf = [run_des_3tier(tw, policy=2, seed=sd, T_warmup=36.0, T_sim=480.0, ed_bays=bays, ed_bg_rate_hr=bg_rate, stress_m=sm_mult) for sd in des_seeds]
                rc = [run_des_3tier(tw, policy=5, seed=sd, T_warmup=36.0, T_sim=480.0, ed_bays=bays, ed_bg_rate_hr=bg_rate, stress_m=sm_mult, amb_als_reserve=2, shadow_pi_f=h_pi.shadow_pi_f) for sd in des_seeds]
                des_rho_sep = float(np.mean([r["rho_f"] for r in rs]))
                des_rho_full = float(np.mean([r["rho_f"] for r in rf]))
                des_rho_scor = float(np.mean([r["rho_f"] for r in rc]))
                des_gt6_s_pct = float(np.mean([r["fire_gt6m_pct"] for r in rs]))
                des_gt6_f_pct = float(np.mean([r["fire_gt6m_pct"] for r in rf]))
                des_gt6_c_pct = float(np.mean([r["fire_gt6m_pct"] for r in rc]))
                des_base_rho = max(0.02, des_rho_sep)
                des_d_rho = max(0.0, min(1.0, (des_rho_full - des_rho_sep) / max(0.05, 1.0 - des_base_rho)))
                des_gt6_s = des_gt6_s_pct / 100.0
                des_gt6_f = des_gt6_f_pct / 100.0
                des_norm_gt6 = max(0.0, min(1.0, (des_gt6_f - des_gt6_s) / max(0.03, 1.0 - des_gt6_s)))
                row["des_rho_ed"] = float(np.mean([r["rho_ed"] for r in rf]))
                row["des_rho_m"] = float(np.mean([r["rho_m"] for r in rf]))
                row["des_rho_f_sep"] = des_rho_sep
                row["des_rho_f_full"] = des_rho_full
                row["des_rho_f_scor"] = des_rho_scor
                row["des_delta_rho_rel"] = float(des_d_rho)
                row["des_gt6m_sep_pct"] = des_gt6_s_pct
                row["des_gt6m_full_pct"] = des_gt6_f_pct
                row["des_gt6m_scor_pct"] = des_gt6_c_pct
                row["des_als_first_scor_min"] = float(np.mean([r["als_first_resp_mean_min"] for r in rc]))
                row["des_norm_gt6_collapse"] = float(des_norm_gt6)
                row["des_ms"] = float(rf[0]["wall_ms"])
            else:
                r_sep = run_des_3tier(tw, policy=0, seed=100 + k_idx, T_warmup=36.0, T_sim=480.0, ed_bays=bays, ed_bg_rate_hr=bg_rate, stress_m=sm_mult)
                r_full = run_des_3tier(tw, policy=2, seed=100 + k_idx, T_warmup=36.0, T_sim=480.0, ed_bays=bays, ed_bg_rate_hr=bg_rate, stress_m=sm_mult)
                des_base_rho = max(0.02, float(r_sep["rho_f"]))
                des_d_rho = max(0.0, min(1.0, (float(r_full["rho_f"]) - float(r_sep["rho_f"])) / max(0.05, 1.0 - des_base_rho)))
                des_gt6_s = float(r_sep["fire_gt6m_pct"]) / 100.0
                des_gt6_f = float(r_full["fire_gt6m_pct"]) / 100.0
                des_norm_gt6 = max(0.0, min(1.0, (des_gt6_f - des_gt6_s) / max(0.03, 1.0 - des_gt6_s)))
                row["des_rho_ed"] = float(r_full["rho_ed"])
                row["des_rho_m"] = float(r_full["rho_m"])
                row["des_rho_f_sep"] = float(r_sep["rho_f"])
                row["des_rho_f_full"] = float(r_full["rho_f"])
                row["des_delta_rho_rel"] = float(des_d_rho)
                row["des_gt6m_sep_pct"] = float(r_sep["fire_gt6m_pct"])
                row["des_gt6m_full_pct"] = float(r_full["fire_gt6m_pct"])
                row["des_norm_gt6_collapse"] = float(des_norm_gt6)
                row["des_ms"] = float(r_full["wall_ms"])
        rows.append(row)
    return rows


def _allocate_exact_plus_pct_amb(tw: TwinModel3Tier, pct: float = 0.20) -> np.ndarray:
    """Allocate round(pct * total_amb_fleet) ambulances greedily to highest-demand bases."""
    cap = tw.cap_m.copy().astype(np.int32)
    n_add = max(1, int(round(pct * int(cap.sum()))))
    nearest_m = tw.pref_sm[:, 0]
    base_dem = np.bincount(nearest_m, weights=tw.Lambda_m * tw.frac_j_m.astype(np.float64), minlength=tw.S_m)
    order = np.argsort(-base_dem)
    for i in range(n_add):
        cap[order[i % len(order)]] += 1
    return cap


def _city_policy_worker(twin_path: str) -> dict[str, Any]:
    """Run all 6 policies + 3-sector hardware counterfactuals + CELF on a real empirical city across 6 CRN seeds."""
    tw = TwinModel3Tier.from_npz(Path(twin_path))
    city = tw.city
    seeds = [101, 202, 303, 404, 505, 606]
    bays = max(4, tw.ed_bays)
    cap_ed_rate = bays / max(float(np.mean(tw.ed_offload_pool)), 0.1)
    ems_ed = tw.Lambda_m * tw.ed_trans_prob

    # Two macro regimes: Empirical Baseline vs Sub-Critical Severe ED Crowding Surge (~rho_ed ~ 0.88)
    regimes = {
        "Baseline": {"ed_bg": 0.0, "ed_scale": 1.0, "stress_m": 1.0},
        "ED_Surge": {"ed_bg": max(0.0, 0.88 * cap_ed_rate - ems_ed * 1.05), "ed_scale": 1.0, "stress_m": 1.05},
    }

    cap_m_plus20 = _allocate_exact_plus_pct_amb(tw, 0.20)
    amb_base_fleet = int(tw.cap_m.sum())
    amb_plus20_fleet = int(cap_m_plus20.sum())

    policy_rows = []
    perseed_rows = []
    frontier_rows = []
    frontier_by_seed_rows = []
    for reg_name, reg_p in regimes.items():
        h_ref = solve_sc_hmf_3tier(tw, policy=2, ed_bays=bays, ed_bg_rate_hr=reg_p["ed_bg"], ed_srv_scale=reg_p["ed_scale"], stress_m=reg_p["stress_m"], re_solve_fd=True)
        pi_ref = h_ref.shadow_pi_f
        pi_const = np.full_like(pi_ref, float(np.mean(pi_ref)))

        # Downstream policies (P0..P5) + Cross-sector benchmarks + Mechanism ablations
        # Tuple: (arm_name, policy, bg_r, ed_sc, use_plus20, res_k, pi_mode, local_alpha, shadow_scale)
        arms = [
            ("Separate (P0)", 0, reg_p["ed_bg"], reg_p["ed_scale"], False, 0, "ref", 1.8, 0.025),
            ("Partial FR (P1)", 1, reg_p["ed_bg"], reg_p["ed_scale"], False, 0, "ref", 1.8, 0.025),
            ("Full FR (P2)", 2, reg_p["ed_bg"], reg_p["ed_scale"], False, 0, "ref", 1.8, 0.025),
            ("Fire-Medic (P3)", 3, reg_p["ed_bg"], reg_p["ed_scale"], False, 0, "ref", 1.8, 0.025),
            ("Guardrail (P4)", 4, reg_p["ed_bg"], reg_p["ed_scale"], False, 2, "ref", 1.8, 0.025),
            ("Coupled-SCOR ($0 HW)", 5, reg_p["ed_bg"], reg_p["ed_scale"], False, 2, "ref", 1.8, 0.025),
            ("ED relief + P0", 0, reg_p["ed_bg"] * 0.5, max(0.55, reg_p["ed_scale"] * 0.65), False, 0, "ref", 1.8, 0.025),
            ("+20% Amb + P0", 0, reg_p["ed_bg"], reg_p["ed_scale"], True, 0, "ref", 1.8, 0.025),
            ("ED relief + P2", 2, reg_p["ed_bg"] * 0.5, max(0.55, reg_p["ed_scale"] * 0.65), False, 0, "ref", 1.8, 0.025),
            ("Synergy (SCOR + ED)", 5, reg_p["ed_bg"] * 0.5, max(0.55, reg_p["ed_scale"] * 0.65), False, 2, "ref", 1.8, 0.025),
            ("Partial FR + Res2", 1, reg_p["ed_bg"], reg_p["ed_scale"], False, 2, "ref", 1.8, 0.025),
            ("SCOR (No Reserve)", 5, reg_p["ed_bg"], reg_p["ed_scale"], False, 0, "ref", 1.8, 0.025),
            ("Constant-Price + Res2", 5, reg_p["ed_bg"], reg_p["ed_scale"], False, 2, "const", 0.0, 0.025),
            ("Local-Feedback + Res2", 5, reg_p["ed_bg"], reg_p["ed_scale"], False, 2, "const", 1.8, 0.025),
            ("Spatial-Pi Only + Res2", 5, reg_p["ed_bg"], reg_p["ed_scale"], False, 2, "ref", 0.0, 0.025),
        ]

        for arm_name, pol, bg_r, ed_sc, use_plus20, res_k, pi_mode, loc_al, sh_sc in arms:
            if use_plus20:
                tw_arm = TwinModel3Tier(
                    city=tw.city, K=tw.K, S_f=tw.S_f, S_m=tw.S_m,
                    cap_f=tw.cap_f, cap_m=cap_m_plus20,
                    t_sf_zone=tw.t_sf_zone, t_sm_zone=tw.t_sm_zone, pref_sf=tw.pref_sf, pref_sm=tw.pref_sm,
                    diurnal_f=tw.diurnal_f, diurnal_m=tw.diurnal_m,
                    frac_j_f=tw.frac_j_f, frac_j_ma=tw.frac_j_ma, frac_j_mb=tw.frac_j_mb, frac_j_m=tw.frac_j_m,
                    fire_engine_pmf=tw.fire_engine_pmf, zone_svi=tw.zone_svi, station_svi=tw.station_svi,
                    Lambda_f=tw.Lambda_f, Lambda_ma=tw.Lambda_ma, Lambda_mb=tw.Lambda_mb, Lambda_m=tw.Lambda_m,
                    t_turnout_f=tw.t_turnout_f, t_turnout_m=tw.t_turnout_m,
                    handoff_lockin_sec=tw.handoff_lockin_sec, recall_cancel_prob=tw.recall_cancel_prob,
                    ed_bays=tw.ed_bays, ed_trans_prob=tw.ed_trans_prob,
                    turn_pool_f=tw.turn_pool_f, turn_pool_m=tw.turn_pool_m,
                    srv_pool_ff=tw.srv_pool_ff, srv_pool_fm=tw.srv_pool_fm,
                    srv_pool_ma_pre=tw.srv_pool_ma_pre, srv_pool_mb_pre=tw.srv_pool_mb_pre,
                    ed_offload_pool=tw.ed_offload_pool,
                    station_f_lat=tw.station_f_lat, station_f_lon=tw.station_f_lon, zone_lat=tw.zone_lat, zone_lon=tw.zone_lon,
                )
            else:
                tw_arm = tw

            pi_use = pi_ref if pi_mode == "ref" else pi_const
            runs = [
                run_des_3tier(
                    tw_arm, policy=pol, seed=sd, T_warmup=48.0, T_sim=480.0,
                    ed_bays=bays, ed_bg_rate_hr=bg_r, ed_srv_scale=ed_sc, stress_m=reg_p["stress_m"],
                    amb_als_reserve=res_k, shadow_pi_f=pi_use, scor_local_alpha=loc_al, scor_shadow_scale=sh_sc,
                )
                for sd in seeds
            ]
            for sd, r in zip(seeds, runs):
                perseed_rows.append({
                    "city": city, "regime": reg_name, "arm": arm_name, "seed": sd,
                    "fire_resp_mean_min": float(r["fire_resp_mean_min"]),
                    "fire_gt6m_pct": float(r["fire_gt6m_pct"]),
                    "als_first_resp_min": float(r["als_first_resp_mean_min"]),
                    "als_le8m_pct": float(100.0 - r["als_gt8m_pct"]),
                    "als_survival": float(r["als_survival_mean"]),
                    "als_svi_wq1_min": float(r["als_svi_wq1_resp_min"]),
                    "als_svi_wq4_min": float(r["als_svi_wq4_resp_min"]),
                    "fire_svi_wq1_gt6m_pct": float(r["fire_svi_wq1_gt6m_pct"]),
                    "fire_svi_wq4_gt6m_pct": float(r["fire_svi_wq4_gt6m_pct"]),
                })
            row = {
                "city": city, "regime": reg_name, "arm": arm_name, "policy": pol,
                "amb_fleet_base": amb_base_fleet,
                "amb_fleet_arm": amb_plus20_fleet if use_plus20 else amb_base_fleet,
                "actual_amb_fleet_pct_added": float(100.0 * (amb_plus20_fleet - amb_base_fleet) / max(1, amb_base_fleet)) if use_plus20 else 0.0,
                "rho_ed": float(np.mean([r["rho_ed"] for r in runs])),
                "ed_wall_wait_min": float(np.mean([r["ed_wall_wait_mean_min"] for r in runs])),
                "rho_m": float(np.mean([r["rho_m"] for r in runs])),
                "rho_f": float(np.mean([r["rho_f"] for r in runs])),
                "fire_resp_mean_min": float(np.mean([r["fire_resp_mean_min"] for r in runs])),
                "fire_resp_p90_min": float(np.mean([r["fire_resp_p90_min"] for r in runs])),
                "fire_gt6m_pct": float(np.mean([r["fire_gt6m_pct"] for r in runs])),
                "fire_gt6m_sd": float(np.std([r["fire_gt6m_pct"] for r in runs], ddof=1)),
                "als_first_resp_min": float(np.mean([r["als_first_resp_mean_min"] for r in runs])),
                "als_amb_resp_min": float(np.mean([r["als_amb_resp_mean_min"] for r in runs])),
                "als_le8m_pct": float(100.0 - np.mean([r["als_gt8m_pct"] for r in runs])),
                "als_survival": float(np.mean([r["als_survival_mean"] for r in runs])),
                "als_survival_sd": float(np.std([r["als_survival_mean"] for r in runs], ddof=1)),
                "als_queued_end_mean": float(np.mean([r["n_als_queued_end"] for r in runs])),
                "fire_queued_end_mean": float(np.mean([r["n_fire_queued_end"] for r in runs])),
                "svi_equity_gap_min": float(np.mean([r["svi_equity_gap_min"] for r in runs])),
                "als_svi_low_min": float(np.mean([r["als_svi_low_resp_min"] for r in runs])),
                "als_svi_high_min": float(np.mean([r["als_svi_high_resp_min"] for r in runs])),
                "als_svi_low_surv": float(np.mean([r["als_svi_low_surv"] for r in runs])),
                "als_svi_high_surv": float(np.mean([r["als_svi_high_surv"] for r in runs])),
                "fire_svi_low_gt6m_pct": float(np.mean([r["fire_svi_low_gt6m_pct"] for r in runs])),
                "fire_svi_high_gt6m_pct": float(np.mean([r["fire_svi_high_gt6m_pct"] for r in runs])),
                "als_svi_wq1_min": float(np.mean([r["als_svi_wq1_resp_min"] for r in runs])),
                "als_svi_wq4_min": float(np.mean([r["als_svi_wq4_resp_min"] for r in runs])),
                "fire_svi_wq1_gt6m_pct": float(np.mean([r["fire_svi_wq1_gt6m_pct"] for r in runs])),
                "fire_svi_wq4_gt6m_pct": float(np.mean([r["fire_svi_wq4_gt6m_pct"] for r in runs])),
                "fire_locked_frac": float(np.mean([r["fire_locked_unit_hr_frac"] for r in runs])),
            }
            policy_rows.append(row)

        if reg_name == "ED_Surge":
            for ctrl_name, pi_use, loc_al in [
                ("Coupled-SCOR", pi_ref, 1.8),
                ("Local-Feedback", pi_const, 1.8),
                ("Constant-Price", pi_const, 0.0),
            ]:
                for sh_sc in [0.004, 0.010, 0.018, 0.025, 0.040, 0.065]:
                    fruns = [
                        run_des_3tier(
                            tw, policy=5, seed=sd, T_warmup=48.0, T_sim=480.0,
                            ed_bays=bays, ed_bg_rate_hr=reg_p["ed_bg"], ed_srv_scale=reg_p["ed_scale"], stress_m=reg_p["stress_m"],
                            amb_als_reserve=2, shadow_pi_f=pi_use, scor_local_alpha=loc_al, scor_shadow_scale=sh_sc,
                        )
                        for sd in seeds
                    ]
                    for sd, r in zip(seeds, fruns):
                        frontier_by_seed_rows.append({
                            "city": city, "controller": ctrl_name, "scor_shadow_scale": sh_sc, "seed": sd,
                            "fire_gt6m_pct": float(r["fire_gt6m_pct"]),
                            "als_first_resp_min": float(r["als_first_resp_mean_min"]),
                            "als_survival": float(r["als_survival_mean"]),
                        })
                    frontier_rows.append({
                        "city": city, "controller": ctrl_name, "scor_shadow_scale": sh_sc,
                        "fire_gt6m_pct": float(np.mean([r["fire_gt6m_pct"] for r in fruns])),
                        "fire_resp_mean_min": float(np.mean([r["fire_resp_mean_min"] for r in fruns])),
                        "als_first_resp_min": float(np.mean([r["als_first_resp_mean_min"] for r in fruns])),
                        "als_le8m_pct": float(100.0 - np.mean([r["als_gt8m_pct"] for r in fruns])),
                        "als_survival": float(np.mean([r["als_survival_mean"] for r in fruns])),
                    })

    # CELF submodular station targeting rollout curve (10%..100%) under ED Surge + Policy 5
    celf = celf_select_stations(tw, max_k=tw.S_f, ed_bg_rate_hr=regimes["ED_Surge"]["ed_bg"], ed_srv_scale=regimes["ED_Surge"]["ed_scale"], stress_m=regimes["ED_Surge"]["stress_m"], fire_penalty_weight=0.008)
    order = celf["selected_order"]
    h_surge = solve_sc_hmf_3tier(tw, policy=2, ed_bays=bays, ed_bg_rate_hr=regimes["ED_Surge"]["ed_bg"], ed_srv_scale=regimes["ED_Surge"]["ed_scale"], stress_m=regimes["ED_Surge"]["stress_m"], re_solve_fd=True)
    celf_rows = []
    for pct in [10, 20, 30, 40, 50, 75, 100]:
        k_st = max(1, int(round(tw.S_f * pct / 100.0)))
        tr_mask = np.zeros(tw.S_f, dtype=np.uint8)
        tr_mask[order[:k_st]] = 1
        r_c = run_des_3tier(
            tw, policy=5, seed=101, T_warmup=36.0, T_sim=420.0,
            ed_bays=bays, ed_bg_rate_hr=regimes["ED_Surge"]["ed_bg"], ed_srv_scale=regimes["ED_Surge"]["ed_scale"], stress_m=regimes["ED_Surge"]["stress_m"],
            amb_als_reserve=2, shadow_pi_f=h_surge.shadow_pi_f, trained_f=tr_mask,
        )
        celf_rows.append({
            "city": city, "pct_stations": pct, "n_stations": k_st,
            "als_survival": float(r_c["als_survival_mean"]),
            "als_first_resp_min": float(r_c["als_first_resp_mean_min"]),
            "fire_gt6m_pct": float(r_c["fire_gt6m_pct"]),
            "cum_celf_share": float(celf["cumulative_share"][min(k_st - 1, len(celf["cumulative_share"]) - 1)]),
        })

    # Station-level physical finite-difference shadow price vs CDC SVI + local demand exposure
    nearest_s_f = np.argmin(tw.t_sf_zone, axis=0)
    st_fire_rate = np.bincount(nearest_s_f, weights=tw.Lambda_f * tw.frac_j_f.astype(np.float64), minlength=tw.S_f)
    st_med_rate = np.bincount(nearest_s_f, weights=tw.Lambda_m * tw.frac_j_m.astype(np.float64), minlength=tw.S_f)
    st_records = [
        {
            "city": city, "station_idx": int(s),
            "lat": float(tw.station_f_lat[s]), "lon": float(tw.station_f_lon[s]),
            "svi": float(tw.station_svi[s]),
            "shadow_pi_f": float(h_surge.shadow_pi_f[s]),
            "station_rho_f": float(h_surge.station_rho_f[s]),
            "log_fire_rate": float(np.log1p(st_fire_rate[s])),
            "log_med_rate": float(np.log1p(st_med_rate[s])),
        }
        for s in range(tw.S_f)
    ]
    return {
        "policy_rows": policy_rows, "perseed_rows": perseed_rows,
        "frontier_rows": frontier_rows, "frontier_by_seed_rows": frontier_by_seed_rows,
        "celf_rows": celf_rows, "station_svi_rows": st_records,
    }


def run_sensitivity_audits(sf_twin_path: Path) -> dict[str, Any]:
    """5x5 hyperparameter heatmap (shadow_scale x local_alpha) + clinical alpha sensitivity."""
    tw = TwinModel3Tier.from_npz(sf_twin_path)
    bays = max(4, tw.ed_bays)
    h_base = solve_sc_hmf_3tier(tw, policy=2, ed_bays=bays)

    grid_rows = []
    for sh_sc in [0.008, 0.015, 0.025, 0.035, 0.050]:
        for loc_al in [0.6, 1.2, 1.8, 2.4, 3.0]:
            r = run_des_3tier(
                tw, policy=5, seed=101, T_warmup=36.0, T_sim=420.0,
                ed_bays=bays, amb_als_reserve=2,
                scor_shadow_scale=sh_sc, scor_local_alpha=loc_al,
                shadow_pi_f=h_base.shadow_pi_f,
            )
            grid_rows.append({
                "scor_shadow_scale": sh_sc, "scor_local_alpha": loc_al,
                "fire_gt6m_pct": float(r["fire_gt6m_pct"]),
                "als_survival": float(r["als_survival_mean"]),
                "rho_f": float(r["rho_f"]),
            })

    alpha_rows = []
    for alpha_c in [0.07, 0.10, 0.14, 0.18, 0.22]:
        for pol, lbl, res_k in [(0, "Separate (P0)", 0), (2, "Full FR (P2)", 0), (5, "Coupled-SCOR", 2)]:
            r = run_des_3tier(
                tw, policy=pol, seed=101, T_warmup=36.0, T_sim=420.0,
                ed_bays=bays, amb_als_reserve=res_k,
                alpha_als_per_min=alpha_c, shadow_pi_f=h_base.shadow_pi_f,
            )
            alpha_rows.append({"alpha_als_per_min": alpha_c, "arm": lbl, "als_survival": float(r["als_survival_mean"]), "fire_gt6m_pct": float(r["fire_gt6m_pct"])})

    return {"hyperparam_5x5": grid_rows, "clinical_alpha_sweep": alpha_rows}


def _sf_pert_worker(args: tuple[str, int, float, float, float, int]) -> dict[str, Any]:
    twin_path, st_idx, bg_r, stress_m, delta_a, bays = args
    tw = TwinModel3Tier.from_npz(Path(twin_path))
    mean_fm = float(np.mean(tw.srv_pool_fm))
    extra_rate = delta_a / max(mean_fm, 1e-6)
    seeds = [101, 202, 303, 404, 505, 606, 707, 808]
    diffs_gt6, diffs_rho = [], []
    for sd in seeds:
        r0 = run_des_3tier(tw, policy=2, seed=sd, T_warmup=48.0, T_sim=2000.0, ed_bays=bays, ed_bg_rate_hr=bg_r, stress_m=stress_m)
        rp = run_des_3tier(tw, policy=2, seed=sd, T_warmup=48.0, T_sim=2000.0, ed_bays=bays, ed_bg_rate_hr=bg_r, stress_m=stress_m, pert_station_idx=st_idx, pert_extra_rate_hr=extra_rate)
        diffs_gt6.append((rp["fire_gt6m_pct"] - r0["fire_gt6m_pct"]) / delta_a)
        diffs_rho.append((rp["rho_f"] - r0["rho_f"]) / delta_a)
    return {
        "station_idx": st_idx,
        "des_pi_gt6m_mean": float(np.mean(diffs_gt6)),
        "des_pi_gt6m_se": float(np.std(diffs_gt6, ddof=1) / math.sqrt(len(seeds))),
        "des_d_rhof_mean": float(np.mean(diffs_rho)),
    }


def validate_shadow_price_vs_des(sf_twin_path: Path) -> dict[str, Any]:
    """Validate conditional fire-subnetwork re-equilibrium SC-HMF Pi_f against paired-CRN DES micro-perturbations."""
    tw = TwinModel3Tier.from_npz(sf_twin_path)
    bays = max(4, tw.ed_bays)
    cap_ed_rate = bays / max(float(np.mean(tw.ed_offload_pool)), 0.1)
    bg_surge = max(0.0, 0.88 * cap_ed_rate - tw.Lambda_m * tw.ed_trans_prob * 1.05)
    h_full = solve_sc_hmf_3tier(tw, policy=2, ed_bays=bays, ed_bg_rate_hr=bg_surge, stress_m=1.05, re_solve_fd=True, fd_delta=0.02)
    h_full_d18 = solve_sc_hmf_3tier(tw, policy=2, ed_bays=bays, ed_bg_rate_hr=bg_surge, stress_m=1.05, re_solve_fd=True, fd_delta=0.18)
    h_frozen = solve_sc_hmf_3tier(tw, policy=2, ed_bays=bays, ed_bg_rate_hr=bg_surge, stress_m=1.05, re_solve_fd=False, fd_delta=0.02)

    delta_a = 0.18
    tasks = [(str(sf_twin_path), s, bg_surge, 1.05, delta_a, bays) for s in range(tw.S_f)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        des_rows = list(ex.map(_sf_pert_worker, tasks))
    df_v = pd.DataFrame(des_rows).sort_values("station_idx").reset_index(drop=True)
    df_v["hmf_full_pi_f"] = h_full.shadow_pi_f
    df_v["hmf_full_d18_pi_f"] = h_full_d18.shadow_pi_f
    df_v["hmf_frozen_pi_f"] = h_frozen.shadow_pi_f
    df_v["station_rho_f"] = h_full.station_rho_f
    df_v["station_svi"] = tw.station_svi
    df_v.to_csv(RESULTS / "shadow_price_des_validation.csv", index=False)

    hmf_v = df_v["hmf_full_pi_f"].to_numpy()
    hmf18_v = df_v["hmf_full_d18_pi_f"].to_numpy()
    frz_v = df_v["hmf_frozen_pi_f"].to_numpy()
    des_v = df_v["des_pi_gt6m_mean"].to_numpy()
    pr_full, pp_full = stats.pearsonr(hmf_v, des_v)
    sr_full, sp_full = stats.spearmanr(hmf_v, des_v)
    sl_02, ic_02, _, _, _ = stats.linregress(hmf_v, des_v)
    pr_18, pp_18 = stats.pearsonr(hmf18_v, des_v)
    sr_18, sp_18 = stats.spearmanr(hmf18_v, des_v)
    sl_18, ic_18, _, _, _ = stats.linregress(hmf18_v, des_v)
    sign_agree = float(100.0 * np.mean(des_v > 0.0))
    res = {
        "n_stations": int(tw.S_f),
        "delta_a_unit_hr": delta_a,
        "hmf_full_mean": float(np.mean(hmf_v)),
        "hmf_full_d18_mean": float(np.mean(hmf18_v)),
        "hmf_frozen_mean": float(np.mean(frz_v)),
        "des_pi_mean": float(np.mean(des_v)),
        "des_over_hmf_ratio_d02": float(np.mean(des_v) / max(np.mean(hmf_v), 1e-9)),
        "des_over_hmf_ratio_d18": float(np.mean(des_v) / max(np.mean(hmf18_v), 1e-9)),
        "spillover_uplift_pct": float(100.0 * (np.mean(hmf_v) / max(np.mean(frz_v), 1e-9) - 1.0)),
        "pearson_r_hmf_vs_des": float(pr_full),
        "pearson_p": float(pp_full),
        "spearman_rho_hmf_vs_des": float(sr_full),
        "spearman_p": float(sp_full),
        "cal_slope_d02": float(sl_02),
        "cal_intercept_d02": float(ic_02),
        "pearson_r_d18": float(pr_18),
        "pearson_p_d18": float(pp_18),
        "spearman_rho_d18": float(sr_18),
        "cal_slope_d18": float(sl_18),
        "cal_intercept_d18": float(ic_18),
        "des_positive_sign_pct": sign_agree,
    }
    (RESULTS / "shadow_price_des_validation.json").write_text(json.dumps(res, indent=2))
    return res


def build_sf_244tract_choropleth(sf_twin_path: Path, station_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Map San Francisco's 244 Census Tracts to CDC SVI + station occupancy/Pi_f with station-clustered & 2-km block SEs."""
    gj = json.loads((RAW / "geo" / "sf_census_tracts_2020.geojson").read_text())
    svi = pd.read_csv(RAW / "geo" / "svi_2022_california.csv", dtype=str)
    svi["svi"] = pd.to_numeric(svi["RPL_THEMES"], errors="coerce")
    svi_map = dict(zip(svi["FIPS"], svi["svi"]))

    sf_st = station_df[station_df["city"] == "San Francisco"].copy()
    st_lat = sf_st["lat"].to_numpy()
    st_lon = sf_st["lon"].to_numpy()
    st_pi = sf_st["shadow_pi_f"].to_numpy()
    st_rho = sf_st["station_rho_f"].to_numpy()

    rows = []
    for feat in gj["features"]:
        pr = feat["properties"]
        geoid = str(pr["GEOID"])
        clat = float(pr["CENTLAT"])
        clon = float(pr["CENTLON"])
        d = np.hypot((clat - st_lat) * 111.0, (clon - st_lon) * 88.0)
        idx = int(np.argmin(d))
        svi_val = svi_map.get(geoid, np.nan)
        rows.append({
            "geoid": geoid, "tract_name": pr.get("NAME", ""),
            "centlat": clat, "centlon": clon,
            "svi": float(svi_val) if pd.notna(svi_val) and float(svi_val) >= 0 else np.nan,
            "nearest_station_idx": idx,
            "shadow_pi_f": float(st_pi[idx]),
            "station_rho_f": float(st_rho[idx]),
            "dist_station_km": float(d[idx]),
        })
    df = pd.DataFrame(rows)
    df["block_2km"] = pd.factorize(
        (np.floor((df["centlat"] - df["centlat"].min()) * 111.0 / 2.0).astype(int)).astype(str)
        + "_"
        + (np.floor((df["centlon"] - df["centlon"].min()) * 88.0 / 2.0).astype(int)).astype(str)
    )[0]

    sub = df.dropna(subset=["svi"]).copy()
    q25, q75 = sub["svi"].quantile(0.25), sub["svi"].quantile(0.75)
    q1 = sub[sub["svi"] <= q25]
    q4 = sub[sub["svi"] >= q75]

    rng = np.random.default_rng(2026)

    def _cluster_boot(col: str, cluster_col: str, n_boot: int = 4000) -> dict[str, Any]:
        c_ids = sub[cluster_col].unique()
        groups = [sub[sub[cluster_col] == c] for c in c_ids]
        obs_q4, obs_q1 = float(q4[col].mean()), float(q1[col].mean())
        obs_diff = obs_q4 - obs_q1
        obs_ratio = obs_q4 / max(obs_q1, 1e-12)
        b_diffs, b_ratios = [], []
        for _ in range(n_boot):
            draw = rng.integers(0, len(groups), size=len(groups))
            bdf = pd.concat([groups[i] for i in draw], ignore_index=True)
            bq1 = bdf[bdf["svi"] <= bdf["svi"].quantile(0.25)]
            bq4 = bdf[bdf["svi"] >= bdf["svi"].quantile(0.75)]
            if len(bq1) >= 5 and len(bq4) >= 5:
                m4, m1 = float(bq4[col].mean()), float(bq1[col].mean())
                b_diffs.append(m4 - m1)
                b_ratios.append(m4 / max(m1, 1e-12))
        bd = np.asarray(b_diffs, dtype=np.float64)
        p_two = float(max(1.0 / (len(bd) + 1), 2.0 * min(np.mean(bd <= 0.0), np.mean(bd >= 0.0))))
        return {
            "q4_mean": obs_q4, "q1_mean": obs_q1, "diff_q4_q1": obs_diff, "ratio_q4_q1": obs_ratio,
            "diff_ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
            "ratio_ci95": [float(np.percentile(b_ratios, 2.5)), float(np.percentile(b_ratios, 97.5))],
            "cluster_boot_p": p_two,
            "n_clusters": int(len(c_ids)),
            "tract_mwu_p_ref": float(stats.mannwhitneyu(q4[col], q1[col], alternative="two-sided")[1]),
        }

    eq_stats = {
        "n_tracts_total": int(len(df)), "n_tracts_svi": int(len(sub)),
        "station_clustered_rho_f": _cluster_boot("station_rho_f", "nearest_station_idx"),
        "block2km_rho_f": _cluster_boot("station_rho_f", "block_2km"),
        "station_clustered_pi_f": _cluster_boot("shadow_pi_f", "nearest_station_idx"),
        "station_clustered_dist_km": _cluster_boot("dist_station_km", "nearest_station_idx"),
    }
    return df, eq_stats


def _cluster_boot_des_hill(df_sub: pd.DataFrame, pred: np.ndarray, true_vals: np.ndarray, n_boot: int = 2000) -> dict[str, Any]:
    """Network-clustered bootstrap 95% CIs for R2 and RMSE across independent DES outcomes."""
    nets = df_sub["network_id"].unique()
    idx_groups = [np.where(df_sub["network_id"].to_numpy() == nid)[0] for nid in nets]
    rng = np.random.default_rng(2026)

    def _calc(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float]:
        ss_r = float(np.sum((yt - yp) ** 2))
        ss_t = float(np.sum((yt - np.mean(yt)) ** 2))
        return 1.0 - ss_r / max(ss_t, 1e-12), float(np.sqrt(np.mean((yt - yp) ** 2)))

    r2_0, rmse_0 = _calc(true_vals, pred)
    r2_b, rmse_b = [], []
    for _ in range(n_boot):
        draw = rng.integers(0, len(idx_groups), size=len(idx_groups))
        sel = np.concatenate([idx_groups[i] for i in draw])
        rr, rm = _calc(true_vals[sel], pred[sel])
        r2_b.append(rr)
        rmse_b.append(rm)
    return {
        "n_networks": int(len(nets)), "n_points": int(len(true_vals)),
        "R2": r2_0, "R2_ci95": [float(np.percentile(r2_b, 2.5)), float(np.percentile(r2_b, 97.5))],
        "RMSE": rmse_0, "RMSE_ci95": [float(np.percentile(rmse_b, 2.5)), float(np.percentile(rmse_b, 97.5))],
    }


def main():
    t_start = time.perf_counter()
    twin_files = sorted(TWINS_DIR.glob("*.npz"))
    print(f"[STEP 4.1] Found {len(twin_files)} clean-room city twins: {[p.stem for p in twin_files]}", flush=True)

    # 1. 128-Network 3-Tier Collapse Atlas (real twins + 120 synthetic across 6 families; independent DES on ALL 8 real + 30 synthetic)
    tasks = []
    for p in twin_files:
        tasks.append((p.stem, "Real_City", str(p), 1))
    families = ["Monocentric", "Polycentric", "Grid", "SmallWorld", "ScaleFree", "Sprawl"]
    for fam in families:
        for rep in range(20):
            tasks.append((f"{fam}_{rep:02d}", fam, None, 1 if rep < 5 else 0))

    print(f"[STEP 4.2] Running {len(tasks)}-network 3-tier collapse atlas (max_workers=4)...", flush=True)
    atlas_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res_list in ex.map(_atlas_worker, tasks):
            atlas_rows.extend(res_list)

    df_atlas = pd.DataFrame(atlas_rows)
    df_atlas.to_csv(RESULTS / "step4_128network_atlas.csv", index=False)

    # Evaluate zero-parameter min(1, C3), 2-param Hill morphospace fit, LOFO CV, and NON-CIRCULAR Independent DES Validation
    c3 = df_atlas["contagion_c3"].to_numpy()
    y_rel = np.clip(df_atlas["delta_rho_rel"].to_numpy(), 0.0, 1.0)
    y_gt6 = df_atlas["norm_gt6_collapse"].to_numpy()

    def _hill(x: np.ndarray, c50: float, h: float) -> np.ndarray:
        xh = np.power(np.maximum(x, 1e-6), h)
        return xh / (c50 ** h + xh)

    popt_rel, _ = optimize.curve_fit(_hill, c3, y_rel, p0=[0.6, 2.0], bounds=([0.05, 0.3], [5.0, 8.0]))
    popt_gt6, _ = optimize.curve_fit(_hill, c3, y_gt6, p0=[0.6, 2.0], bounds=([0.05, 0.3], [5.0, 8.0]))

    # Frozen synthetic-only SC-HMF fit -> predict independent held-out DES (all 38 nets & 8 real cities)
    syn_mask = ~df_atlas["is_real_city"]
    popt_syn_hmf, _ = optimize.curve_fit(_hill, c3[syn_mask], y_rel[syn_mask], p0=[0.6, 2.0], bounds=([0.05, 0.3], [5.0, 8.0]))

    def _r2_rmse(y_t: np.ndarray, y_p: np.ndarray) -> tuple[float, float]:
        ss_res = float(np.sum((y_t - y_p) ** 2))
        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12), float(np.sqrt(np.mean((y_t - y_p) ** 2)))

    r2_hill_rel, rmse_hill_rel = _r2_rmse(y_rel, _hill(c3, *popt_rel))
    r2_hill_gt6, rmse_hill_gt6 = _r2_rmse(y_gt6, _hill(c3, *popt_gt6))
    r2_zero_rel, rmse_zero_rel = _r2_rmse(y_rel, c3 / (1.0 + np.maximum(c3, 0.0)))
    c1 = df_atlas["contagion_c1_static"].to_numpy()
    popt_c1, _ = optimize.curve_fit(_hill, c1, y_rel, p0=[0.6, 2.0], bounds=([0.02, 0.2], [5.0, 8.0]))
    r2_c1_rel, rmse_c1_rel = _r2_rmse(y_rel, _hill(c1, *popt_c1))
    popt_c1_gt6, _ = optimize.curve_fit(_hill, c1, y_gt6, p0=[0.6, 2.0], bounds=([0.02, 0.2], [5.0, 8.0]))
    r2_c1_gt6, rmse_c1_gt6 = _r2_rmse(y_gt6, _hill(c1, *popt_c1_gt6))

    # Non-circular independent DES scaling test (frozen synthetic parameters predicting independent DES delta_rho_rel & >6m collapse)
    des_sub = df_atlas.dropna(subset=["des_delta_rho_rel"]).copy()
    des_syn = des_sub[~des_sub["is_real_city"]].copy()
    des_real = des_sub[des_sub["is_real_city"]].copy()

    # Fit Hill purely on 30 synthetic DES networks -> test strictly out-of-sample on 8 real-city DES networks
    popt_syn_des, _ = optimize.curve_fit(_hill, des_syn["contagion_c3"].to_numpy(), des_syn["des_delta_rho_rel"].to_numpy(), p0=[0.6, 2.0], bounds=([0.05, 0.3], [5.0, 8.0]))
    des_val_all = _cluster_boot_des_hill(des_sub, _hill(des_sub["contagion_c3"].to_numpy(), *popt_syn_hmf), des_sub["des_delta_rho_rel"].to_numpy())
    des_val_real_from_hmf = _cluster_boot_des_hill(des_real, _hill(des_real["contagion_c3"].to_numpy(), *popt_syn_hmf), des_real["des_delta_rho_rel"].to_numpy())
    des_val_real_from_des = _cluster_boot_des_hill(des_real, _hill(des_real["contagion_c3"].to_numpy(), *popt_syn_des), des_real["des_delta_rho_rel"].to_numpy())
    des_gt6_val_all = _cluster_boot_des_hill(des_sub, _hill(des_sub["contagion_c3"].to_numpy(), *popt_gt6), des_sub["des_norm_gt6_collapse"].to_numpy())

    # Apples-to-apples static C1 evaluation on the IDENTICAL held-out DES targets
    popt_c1_syn_hmf, _ = optimize.curve_fit(_hill, c1[syn_mask], y_rel[syn_mask], p0=[0.6, 2.0], bounds=([0.02, 0.2], [5.0, 8.0]))
    popt_c1_syn_des, _ = optimize.curve_fit(_hill, des_syn["contagion_c1_static"].to_numpy(), des_syn["des_delta_rho_rel"].to_numpy(), p0=[0.6, 2.0], bounds=([0.02, 0.2], [5.0, 8.0]))
    des_c1_all = _cluster_boot_des_hill(des_sub, _hill(des_sub["contagion_c1_static"].to_numpy(), *popt_c1_syn_hmf), des_sub["des_delta_rho_rel"].to_numpy())
    des_c1_real_from_hmf = _cluster_boot_des_hill(des_real, _hill(des_real["contagion_c1_static"].to_numpy(), *popt_c1_syn_hmf), des_real["des_delta_rho_rel"].to_numpy())
    des_c1_real_from_des = _cluster_boot_des_hill(des_real, _hill(des_real["contagion_c1_static"].to_numpy(), *popt_c1_syn_des), des_real["des_delta_rho_rel"].to_numpy())

    # Subcritical vs Supercritical SC-HMF vs DES agreement
    sub_crit = des_sub[des_sub["rho_ed"] < 0.95]
    sup_crit = des_sub[des_sub["rho_ed"] >= 0.95]
    hmf_des_r = float(np.corrcoef(des_sub["rho_f_full"], des_sub["des_rho_f_full"])[0, 1])
    hmf_des_mae = float(np.mean(np.abs(des_sub["rho_f_full"] - des_sub["des_rho_f_full"])))
    hmf_des_sub_r = float(np.corrcoef(sub_crit["rho_f_full"], sub_crit["des_rho_f_full"])[0, 1]) if len(sub_crit) > 5 else np.nan
    hmf_des_sup_r = float(np.corrcoef(sup_crit["rho_f_full"], sup_crit["des_rho_f_full"])[0, 1]) if len(sup_crit) > 5 else np.nan

    print(f"  Static C1 R2={r2_c1_rel:.4f} vs SC-HMF C3 R2={r2_hill_rel:.4f} | Out-of-sample DES R2 (38 nets)={des_val_all['R2']:.4f} {des_val_all['R2_ci95']} | Real-8 DES R2={des_val_real_from_des['R2']:.4f}", flush=True)

    # Leave-one-family-out CV
    lofo_r2 = {}
    for fam in families + ["Real_City"]:
        tr = df_atlas["family"] != fam
        te = df_atlas["family"] == fam
        po, _ = optimize.curve_fit(_hill, c3[tr], y_rel[tr], p0=[0.6, 2.0], bounds=([0.05, 0.3], [5.0, 8.0]))
        r2_te, _ = _r2_rmse(y_rel[te], _hill(c3[te], *po))
        lofo_r2[fam] = float(r2_te)

    # Apples-to-apples 10-seed full-year (8,760h) DES vs SC-HMF speedup benchmark
    bench_sp = []
    for cslug in ["san_francisco", "cincinnati", "los_angeles"]:
        cp = TWINS_DIR / f"{cslug}.npz"
        if cp.exists():
            tw_b = TwinModel3Tier.from_npz(cp)
            hb = solve_sc_hmf_3tier(tw_b, policy=2, compute_shadow_price=False)
            t_des_tot = sum(run_des_3tier(tw_b, policy=2, seed=sd, T_warmup=48.0, T_sim=8760.0)["wall_ms"] for sd in range(10))
            sp = t_des_tot / max(hb.solve_ms, 0.05)
            bench_sp.append({"city": cslug, "des_10seed_yr_ms": float(t_des_tot), "hmf_ms": float(hb.solve_ms), "speedup_x": float(sp)})
    speedup = float(np.median([b["speedup_x"] for b in bench_sp])) if bench_sp else 1.0

    # 2. 8-City Multi-Seed 3-Sector Policy Benchmark + Ablations + CELF
    print("[STEP 4.3] Running 8-city 6-seed CRN 3-sector policy benchmark + ablations + CELF (max_workers=4)...", flush=True)
    pol_rows, perseed_rows, frontier_rows, frontier_seed_rows, celf_rows, st_rows = [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res_c in ex.map(_city_policy_worker, [str(p) for p in twin_files]):
            pol_rows.extend(res_c["policy_rows"])
            perseed_rows.extend(res_c["perseed_rows"])
            frontier_rows.extend(res_c["frontier_rows"])
            frontier_seed_rows.extend(res_c["frontier_by_seed_rows"])
            celf_rows.extend(res_c["celf_rows"])
            st_rows.extend(res_c["station_svi_rows"])

    df_pol = pd.DataFrame(pol_rows)
    df_seed = pd.DataFrame(perseed_rows)
    df_front = pd.DataFrame(frontier_rows)
    df_front_seed = pd.DataFrame(frontier_seed_rows)
    df_celf = pd.DataFrame(celf_rows)
    df_st = pd.DataFrame(st_rows)
    df_pol.to_csv(RESULTS / "step4_8city_policies.csv", index=False)
    df_seed.to_csv(RESULTS / "step4_8city_policies_perseed.csv", index=False)
    df_front.to_csv(RESULTS / "step4_scor_ablation_frontier.csv", index=False)
    df_front_seed.to_csv(RESULTS / "step4_scor_ablation_frontier_by_seed.csv", index=False)
    df_celf.to_csv(RESULTS / "step4_8city_celf.csv", index=False)
    df_st.to_csv(RESULTS / "step4_station_svi_shadow.csv", index=False)

    # 6-seed paired comparisons (Coupled-SCOR vs key baselines & ablations across 8-city means in ED_Surge)
    seed_means = df_seed[df_seed["regime"] == "ED_Surge"].groupby(["arm", "seed"], as_index=False)[["fire_gt6m_pct", "fire_resp_mean_min", "als_first_resp_min", "als_le8m_pct", "als_survival"]].mean()
    scor_s = seed_means[seed_means["arm"] == "Coupled-SCOR ($0 HW)"].sort_values("seed").reset_index(drop=True)
    comp_arms = ["Full FR (P2)", "Partial FR (P1)", "Partial FR + Res2", "SCOR (No Reserve)", "Constant-Price + Res2", "Local-Feedback + Res2", "Spatial-Pi Only + Res2", "+20% Amb + P0", "ED relief + P0", "Separate (P0)"]
    paired_ci_rows = []
    tcrit5 = float(stats.t.ppf(0.975, df=5))
    for ca in comp_arms:
        sub_s = seed_means[seed_means["arm"] == ca].sort_values("seed").reset_index(drop=True)
        row_c = {"comparator": ca}
        for col in ("fire_gt6m_pct", "fire_resp_mean_min", "als_first_resp_min", "als_le8m_pct", "als_survival"):
            d = scor_s[col].to_numpy() - sub_s[col].to_numpy()
            m = float(np.mean(d))
            sd = float(np.std(d, ddof=1))
            hw = tcrit5 * sd / math.sqrt(len(d))
            _, p_t = stats.ttest_rel(scor_s[col].to_numpy(), sub_s[col].to_numpy())
            row_c[f"d_{col}_mean"] = m
            row_c[f"d_{col}_ci95_lo"] = m - hw
            row_c[f"d_{col}_ci95_hi"] = m + hw
            row_c[f"d_{col}_p"] = float(p_t)
        paired_ci_rows.append(row_c)
    pd.DataFrame(paired_ci_rows).to_csv(RESULTS / "step4_policy_paired_cis.csv", index=False)

    # Bounds-checked non-dominated Pareto envelope + per-seed common-cap comparisons (NO out-of-support extrapolation!)
    def _nondominated_mask(sub: pd.DataFrame) -> np.ndarray:
        f_vals = sub["fire_gt6m_pct"].to_numpy()
        u_vals = sub["als_survival"].to_numpy()
        keep = np.ones(len(sub), dtype=bool)
        for i in range(len(sub)):
            for j in range(len(sub)):
                if i != j and f_vals[j] <= f_vals[i] + 1e-12 and u_vals[j] >= u_vals[i] - 1e-12:
                    if f_vals[j] < f_vals[i] - 1e-12 or u_vals[j] > u_vals[i] + 1e-12:
                        keep[i] = False
                        break
        return keep

    def _safe_interp(x_arr: np.ndarray, y_arr: np.ndarray, target: float) -> tuple[bool, float | None]:
        lo, hi = float(np.min(x_arr)), float(np.max(x_arr))
        if target < lo or target > hi:
            return False, None
        order = np.argsort(x_arr)
        return True, float(np.interp(target, x_arr[order], y_arr[order]))

    f_agg = df_front.groupby(["controller", "scor_shadow_scale"], as_index=False)[["fire_gt6m_pct", "als_first_resp_min", "als_survival"]].mean()
    p1_als_mean = float(df_pol[(df_pol["regime"] == "ED_Surge") & (df_pol["arm"] == "Partial FR (P1)")]["als_first_resp_min"].mean())
    matched_frontier = {}
    nondom_summary = {}
    for ctrl in ("Coupled-SCOR", "Local-Feedback", "Constant-Price"):
        sub_c = f_agg[f_agg["controller"] == ctrl].sort_values("fire_gt6m_pct").reset_index(drop=True)
        nd_mask = _nondominated_mask(sub_c)
        sub_nd = sub_c[nd_mask].sort_values("fire_gt6m_pct").reset_index(drop=True)
        in_f30, u_at_30 = _safe_interp(sub_nd["fire_gt6m_pct"].to_numpy(), sub_nd["als_survival"].to_numpy(), 30.0)
        _, a_at_30 = _safe_interp(sub_nd["fire_gt6m_pct"].to_numpy(), sub_nd["als_first_resp_min"].to_numpy(), 30.0)
        in_p1, f_at_p1 = _safe_interp(sub_c["als_first_resp_min"].to_numpy(), sub_c["fire_gt6m_pct"].to_numpy(), p1_als_mean)
        best_u_row = sub_nd.loc[sub_nd["als_survival"].idxmax()]
        cap30 = sub_nd[sub_nd["fire_gt6m_pct"] <= 30.0]
        cap30_best = cap30.loc[cap30["als_survival"].idxmax()] if len(cap30) else best_u_row
        matched_frontier[ctrl] = {
            "als_support_min_max": [float(sub_c["als_first_resp_min"].min()), float(sub_c["als_first_resp_min"].max())],
            "fire_support_min_max": [float(sub_c["fire_gt6m_pct"].min()), float(sub_c["fire_gt6m_pct"].max())],
            "partial_fr_als_target_min": p1_als_mean,
            "partial_fr_als_in_support": in_p1,
            "fire_gt6m_at_partial_fr_als": f_at_p1,
            "fire30_in_support": in_f30,
            "u_als_at_30pct_fire_nondom": u_at_30,
            "als_min_at_30pct_fire_nondom": a_at_30,
            "nondom_scales": [float(x) for x in sub_nd["scor_shadow_scale"].tolist()],
        }
        nondom_summary[ctrl] = {
            "best_u_scale": float(best_u_row["scor_shadow_scale"]),
            "best_u_fire_gt6m_pct": float(best_u_row["fire_gt6m_pct"]),
            "best_u_als_min": float(best_u_row["als_first_resp_min"]),
            "best_u_als_survival": float(best_u_row["als_survival"]),
            "cap30_best_scale": float(cap30_best["scor_shadow_scale"]),
            "cap30_best_fire_gt6m_pct": float(cap30_best["fire_gt6m_pct"]),
            "cap30_best_als_min": float(cap30_best["als_first_resp_min"]),
            "cap30_best_als_survival": float(cap30_best["als_survival"]),
        }

    # Per-seed 8-city means across frontier points for paired CIs on non-dominated envelope & Fire=30% interpolation
    fs_agg = df_front_seed.groupby(["controller", "scor_shadow_scale", "seed"], as_index=False)[["fire_gt6m_pct", "als_first_resp_min", "als_survival"]].mean()
    seeds_f = sorted(fs_agg["seed"].unique())
    nondom_paired_rows = []
    # (a) Per-seed interpolated U_ALS at exact Fire >6m = 30.0% across non-dominated hull
    u30_by_ctrl: dict[str, list[float]] = {c: [] for c in ("Coupled-SCOR", "Local-Feedback", "Constant-Price")}
    best_by_ctrl: dict[str, list[tuple[float, float, float]]] = {c: [] for c in ("Coupled-SCOR", "Local-Feedback", "Constant-Price")}
    cap30_by_ctrl: dict[str, list[tuple[float, float, float]]] = {c: [] for c in ("Coupled-SCOR", "Local-Feedback", "Constant-Price")}
    for sd in seeds_f:
        for c in ("Coupled-SCOR", "Local-Feedback", "Constant-Price"):
            sub_sd = fs_agg[(fs_agg["controller"] == c) & (fs_agg["seed"] == sd)].sort_values("fire_gt6m_pct").reset_index(drop=True)
            nd_sd = sub_sd[_nondominated_mask(sub_sd)].sort_values("fire_gt6m_pct")
            ok_s, val_s = _safe_interp(nd_sd["fire_gt6m_pct"].to_numpy(), nd_sd["als_survival"].to_numpy(), 30.0)
            if ok_s and val_s is not None:
                u30_by_ctrl[c].append(val_s)
            sc_b = nondom_summary[c]["best_u_scale"]
            rb = sub_sd[sub_sd["scor_shadow_scale"] == sc_b].iloc[0]
            best_by_ctrl[c].append((float(rb["fire_gt6m_pct"]), float(rb["als_first_resp_min"]), float(rb["als_survival"])))
            sc_c = nondom_summary[c]["cap30_best_scale"]
            rc = sub_sd[sub_sd["scor_shadow_scale"] == sc_c].iloc[0]
            cap30_by_ctrl[c].append((float(rc["fire_gt6m_pct"]), float(rc["als_first_resp_min"]), float(rc["als_survival"])))

    for comp_c in ("Local-Feedback", "Constant-Price"):
        row_np: dict[str, Any] = {"comparator": comp_c}
        if len(u30_by_ctrl["Coupled-SCOR"]) == len(seeds_f) and len(u30_by_ctrl[comp_c]) == len(seeds_f):
            du = np.array(u30_by_ctrl["Coupled-SCOR"]) - np.array(u30_by_ctrl[comp_c])
            mu = float(np.mean(du))
            hwu = tcrit5 * float(np.std(du, ddof=1)) / math.sqrt(len(du))
            _, pu = stats.ttest_rel(u30_by_ctrl["Coupled-SCOR"], u30_by_ctrl[comp_c])
            row_np.update({"d_u_at_30pct_mean": mu, "d_u_at_30pct_ci95_lo": mu - hwu, "d_u_at_30pct_ci95_hi": mu + hwu, "d_u_at_30pct_p": float(pu)})
        else:
            row_np.update({"d_u_at_30pct_mean": np.nan, "d_u_at_30pct_ci95_lo": np.nan, "d_u_at_30pct_ci95_hi": np.nan, "d_u_at_30pct_p": np.nan})
        for lbl, dmap in [("cap30", cap30_by_ctrl), ("best_u", best_by_ctrl)]:
            a_arr = np.array(dmap["Coupled-SCOR"])
            b_arr = np.array(dmap[comp_c])
            for j_col, m_col in enumerate(["fire_gt6m_pct", "als_min", "u_als"]):
                dv = a_arr[:, j_col] - b_arr[:, j_col]
                md = float(np.mean(dv))
                hw = tcrit5 * float(np.std(dv, ddof=1)) / math.sqrt(len(dv))
                _, pv = stats.ttest_rel(a_arr[:, j_col], b_arr[:, j_col])
                row_np[f"{lbl}_d_{m_col}_mean"] = md
                row_np[f"{lbl}_d_{m_col}_ci95_lo"] = md - hw
                row_np[f"{lbl}_d_{m_col}_ci95_hi"] = md + hw
                row_np[f"{lbl}_d_{m_col}_p"] = float(pv)
        nondom_paired_rows.append(row_np)
    pd.DataFrame(nondom_paired_rows).to_csv(RESULTS / "step4_nondominated_frontier_paired.csv", index=False)

    # Multi-company 64-unit ENGINE+TRUCK SF sensitivity audit under ED Surge (6 CRN seeds)
    sf64_rows = []
    sf64_npz = RESULTS / "san_francisco_et64.npz"
    if sf64_npz.exists():
        tw64 = TwinModel3Tier.from_npz(sf64_npz)
        bays64 = max(4, tw64.ed_bays)
        cap_ed64 = bays64 / max(float(np.mean(tw64.ed_offload_pool)), 0.1)
        bg64 = max(0.0, 0.88 * cap_ed64 - tw64.Lambda_m * 1.05 * tw64.ed_trans_prob)
        pi64 = solve_sc_hmf_3tier(tw64, policy=2, ed_bays=bays64, ed_bg_rate_hr=bg64, stress_m=1.05, re_solve_fd=True).shadow_pi_f
        for arm_lbl, pol64, res64 in [("Separate (P0)", 0, 0), ("Partial FR (P1)", 1, 0), ("Full FR (P2)", 2, 0), ("Coupled-SCOR ($0 HW)", 5, 2)]:
            runs64 = [run_des_3tier(tw64, policy=pol64, seed=sd, T_warmup=48.0, T_sim=480.0, ed_bays=bays64, ed_bg_rate_hr=bg64, stress_m=1.05, amb_als_reserve=res64, shadow_pi_f=pi64, scor_shadow_scale=0.025) for sd in [101, 202, 303, 404, 505, 606]]
            sf64_rows.append({
                "arm": arm_lbl, "cap_f_total": int(tw64.cap_f.sum()),
                "fire_resp_mean_min": float(np.mean([r["fire_resp_mean_min"] for r in runs64])),
                "fire_gt6m_pct": float(np.mean([r["fire_gt6m_pct"] for r in runs64])),
                "als_first_resp_min": float(np.mean([r["als_first_resp_mean_min"] for r in runs64])),
                "als_survival": float(np.mean([r["als_survival_mean"] for r in runs64])),
                "rho_f": float(np.mean([r["rho_f"] for r in runs64])),
            })
        pd.DataFrame(sf64_rows).to_csv(RESULTS / "step4_sf_64u_sensitivity.csv", index=False)

    # 3. 7-City US Stratified CDC SVI Shadow-Price Analysis + TOST Equivalence + SF 244-Tract Station-Clustered Equity
    us_st = df_st[df_st["city"] != "Edmonton"].copy()
    us_st["pi_centered"] = us_st["shadow_pi_f"] - us_st.groupby("city")["shadow_pi_f"].transform("mean")
    us_st["svi_centered"] = us_st["svi"] - us_st.groupby("city")["svi"].transform("mean")
    r_within, p_within = stats.pearsonr(us_st["svi_centered"], us_st["pi_centered"])
    rho_sp, p_sp = stats.spearmanr(us_st["svi_centered"], us_st["pi_centered"])

    # Formal TOST for Fisher-z r within [-0.20, +0.20] and [-0.15, +0.15]
    n_st_us = len(us_st)
    z_r = np.arctanh(np.clip(r_within, -0.999, 0.999))
    se_z = 1.0 / math.sqrt(max(1, n_st_us - 3 - us_st["city"].nunique()))
    r_ci90 = [float(np.tanh(z_r - 1.6449 * se_z)), float(np.tanh(z_r + 1.6449 * se_z))]
    def _tost_r(bound: float) -> float:
        zb = np.arctanh(bound)
        z1 = (z_r + zb) / se_z
        z2 = (zb - z_r) / se_z
        return float(max(1.0 - stats.norm.cdf(z1), 1.0 - stats.norm.cdf(z2)))

    rng_p = np.random.default_rng(2026)
    obs_cov = float(np.mean(us_st["svi_centered"] * us_st["pi_centered"]))
    city_groups = [us_st[us_st["city"] == c] for c in us_st["city"].unique()]
    ge_cnt = 0
    n_perm = 10000
    for _ in range(n_perm):
        perm_vals = [np.mean(g["svi_centered"].to_numpy() * rng_p.permutation(g["pi_centered"].to_numpy())) for g in city_groups]
        strat_stat = sum(len(g) * v for g, v in zip(city_groups, perm_vals)) / len(us_st)
        if strat_stat >= obs_cov:
            ge_cnt += 1
    p_perm = (ge_cnt + 1) / (n_perm + 1)

    q1 = us_st[us_st["svi"] <= us_st["svi"].quantile(0.25)]["pi_centered"]
    q4 = us_st[us_st["svi"] >= us_st["svi"].quantile(0.75)]["pi_centered"]
    _, p_mwu = stats.mannwhitneyu(q4, q1, alternative="greater")

    for col in ("log_fire_rate", "log_med_rate"):
        us_st[f"{col}_c"] = us_st[col] - us_st.groupby("city")[col].transform("mean")
    X_mv = np.column_stack([us_st["svi_centered"], us_st["log_fire_rate_c"], us_st["log_med_rate_c"]])
    y_mv = us_st["pi_centered"].to_numpy()
    b_mv, _, _, _ = np.linalg.lstsq(X_mv, y_mv, rcond=None)
    res_mv = y_mv - X_mv @ b_mv
    df_mv = max(1, len(y_mv) - 10)
    cov_mv = (np.sum(res_mv ** 2) / df_mv) * np.linalg.inv(X_mv.T @ X_mv)
    se_svi_mv = float(np.sqrt(cov_mv[0, 0]))
    t_svi_mv = float(b_mv[0] / max(se_svi_mv, 1e-12))
    p_svi_mv = float(2.0 * (1.0 - stats.t.cdf(abs(t_svi_mv), df=df_mv)))
    beta_ci90 = [float(b_mv[0] - stats.t.ppf(0.95, df_mv) * se_svi_mv), float(b_mv[0] + stats.t.ppf(0.95, df_mv) * se_svi_mv)]
    tost_beta_p05 = float(max(1.0 - stats.t.cdf((b_mv[0] + 0.5) / se_svi_mv, df_mv), 1.0 - stats.t.cdf((0.5 - b_mv[0]) / se_svi_mv, df_mv)))
    tost_beta_p075 = float(max(1.0 - stats.t.cdf((b_mv[0] + 0.75) / se_svi_mv, df_mv), 1.0 - stats.t.cdf((0.75 - b_mv[0]) / se_svi_mv, df_mv)))

    sf_tracts_df, sf_eq_stats = build_sf_244tract_choropleth(TWINS_DIR / "san_francisco.npz", df_st)
    sf_tracts_df.to_csv(RESULTS / "step4_sf_tract_map.csv", index=False)

    # 4. Validate Full Re-Equilibrium Shadow Price vs Independent DES Micro-Perturbation
    print("[STEP 4.4] Validating full re-equilibrium FD Pi_f against paired-CRN DES micro-perturbations (SF 42 stations)...", flush=True)
    sp_des_val = validate_shadow_price_vs_des(TWINS_DIR / "san_francisco.npz")
    print(f"  Full re-eq Pi_f vs DES: r={sp_des_val['pearson_r_hmf_vs_des']:.3f}, rho={sp_des_val['spearman_rho_hmf_vs_des']:.3f}, positive DES={sp_des_val['des_positive_sign_pct']:.1f}%, spillover={sp_des_val['spillover_uplift_pct']:+.1f}%", flush=True)

    # 5. Sensitivity Sweeps
    print("[STEP 4.5] Running 5x5 hyperparameter + clinical alpha sensitivity...", flush=True)
    sens = run_sensitivity_audits(TWINS_DIR / "san_francisco.npz")

    summary = {
        "n_cities_real": len(twin_files),
        "n_networks_atlas": len(tasks),
        "elapsed_sec": time.perf_counter() - t_start,
        "atlas_fit": {
            "hill_rho_f": {"c50": float(popt_rel[0]), "h": float(popt_rel[1]), "R2": r2_hill_rel, "RMSE": rmse_hill_rel},
            "hill_gt6m": {"c50": float(popt_gt6[0]), "h": float(popt_gt6[1]), "R2": r2_hill_gt6, "RMSE": rmse_hill_gt6},
            "hill_syn_hmf_params": {"c50": float(popt_syn_hmf[0]), "h": float(popt_syn_hmf[1])},
            "hill_syn_des_params": {"c50": float(popt_syn_des[0]), "h": float(popt_syn_des[1])},
            "independent_des_validation_all38": des_val_all,
            "independent_des_real8_from_hmf": des_val_real_from_hmf,
            "independent_des_real8_from_syn_des": des_val_real_from_des,
            "independent_des_c1_all38": des_c1_all,
            "independent_des_c1_real8_from_hmf": des_c1_real_from_hmf,
            "independent_des_c1_real8_from_syn_des": des_c1_real_from_des,
            "independent_des_gt6m_all38": des_gt6_val_all,
            "static_c1_baseline": {"R2_rho_f": r2_c1_rel, "RMSE_rho_f": rmse_c1_rel, "R2_gt6m": r2_c1_gt6, "RMSE_gt6m": rmse_c1_gt6},
            "zero_param_erlang_b": {"R2": r2_zero_rel, "RMSE": rmse_zero_rel},
            "leave_one_family_out_R2": lofo_r2,
            "hmf_vs_des_r": hmf_des_r,
            "hmf_vs_des_mae": hmf_des_mae,
            "hmf_vs_des_subcritical_r": hmf_des_sub_r,
            "hmf_vs_des_supercritical_r": hmf_des_sup_r,
            "annual_10seed_speedup_x": speedup,
            "annual_speedup_benchmark": bench_sp,
        },
        "us_7city_svi_deserts": {
            "n_us_cities": int(us_st["city"].nunique()),
            "n_stations": int(n_st_us),
            "within_city_pearson_r": float(r_within),
            "within_city_pearson_p": float(p_within),
            "within_city_r_ci90": r_ci90,
            "tost_r_pm020_p": _tost_r(0.20),
            "tost_r_pm025_p": _tost_r(0.25),
            "within_city_spearman_rho": float(rho_sp),
            "within_city_spearman_p": float(p_sp),
            "stratified_permutation_10k_p": float(p_perm),
            "q4_vs_q1_mwu_p": float(p_mwu),
            "demand_adjusted_svi_beta": float(b_mv[0]),
            "demand_adjusted_svi_se": se_svi_mv,
            "demand_adjusted_svi_p": p_svi_mv,
            "demand_adjusted_beta_ci90": beta_ci90,
            "tost_beta_pm050_p": tost_beta_p05,
            "tost_beta_pm075_p": tost_beta_p075,
            "sf_244tract_count": int(len(sf_tracts_df)),
            "sf_tract_clustered_equity": sf_eq_stats,
        },
        "shadow_price_des_validation": sp_des_val,
        "policy_paired_comparisons": paired_ci_rows,
        "matched_frontier_ablation": matched_frontier,
        "nondominated_frontier": nondom_summary,
        "nondominated_frontier_paired": nondom_paired_rows,
        "sf_64u_et_sensitivity": sf64_rows,
        "sensitivity": sens,
    }
    (RESULTS / "step4_atlas_policies_summary.json").write_text(json.dumps(summary, indent=2))
    print("[DONE] Saved all Step 4 atlas, independent DES, policy, CELF, SVI/TOST, and FD validation results!", flush=True)


if __name__ == "__main__":
    main()
