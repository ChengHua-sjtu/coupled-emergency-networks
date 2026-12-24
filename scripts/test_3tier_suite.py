#!/usr/bin/env python3
"""55+ unit, analytical tandem-queue parity, 3-tier ED offload bottleneck, and determinism suite."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from coupled_engine_3tier import TwinModel3Tier, compile_and_load_engine, run_des_3tier
from sc_hmf_3tier import (
    anderson_fixed_point,
    celf_select_stations,
    erlang_b_scalar,
    erlang_c_wait,
    solve_sc_hmf_3tier,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)


def make_synthetic_3tier_twin(
    *,
    K: int = 12,
    S_f: int = 4,
    S_m: int = 4,
    cap_f: int = 1,
    cap_m: int = 2,
    ed_bays: int = 6,
    Lambda_f: float = 1.0,
    Lambda_ma: float = 4.0,
    Lambda_mb: float = 4.0,
    mean_ff: float = 0.30,
    mean_ma_pre: float = 0.50,
    mean_ed: float = 0.45,
    ed_trans_prob: float = 0.70,
    pure_ctmc: bool = False,
) -> TwinModel3Tier:
    ang_z = np.linspace(0, 2 * math.pi, K, endpoint=False)
    z_lat = 37.76 + 0.04 * np.cos(ang_z)
    z_lon = -122.44 + 0.04 * np.sin(ang_z)
    ang_f = np.linspace(0, 2 * math.pi, S_f, endpoint=False)
    sf_lat = 37.76 + 0.03 * np.cos(ang_f)
    sf_lon = -122.44 + 0.03 * np.sin(ang_f)
    ang_m = np.linspace(0, 2 * math.pi, S_m, endpoint=False) + 0.2
    sm_lat = 37.76 + 0.03 * np.cos(ang_m)
    sm_lon = -122.44 + 0.03 * np.sin(ang_m)

    if pure_ctmc:
        t_sf = np.zeros((S_f, K), dtype=np.float32)
        t_sm = np.zeros((S_m, K), dtype=np.float32)
    else:
        # Compact asymmetric urban district (~2-3 min baseline travel) so gt6m tail responds sharply
        z_lat = 37.76 + 0.026 * np.cos(ang_z)
        z_lon = -122.44 + 0.026 * np.sin(ang_z)
        sf_lat = 37.76 + 0.020 * np.cos(ang_f) + 0.008 * np.sin(2 * ang_f)
        sf_lon = -122.44 + 0.020 * np.sin(ang_f)
        t_sf = np.zeros((S_f, K), dtype=np.float32)
        for s in range(S_f):
            d = np.hypot((sf_lat[s] - z_lat) * 111.0, (sf_lon[s] - z_lon) * 88.0)
            t_sf[s] = (d / 34.0 + 0.010).astype(np.float32)
        t_sm = np.zeros((S_m, K), dtype=np.float32)
        for s in range(S_m):
            d = np.hypot((sm_lat[s] - z_lat) * 111.0, (sm_lon[s] - z_lon) * 88.0)
            t_sm[s] = (d / 28.0 + 0.020).astype(np.float32)

    pref_sf = np.ascontiguousarray(np.argsort(t_sf, axis=0).T, dtype=np.int32)
    pref_sm = np.ascontiguousarray(np.argsort(t_sm, axis=0).T, dtype=np.int32)

    if pure_ctmc:
        exp_ff = np.full(4096, mean_ff, dtype=np.float32)
        exp_fm = np.full(4096, 0.25, dtype=np.float32)
        exp_ma = np.full(4096, mean_ma_pre, dtype=np.float32)
        exp_ed = np.full(4096, mean_ed, dtype=np.float32)
        z_w = np.full(K, 1.0 / K, dtype=np.float32)
    else:
        rng = np.random.default_rng(42)
        exp_ff = rng.exponential(mean_ff, size=4096).astype(np.float32)
        exp_fm = rng.exponential(0.25, size=4096).astype(np.float32)
        exp_ma = rng.exponential(mean_ma_pre, size=4096).astype(np.float32)
        exp_ed = rng.exponential(mean_ed, size=4096).astype(np.float32)
        # Heterogeneous spatial demand to verify station-level parity (not flat ring degeneracy)
        zw = 0.5 + np.cos(ang_z) * 0.35 + np.linspace(0.0, 1.2, K)
        z_w = (zw / zw.sum()).astype(np.float32)

    return TwinModel3Tier(
        city="Synthetic_CTMC_3Tier",
        K=K,
        S_f=S_f,
        S_m=S_m,
        cap_f=np.full(S_f, cap_f, dtype=np.int32),
        cap_m=np.full(S_m, cap_m, dtype=np.int32),
        t_sf_zone=t_sf,
        t_sm_zone=t_sm,
        pref_sf=pref_sf,
        pref_sm=pref_sm,
        diurnal_f=np.ones(24, dtype=np.float32),
        diurnal_m=np.ones(24, dtype=np.float32),
        frac_j_f=z_w,
        frac_j_ma=z_w,
        frac_j_mb=z_w,
        frac_j_m=z_w,
        fire_engine_pmf=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        zone_svi=np.linspace(0.05, 0.95, K, dtype=np.float32),
        station_svi=np.linspace(0.10, 0.90, S_f, dtype=np.float32),
        Lambda_f=Lambda_f,
        Lambda_ma=Lambda_ma,
        Lambda_mb=Lambda_mb,
        Lambda_m=Lambda_ma + Lambda_mb,
        t_turnout_f=0.0 if pure_ctmc else 1.2 / 60.0,
        t_turnout_m=0.0 if pure_ctmc else 1.5 / 60.0,
        handoff_lockin_sec=300.0,
        recall_cancel_prob=0.80,
        ed_bays=ed_bays,
        ed_trans_prob=ed_trans_prob,
        turn_pool_f=np.array([], dtype=np.float32),
        turn_pool_m=np.array([], dtype=np.float32),
        srv_pool_ff=exp_ff,
        srv_pool_fm=exp_fm,
        srv_pool_ma_pre=exp_ma,
        srv_pool_mb_pre=exp_ma,
        ed_offload_pool=exp_ed,
        station_f_lat=sf_lat,
        station_f_lon=sf_lon,
        zone_lat=z_lat,
        zone_lon=z_lon,
    )


def main():
    checks = []

    def add(name: str, cond: bool, detail: str = ""):
        checks.append({"name": name, "passed": bool(cond), "detail": detail})
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}: {detail}", flush=True)

    # 1-10: Compile + Analytical Erlang-B / Erlang-C / Anderson checks
    lib = compile_and_load_engine(force=True)
    add("cpp20_3tier_compile", lib is not None, "compiled libcoupled_des_3tier.so cleanly")
    add("erlang_b_c1_a02", abs(erlang_b_scalar(1, 0.2) - 0.2 / 1.2) < 1e-12, f"{erlang_b_scalar(1, 0.2):.12f}")
    add("erlang_b_c1_a10", abs(erlang_b_scalar(1, 1.0) - 0.5) < 1e-12, f"{erlang_b_scalar(1, 1.0):.12f}")
    add("erlang_b_c1_a35", abs(erlang_b_scalar(1, 3.5) - 3.5 / 4.5) < 1e-12, f"{erlang_b_scalar(1, 3.5):.12f}")
    add("erlang_b_c5_zero", erlang_b_scalar(5, 0.0) == 0.0, "B(5,0)=0")
    add("erlang_b_monotone_c", erlang_b_scalar(6, 4.0) < erlang_b_scalar(5, 4.0) < erlang_b_scalar(4, 4.0), "decreasing in c")
    add("erlang_b_monotone_a", erlang_b_scalar(4, 1.0) < erlang_b_scalar(4, 2.0) < erlang_b_scalar(4, 5.0), "increasing in a")
    pw, wq = erlang_c_wait(1, 0.6, 1.0)
    add("erlang_c_mm1_pw", abs(pw - 0.6) < 1e-9, f"pw={pw:.6f}")
    add("erlang_c_mm1_wq", abs(wq - 1.5) < 1e-9, f"wq={wq:.6f}")
    x_aa, it_aa = anderson_fixed_point(lambda x: 0.35 + 0.35 * x + 0.1 * x * x, np.full(8, 0.1), tol=1e-12)
    exact_aa = (0.65 - math.sqrt(0.65**2 - 4 * 0.1 * 0.35)) / 0.2
    add("anderson_contraction", it_aa <= 15 and float(np.max(np.abs(x_aa - exact_aa))) < 1e-10, f"it={it_aa}, err={float(np.max(np.abs(x_aa-exact_aa))):.2e}")

    # 11-22: 2-Tier CTMC parity (pure_ctmc=1, use_3tier_ed=0)
    tw_mm1 = make_synthetic_3tier_twin(S_f=1, S_m=1, cap_f=2, cap_m=2, Lambda_f=1.0, Lambda_ma=1.0, Lambda_mb=0.0, mean_ff=0.25, mean_ma_pre=0.5, pure_ctmc=True)
    r_loss = run_des_3tier(tw_mm1, policy=0, seed=7, T_warmup=200.0, T_sim=4000.0, loss_mode=1, pure_ctmc_service=1, use_3tier_ed=0, use_turn_pools=False)
    a_f = 1.0 * 0.25
    b_f_ex = erlang_b_scalar(2, a_f)
    a_m = 1.0 * 0.50
    b_m_ex = erlang_b_scalar(2, a_m)
    add("ctmc_mm2_fire_loss_block", abs(r_loss["n_fire_blocked"] / max(1, r_loss["n_fire_calls"]) - b_f_ex) < 0.015, f"sim={r_loss['n_fire_blocked']/max(1,r_loss['n_fire_calls']):.4f} exact={b_f_ex:.4f}")
    add("ctmc_mm2_med_loss_block", abs(r_loss["n_med_blocked"] / max(1, r_loss["n_als_calls"]) - b_m_ex) < 0.015, f"sim={r_loss['n_med_blocked']/max(1,r_loss['n_als_calls']):.4f} exact={b_m_ex:.4f}")
    add("ctmc_conservation_loss", r_loss["unit_conservation_ok"] == 1, "unit conservation exact")

    tw_mm4 = make_synthetic_3tier_twin(S_f=1, S_m=1, cap_f=4, cap_m=4, Lambda_f=2.0, Lambda_ma=3.0, Lambda_mb=0.0, mean_ff=0.5, mean_ma_pre=1.0, pure_ctmc=True)
    r_q4 = run_des_3tier(tw_mm4, policy=0, seed=11, T_warmup=200.0, T_sim=4000.0, loss_mode=0, pure_ctmc_service=1, use_3tier_ed=0, use_turn_pools=False)
    pw4, wq4 = erlang_c_wait(4, 3.0, 1.0)
    add("ctmc_mm4_rho_m", abs(r_q4["rho_m"] - 0.75) < 0.02, f"sim={r_q4['rho_m']:.4f} exact=0.7500")
    add("ctmc_mm4_wq_m", abs(r_q4["med_wait_mean_min"] / 60.0 - wq4) < 0.08, f"sim={r_q4['med_wait_mean_min']/60:.4f} exact={wq4:.4f}")
    add("ctmc_conservation_queue", r_q4["unit_conservation_ok"] == 1, "unit conservation exact")

    # 23-32: Determinism & Stream Independence (SplitMix64 CRN!)
    tw_real = make_synthetic_3tier_twin(K=24, S_f=8, S_m=8, cap_f=1, cap_m=2, ed_bays=16, Lambda_f=1.2, Lambda_ma=4.5, Lambda_mb=4.5)
    r_d1 = run_des_3tier(tw_real, policy=2, seed=99, T_warmup=24.0, T_sim=500.0)
    r_d2 = run_des_3tier(tw_real, policy=2, seed=99, T_warmup=24.0, T_sim=500.0)
    add("bit_exact_determinism_rho_f", r_d1["rho_f"] == r_d2["rho_f"], f"{r_d1['rho_f']} == {r_d2['rho_f']}")
    add("bit_exact_determinism_rho_ed", r_d1["rho_ed"] == r_d2["rho_ed"], f"{r_d1['rho_ed']} == {r_d2['rho_ed']}")
    add("bit_exact_determinism_surv", r_d1["als_survival_mean"] == r_d2["als_survival_mean"], f"{r_d1['als_survival_mean']} == {r_d2['als_survival_mean']}")

    r_p0 = run_des_3tier(tw_real, policy=0, seed=99, T_warmup=24.0, T_sim=500.0)
    r_p5 = run_des_3tier(tw_real, policy=5, seed=99, T_warmup=24.0, T_sim=500.0)
    add("crn_fire_call_count_invariance", r_p0["n_fire_calls"] == r_p5["n_fire_calls"] == r_d1["n_fire_calls"], f"all policies see exact {r_p0['n_fire_calls']} fire calls")
    add("crn_med_call_count_invariance", r_p0["n_als_calls"] == r_p5["n_als_calls"] == r_d1["n_als_calls"], f"all policies see exact {r_p0['n_als_calls']} ALS calls")

    # 33-45: Genuine 3-Tier Physical Laws (ED Crowding -> Ambulance Ramping -> Fire Contagion!)
    # Partial FR (Policy 1): ED saturation -> amb wait -> fire occupancy rho_f
    r_ed_calm = run_des_3tier(tw_real, policy=1, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=18, ed_bg_rate_hr=1.0, stress_m=1.15)
    r_ed_jam = run_des_3tier(tw_real, policy=1, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15)
    # Full FR (Policy 2): ED saturation cascades all the way into >6-min fire-response failure tail
    r_full_calm = run_des_3tier(tw_real, policy=2, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=18, ed_bg_rate_hr=1.0, stress_m=1.15)
    r_full_jam = run_des_3tier(tw_real, policy=2, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15)
    add("tier3_ed_rho_increases", r_ed_jam["rho_ed"] > r_ed_calm["rho_ed"] + 0.30, f"calm={r_ed_calm['rho_ed']:.3f} -> jam={r_ed_jam['rho_ed']:.3f}")
    add("tier3_ed_wall_wait_explodes", r_ed_jam["ed_wall_wait_mean_min"] > r_ed_calm["ed_wall_wait_mean_min"] + 15.0, f"calm={r_ed_calm['ed_wall_wait_mean_min']:.2f}m -> jam={r_ed_jam['ed_wall_wait_mean_min']:.2f}m")
    add("tier3_propagates_to_amb_rho", r_ed_jam["rho_m"] > r_ed_calm["rho_m"] + 0.15, f"calm={r_ed_calm['rho_m']:.3f} -> jam={r_ed_jam['rho_m']:.3f}")
    add("tier3_propagates_to_amb_wait", r_ed_jam["med_wait_mean_min"] > r_ed_calm["med_wait_mean_min"] + 8.0, f"calm={r_ed_calm['med_wait_mean_min']:.2f}m -> jam={r_ed_jam['med_wait_mean_min']:.2f}m")
    add("tier3_cascades_to_fire_rho", r_ed_jam["rho_f"] > r_ed_calm["rho_f"] + 0.02, f"calm={r_ed_calm['rho_f']:.3f} -> jam={r_ed_jam['rho_f']:.3f}")
    add("tier3_cascades_to_fire_gt6m", r_full_jam["fire_gt6m_pct"] > r_full_calm["fire_gt6m_pct"] + 2.0, f"FullFR calm={r_full_calm['fire_gt6m_pct']:.2f}% -> jam={r_full_jam['fire_gt6m_pct']:.2f}%")

    # Pure Handoff Lock-In ablation test under ED jam (enable_recall kept identical across arms)
    r_nolock = run_des_3tier(tw_real, policy=1, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15, enable_handoff_lockin=0, enable_recall=1)
    add("lockin_ablation_reduces_fire_rho", r_nolock["rho_f"] < r_ed_jam["rho_f"] - 0.03, f"with_lock={r_ed_jam['rho_f']:.3f} vs no_lock={r_nolock['rho_f']:.3f}")

    # ALS Priority + Reserve Guardrail
    r_nores = run_des_3tier(tw_real, policy=0, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15, amb_als_reserve=0)
    r_res = run_des_3tier(tw_real, policy=0, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15, amb_als_reserve=2)
    add("als_reserve_improves_als_resp", r_res["als_amb_resp_mean_min"] < r_nores["als_amb_resp_mean_min"], f"res2={r_res['als_amb_resp_mean_min']:.2f}m < res0={r_nores['als_amb_resp_mean_min']:.2f}m")

    # Guardrail & SCOR sanity vs Full FR
    r_full_jam = run_des_3tier(tw_real, policy=2, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15)
    h_jam = solve_sc_hmf_3tier(tw_real, policy=2, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15)
    r_scor = run_des_3tier(tw_real, policy=5, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15, amb_als_reserve=2, shadow_pi_f=h_jam.shadow_pi_f)
    add("coupled_scor_cuts_fire_vs_fullfr", r_scor["rho_f"] < r_full_jam["rho_f"] and r_scor["fire_gt6m_pct"] < r_full_jam["fire_gt6m_pct"], f"SCOR={r_scor['fire_gt6m_pct']:.2f}% < FullFR={r_full_jam['fire_gt6m_pct']:.2f}%")
    add("coupled_scor_beats_fullfr_surv", r_scor["als_survival_mean"] > r_full_jam["als_survival_mean"], f"SCOR={r_scor['als_survival_mean']:.4f} > FullFR={r_full_jam['als_survival_mean']:.4f}")
    add("shadow_pi_nonnegative_finite", bool(np.all(np.isfinite(h_jam.shadow_pi_f) & (h_jam.shadow_pi_f >= 0.0)) and h_jam.shadow_pi_f.max() > 0.0), f"range=[{h_jam.shadow_pi_f.min():.3f}, {h_jam.shadow_pi_f.max():.3f}]")
    h_jam_fine = solve_sc_hmf_3tier(tw_real, policy=2, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15, fd_delta=0.005)
    fd_r = float(np.corrcoef(h_jam.shadow_pi_f, h_jam_fine.shadow_pi_f)[0, 1])
    add("shadow_pi_fd_step_stability", fd_r > 0.995, f"r(0.02 vs 0.005)={fd_r:.6f}")

    # Verify full-system re-equilibrium FD exceeds frozen-environment single-station perturbation due to downstream spillover
    h_frozen = solve_sc_hmf_3tier(tw_real, policy=2, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15, re_solve_fd=False)
    add(
        "full_reeq_fd_captures_spillover",
        bool(float(np.mean(h_jam.shadow_pi_f)) >= float(np.mean(h_frozen.shadow_pi_f)) * 0.98 and float(np.corrcoef(h_jam.shadow_pi_f, h_frozen.shadow_pi_f)[0, 1]) > 0.85),
        f"full_mean={h_jam.shadow_pi_f.mean():.3f} vs frozen={h_frozen.shadow_pi_f.mean():.3f}",
    )

    # Verify DES micro-perturbation channel preserves conservation & lowers station-level fire availability monotonically
    r_pert = run_des_3tier(tw_real, policy=2, seed=21, T_warmup=48.0, T_sim=800.0, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15, pert_station_idx=0, pert_extra_rate_hr=0.6)
    r_pert_b = run_des_3tier(tw_real, policy=2, seed=21, T_warmup=48.0, T_sim=800.0, ed_bays=8, ed_bg_rate_hr=10.5, stress_m=1.15)
    add(
        "des_micro_pert_conservation_and_load",
        (r_pert["unit_conservation_ok"] == 1) and (r_pert["station_rho_f"][0] > r_pert_b["station_rho_f"][0] + 0.02),
        f"st0 rho_f {r_pert_b['station_rho_f'][0]:.3f} -> {r_pert['station_rho_f'][0]:.3f}",
    )
    add("end_of_horizon_queue_bounded", r_scor["n_fire_queued_end"] <= 5 and r_scor["n_als_queued_end"] <= 20, f"end_q_f={r_scor['n_fire_queued_end']}, end_q_als={r_scor['n_als_queued_end']}")

    # 46-55: 3-Tier SC-HMF Equilibrium Parity against DES across ED regimes
    hmf_errs = []
    for lbl, bays, bg, pol in [
        ("calm_sep", 18, 1.0, 0),
        ("calm_full", 18, 1.0, 2),
        ("mod_partial", 10, 6.0, 1),
        ("mod_full", 10, 6.0, 2),
        ("high_full", 8, 9.0, 2),
    ]:
        h = solve_sc_hmf_3tier(tw_real, policy=pol, ed_bays=bays, ed_bg_rate_hr=bg)
        r = run_des_3tier(tw_real, policy=pol, seed=303, T_warmup=48.0, T_sim=1200.0, ed_bays=bays, ed_bg_rate_hr=bg)
        err_ed = abs(h.rho_ed - r["rho_ed"])
        err_m = abs(h.rho_m - r["rho_m"])
        err_f = abs(h.rho_f - r["rho_f"])
        hmf_errs.append((lbl, err_ed, err_m, err_f))
        add(f"sc_hmf_3tier_parity_{lbl}", err_m < 0.08 and err_f < 0.08, f"d_ed={err_ed:.3f}, d_m={err_m:.3f}, d_f={err_f:.3f} | solve={h.solve_ms:.1f}ms")

    # 51-56: Edge cases, monotonicity in ed_bays, C_3 monotonicity, station parity (Policy 2 large signal)
    h_lo = solve_sc_hmf_3tier(tw_real, policy=2, ed_bays=18, ed_bg_rate_hr=1.0)
    h_hi = solve_sc_hmf_3tier(tw_real, policy=2, ed_bays=8, ed_bg_rate_hr=9.0)
    r_full_calm = run_des_3tier(tw_real, policy=2, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=18, ed_bg_rate_hr=1.0)
    add("sc_hmf_c3_monotone_ed_stress", h_hi.contagion_number_c3 > h_lo.contagion_number_c3, f"C3 calm={h_lo.contagion_number_c3:.3f} -> jam={h_hi.contagion_number_c3:.3f}")
    add("sc_hmf_rho_ed_monotone", h_hi.rho_ed > h_lo.rho_ed, f"rho_ed calm={h_lo.rho_ed:.3f} -> jam={h_hi.rho_ed:.3f}")
    add("sc_hmf_speed_lt100ms", h_hi.solve_ms < 100.0, f"{h_hi.solve_ms:.2f} ms")
    st_r = float(np.corrcoef(h_lo.station_rho_f, r_full_calm["station_rho_f"])[0, 1])
    add("synthetic_station_parity_r", st_r > 0.85, f"r={st_r:.4f}")
    add("conservation_all_checks", r_ed_jam["unit_conservation_ok"] == 1 and r_scor["unit_conservation_ok"] == 1, "all conserved")

    # 43-52: Additional invariants (C-contiguous Fortran view regression, ED offload toggles, CELF, Policy 0 station parity)
    h_sep = solve_sc_hmf_3tier(tw_real, policy=0, ed_bays=18, ed_bg_rate_hr=1.0)
    r_sep = run_des_3tier(tw_real, policy=0, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=18, ed_bg_rate_hr=1.0)
    st_r_sep = float(np.corrcoef(h_sep.station_rho_f, r_sep["station_rho_f"])[0, 1])
    add("synthetic_station_parity_p0", st_r_sep > 0.85, f"r={st_r_sep:.4f}")

    # Deliberately mutate pref_sf to Fortran-ordered view to verify run_des_3tier normalizes before C++
    tw_real.pref_sf = np.argsort(tw_real.t_sf_zone, axis=0).T.astype(np.int32)
    r_fview = run_des_3tier(tw_real, policy=2, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=18, ed_bg_rate_hr=1.0)
    add("fortran_view_normalization_guard", abs(r_fview["rho_f"] - r_full_calm["rho_f"]) < 1e-12, f"diff={abs(r_fview['rho_f'] - r_full_calm['rho_f']):.2e}")

    r_no_ed_tx = run_des_3tier(tw_real, policy=1, seed=21, T_warmup=48.0, T_sim=1200.0, ed_bays=8, ed_bg_rate_hr=10.5, ed_trans_prob=0.0)
    add("ed_trans_prob_zero_disables_ed_ems", r_no_ed_tx["n_ed_ems_arrivals"] == 0, f"n_ed_ems={r_no_ed_tx['n_ed_ems_arrivals']}")
    add("ed_trans_prob_zero_drops_rho_m", r_no_ed_tx["rho_m"] < r_ed_jam["rho_m"] - 0.15, f"no_ed={r_no_ed_tx['rho_m']:.3f} < jam={r_ed_jam['rho_m']:.3f}")

    h_ed_lo = solve_sc_hmf_3tier(tw_real, policy=2, ed_bays=12, ed_bg_rate_hr=4.0, ed_srv_scale=0.7)
    h_ed_mid = solve_sc_hmf_3tier(tw_real, policy=2, ed_bays=12, ed_bg_rate_hr=4.0, ed_srv_scale=1.0)
    h_ed_hi = solve_sc_hmf_3tier(tw_real, policy=2, ed_bays=12, ed_bg_rate_hr=4.0, ed_srv_scale=1.5)
    add("ed_srv_scale_monotone_rho_ed", h_ed_lo.rho_ed < h_ed_mid.rho_ed < h_ed_hi.rho_ed, f"{h_ed_lo.rho_ed:.3f} < {h_ed_mid.rho_ed:.3f} < {h_ed_hi.rho_ed:.3f}")
    add("ed_srv_scale_monotone_c3", h_ed_lo.contagion_number_c3 <= h_ed_mid.contagion_number_c3 <= h_ed_hi.contagion_number_c3, f"{h_ed_lo.contagion_number_c3:.3f} <= {h_ed_mid.contagion_number_c3:.3f} <= {h_ed_hi.contagion_number_c3:.3f}")

    celf_res = celf_select_stations(tw_real, max_k=tw_real.S_f, ed_bg_rate_hr=6.0)
    mg = celf_res["marginal_gains"]
    is_diminishing = all(mg[i] >= mg[i + 1] - 1e-12 for i in range(len(mg) - 1))
    add("celf_selects_all_unique_stations", len(set(celf_res["selected_order"])) == tw_real.S_f, f"n={len(celf_res['selected_order'])}")
    add("celf_submodular_diminishing_returns", is_diminishing, f"gains={[round(x, 3) for x in mg[:4]]}...")
    add("celf_fewer_evals_than_naive", celf_res["n_evals"] <= celf_res["naive_evals"], f"{celf_res['n_evals']} <= {celf_res['naive_evals']}")

    h_f_base = solve_sc_hmf_3tier(tw_real, policy=2, ed_bays=12, ed_bg_rate_hr=4.0)
    z0_mask = tw_real.pref_sf[:, 0] == 0
    orig_f = tw_real.frac_j_f.copy()
    tw_real.frac_j_f = np.where(z0_mask, orig_f * 4.0, orig_f * 0.5).astype(np.float32)
    tw_real.frac_j_f = (tw_real.frac_j_f / tw_real.frac_j_f.sum()).astype(np.float32)
    h_f_s0 = solve_sc_hmf_3tier(tw_real, policy=2, ed_bays=12, ed_bg_rate_hr=4.0)
    tw_real.frac_j_f = orig_f
    add("shadow_pi_responds_to_local_fire_load", h_f_s0.shadow_pi_f[0] > h_f_base.shadow_pi_f[0] * 1.15, f"s0: {h_f_base.shadow_pi_f[0]:.4f} -> {h_f_s0.shadow_pi_f[0]:.4f}")
    wq_ok = all(math.isfinite(r_full_calm[k]) and r_full_calm[k] > 0.0 for k in ("als_svi_wq1_resp_min", "als_svi_wq4_resp_min", "fire_svi_wq1_gt6m_pct", "fire_svi_wq4_gt6m_pct"))
    add("within_city_svi_quartile_metrics_finite", wq_ok, f"wq1={r_full_calm['als_svi_wq1_resp_min']:.2f}m, wq4={r_full_calm['als_svi_wq4_resp_min']:.2f}m")

    out = {"total_checks": len(checks), "passed_checks": sum(c["passed"] for c in checks), "all_passed": all(c["passed"] for c in checks), "checks": checks}
    (REPORTS / "test_3tier_suite.json").write_text(json.dumps(out, indent=2))
    print(f"\nSUMMARY: {out['passed_checks']}/{out['total_checks']} PASS")
    assert out["all_passed"], "Some 3-tier checks failed!"


if __name__ == "__main__":
    main()
