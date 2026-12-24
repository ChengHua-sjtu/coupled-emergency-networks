"""Clean-room 3-Tier SC-HMF Solver: Stage 0 (Hospital ED Offload) -> Stage A (Ambulance) -> Stage B (Fire Lock-In)."""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from coupled_engine_3tier import TwinModel3Tier


def erlang_b_scalar(c: int, a: float) -> float:
    """Numerically exact Erlang-B blocking probability B(c, a)."""
    if c <= 0:
        return 1.0
    if a <= 0.0:
        return 0.0
    b = 1.0
    for k in range(1, c + 1):
        b = (a * b) / (k + a * b)
    return float(min(max(b, 0.0), 1.0))


def erlang_b_vec(caps: np.ndarray, offered: np.ndarray) -> np.ndarray:
    c_arr = np.asarray(caps, dtype=np.int64)
    a_arr = np.maximum(0.0, np.asarray(offered, dtype=np.float64))
    max_c = int(c_arr.max()) if len(c_arr) > 0 else 0
    if max_c == 1 and np.all(c_arr == 1):
        return np.clip(a_arr / (1.0 + a_arr), 0.0, 1.0)
    b = np.where(c_arr <= 0, 1.0, np.where(a_arr <= 0.0, 0.0, 1.0))
    for k in range(1, max_c + 1):
        mask = (c_arr >= k) & (a_arr > 0.0)
        if np.any(mask):
            ab = a_arr[mask] * b[mask]
            b[mask] = ab / (k + ab)
    return np.clip(b, 0.0, 1.0)


def erlang_c_block_vec(caps: np.ndarray, offered: np.ndarray) -> np.ndarray:
    c_arr = np.maximum(1, np.asarray(caps, dtype=np.int64))
    a_arr = np.maximum(0.0, np.asarray(offered, dtype=np.float64))
    rho = np.minimum(0.999, a_arr / c_arr)
    b = erlang_b_vec(c_arr, np.minimum(a_arr, 0.999 * c_arr))
    denom = np.maximum(1e-6, 1.0 - rho * (1.0 - b))
    p_busy = np.where(a_arr >= 0.999 * c_arr, 0.999, b / denom)
    return np.clip(p_busy, 0.0, 0.999)


def erlang_c_wait(
    n_servers: int,
    total_rate: float,
    mean_service_hr: float,
    horizon_hr: float = 4.0,
    cv2_srv: float = 1.0,
) -> tuple[float, float]:
    """M/G/c Kingman/Allen-Cunneen corrected wait with supercritical finite-horizon safeguard."""
    if n_servers <= 0 or total_rate <= 0.0 or mean_service_hr <= 0.0:
        return 0.0, 0.0
    a = total_rate * mean_service_hr
    rho = a / n_servers
    b = erlang_b_scalar(n_servers, a)
    denom = 1.0 - rho * (1.0 - b)
    p_wait = min(1.0, b / max(denom, 1e-12)) if rho < 1.0 else 1.0
    if rho < 0.995:
        wq_mm = p_wait * mean_service_hr / (n_servers * (1.0 - rho))
        wq = wq_mm * 0.5 * (1.0 + max(0.0, cv2_srv))
    else:
        wq = (0.5 * horizon_hr) * max(0.0, 1.0 - 1.0 / rho) + (mean_service_hr / (n_servers * 0.005)) * p_wait * 0.5 * (1.0 + max(0.0, cv2_srv))
    return float(p_wait), float(wq)


def anderson_fixed_point(
    fn,
    x0: np.ndarray,
    m: int = 5,
    max_iter: int = 40,
    tol: float = 1e-6,
    damping: float = 0.7,
) -> tuple[np.ndarray, int]:
    x = np.clip(x0.astype(np.float64), 0.0, 1.0)
    hist_x: list[np.ndarray] = []
    hist_f: list[np.ndarray] = []
    for it in range(1, max_iter + 1):
        gx = np.clip(fn(x), 0.0, 1.0)
        f = gx - x
        err = float(np.max(np.abs(f)))
        if err < tol:
            return gx, it
        hist_x.append(x.copy())
        hist_f.append(f.copy())
        if len(hist_x) > m:
            hist_x.pop(0)
            hist_f.pop(0)
        if len(hist_x) >= 2:
            k = len(hist_x)
            df = np.column_stack([hist_f[i + 1] - hist_f[i] for i in range(k - 1)])
            dx = np.column_stack([hist_x[i + 1] - hist_x[i] for i in range(k - 1)])
            reg = 1e-8 * np.eye(df.shape[1])
            try:
                gram = df.T @ df + reg
                gamma = np.linalg.solve(gram, df.T @ f)
                x_aa = gx - (dx + df) @ gamma
                if np.all(np.isfinite(x_aa)) and np.max(np.abs(x_aa - x)) < 0.8:
                    x = np.clip(x_aa, 0.0, 1.0)
                else:
                    x = np.clip(x + damping * f, 0.0, 1.0)
            except np.linalg.LinAlgError:
                x = np.clip(x + damping * f, 0.0, 1.0)
        else:
            x = np.clip(x + damping * f, 0.0, 1.0)
    return x, max_iter


def _clinical_survival_np(tau_hr: np.ndarray, alpha_als_per_min: float = 0.14) -> np.ndarray:
    tau_min = tau_hr * 60.0
    return np.exp(-alpha_als_per_min * np.maximum(0.0, tau_min - 1.0))


def _rank_probs(pref_mat: np.ndarray, block_probs: np.ndarray, caps: np.ndarray | None = None, k_multi: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    K, S = pref_mat.shape
    b_ord = block_probs[pref_mat]
    cum_b = np.empty_like(b_ord)
    cum_b[:, 0] = 1.0
    if S > 1:
        np.cumprod(b_ord[:, :-1], axis=1, out=cum_b[:, 1:])
    p_all_blocked = cum_b[:, -1] * b_ord[:, -1]
    avail_ord = 1.0 - b_ord
    p_rank = cum_b * avail_ord

    if k_multi > 1.001:
        caps_ord = caps[pref_mat] if caps is not None else np.ones((K, S), dtype=np.float64)
        avail_cap = caps_ord * avail_ord
        cap_before = np.cumsum(avail_cap, axis=1) - avail_cap
        p_rank = np.clip(k_multi - cap_before, 0.0, avail_cap)
    return p_rank, p_all_blocked


def _station_dispatch_probs(pref_mat: np.ndarray, block_probs: np.ndarray, caps: np.ndarray | None = None, k_multi: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    K, S = pref_mat.shape
    p_rank, p_all_blocked = _rank_probs(pref_mat, block_probs, caps=caps, k_multi=k_multi)
    P_sz = np.zeros((S, K), dtype=np.float64)
    zone_idx = np.broadcast_to(np.arange(K)[:, None], (K, S))
    P_sz[pref_mat, zone_idx] = p_rank
    return P_sz, p_all_blocked


@dataclass
class SCHMF3TierResult:
    rho_ed: float
    ed_wall_wait_min: float
    ed_offload_total_min: float
    rho_m: float
    rho_f: float
    station_rho_m: np.ndarray
    station_rho_f: np.ndarray
    station_block_m: np.ndarray
    station_block_f: np.ndarray
    amb_wait_hr: float
    als_amb_resp_hr: float
    als_first_resp_hr: float
    fire_resp_mean_hr: float
    fire_gt6m_frac: float
    als_survival_mean: float
    shadow_pi_f: np.ndarray
    contagion_number_c3: float
    contagion_number_c1_static: float
    n_iter_m: int
    n_iter_f: int
    solve_ms: float


def solve_sc_hmf_3tier(
    twin: TwinModel3Tier,
    *,
    policy: int = 0,
    stress_f: float = 1.0,
    stress_m: float = 1.0,
    srv_scale_f: float = 1.0,
    srv_scale_m: float = 1.0,
    loss_mode: int = 0,
    enable_handoff_lockin: int = 1,
    enable_recall: int = 1,
    pure_ctmc_service: int = 0,
    use_3tier_ed: int = 1,
    ed_bays: int | None = None,
    ed_bg_rate_hr: float = 0.0,
    ed_srv_scale: float = 1.0,
    ed_trans_prob: float | None = None,
    trained_f: np.ndarray | None = None,
    alpha_als_per_min: float = 0.14,
    bls_clinical_weight: float = 0.04,
    horizon_hr: float = 4.0,
    fd_delta: float = 0.02,
    compute_shadow_price: bool = True,
    re_solve_fd: bool = True,
) -> SCHMF3TierResult:
    """Three-stage equilibrium fixed-point solver: Stage 0 (Hospital ED) -> Stage A (Ambulance) -> Stage B (Fire).

    Note: for rho_ed < 0.995 steady-state M/G/c_ed Allen-Cunneen wait is used; for supercritical
    surge (rho_ed >= 0.995) a finite-horizon (horizon_hr = 4.0 h) fluid queue safeguard applies.
    """
    t0 = time.perf_counter()
    K, Sf, Sm = twin.K, twin.S_f, twin.S_m
    cap_f = twin.cap_f.astype(np.int64)
    cap_m = twin.cap_m.astype(np.int64)
    tot_f = int(cap_f.sum())
    tot_m = int(cap_m.sum())
    tr_mask = np.ones(Sf, dtype=bool) if trained_f is None else trained_f.astype(bool)

    mean_ff_srv = float(np.mean(twin.srv_pool_ff)) * srv_scale_f
    mean_fm_srv = float(np.mean(twin.srv_pool_fm)) * srv_scale_f
    mean_ma_pre = float(np.mean(twin.srv_pool_ma_pre)) * srv_scale_m
    mean_mb_pre = float(np.mean(twin.srv_pool_mb_pre)) * srv_scale_m

    lam_f = twin.Lambda_f * stress_f
    lam_ma = twin.Lambda_ma * stress_m
    lam_mb = twin.Lambda_mb * stress_m
    lam_m = lam_ma + lam_mb
    p_als = lam_ma / max(lam_m, 1e-12)

    # --- Stage 0: Hospital ED Offload Queue (M/G/c_ED with walk-in crowding) ---
    p_trans = float(twin.ed_trans_prob if ed_trans_prob is None else ed_trans_prob)
    bays_ed = int(twin.ed_bays if ed_bays is None else ed_bays)
    ed_pool = twin.ed_offload_pool.astype(np.float64) * ed_srv_scale
    mean_ed_srv = float(np.mean(ed_pool)) if len(ed_pool) > 0 else 0.45
    var_ed = float(np.var(ed_pool)) if len(ed_pool) > 1 else (mean_ed_srv ** 2)
    cv2_ed = var_ed / max(mean_ed_srv ** 2, 1e-9)

    if use_3tier_ed and bays_ed > 0 and pure_ctmc_service == 0:
        lam_ed_ems = lam_m * p_trans if loss_mode == 0 else lam_m * p_trans * 0.9
        lam_ed_tot = lam_ed_ems + max(0.0, ed_bg_rate_hr)
        rho_ed = min(1.50, (lam_ed_tot * mean_ed_srv) / max(1, bays_ed))
        _, wq_ed_hr = erlang_c_wait(bays_ed, lam_ed_tot, mean_ed_srv, horizon_hr=horizon_hr, cv2_srv=cv2_ed)
        ed_cycle_add = p_trans * (wq_ed_hr + mean_ed_srv)
    else:
        rho_ed = 0.0
        wq_ed_hr = 0.0
        mean_ed_srv = 0.0
        ed_cycle_add = 0.0

    mean_m_srv_eff = p_als * (mean_ma_pre + ed_cycle_add) + (1.0 - p_als) * (mean_mb_pre + ed_cycle_add)

    k_fire_mean = float(np.dot(np.arange(1, 7), twin.fire_engine_pmf))
    lam_f_vec = lam_f * twin.frac_j_f.astype(np.float64)
    lam_ma_vec = lam_ma * twin.frac_j_ma.astype(np.float64)
    lam_mb_vec = lam_mb * twin.frac_j_mb.astype(np.float64)
    lam_m_vec = lam_ma_vec + lam_mb_vec

    pref_sf = twin.pref_sf
    pref_sm = twin.pref_sm
    pref_sf_flat = pref_sf.ravel()
    pref_sm_flat = pref_sm.ravel()
    t_sf = twin.t_sf_zone.astype(np.float64)
    t_sm = twin.t_sm_zone.astype(np.float64)
    k_idx = np.arange(K)[:, None]
    t_sf_ord = t_sf.T[k_idx, pref_sf]
    t_sm_ord = t_sm.T[k_idx, pref_sm]

    mean_m_trav_z = (cap_m @ t_sm) / max(1, tot_m)
    mean_f_trav_z = (cap_f @ t_sf) / max(1, tot_f)
    avg_amb_trav0 = float(np.dot(twin.frac_j_m, t_sm_ord[:, 0]))
    tau_m_est0 = (0.0 if pure_ctmc_service else (twin.t_turnout_m + avg_amb_trav0)) + mean_m_srv_eff
    init_rho_m = min(0.95, (lam_m * tau_m_est0) / max(1, tot_m))

    w_q_m_box = [0.0]
    w_q_als_box = [0.0]
    w_q_bls_box = [0.0]

    # --- Stage A: Coupled Ambulance Blocking + Priority Waiting Fixed Point ---
    def med_fp(b_m: np.ndarray) -> np.ndarray:
        p_rank, p_blk_z = _rank_probs(pref_sm, b_m)
        w_mat = p_rank * lam_m_vec[:, None]
        imm_rate_s = np.bincount(pref_sm_flat, weights=w_mat.ravel(), minlength=Sm)
        trav_work_s = np.bincount(pref_sm_flat, weights=(w_mat * t_sm_ord).ravel(), minlength=Sm)
        trav_s = trav_work_s / np.maximum(imm_rate_s, 1e-12)
        mean_occ_s = (0.0 if pure_ctmc_service else (twin.t_turnout_m + trav_s)) + mean_m_srv_eff

        imm_trav_z = np.sum(p_rank * t_sm_ord, axis=1) + p_blk_z * mean_m_trav_z
        avg_imm_trav = float(np.dot(twin.frac_j_m, imm_trav_z))
        mean_sys_srv0 = (0.0 if pure_ctmc_service else (twin.t_turnout_m + avg_imm_trav)) + mean_m_srv_eff

        if loss_mode == 0:
            pw_m, _ = erlang_c_wait(tot_m, lam_m, mean_sys_srv0, horizon_hr=horizon_hr)
            zone_trav = (1.0 - pw_m) * imm_trav_z + pw_m * mean_m_trav_z
            avg_trav_all = float(np.dot(twin.frac_j_m, zone_trav))
            mean_sys_srv = (0.0 if pure_ctmc_service else (twin.t_turnout_m + avg_trav_all)) + mean_m_srv_eff
            pw_m, wq_all = erlang_c_wait(tot_m, lam_m, mean_sys_srv, horizon_hr=horizon_hr)
            rho_als_eff = min(0.95, (lam_ma * mean_sys_srv) / max(1, tot_m))
            wq_als = pw_m * mean_sys_srv / max(1e-6, tot_m * (1.0 - rho_als_eff))
            wq_bls = max(wq_all, (wq_all - p_als * wq_als) / max(1e-6, 1.0 - p_als))
            w_q_m_box[0] = wq_all
            w_q_als_box[0] = wq_als
            w_q_bls_box[0] = wq_bls
            overflow_rate = float(np.dot(lam_m_vec, p_blk_z))
            queued_s = overflow_rate * (cap_m / max(1, tot_m))
            offered_a = (imm_rate_s + queued_s) * mean_occ_s
            return erlang_c_block_vec(cap_m, offered_a)
        else:
            w_q_m_box[0] = w_q_als_box[0] = w_q_bls_box[0] = 0.0
            offered_a = imm_rate_s * mean_occ_s / np.maximum(1.0 - b_m, 1e-4)
            return erlang_b_vec(cap_m, offered_a)

    b_m, n_it_m = anderson_fixed_point(med_fp, np.full(Sm, init_rho_m ** 2, dtype=np.float64), m=5, max_iter=35, tol=1e-4)
    p_rank_m, p_blk_zm = _rank_probs(pref_sm, b_m)
    w_m_mat = p_rank_m * lam_m_vec[:, None]
    imm_m_s = np.bincount(pref_sm_flat, weights=w_m_mat.ravel(), minlength=Sm)
    trav_m_s = np.bincount(pref_sm_flat, weights=(w_m_mat * t_sm_ord).ravel(), minlength=Sm) / np.maximum(imm_m_s, 1e-12)
    occ_m_s = (0.0 if pure_ctmc_service else (twin.t_turnout_m + trav_m_s)) + mean_m_srv_eff

    imm_amb_trav = np.sum(p_rank_m * t_sm_ord, axis=1) + p_blk_zm * mean_m_trav_z
    if loss_mode == 0:
        sys_occ_0 = (0.0 if pure_ctmc_service else (twin.t_turnout_m + float(np.dot(twin.frac_j_m, imm_amb_trav)))) + mean_m_srv_eff
        pw_m_fin, _ = erlang_c_wait(tot_m, lam_m, sys_occ_0, horizon_hr=horizon_hr)
        amb_zone_trav = (1.0 - pw_m_fin) * imm_amb_trav + pw_m_fin * mean_m_trav_z
        sys_occ_m = (0.0 if pure_ctmc_service else (twin.t_turnout_m + float(np.dot(twin.frac_j_m, amb_zone_trav)))) + mean_m_srv_eff
        rho_m_sys = min(0.999, (lam_m * sys_occ_m) / max(1, tot_m))
        station_rho_m = np.minimum(0.999, ((imm_m_s + float(np.dot(lam_m_vec, p_blk_zm)) * (cap_m / max(1, tot_m))) * occ_m_s) / np.maximum(1, cap_m))
        if float(np.dot(station_rho_m, cap_m)) > 0:
            station_rho_m = np.clip(station_rho_m * (rho_m_sys * tot_m / float(np.dot(station_rho_m, cap_m))), 0.0, 0.999)
    else:
        amb_zone_trav = imm_amb_trav
        station_rho_m = (imm_m_s * occ_m_s) / np.maximum(1, cap_m)
        rho_m_sys = float(np.dot(station_rho_m, cap_m) / max(1, tot_m))

    mean_amb_resp_als_z = w_q_als_box[0] + (0.0 if pure_ctmc_service else (twin.t_turnout_m + amb_zone_trav))
    mean_amb_resp_bls_z = w_q_bls_box[0] + (0.0 if pure_ctmc_service else (twin.t_turnout_m + amb_zone_trav))
    als_amb_resp_hr = float(np.dot(twin.frac_j_ma, mean_amb_resp_als_z))

    # --- Stage B: Coupled Fire Subsystem with Handoff Lock-In ---
    if policy == 0:
        lam_fr_a = np.zeros(K, dtype=np.float64)
        lam_fr_b = np.zeros(K, dtype=np.float64)
    elif policy == 1:
        lam_fr_a = lam_ma_vec.copy()
        lam_fr_b = np.zeros(K, dtype=np.float64)
    elif policy == 2:
        lam_fr_a = lam_ma_vec.copy()
        lam_fr_b = lam_mb_vec.copy()
    elif policy == 3:
        lam_fr_a = lam_ma_vec.copy()
        lam_fr_b = lam_mb_vec * p_blk_zm
    elif policy in (4, 5):
        lam_fr_a = lam_ma_vec.copy()
        lam_fr_b = (0.0 if policy == 5 and bls_clinical_weight < 0.05 else 0.15) * lam_mb_vec
    else:
        lam_fr_a = np.zeros(K, dtype=np.float64)
        lam_fr_b = np.zeros(K, dtype=np.float64)

    handoff_hr = twin.handoff_lockin_sec / 3600.0
    f_arr_ord = 0.0 if pure_ctmc_service else (twin.t_turnout_f + t_sf_ord)

    def _fr_occ_ord(amb_trav_col: np.ndarray, w_q_tier: float, p_wait_tier: float) -> np.ndarray:
        """Exact two-regime expectation: immediate dispatch (Gauss-Hermite handoff) vs queued ramp catch probability."""
        delta_f = np.maximum(0.05, f_arr_ord + mean_fm_srv)
        # Recall probability evaluated at nominal ambulance arrival (without 0.55 artifact!)
        if enable_recall:
            beats = amb_trav_col < (f_arr_ord - 30.0 / 3600.0)
            p_rec = np.where(beats, twin.recall_cancel_prob, 0.0)
            c_occ = np.maximum(0.02, amb_trav_col)
        else:
            p_rec = np.zeros_like(f_arr_ord)
            c_occ = 0.0

        def _handoff_locked(az: np.ndarray) -> np.ndarray:
            if enable_handoff_lockin:
                w_amb = np.maximum(0.0, az - f_arr_ord)
                return f_arr_ord + np.maximum(mean_fm_srv, w_amb + handoff_hr)
            return f_arr_ord + mean_fm_srv

        occ_nolock_or_lock = 0.5 * (_handoff_locked(0.65 * amb_trav_col) + _handoff_locked(1.35 * amb_trav_col))
        occ_imm = p_rec * c_occ + (1.0 - p_rec) * occ_nolock_or_lock

        if enable_handoff_lockin and w_q_tier > 1e-6:
            p_catch = 1.0 - np.exp(-delta_f / max(w_q_tier, 1e-6))
            exp_wq_given_catch = w_q_tier - delta_f * np.exp(-delta_f / max(w_q_tier, 1e-6)) / np.maximum(p_catch, 1e-6)
            t_amb_caught = exp_wq_given_catch + amb_trav_col
            lock_caught = np.maximum(mean_fm_srv, np.maximum(0.0, t_amb_caught - f_arr_ord) + handoff_hr)
            occ_q = f_arr_ord + p_catch * lock_caught + (1.0 - p_catch) * mean_fm_srv
        else:
            occ_q = f_arr_ord + mean_fm_srv
        return (1.0 - p_wait_tier) * occ_imm + p_wait_tier * occ_q

    amb_trav_total_z = (0.0 if pure_ctmc_service else (twin.t_turnout_m + amb_zone_trav))[:, None]
    pw_m_sys = pw_m_fin if loss_mode == 0 else 0.0
    fr_tot_a_ord = _fr_occ_ord(amb_trav_total_z, w_q_als_box[0], pw_m_sys)
    fr_tot_b_ord = _fr_occ_ord(amb_trav_total_z, w_q_bls_box[0], pw_m_sys)
    w_q_f_box = [0.0]
    occ_fire_ord = (0.0 if pure_ctmc_service else (twin.t_turnout_f + t_sf_ord)) + mean_ff_srv

    def _fire_fp_step(b_f: np.ndarray, extra_offered: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        p_rank_f, p_blk_zf = _rank_probs(pref_sf, b_f, caps=cap_f, k_multi=k_fire_mean)
        wf_mat = p_rank_f * lam_f_vec[:, None]
        rate_fire_s = np.bincount(pref_sf_flat, weights=wf_mat.ravel(), minlength=Sf)
        work_fire_s = np.bincount(pref_sf_flat, weights=(wf_mat * occ_fire_ord).ravel(), minlength=Sf)

        if (np.any(lam_fr_a > 0.0) or np.any(lam_fr_b > 0.0)) and np.any(tr_mask):
            b_f_tr = np.where(tr_mask, b_f, 1.0)
            p_rank_fr, p_blk_fr_ind = _rank_probs(pref_sf, b_f_tr)
            mean_bf = float(np.mean(b_f))
            b_tot_cur = erlang_b_scalar(tot_f, min(mean_bf * tot_f, 0.995 * tot_f))
            pw_f_cur = min(0.995, b_tot_cur / max(1.0 - min(0.995, mean_bf) * (1.0 - b_tot_cur), 1e-6))
            cons_scale = np.minimum(1.0, (1.0 - pw_f_cur) / np.maximum(1.0 - p_blk_fr_ind, 1e-6))[:, None]
            if policy in (4, 5):
                wfr_a = p_rank_fr * cons_scale * (f_arr_ord < mean_amb_resp_als_z[:, None]) * lam_fr_a[:, None]
                wfr_b = p_rank_fr * cons_scale * (f_arr_ord < mean_amb_resp_bls_z[:, None]) * lam_fr_b[:, None]
            else:
                wfr_a = p_rank_fr * cons_scale * lam_fr_a[:, None]
                wfr_b = p_rank_fr * cons_scale * lam_fr_b[:, None]
            rate_fr_s = np.bincount(pref_sf_flat, weights=(wfr_a + wfr_b).ravel(), minlength=Sf)
            work_fr_s = np.bincount(pref_sf_flat, weights=(wfr_a * fr_tot_a_ord + wfr_b * fr_tot_b_ord).ravel(), minlength=Sf)
        else:
            rate_fr_s = np.zeros(Sf, dtype=np.float64)
            work_fr_s = np.zeros(Sf, dtype=np.float64)

        work_s = work_fire_s + work_fr_s
        if extra_offered is not None:
            work_s = work_s + extra_offered * np.maximum(1.0 - b_f, 0.03)
        tot_rate_f_eff = max(float(np.sum(rate_fire_s)), 1e-9)
        tot_fr_carried = float(np.sum(rate_fr_s)) + (float(np.sum(extra_offered * (1.0 - b_f))) / max(mean_fm_srv, 1e-6) if extra_offered is not None else 0.0)

        if loss_mode == 0:
            tot_work_all_f = float(np.sum(work_s))
            rho_f_tot = min(0.995, tot_work_all_f / max(1, tot_f))
            rho_fire_only = min(0.95, float(np.sum(work_fire_s)) / max(1, tot_f))
            b_tot_f = erlang_b_scalar(tot_f, min(tot_work_all_f, 0.995 * tot_f))
            pw_f = min(1.0, b_tot_f / max(1.0 - rho_f_tot * (1.0 - b_tot_f), 1e-6))
            eff_srv_rel = min(2.0, max(mean_ff_srv, tot_work_all_f / max(tot_rate_f_eff + tot_fr_carried, 1e-9)))
            wqf = pw_f * eff_srv_rel / max(1e-6, tot_f * (1.0 - rho_fire_only))
            overflow_f = float(np.dot(lam_f_vec * k_fire_mean, p_blk_zf)) * mean_ff_srv
            work_s_eff = work_s + overflow_f * (cap_f / max(1, tot_f))
            return erlang_b_vec(cap_f, work_s_eff / np.maximum(1.0 - b_f, 0.03)), wqf
        else:
            return erlang_b_vec(cap_f, work_s / np.maximum(1.0 - b_f, 1e-4)), 0.0

    def fire_fp(b_f: np.ndarray) -> np.ndarray:
        b_next, wqf_val = _fire_fp_step(b_f, None)
        w_q_f_box[0] = wqf_val
        return b_next

    init_rho_f = min(0.8, (lam_f * k_fire_mean * (twin.t_turnout_f + mean_ff_srv)) / max(1, tot_f))
    b_f, n_it_f = anderson_fixed_point(fire_fp, np.full(Sf, init_rho_f, dtype=np.float64), m=5, max_iter=35, tol=1e-4)

    p_rank_f, _ = _rank_probs(pref_sf, b_f, caps=cap_f, k_multi=k_fire_mean)
    p_rank_f1, p_blk_zf1 = _rank_probs(pref_sf, b_f)

    work_fire_s = np.bincount(pref_sf_flat, weights=(p_rank_f * lam_f_vec[:, None] * occ_fire_ord).ravel(), minlength=Sf)
    if (np.any(lam_fr_a > 0.0) or np.any(lam_fr_b > 0.0)) and np.any(tr_mask):
        p_rank_fr, p_blk_fr_ind = _rank_probs(pref_sf, np.where(tr_mask, b_f, 1.0))
        mean_bf = float(np.mean(b_f))
        b_tot_cur = erlang_b_scalar(tot_f, min(mean_bf * tot_f, 0.995 * tot_f))
        pw_f_cur = min(0.995, b_tot_cur / max(1.0 - min(0.995, mean_bf) * (1.0 - b_tot_cur), 1e-6))
        cons_scale = np.minimum(1.0, (1.0 - pw_f_cur) / np.maximum(1.0 - p_blk_fr_ind, 1e-6))[:, None]
        if policy in (4, 5):
            p_rank_fr_a = p_rank_fr * cons_scale * (f_arr_ord < mean_amb_resp_als_z[:, None])
            p_rank_fr_b = p_rank_fr * cons_scale * (f_arr_ord < mean_amb_resp_bls_z[:, None])
        else:
            p_rank_fr_a = p_rank_fr * cons_scale
            p_rank_fr_b = p_rank_fr * cons_scale
        work_fr_s = np.bincount(pref_sf_flat, weights=(p_rank_fr_a * lam_fr_a[:, None] * fr_tot_a_ord + p_rank_fr_b * lam_fr_b[:, None] * fr_tot_b_ord).ravel(), minlength=Sf)
        rate_fr_s = np.bincount(pref_sf_flat, weights=(p_rank_fr_a * lam_fr_a[:, None] + p_rank_fr_b * lam_fr_b[:, None]).ravel(), minlength=Sf)
    else:
        p_rank_fr_a = np.zeros((K, Sf), dtype=np.float64)
        work_fr_s = np.zeros(Sf, dtype=np.float64)
        rate_fr_s = np.zeros(Sf, dtype=np.float64)

    station_rho_f = np.minimum(0.999, (work_fire_s + work_fr_s) / np.maximum(1, cap_f))
    rho_f_sys = float(np.dot(station_rho_f, cap_f) / max(1, tot_f))

    # Baseline spare capacity and pure first-principles 3-Tier Contagion Number C_3(rho_ed)
    rho_f0 = min(0.90, float(np.sum(work_fire_s)) / max(1, tot_f))
    spare_f = max(0.05, tot_f * (1.0 - rho_f0))
    p_rank_fr0, _ = _rank_probs(pref_sf, np.where(tr_mask, init_rho_f * np.ones(Sf), 1.0))
    if policy in (4, 5):
        w_fr0_a = p_rank_fr0 * (f_arr_ord < mean_amb_resp_als_z[:, None]) * lam_fr_a[:, None]
        w_fr0_b = p_rank_fr0 * (f_arr_ord < mean_amb_resp_bls_z[:, None]) * lam_fr_b[:, None]
    else:
        w_fr0_a = p_rank_fr0 * lam_fr_a[:, None]
        w_fr0_b = p_rank_fr0 * lam_fr_b[:, None]
    offered_fr_work = float(np.sum(w_fr0_a * fr_tot_a_ord + w_fr0_b * fr_tot_b_ord))
    contagion_c3 = offered_fr_work / spare_f
    # Static single-tier Little's-law baseline C_1 (omitting ED offload crowding & scene handoff lock-in)
    static_fr_occ = f_arr_ord + mean_fm_srv
    offered_fr_static = float(np.sum((w_fr0_a + w_fr0_b) * static_fr_occ))
    contagion_c1_static = offered_fr_static / spare_f

    def _eval_fire_gt6m(b_vec: np.ndarray, wqf_val: float) -> float:
        pr, pb = _rank_probs(pref_sf, b_vec)
        r_ord = wqf_val + (0.0 if pure_ctmc_service else (twin.t_turnout_f + t_sf_ord))
        r_blk = wqf_val + (0.0 if pure_ctmc_service else (twin.t_turnout_f + mean_f_trav_z))
        g_ord = 1.0 / (1.0 + np.exp(-(r_ord * 60.0 - 6.0) / 0.45))
        g_blk = 1.0 / (1.0 + np.exp(-(r_blk * 60.0 - 6.0) / 0.45))
        return float(np.dot(twin.frac_j_f, np.sum(pr * g_ord, axis=1) + pb * g_blk))

    fire_resp_ord = w_q_f_box[0] + (0.0 if pure_ctmc_service else (twin.t_turnout_f + t_sf_ord))
    fire_blk_resp_z = w_q_f_box[0] + (0.0 if pure_ctmc_service else (twin.t_turnout_f + mean_f_trav_z))
    p_rank_f1, p_blk_zf1 = _rank_probs(pref_sf, b_f)
    fire_resp_z = np.sum(p_rank_f1 * fire_resp_ord, axis=1) + p_blk_zf1 * fire_blk_resp_z
    fire_resp_mean_hr = float(np.dot(twin.frac_j_f, fire_resp_z))
    fire_gt6m_frac = _eval_fire_gt6m(b_f, w_q_f_box[0])

    if np.any(lam_fr_a > 0.0) and np.any(tr_mask):
        fr_prob_z = np.sum(p_rank_fr_a, axis=1)
        fr_mean_resp_z = np.sum(p_rank_fr_a * f_arr_ord, axis=1) / np.maximum(fr_prob_z, 1e-12)
        als_resp_z = fr_prob_z * np.minimum(mean_amb_resp_als_z, fr_mean_resp_z) + (1.0 - fr_prob_z) * mean_amb_resp_als_z
        surv_ord = _clinical_survival_np(np.minimum(mean_amb_resp_als_z[:, None], f_arr_ord), alpha_als_per_min)
        surv_amb_z = _clinical_survival_np(mean_amb_resp_als_z, alpha_als_per_min)
        als_surv_z = np.sum(p_rank_fr_a * surv_ord, axis=1) + (1.0 - fr_prob_z) * surv_amb_z
    else:
        als_resp_z = mean_amb_resp_als_z
        als_surv_z = _clinical_survival_np(mean_amb_resp_als_z, alpha_als_per_min)

    als_first_resp_hr = float(np.dot(twin.frac_j_ma, als_resp_z))
    als_survival_mean = float(np.dot(twin.frac_j_ma, als_surv_z))

    # True analytical SC-HMF finite-difference shadow price pi_s = 100 * d(P_{>6m}) / d(a_{f,s})
    # When re_solve_fd=True, each station perturbation warm-starts Anderson fixed-point across the FULL Sf-station network.
    pi_fd = np.zeros(Sf, dtype=np.float64)
    if compute_shadow_price:
        delta_a = max(1e-4, float(fd_delta))
        if re_solve_fd:
            for k in range(Sf):
                extra_a = np.zeros(Sf, dtype=np.float64)
                extra_a[k] = delta_a
                b_pert, _ = anderson_fixed_point(
                    lambda b: _fire_fp_step(b, extra_a)[0],
                    b_f.copy(),
                    m=5,
                    max_iter=35,
                    tol=1e-7,
                )
                _, wqf_pert = _fire_fp_step(b_pert, extra_a)
                gt6_pert = _eval_fire_gt6m(b_pert, wqf_pert)
                pi_fd[k] = max(0.0, 100.0 * (gt6_pert - fire_gt6m_frac) / delta_a)
        else:
            work_s_conv = work_fire_s + work_fr_s
            tot_work_base = float(np.sum(work_s_conv))
            eff_load_s = work_s_conv / np.maximum(1.0 - b_f, 0.03)
            if loss_mode == 0:
                overflow_base = float(np.dot(lam_f_vec * k_fire_mean, p_blk_zf1)) * mean_ff_srv
                eff_load_s = eff_load_s + (overflow_base * (cap_f / max(1, tot_f))) / np.maximum(1.0 - b_f, 0.03)
            tot_rate_fire_conv = max(float(np.sum(p_rank_f * lam_f_vec[:, None])), 1e-9)
            tot_rate_fr_conv = float(np.sum(rate_fr_s))
            rho_fire_base = min(0.95, float(np.sum(work_fire_s)) / max(1, tot_f))
            if loss_mode == 0:
                tot_w_p = tot_work_base + delta_a
                rho_f_p = min(0.995, tot_w_p / max(1, tot_f))
                b_tot_p = erlang_b_scalar(tot_f, min(tot_w_p, 0.995 * tot_f))
                pw_f_p = min(1.0, b_tot_p / max(1.0 - rho_f_p * (1.0 - b_tot_p), 1e-6))
                eff_srv_p = min(2.0, max(mean_ff_srv, tot_w_p / max(tot_rate_fire_conv + tot_rate_fr_conv, 1e-9)))
                wqf_pert = pw_f_p * eff_srv_p / max(1e-6, tot_f * (1.0 - rho_fire_base))
            else:
                wqf_pert = 0.0
            for k in range(Sf):
                b_pert = b_f.copy()
                b_pert[k] = erlang_b_scalar(int(cap_f[k]), float(eff_load_s[k] + delta_a))
                gt6_pert = _eval_fire_gt6m(b_pert, wqf_pert)
                pi_fd[k] = max(0.0, 100.0 * (gt6_pert - fire_gt6m_frac) / delta_a)
    shadow_pi_f = pi_fd.astype(np.float32)

    return SCHMF3TierResult(
        rho_ed=rho_ed,
        ed_wall_wait_min=wq_ed_hr * 60.0,
        ed_offload_total_min=(wq_ed_hr + mean_ed_srv) * 60.0,
        rho_m=rho_m_sys,
        rho_f=rho_f_sys,
        station_rho_m=station_rho_m,
        station_rho_f=station_rho_f,
        station_block_m=b_m,
        station_block_f=b_f,
        amb_wait_hr=w_q_m_box[0],
        als_amb_resp_hr=als_amb_resp_hr,
        als_first_resp_hr=als_first_resp_hr,
        fire_resp_mean_hr=fire_resp_mean_hr,
        fire_gt6m_frac=fire_gt6m_frac,
        als_survival_mean=als_survival_mean,
        shadow_pi_f=shadow_pi_f,
        contagion_number_c3=contagion_c3,
        contagion_number_c1_static=contagion_c1_static,
        n_iter_m=n_it_m,
        n_iter_f=n_it_f,
        solve_ms=(time.perf_counter() - t0) * 1000.0,
    )


def celf_select_stations(
    twin: TwinModel3Tier,
    max_k: int | None = None,
    *,
    stress_f: float = 1.0,
    stress_m: float = 1.0,
    ed_bg_rate_hr: float = 0.0,
    ed_srv_scale: float = 1.0,
    fire_penalty_weight: float = 0.012,
    lambda_eq: float = 0.0,
    alpha_als_per_min: float = 0.14,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    Sf = twin.S_f
    if max_k is None:
        max_k = Sf

    base = solve_sc_hmf_3tier(
        twin, policy=0, stress_f=stress_f, stress_m=stress_m,
        ed_bg_rate_hr=ed_bg_rate_hr, ed_srv_scale=ed_srv_scale,
        alpha_als_per_min=alpha_als_per_min,
    )
    P_sm, p_blk_zm = _station_dispatch_probs(twin.pref_sm, base.station_block_m)
    t_sm = twin.t_sm_zone.astype(np.float64)
    nearest_m = t_sm[twin.pref_sm[:, 0], np.arange(twin.K)]
    amb_trav_z = np.sum(P_sm * t_sm, axis=0) + p_blk_zm * nearest_m
    amb_resp_z = base.amb_wait_hr + twin.t_turnout_m + amb_trav_z

    surv_amb_z = _clinical_survival_np(amb_resp_z, alpha_als_per_min)
    eq_w_z = np.maximum(0.1, 1.0 + lambda_eq * (twin.zone_svi.astype(np.float64) - 0.5))
    lam_ma_z = twin.Lambda_ma * stress_m * twin.frac_j_ma.astype(np.float64)

    t_sf = twin.t_sf_zone.astype(np.float64)
    fire_resp_all = twin.t_turnout_f + t_sf
    surv_mat = _clinical_survival_np(np.minimum(amb_resp_z[None, :], fire_resp_all), alpha_als_per_min)
    avail_prob = np.maximum(0.05, 1.0 - base.station_rho_f)[:, None]
    gain_sz = np.maximum(0.0, surv_mat - surv_amb_z[None, :]) * eq_w_z[None, :] * lam_ma_z[None, :] * avail_prob

    handoff_hr = twin.handoff_lockin_sec / 3600.0
    wait_sz = np.maximum(0.0, amb_resp_z[None, :] - fire_resp_all)
    lock_hr_sz = fire_resp_all + np.maximum(float(np.mean(twin.srv_pool_fm)), wait_sz + handoff_hr)
    cost_sz = fire_penalty_weight * base.shadow_pi_f[:, None] * lock_hr_sz * lam_ma_z[None, :] * avail_prob
    net_sz = np.maximum(0.0, gain_sz - cost_sz)

    cur_best_z = np.zeros(twin.K, dtype=np.float64)
    selected: list[int] = []
    marginal_gains: list[float] = []
    cum_gains: list[float] = []
    heap: list[tuple[float, int, int]] = []
    n_evals = 0

    for s in range(Sf):
        g = float(np.sum(net_sz[s]))
        n_evals += 1
        heapq.heappush(heap, (-g, s, 0))

    total_possible = float(np.sum(np.max(net_sz, axis=0))) if Sf > 0 else 1.0
    total_val = 0.0

    for step in range(1, max_k + 1):
        while heap:
            neg_g, s, last_it = heapq.heappop(heap)
            if last_it == step - 1:
                g_pos = -neg_g
                selected.append(s)
                cur_best_z = np.maximum(cur_best_z, net_sz[s])
                total_val += g_pos
                marginal_gains.append(g_pos)
                cum_gains.append(total_val)
                break
            else:
                g_re = float(np.sum(np.maximum(cur_best_z, net_sz[s]) - cur_best_z))
                n_evals += 1
                heapq.heappush(heap, (-g_re, s, step - 1))

    return {
        "selected_order": selected,
        "marginal_gains": marginal_gains,
        "cumulative_gains": cum_gains,
        "cumulative_share": [v / max(total_possible, 1e-12) for v in cum_gains],
        "total_possible_gain": total_possible,
        "n_evals": n_evals,
        "naive_evals": Sf * max_k - (max_k * (max_k - 1)) // 2,
        "shadow_pi_f": base.shadow_pi_f,
        "solve_ms": (time.perf_counter() - t0) * 1000.0,
    }
