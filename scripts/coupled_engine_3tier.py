"""Clean-room ctypes interface for coupled_des_3tier.cpp + 3-Tier TwinModel container."""
from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CPP_PATH = ROOT / "scripts" / "coupled_des_3tier.cpp"
LIB_DIR = ROOT / "build"
LIB_PATH = LIB_DIR / "libcoupled_des_3tier.so"


class SimConfig3Tier(ctypes.Structure):
    _fields_ = [
        ("K", ctypes.c_int32),
        ("S_f", ctypes.c_int32),
        ("S_m", ctypes.c_int32),
        ("policy", ctypes.c_int32),
        ("loss_mode", ctypes.c_int32),
        ("enable_handoff_lockin", ctypes.c_int32),
        ("enable_recall", ctypes.c_int32),
        ("pure_ctmc_service", ctypes.c_int32),
        ("use_3tier_ed", ctypes.c_int32),
        ("ed_bays", ctypes.c_int32),
        ("amb_als_reserve", ctypes.c_int32),
        ("guardrail_min_free_f", ctypes.c_int32),
        ("T_warmup", ctypes.c_double),
        ("T_sim", ctypes.c_double),
        ("seed", ctypes.c_uint64),
        ("Lambda_f", ctypes.c_double),
        ("Lambda_m", ctypes.c_double),
        ("Lambda_ma", ctypes.c_double),
        ("Lambda_mb", ctypes.c_double),
        ("stress_f", ctypes.c_double),
        ("stress_m", ctypes.c_double),
        ("srv_scale_f", ctypes.c_double),
        ("srv_scale_m", ctypes.c_double),
        ("ed_bg_rate_hr", ctypes.c_double),
        ("ed_srv_scale", ctypes.c_double),
        ("ed_trans_prob", ctypes.c_double),
        ("t_turnout_f", ctypes.c_double),
        ("t_turnout_m", ctypes.c_double),
        ("handoff_lockin_hr", ctypes.c_double),
        ("recall_cancel_prob", ctypes.c_double),
        ("alpha_als_per_min", ctypes.c_double),
        ("bls_clinical_weight", ctypes.c_double),
        ("lambda_eq", ctypes.c_double),
        ("scor_shadow_scale", ctypes.c_double),
        ("scor_local_alpha", ctypes.c_double),
        ("n_turn_f", ctypes.c_int32),
        ("n_turn_m", ctypes.c_int32),
        ("n_srv_ff", ctypes.c_int32),
        ("n_srv_fm", ctypes.c_int32),
        ("n_srv_ma_pre", ctypes.c_int32),
        ("n_srv_mb_pre", ctypes.c_int32),
        ("n_ed_offload", ctypes.c_int32),
        ("pert_station_idx", ctypes.c_int32),
        ("pert_extra_rate_hr", ctypes.c_double),
    ]


class SimInputs3Tier(ctypes.Structure):
    _fields_ = [
        ("cap_f", ctypes.POINTER(ctypes.c_int32)),
        ("cap_m", ctypes.POINTER(ctypes.c_int32)),
        ("pref_sf", ctypes.POINTER(ctypes.c_int32)),
        ("pref_sm", ctypes.POINTER(ctypes.c_int32)),
        ("t_sf_zone", ctypes.POINTER(ctypes.c_float)),
        ("t_sm_zone", ctypes.POINTER(ctypes.c_float)),
        ("diurnal_f", ctypes.POINTER(ctypes.c_float)),
        ("diurnal_m", ctypes.POINTER(ctypes.c_float)),
        ("frac_j_f", ctypes.POINTER(ctypes.c_float)),
        ("frac_j_ma", ctypes.POINTER(ctypes.c_float)),
        ("frac_j_mb", ctypes.POINTER(ctypes.c_float)),
        ("fire_engine_pmf", ctypes.POINTER(ctypes.c_float)),
        ("zone_svi", ctypes.POINTER(ctypes.c_float)),
        ("shadow_pi_f", ctypes.POINTER(ctypes.c_float)),
        ("trained_f", ctypes.POINTER(ctypes.c_uint8)),
        ("turn_pool_f", ctypes.POINTER(ctypes.c_float)),
        ("turn_pool_m", ctypes.POINTER(ctypes.c_float)),
        ("srv_pool_ff", ctypes.POINTER(ctypes.c_float)),
        ("srv_pool_fm", ctypes.POINTER(ctypes.c_float)),
        ("srv_pool_ma_pre", ctypes.POINTER(ctypes.c_float)),
        ("srv_pool_mb_pre", ctypes.POINTER(ctypes.c_float)),
        ("ed_offload_pool", ctypes.POINTER(ctypes.c_float)),
    ]


class SimResult3Tier(ctypes.Structure):
    _fields_ = [
        ("n_fire_calls", ctypes.c_int64),
        ("n_fire_blocked", ctypes.c_int64),
        ("n_als_calls", ctypes.c_int64),
        ("n_bls_calls", ctypes.c_int64),
        ("n_med_blocked", ctypes.c_int64),
        ("n_fr_dispatched", ctypes.c_int64),
        ("n_fr_recalled", ctypes.c_int64),
        ("n_fr_pinned", ctypes.c_int64),
        ("n_ed_ems_arrivals", ctypes.c_int64),
        ("fire_resp_mean_hr", ctypes.c_double),
        ("fire_resp_p90_hr", ctypes.c_double),
        ("fire_gt6m_frac", ctypes.c_double),
        ("fire_gt8m_frac", ctypes.c_double),
        ("fire_wait_mean_hr", ctypes.c_double),
        ("rho_f", ctypes.c_double),
        ("fire_locked_unit_hr_frac", ctypes.c_double),
        ("als_first_resp_mean_hr", ctypes.c_double),
        ("als_first_resp_p90_hr", ctypes.c_double),
        ("als_amb_resp_mean_hr", ctypes.c_double),
        ("als_gt8m_frac", ctypes.c_double),
        ("bls_first_resp_mean_hr", ctypes.c_double),
        ("med_wait_mean_hr", ctypes.c_double),
        ("med_held_gt5m_frac", ctypes.c_double),
        ("rho_m", ctypes.c_double),
        ("rho_ed", ctypes.c_double),
        ("ed_wall_wait_mean_min", ctypes.c_double),
        ("ed_offload_total_mean_min", ctypes.c_double),
        ("ed_wall_gt30m_frac", ctypes.c_double),
        ("amb_cycle_total_mean_min", ctypes.c_double),
        ("als_survival_mean", ctypes.c_double),
        ("als_svi_low_resp_min", ctypes.c_double),
        ("als_svi_high_resp_min", ctypes.c_double),
        ("svi_equity_gap_min", ctypes.c_double),
        ("fire_svi_low_gt6m_pct", ctypes.c_double),
        ("fire_svi_high_gt6m_pct", ctypes.c_double),
        ("fire_svi_low_resp_min", ctypes.c_double),
        ("fire_svi_high_resp_min", ctypes.c_double),
        ("als_svi_low_surv", ctypes.c_double),
        ("als_svi_high_surv", ctypes.c_double),
        ("n_als_queued_end", ctypes.c_int64),
        ("n_bls_queued_end", ctypes.c_int64),
        ("n_fire_queued_end", ctypes.c_int64),
        ("unit_conservation_ok", ctypes.c_int32),
        ("wall_ms", ctypes.c_double),
        ("als_svi_wq1_resp_min", ctypes.c_double),
        ("als_svi_wq4_resp_min", ctypes.c_double),
        ("fire_svi_wq1_gt6m_pct", ctypes.c_double),
        ("fire_svi_wq4_gt6m_pct", ctypes.c_double),
    ]


_LIB: Optional[ctypes.CDLL] = None


def compile_and_load_engine(force: bool = False) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and not force:
        return _LIB
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    need_build = force or (not LIB_PATH.exists()) or (CPP_PATH.stat().st_mtime > LIB_PATH.stat().st_mtime)
    if need_build:
        cmd = ["g++", "-O3", "-std=c++20", "-shared", "-fPIC", str(CPP_PATH), "-o", str(LIB_PATH)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"C++20 compile failed:\n{res.stderr}")
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.run_coupled_des_3tier.argtypes = [
        ctypes.POINTER(SimConfig3Tier),
        ctypes.POINTER(SimInputs3Tier),
        ctypes.POINTER(SimResult3Tier),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.run_coupled_des_3tier.restype = ctypes.c_int32
    _LIB = lib
    return lib


@dataclass
class TwinModel3Tier:
    city: str
    K: int
    S_f: int
    S_m: int
    cap_f: np.ndarray
    cap_m: np.ndarray
    t_sf_zone: np.ndarray
    t_sm_zone: np.ndarray
    pref_sf: np.ndarray
    pref_sm: np.ndarray
    diurnal_f: np.ndarray
    diurnal_m: np.ndarray
    frac_j_f: np.ndarray
    frac_j_ma: np.ndarray
    frac_j_mb: np.ndarray
    frac_j_m: np.ndarray
    fire_engine_pmf: np.ndarray
    zone_svi: np.ndarray
    station_svi: np.ndarray
    Lambda_f: float
    Lambda_ma: float
    Lambda_mb: float
    Lambda_m: float
    t_turnout_f: float
    t_turnout_m: float
    handoff_lockin_sec: float
    recall_cancel_prob: float
    ed_bays: int
    ed_trans_prob: float
    turn_pool_f: np.ndarray
    turn_pool_m: np.ndarray
    srv_pool_ff: np.ndarray
    srv_pool_fm: np.ndarray
    srv_pool_ma_pre: np.ndarray
    srv_pool_mb_pre: np.ndarray
    ed_offload_pool: np.ndarray
    station_f_lat: np.ndarray
    station_f_lon: np.ndarray
    zone_lat: np.ndarray
    zone_lon: np.ndarray

    def __post_init__(self) -> None:
        self.cap_f = np.ascontiguousarray(self.cap_f, dtype=np.int32)
        self.cap_m = np.ascontiguousarray(self.cap_m, dtype=np.int32)
        self.t_sf_zone = np.ascontiguousarray(self.t_sf_zone, dtype=np.float32)
        self.t_sm_zone = np.ascontiguousarray(self.t_sm_zone, dtype=np.float32)
        self.pref_sf = np.ascontiguousarray(self.pref_sf, dtype=np.int32)
        self.pref_sm = np.ascontiguousarray(self.pref_sm, dtype=np.int32)
        self.diurnal_f = np.ascontiguousarray(self.diurnal_f, dtype=np.float32)
        self.diurnal_m = np.ascontiguousarray(self.diurnal_m, dtype=np.float32)
        self.frac_j_f = np.ascontiguousarray(self.frac_j_f, dtype=np.float32)
        self.frac_j_ma = np.ascontiguousarray(self.frac_j_ma, dtype=np.float32)
        self.frac_j_mb = np.ascontiguousarray(self.frac_j_mb, dtype=np.float32)
        self.frac_j_m = np.ascontiguousarray(self.frac_j_m, dtype=np.float32)
        self.fire_engine_pmf = np.ascontiguousarray(self.fire_engine_pmf, dtype=np.float32)
        self.zone_svi = np.ascontiguousarray(self.zone_svi, dtype=np.float32)
        self.station_svi = np.ascontiguousarray(self.station_svi, dtype=np.float32)
        self.turn_pool_f = np.ascontiguousarray(self.turn_pool_f, dtype=np.float32)
        self.turn_pool_m = np.ascontiguousarray(self.turn_pool_m, dtype=np.float32)
        self.srv_pool_ff = np.ascontiguousarray(self.srv_pool_ff, dtype=np.float32)
        self.srv_pool_fm = np.ascontiguousarray(self.srv_pool_fm, dtype=np.float32)
        self.srv_pool_ma_pre = np.ascontiguousarray(self.srv_pool_ma_pre, dtype=np.float32)
        self.srv_pool_mb_pre = np.ascontiguousarray(self.srv_pool_mb_pre, dtype=np.float32)
        self.ed_offload_pool = np.ascontiguousarray(self.ed_offload_pool, dtype=np.float32)
        self.station_f_lat = np.ascontiguousarray(self.station_f_lat, dtype=np.float64)
        self.station_f_lon = np.ascontiguousarray(self.station_f_lon, dtype=np.float64)
        self.zone_lat = np.ascontiguousarray(self.zone_lat, dtype=np.float64)
        self.zone_lon = np.ascontiguousarray(self.zone_lon, dtype=np.float64)

    def to_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            city=np.array([self.city]),
            K=np.array([self.K], dtype=np.int32),
            S_f=np.array([self.S_f], dtype=np.int32),
            S_m=np.array([self.S_m], dtype=np.int32),
            cap_f=self.cap_f.astype(np.int32),
            cap_m=self.cap_m.astype(np.int32),
            t_sf_zone=self.t_sf_zone.astype(np.float32),
            t_sm_zone=self.t_sm_zone.astype(np.float32),
            pref_sf=self.pref_sf.astype(np.int32),
            pref_sm=self.pref_sm.astype(np.int32),
            diurnal_f=self.diurnal_f.astype(np.float32),
            diurnal_m=self.diurnal_m.astype(np.float32),
            frac_j_f=self.frac_j_f.astype(np.float32),
            frac_j_ma=self.frac_j_ma.astype(np.float32),
            frac_j_mb=self.frac_j_mb.astype(np.float32),
            frac_j_m=self.frac_j_m.astype(np.float32),
            fire_engine_pmf=self.fire_engine_pmf.astype(np.float32),
            zone_svi=self.zone_svi.astype(np.float32),
            station_svi=self.station_svi.astype(np.float32),
            scalars=np.array(
                [
                    self.Lambda_f, self.Lambda_ma, self.Lambda_mb, self.Lambda_m,
                    self.t_turnout_f, self.t_turnout_m, self.handoff_lockin_sec,
                    self.recall_cancel_prob, float(self.ed_bays), self.ed_trans_prob,
                ],
                dtype=np.float64,
            ),
            turn_pool_f=self.turn_pool_f.astype(np.float32),
            turn_pool_m=self.turn_pool_m.astype(np.float32),
            srv_pool_ff=self.srv_pool_ff.astype(np.float32),
            srv_pool_fm=self.srv_pool_fm.astype(np.float32),
            srv_pool_ma_pre=self.srv_pool_ma_pre.astype(np.float32),
            srv_pool_mb_pre=self.srv_pool_mb_pre.astype(np.float32),
            ed_offload_pool=self.ed_offload_pool.astype(np.float32),
            station_f_lat=self.station_f_lat.astype(np.float64),
            station_f_lon=self.station_f_lon.astype(np.float64),
            zone_lat=self.zone_lat.astype(np.float64),
            zone_lon=self.zone_lon.astype(np.float64),
        )

    @classmethod
    def from_npz(cls, path: Path) -> "TwinModel3Tier":
        d = np.load(path, allow_pickle=False)
        sc = d["scalars"]
        return cls(
            city=str(d["city"][0]),
            K=int(d["K"][0]),
            S_f=int(d["S_f"][0]),
            S_m=int(d["S_m"][0]),
            cap_f=np.ascontiguousarray(d["cap_f"], dtype=np.int32),
            cap_m=np.ascontiguousarray(d["cap_m"], dtype=np.int32),
            t_sf_zone=np.ascontiguousarray(d["t_sf_zone"], dtype=np.float32),
            t_sm_zone=np.ascontiguousarray(d["t_sm_zone"], dtype=np.float32),
            pref_sf=np.ascontiguousarray(d["pref_sf"], dtype=np.int32),
            pref_sm=np.ascontiguousarray(d["pref_sm"], dtype=np.int32),
            diurnal_f=np.ascontiguousarray(d["diurnal_f"], dtype=np.float32),
            diurnal_m=np.ascontiguousarray(d["diurnal_m"], dtype=np.float32),
            frac_j_f=np.ascontiguousarray(d["frac_j_f"], dtype=np.float32),
            frac_j_ma=np.ascontiguousarray(d["frac_j_ma"], dtype=np.float32),
            frac_j_mb=np.ascontiguousarray(d["frac_j_mb"], dtype=np.float32),
            frac_j_m=np.ascontiguousarray(d["frac_j_m"], dtype=np.float32),
            fire_engine_pmf=np.ascontiguousarray(d["fire_engine_pmf"], dtype=np.float32),
            zone_svi=np.ascontiguousarray(d["zone_svi"], dtype=np.float32),
            station_svi=np.ascontiguousarray(d["station_svi"], dtype=np.float32),
            Lambda_f=float(sc[0]),
            Lambda_ma=float(sc[1]),
            Lambda_mb=float(sc[2]),
            Lambda_m=float(sc[3]),
            t_turnout_f=float(sc[4]),
            t_turnout_m=float(sc[5]),
            handoff_lockin_sec=float(sc[6]),
            recall_cancel_prob=float(sc[7]),
            ed_bays=int(round(sc[8])),
            ed_trans_prob=float(sc[9]),
            turn_pool_f=np.ascontiguousarray(d["turn_pool_f"], dtype=np.float32),
            turn_pool_m=np.ascontiguousarray(d["turn_pool_m"], dtype=np.float32),
            srv_pool_ff=np.ascontiguousarray(d["srv_pool_ff"], dtype=np.float32),
            srv_pool_fm=np.ascontiguousarray(d["srv_pool_fm"], dtype=np.float32),
            srv_pool_ma_pre=np.ascontiguousarray(d["srv_pool_ma_pre"], dtype=np.float32),
            srv_pool_mb_pre=np.ascontiguousarray(d["srv_pool_mb_pre"], dtype=np.float32),
            ed_offload_pool=np.ascontiguousarray(d["ed_offload_pool"], dtype=np.float32),
            station_f_lat=np.ascontiguousarray(d["station_f_lat"], dtype=np.float64),
            station_f_lon=np.ascontiguousarray(d["station_f_lon"], dtype=np.float64),
            zone_lat=np.ascontiguousarray(d["zone_lat"], dtype=np.float64),
            zone_lon=np.ascontiguousarray(d["zone_lon"], dtype=np.float64),
        )


def run_des_3tier(
    twin: TwinModel3Tier,
    *,
    policy: int = 0,
    seed: int = 101,
    T_warmup: float = 24.0,
    T_sim: float = 240.0,
    stress_f: float = 1.0,
    stress_m: float = 1.0,
    srv_scale_f: float = 1.0,
    srv_scale_m: float = 1.0,
    loss_mode: int = 0,
    enable_handoff_lockin: int = 1,
    enable_recall: int = 1,
    pure_ctmc_service: int = 0,
    use_3tier_ed: int = 1,
    ed_bays: Optional[int] = None,
    ed_bg_rate_hr: float = 0.0,
    ed_srv_scale: float = 1.0,
    ed_trans_prob: Optional[float] = None,
    amb_als_reserve: int = 0,
    guardrail_min_free_f: int = 1,
    alpha_als_per_min: float = 0.14,
    bls_clinical_weight: float = 0.04,
    lambda_eq: float = 0.0,
    scor_shadow_scale: float = 0.025,
    scor_local_alpha: float = 1.8,
    shadow_pi_f: Optional[np.ndarray] = None,
    trained_f: Optional[np.ndarray] = None,
    use_turn_pools: bool = True,
    pert_station_idx: int = -1,
    pert_extra_rate_hr: float = 0.0,
) -> dict:
    lib = compile_and_load_engine()
    if shadow_pi_f is None:
        shadow_pi_f = np.full(twin.S_f, 0.25, dtype=np.float32)
    else:
        shadow_pi_f = np.ascontiguousarray(shadow_pi_f, dtype=np.float32)
    if trained_f is None:
        trained_f = np.ones(twin.S_f, dtype=np.uint8)
    else:
        trained_f = np.ascontiguousarray(trained_f, dtype=np.uint8)

    n_tf = len(twin.turn_pool_f) if (use_turn_pools and len(twin.turn_pool_f) > 0) else 0
    n_tm = len(twin.turn_pool_m) if (use_turn_pools and len(twin.turn_pool_m) > 0) else 0
    turn_f_arr = twin.turn_pool_f if n_tf > 0 else np.zeros(1, dtype=np.float32)
    turn_m_arr = twin.turn_pool_m if n_tm > 0 else np.zeros(1, dtype=np.float32)

    cfg = SimConfig3Tier(
        K=twin.K,
        S_f=twin.S_f,
        S_m=twin.S_m,
        policy=int(policy),
        loss_mode=int(loss_mode),
        enable_handoff_lockin=int(enable_handoff_lockin),
        enable_recall=int(enable_recall),
        pure_ctmc_service=int(pure_ctmc_service),
        use_3tier_ed=int(use_3tier_ed),
        ed_bays=int(ed_bays if ed_bays is not None else twin.ed_bays),
        amb_als_reserve=int(amb_als_reserve),
        guardrail_min_free_f=int(guardrail_min_free_f),
        T_warmup=float(T_warmup),
        T_sim=float(T_sim),
        seed=int(seed),
        Lambda_f=float(twin.Lambda_f),
        Lambda_m=float(twin.Lambda_m),
        Lambda_ma=float(twin.Lambda_ma),
        Lambda_mb=float(twin.Lambda_mb),
        stress_f=float(stress_f),
        stress_m=float(stress_m),
        srv_scale_f=float(srv_scale_f),
        srv_scale_m=float(srv_scale_m),
        ed_bg_rate_hr=float(ed_bg_rate_hr),
        ed_srv_scale=float(ed_srv_scale),
        ed_trans_prob=float(ed_trans_prob if ed_trans_prob is not None else twin.ed_trans_prob),
        t_turnout_f=float(twin.t_turnout_f),
        t_turnout_m=float(twin.t_turnout_m),
        handoff_lockin_hr=float(twin.handoff_lockin_sec) / 3600.0,
        recall_cancel_prob=float(twin.recall_cancel_prob),
        alpha_als_per_min=float(alpha_als_per_min),
        bls_clinical_weight=float(bls_clinical_weight),
        lambda_eq=float(lambda_eq),
        scor_shadow_scale=float(scor_shadow_scale),
        scor_local_alpha=float(scor_local_alpha),
        n_turn_f=int(n_tf),
        n_turn_m=int(n_tm),
        n_srv_ff=int(len(twin.srv_pool_ff)),
        n_srv_fm=int(len(twin.srv_pool_fm)),
        n_srv_ma_pre=int(len(twin.srv_pool_ma_pre)),
        n_srv_mb_pre=int(len(twin.srv_pool_mb_pre)),
        n_ed_offload=int(len(twin.ed_offload_pool)),
        pert_station_idx=int(pert_station_idx),
        pert_extra_rate_hr=float(pert_extra_rate_hr),
    )

    cap_f_c = np.ascontiguousarray(twin.cap_f, dtype=np.int32)
    cap_m_c = np.ascontiguousarray(twin.cap_m, dtype=np.int32)
    pref_sf_c = np.ascontiguousarray(twin.pref_sf, dtype=np.int32)
    pref_sm_c = np.ascontiguousarray(twin.pref_sm, dtype=np.int32)
    t_sf_c = np.ascontiguousarray(twin.t_sf_zone, dtype=np.float32)
    t_sm_c = np.ascontiguousarray(twin.t_sm_zone, dtype=np.float32)
    diurnal_f_c = np.ascontiguousarray(twin.diurnal_f, dtype=np.float32)
    diurnal_m_c = np.ascontiguousarray(twin.diurnal_m, dtype=np.float32)
    frac_f_c = np.ascontiguousarray(twin.frac_j_f, dtype=np.float32)
    frac_ma_c = np.ascontiguousarray(twin.frac_j_ma, dtype=np.float32)
    frac_mb_c = np.ascontiguousarray(twin.frac_j_mb, dtype=np.float32)
    pmf_c = np.ascontiguousarray(twin.fire_engine_pmf, dtype=np.float32)
    svi_c = np.ascontiguousarray(twin.zone_svi, dtype=np.float32)
    turn_f_c = np.ascontiguousarray(turn_f_arr, dtype=np.float32)
    turn_m_c = np.ascontiguousarray(turn_m_arr, dtype=np.float32)
    srv_ff_c = np.ascontiguousarray(twin.srv_pool_ff, dtype=np.float32)
    srv_fm_c = np.ascontiguousarray(twin.srv_pool_fm, dtype=np.float32)
    srv_ma_c = np.ascontiguousarray(twin.srv_pool_ma_pre, dtype=np.float32)
    srv_mb_c = np.ascontiguousarray(twin.srv_pool_mb_pre, dtype=np.float32)
    ed_pool_c = np.ascontiguousarray(twin.ed_offload_pool, dtype=np.float32)

    inp = SimInputs3Tier(
        cap_f=cap_f_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cap_m=cap_m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        pref_sf=pref_sf_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        pref_sm=pref_sm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t_sf_zone=t_sf_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        t_sm_zone=t_sm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        diurnal_f=diurnal_f_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        diurnal_m=diurnal_m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        frac_j_f=frac_f_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        frac_j_ma=frac_ma_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        frac_j_mb=frac_mb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fire_engine_pmf=pmf_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        zone_svi=svi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        shadow_pi_f=shadow_pi_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        trained_f=trained_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        turn_pool_f=turn_f_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        turn_pool_m=turn_m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        srv_pool_ff=srv_ff_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        srv_pool_fm=srv_fm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        srv_pool_ma_pre=srv_ma_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        srv_pool_mb_pre=srv_mb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ed_offload_pool=ed_pool_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    out = SimResult3Tier()
    st_busy = np.zeros(twin.S_f, dtype=np.float64)
    st_fr = np.zeros(twin.S_f, dtype=np.int64)
    rc = lib.run_coupled_des_3tier(
        ctypes.byref(cfg),
        ctypes.byref(inp),
        ctypes.byref(out),
        st_busy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        st_fr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if rc != 0:
        raise RuntimeError(f"run_coupled_des_3tier error code {rc}")

    return {
        "n_fire_calls": int(out.n_fire_calls),
        "n_fire_blocked": int(out.n_fire_blocked),
        "n_als_calls": int(out.n_als_calls),
        "n_bls_calls": int(out.n_bls_calls),
        "n_med_blocked": int(out.n_med_blocked),
        "n_fr_dispatched": int(out.n_fr_dispatched),
        "n_fr_recalled": int(out.n_fr_recalled),
        "n_fr_pinned": int(out.n_fr_pinned),
        "n_ed_ems_arrivals": int(out.n_ed_ems_arrivals),
        "fire_resp_mean_min": float(out.fire_resp_mean_hr * 60.0),
        "fire_resp_p90_min": float(out.fire_resp_p90_hr * 60.0),
        "fire_gt6m_pct": float(out.fire_gt6m_frac * 100.0),
        "fire_gt8m_pct": float(out.fire_gt8m_frac * 100.0),
        "fire_wait_mean_min": float(out.fire_wait_mean_hr * 60.0),
        "rho_f": float(out.rho_f),
        "fire_locked_unit_hr_frac": float(out.fire_locked_unit_hr_frac),
        "als_first_resp_mean_min": float(out.als_first_resp_mean_hr * 60.0),
        "als_first_resp_p90_min": float(out.als_first_resp_p90_hr * 60.0),
        "als_amb_resp_mean_min": float(out.als_amb_resp_mean_hr * 60.0),
        "als_gt8m_pct": float(out.als_gt8m_frac * 100.0),
        "bls_first_resp_mean_min": float(out.bls_first_resp_mean_hr * 60.0),
        "med_wait_mean_min": float(out.med_wait_mean_hr * 60.0),
        "med_held_gt5m_pct": float(out.med_held_gt5m_frac * 100.0),
        "rho_m": float(out.rho_m),
        "rho_ed": float(out.rho_ed),
        "ed_wall_wait_mean_min": float(out.ed_wall_wait_mean_min),
        "ed_offload_total_mean_min": float(out.ed_offload_total_mean_min),
        "ed_wall_gt30m_pct": float(out.ed_wall_gt30m_frac * 100.0),
        "amb_cycle_total_mean_min": float(out.amb_cycle_total_mean_min),
        "als_survival_mean": float(out.als_survival_mean),
        "als_svi_low_resp_min": float(out.als_svi_low_resp_min),
        "als_svi_high_resp_min": float(out.als_svi_high_resp_min),
        "svi_equity_gap_min": float(out.svi_equity_gap_min),
        "fire_svi_low_gt6m_pct": float(out.fire_svi_low_gt6m_pct),
        "fire_svi_high_gt6m_pct": float(out.fire_svi_high_gt6m_pct),
        "fire_svi_low_resp_min": float(out.fire_svi_low_resp_min),
        "fire_svi_high_resp_min": float(out.fire_svi_high_resp_min),
        "als_svi_low_surv": float(out.als_svi_low_surv),
        "als_svi_high_surv": float(out.als_svi_high_surv),
        "n_als_queued_end": int(out.n_als_queued_end),
        "n_bls_queued_end": int(out.n_bls_queued_end),
        "n_fire_queued_end": int(out.n_fire_queued_end),
        "unit_conservation_ok": int(out.unit_conservation_ok),
        "wall_ms": float(out.wall_ms),
        "als_svi_wq1_resp_min": float(out.als_svi_wq1_resp_min),
        "als_svi_wq4_resp_min": float(out.als_svi_wq4_resp_min),
        "fire_svi_wq1_gt6m_pct": float(out.fire_svi_wq1_gt6m_pct),
        "fire_svi_wq4_gt6m_pct": float(out.fire_svi_wq4_gt6m_pct),
        "station_rho_f": st_busy / (float(T_sim) * np.maximum(1, twin.cap_f)),
        "station_fr_disp": st_fr,
    }
