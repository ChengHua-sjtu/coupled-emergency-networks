#!/usr/bin/env python3
"""Paper B Step 3b: Independent 6-City Observed Tail & Quantile Audit + True Unit-Level SF Station Occupancy & Cincinnati Proxy."""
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
sys.path.insert(0, str(ROOT / "scripts"))

from coupled_engine_3tier import TwinModel3Tier, run_des_3tier  # noqa: E402
from sc_hmf_3tier import solve_sc_hmf_3tier  # noqa: E402


def _parse_sf_point(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    ext = s.astype(str).str.extract(r"POINT\s*\(\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*\)")
    return pd.to_numeric(ext[1], errors="coerce").to_numpy(), pd.to_numeric(ext[0], errors="coerce").to_numpy()


def _nearest_station(lat: np.ndarray, lon: np.ndarray, st_lat: np.ndarray, st_lon: np.ndarray) -> np.ndarray:
    d = np.hypot((lat[:, None] - st_lat[None, :]) * 111.0, (lon[:, None] - st_lon[None, :]) * 85.0)
    return np.argmin(d, axis=1)


def _des_5seed_summary(tw: TwinModel3Tier, policy: int, stress_f: float, stress_m: float, base_seed: int) -> dict[str, Any]:
    runs = [run_des_3tier(tw, policy=policy, seed=base_seed + i, T_warmup=48.0, T_sim=800.0, stress_f=stress_f, stress_m=stress_m) for i in range(5)]
    st_mat = np.array([r["station_rho_f"] for r in runs])
    return {
        "fire_mean": float(np.mean([r["fire_resp_mean_min"] for r in runs])),
        "fire_p90": float(np.mean([r["fire_resp_p90_min"] for r in runs])),
        "fire_gt6m_pct": float(np.mean([r["fire_gt6m_pct"] for r in runs])),
        "amb_mean": float(np.mean([r["als_amb_resp_mean_min"] for r in runs])),
        "station_rho_f": np.mean(st_mat, axis=0),
    }


def _merge_unit_intervals_hr(df_u: pd.DataFrame, start_col: str, end_col: str) -> pd.DataFrame:
    """Merge overlapping [start, end] busy intervals per unit_id and return exact non-overlapping active hours per unit."""
    d = df_u[["unit_id", "u_num", start_col, end_col]].dropna().copy()
    d = d[d[end_col] > d[start_col]].copy()
    dur_s = (d[end_col] - d[start_col]).dt.total_seconds()
    d = d[(dur_s >= 60.0) & (dur_s <= 4.0 * 3600.0)].sort_values(["unit_id", start_col, end_col])
    rows = []
    for uid, grp in d.groupby("unit_id", sort=False):
        st_ns = grp[start_col].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        en_ns = grp[end_col].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        tot_ns = 0
        cur_s, cur_e = int(st_ns[0]), int(en_ns[0])
        for s_i, e_i in zip(st_ns[1:], en_ns[1:]):
            s_i, e_i = int(s_i), int(e_i)
            if s_i <= cur_e:
                if e_i > cur_e:
                    cur_e = e_i
            else:
                tot_ns += (cur_e - cur_s)
                cur_s, cur_e = s_i, e_i
        tot_ns += (cur_e - cur_s)
        rows.append({"unit_id": uid, "st_num": int(grp["u_num"].iloc[0]), "active_hr": tot_ns / 3.6e12, "n_runs": len(grp)})
    return pd.DataFrame(rows)


def _cal_metrics(emp: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    pr, pp = stats.pearsonr(emp, pred)
    sr, sp = stats.spearmanr(emp, pred)
    slope, intercept, _, _, _ = stats.linregress(pred, emp)
    return {
        "emp_mean_rho": float(np.mean(emp)),
        "pred_mean_rho": float(np.mean(pred)),
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_rho": float(sr),
        "spearman_p": float(sp),
        "cal_slope": float(slope),
        "cal_intercept": float(intercept),
        "mae": float(np.mean(np.abs(emp - pred))),
        "mean_bias_emp_minus_pred": float(np.mean(emp - pred)),
    }


def main() -> None:
    val_prev = json.loads((RESULTS / "step3_8city_validation.json").read_text())["cities"]
    city_rows: list[dict[str, Any]] = []
    occ_summary: dict[str, Any] = {}
    occ_rows: list[dict[str, Any]] = []

    # 1. San Francisco (Test year 2025)
    cols_sf = ["call_number", "unit_id", "call_type", "received_dttm", "dispatch_dttm", "on_scene_dttm", "available_dttm", "unit_type", "case_location"]
    sf25 = pq.read_table(RAW / "sf" / "sf_cad_2025.parquet", columns=cols_sf).to_pandas()
    for c in ("received_dttm", "dispatch_dttm", "on_scene_dttm", "available_dttm"):
        sf25[c] = pd.to_datetime(sf25[c], errors="coerce")
    sf25["lat"], sf25["lon"] = _parse_sf_point(sf25["case_location"])
    sf25["is_med"] = sf25["call_type"].astype(str).str.contains("Medical", case=False, na=False)
    sf25["is_supp"] = sf25["unit_type"].isin(["ENGINE", "TRUCK", "CHIEF", "RESCUE SQUAD", "RESCUE CAPTAIN"])
    sf25["is_et"] = sf25["unit_type"].isin(["ENGINE", "TRUCK"])
    sf25["is_amb"] = sf25["unit_type"].isin(["MEDIC", "PRIVATE", "BLS"])
    hrs_sf = max(24.0, (sf25["received_dttm"].max() - sf25["received_dttm"].min()).total_seconds() / 3600.0)

    uc_f = sf25[(~sf25["is_med"]) & (sf25["unit_type"] == "ENGINE") & sf25["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number")
    uc_m = sf25[sf25["is_med"] & sf25["is_amb"] & sf25["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number")
    f_rt = ((uc_f["on_scene_dttm"] - uc_f["received_dttm"]).dt.total_seconds() / 60.0)
    f_rt = f_rt[(f_rt > 0.2) & (f_rt <= 30.0)]
    m_rt = ((uc_m["on_scene_dttm"] - uc_m["received_dttm"]).dt.total_seconds() / 60.0)
    m_rt = m_rt[(m_rt > 0.2) & (m_rt <= 45.0)]

    tw_sf = TwinModel3Tier.from_npz(TWINS / "san_francisco.npz")
    med_calls_sf = sf25[sf25["is_med"]].drop_duplicates("call_number")
    sf_f_eng_mult = (len(uc_f) / hrs_sf) / tw_sf.Lambda_f
    sf_m_mult = (len(med_calls_sf) / hrs_sf) / tw_sf.Lambda_m
    d_sf_p0 = _des_5seed_summary(tw_sf, 0, sf_f_eng_mult, sf_m_mult, 3000)
    d_sf_p1 = _des_5seed_summary(tw_sf, 1, sf_f_eng_mult, sf_m_mult, 3001)
    d_sf_p2 = _des_5seed_summary(tw_sf, 2, sf_f_eng_mult, sf_m_mult, 3002)
    h_sf_p1 = solve_sc_hmf_3tier(tw_sf, policy=1, stress_f=sf_f_eng_mult, stress_m=sf_m_mult)

    vp = val_prev["San Francisco"]["blind_validation"]
    city_rows.append({
        "city": "San Francisco", "train_years": vp["train_years"], "test_year": vp["test_year"],
        "clock_definition": "received_dttm -> on_scene_dttm (ENGINE cohort)",
        "n_test_fire_calls": int(len(f_rt)), "n_test_amb_calls": int(len(m_rt)),
        "obs_fire_mean_min": float(f_rt.mean()), "obs_fire_p50_min": float(np.quantile(f_rt, 0.50)), "obs_fire_p90_min": float(np.quantile(f_rt, 0.90)),
        "des_fire_mean_min": vp["des_fire_resp_min"], "hmf_fire_mean_min": vp["hmf_fire_resp_min"], "des_fire_p90_min": d_sf_p1["fire_p90"],
        "obs_fire_gt6m_pct": vp["obs_fire_gt6m_pct"], "des_fire_gt6m_pct": vp["des_fire_gt6m_pct"],
        "abs_tail_err_pp": abs(float(vp["des_fire_gt6m_pct"]) - float(vp["obs_fire_gt6m_pct"])),
        "obs_amb_mean_min": float(m_rt.mean()), "obs_amb_p50_min": float(np.quantile(m_rt, 0.50)), "obs_amb_p90_min": float(np.quantile(m_rt, 0.90)),
        "des_amb_mean_min": vp["des_amb_resp_min"], "station_des_hmf_r": vp["station_rho_f_des_hmf_r"],
    })

    # True unit-level station occupancy in SF 2025 mapped by unit_id -> station number (#1..#48)
    fac = pd.read_csv(RAW / "sf" / "sf_city_facilities_fire_police.csv")
    fsta = fac[fac["common_name"].astype(str).str.contains("Fire Station", case=False, na=False)].copy()
    fsta["lat"] = pd.to_numeric(fsta["latitude"], errors="coerce")
    fsta["lon"] = pd.to_numeric(fsta["longitude"], errors="coerce")
    fsta = fsta.dropna(subset=["lat", "lon"]).drop_duplicates(subset=["common_name"]).reset_index(drop=True)
    fsta["st_num"] = fsta["common_name"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    assert len(fsta) == tw_sf.S_f, f"Station facility count mismatch: {len(fsta)} vs {tw_sf.S_f}"

    sf25["day"] = sf25["received_dttm"].dt.date
    sf25["u_num"] = pd.to_numeric(sf25["unit_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    valid_st_nums = set(fsta["st_num"].tolist())

    # 1a. Primary ENGINE-aligned model (1 career engine per station, 45 units) vs permanent (>=300 active days) SF ENGINE units
    eng25 = sf25[(sf25["unit_type"] == "ENGINE") & sf25["u_num"].isin(valid_st_nums)].copy()
    eng25["u_num"] = eng25["u_num"].astype(int)
    eng_days = eng25.groupby("unit_id")["day"].nunique()
    perm_eng_ids = set(eng_days[eng_days >= 300].index)
    eng_perm = eng25[eng25["unit_id"].isin(perm_eng_ids)].copy()

    fsta_eng = fsta[["st_num"]].copy()
    fsta_eng["des_p0_rho"] = d_sf_p0["station_rho_f"]
    fsta_eng["des_p1_rho"] = d_sf_p1["station_rho_f"]
    fsta_eng["des_p2_rho"] = d_sf_p2["station_rho_f"]
    fsta_eng["hmf_p1_rho"] = h_sf_p1.station_rho_f
    st_model_eng = fsta_eng.groupby("st_num", as_index=False)[["des_p0_rho", "des_p1_rho", "des_p2_rho", "hmf_p1_rho"]].mean()

    u_eng_all = _merge_unit_intervals_hr(eng_perm, "dispatch_dttm", "available_dttm")
    st_eng_all = u_eng_all.groupby("st_num", as_index=False).agg(emp_hr_all=("active_hr", "sum"), n_units=("unit_id", "nunique"))
    st_eng_all["emp_rho_all"] = st_eng_all["emp_hr_all"] / (hrs_sf * st_eng_all["n_units"])
    u_eng_fire = _merge_unit_intervals_hr(eng_perm[~eng_perm["is_med"]], "dispatch_dttm", "available_dttm")
    st_eng_fire = u_eng_fire.groupby("st_num", as_index=False).agg(emp_hr_fire=("active_hr", "sum"))

    sf_eng_m = st_model_eng.merge(st_eng_all, on="st_num", how="inner").merge(st_eng_fire, on="st_num", how="left")
    sf_eng_m["emp_hr_fire"] = sf_eng_m["emp_hr_fire"].fillna(0.0)
    sf_eng_m["emp_rho_fire"] = sf_eng_m["emp_hr_fire"] / (hrs_sf * sf_eng_m["n_units"])

    cal_eng_p1 = _cal_metrics(sf_eng_m["emp_rho_all"].to_numpy(), sf_eng_m["des_p1_rho"].to_numpy())
    cal_eng_hmf1 = _cal_metrics(sf_eng_m["emp_rho_all"].to_numpy(), sf_eng_m["hmf_p1_rho"].to_numpy())
    cal_eng_fire_p0 = _cal_metrics(sf_eng_m["emp_rho_fire"].to_numpy(), sf_eng_m["des_p0_rho"].to_numpy())

    # 1b. Sensitivity: Full Multi-Company ENGINE+TRUCK Twin (exact permanent >=300d units per station)
    et25 = sf25[sf25["is_et"] & sf25["u_num"].isin(valid_st_nums)].copy()
    et25["u_num"] = et25["u_num"].astype(int)
    et_days = et25.groupby("unit_id")["day"].nunique()
    perm_et_ids = set(et_days[et_days >= 300].index)
    et_perm = et25[et25["unit_id"].isin(perm_et_ids)].copy()

    st_cap_map = et_perm.groupby("u_num")["unit_id"].nunique().to_dict()
    cap_f_64 = np.array([max(1, st_cap_map.get(int(s), 1)) for s in fsta["st_num"]], dtype=np.int32)
    et_nm = et25[~et25["is_med"]].copy()
    cnt_et = et_nm.groupby("call_number")["unit_id"].nunique().clip(1, 6)
    pmf_et = np.zeros(6, dtype=np.float32)
    for ku, vc in cnt_et.value_counts().items():
        pmf_et[int(ku) - 1] = vc
    pmf_et /= max(1.0, float(pmf_et.sum()))
    lam_f_et = et_nm["call_number"].nunique() / hrs_sf

    tw_sf_et64 = TwinModel3Tier(**{f: getattr(tw_sf, f) for f in tw_sf.__dataclass_fields__})
    tw_sf_et64.cap_f = cap_f_64
    tw_sf_et64.fire_engine_pmf = pmf_et
    tw_sf_et64.Lambda_f = float(lam_f_et)
    tw_sf_et64.to_npz(RESULTS / "san_francisco_et64.npz")

    d_et_p0 = _des_5seed_summary(tw_sf_et64, 0, 1.0, sf_m_mult, 3005)
    d_et_p1 = _des_5seed_summary(tw_sf_et64, 1, 1.0, sf_m_mult, 3006)
    fsta_et = fsta[["st_num"]].copy()
    fsta_et["des_p0_rho"] = d_et_p0["station_rho_f"]
    fsta_et["des_p1_rho"] = d_et_p1["station_rho_f"]
    st_model_et = fsta_et.groupby("st_num", as_index=False)[["des_p0_rho", "des_p1_rho"]].mean()

    u_all = _merge_unit_intervals_hr(et_perm, "dispatch_dttm", "available_dttm")
    st_emp_all = u_all.groupby("st_num", as_index=False).agg(emp_hr_all=("active_hr", "sum"), n_units=("unit_id", "nunique"))
    st_emp_all["emp_rho_all"] = st_emp_all["emp_hr_all"] / (hrs_sf * st_emp_all["n_units"])
    u_fire = _merge_unit_intervals_hr(et_perm[~et_perm["is_med"]], "dispatch_dttm", "available_dttm")
    st_emp_fire = u_fire.groupby("st_num", as_index=False).agg(emp_hr_fire=("active_hr", "sum"))

    sf_m = st_model_et.merge(st_emp_all, on="st_num", how="inner").merge(st_emp_fire, on="st_num", how="left")
    sf_m["emp_hr_fire"] = sf_m["emp_hr_fire"].fillna(0.0)
    sf_m["emp_rho_fire"] = sf_m["emp_hr_fire"] / (hrs_sf * sf_m["n_units"])

    cal_et_p1 = _cal_metrics(sf_m["emp_rho_all"].to_numpy(), sf_m["des_p1_rho"].to_numpy())
    cal_fire_p0 = _cal_metrics(sf_m["emp_rho_fire"].to_numpy(), sf_m["des_p0_rho"].to_numpy())

    occ_summary["San Francisco"] = {
        "validation_type": "direct_unit_level_station_occupancy",
        "cad_clock": "dispatch_dttm -> available_dttm (merged intervals per unit_id >=300 active days, 2025)",
        "n_matched_stations_eng": int(len(sf_eng_m)),
        "total_perm_engine_units": int(sf_eng_m["n_units"].sum()),
        "model_cap_f_eng": int(tw_sf.cap_f.sum()),
        "engine_all_vs_des_p1": cal_eng_p1,
        "engine_all_vs_hmf_p1": cal_eng_hmf1,
        "engine_fire_only_vs_des_p0": cal_eng_fire_p0,
        "des_vs_hmf_p1_r": float(np.corrcoef(sf_eng_m["des_p1_rho"], sf_eng_m["hmf_p1_rho"])[0, 1]),
        "n_matched_stations_et64": int(len(sf_m)),
        "total_perm_et_units": int(sf_m["n_units"].sum()),
        "model_cap_f_et64": int(cap_f_64.sum()),
        "et64_all_vs_des_p1": cal_et_p1,
        "et64_fire_only_vs_des_p0": cal_fire_p0,
    }
    for _, row in sf_eng_m.iterrows():
        occ_rows.append({
            "city": "San Francisco", "validation_type": "direct_unit_level_engine", "station_id_or_idx": int(row["st_num"]),
            "n_units": int(row["n_units"]),
            "emp_cad_rho_f": float(row["emp_rho_all"]),
            "emp_cad_fire_only_rho_f": float(row["emp_rho_fire"]),
            "des_rho_f": float(row["des_p1_rho"]),
            "des_p0_rho_f": float(row["des_p0_rho"]),
            "hmf_rho_f": float(row["hmf_p1_rho"]),
        })
    for _, row in sf_m.iterrows():
        occ_rows.append({
            "city": "San Francisco", "validation_type": "direct_unit_level_et64", "station_id_or_idx": int(row["st_num"]),
            "n_units": int(row["n_units"]),
            "emp_cad_rho_f": float(row["emp_rho_all"]),
            "emp_cad_fire_only_rho_f": float(row["emp_rho_fire"]),
            "des_rho_f": float(row["des_p1_rho"]),
            "des_p0_rho_f": float(row["des_p0_rho"]),
            "hmf_rho_f": np.nan,
        })

    # 2. Cincinnati (Test year 2025 — explicit catchment workload proxy; public CAD lacks unit_id)
    cols_cin = ["event_number", "create_time_incident", "dispatch_time_primary_unit", "arrival_time_primary_unit", "closed_time_incident", "incident_type_id", "latitude_x", "longitude_x"]
    cin25 = pq.read_table(RAW / "cincinnati" / "cincinnati_cad_2025.parquet", columns=cols_cin).to_pandas().drop_duplicates("event_number")
    for s_c, t_c in [("create_time_incident", "t0"), ("dispatch_time_primary_unit", "t1"), ("arrival_time_primary_unit", "t2"), ("closed_time_incident", "t3")]:
        cin25[t_c] = pd.to_datetime(cin25[s_c], errors="coerce")
    cin25["lat"] = pd.to_numeric(cin25["latitude_x"], errors="coerce")
    cin25["lon"] = pd.to_numeric(cin25["longitude_x"], errors="coerce")
    cin25 = cin25[cin25["t0"].notna() & cin25["lat"].between(39.02, 39.25) & cin25["lon"].between(-84.72, -84.35)].copy()
    tid = cin25["incident_type_id"].fillna("").astype(str).str.upper()
    fire_kw = "FIRE|ALARM|FALARM|SMOKE|ODOR|GAS|HAZ|WIRE|POLE|RESC|ELEV|LOCK|WATER|INFO|EXPLOS|APPL|TREE|BURN|ARC|SERV|DETAIL|BRUSH|TRASH|VEH|STRU"
    med_kw = "^EMS$|MEDICAL|SICK|FALL|LIFT|BREATH|CHEST|PERDWN|FAINT|SEIZ|STROKE|CARD|ABDOM|BLEED|OVERD|OD|TRAUMA|UNCON|DIAB|ALLERG|ASSLT|PSYCH|STAB|SHOT|OB|PREG|INJ|HEART|CHOKE|HEAD|BACK|EYE|PEDS|SYNCOPE|HEAT|COLD"
    cin25["is_fire"] = tid.str.contains(fire_kw, regex=True)
    cin25["is_med"] = tid.str.contains(med_kw, regex=True) & (~cin25["is_fire"])
    hrs_cin = max(24.0, (cin25["t0"].max() - cin25["t0"].min()).total_seconds() / 3600.0)
    f_cin = cin25[cin25["is_fire"]]
    m_cin = cin25[cin25["is_med"]]
    rt_fc = ((f_cin["t2"] - f_cin["t0"]).dt.total_seconds() / 60.0).dropna(); rt_fc = rt_fc[(rt_fc > 0.2) & (rt_fc <= 30.0)]
    rt_mc = ((m_cin["t2"] - m_cin["t0"]).dt.total_seconds() / 60.0).dropna(); rt_mc = rt_mc[(rt_mc > 0.2) & (rt_mc <= 35.0)]

    tw_cin = TwinModel3Tier.from_npz(TWINS / "cincinnati.npz")
    cin_f_mult = (len(f_cin) / hrs_cin) / tw_cin.Lambda_f
    cin_m_mult = (len(m_cin) / hrs_cin) / tw_cin.Lambda_m
    d_cin_p0 = _des_5seed_summary(tw_cin, 0, cin_f_mult, cin_m_mult, 3010)
    d_cin_p1 = _des_5seed_summary(tw_cin, 1, cin_f_mult, cin_m_mult, 3011)
    h_cin_p0 = solve_sc_hmf_3tier(tw_cin, policy=0, stress_f=cin_f_mult, stress_m=cin_m_mult)
    vp = val_prev["Cincinnati"]["blind_validation"]
    city_rows.append({
        "city": "Cincinnati", "train_years": vp["train_years"], "test_year": vp["test_year"],
        "clock_definition": "create_time_incident -> arrival_time_primary_unit",
        "n_test_fire_calls": int(len(rt_fc)), "n_test_amb_calls": int(len(rt_mc)),
        "obs_fire_mean_min": float(rt_fc.mean()), "obs_fire_p50_min": float(np.quantile(rt_fc, 0.50)), "obs_fire_p90_min": float(np.quantile(rt_fc, 0.90)),
        "des_fire_mean_min": vp["des_fire_resp_min"], "hmf_fire_mean_min": vp["hmf_fire_resp_min"], "des_fire_p90_min": d_cin_p1["fire_p90"],
        "obs_fire_gt6m_pct": vp["obs_fire_gt6m_pct"], "des_fire_gt6m_pct": vp["des_fire_gt6m_pct"],
        "abs_tail_err_pp": abs(float(vp["des_fire_gt6m_pct"]) - float(vp["obs_fire_gt6m_pct"])),
        "obs_amb_mean_min": float(rt_mc.mean()), "obs_amb_p50_min": float(np.quantile(rt_mc, 0.50)), "obs_amb_p90_min": float(np.quantile(rt_mc, 0.90)),
        "des_amb_mean_min": vp["des_amb_resp_min"], "station_des_hmf_r": vp["station_rho_f_des_hmf_r"],
    })

    act_cin = cin25[cin25["is_fire"] & cin25["t1"].notna() & cin25["t3"].notna()].copy()
    act_cin["dur_hr"] = (act_cin["t3"] - act_cin["t1"]).dt.total_seconds() / 3600.0
    act_cin = act_cin[(act_cin["dur_hr"] >= 1.0 / 60.0) & (act_cin["dur_hr"] <= 4.0)]
    act_cin["st_idx"] = _nearest_station(act_cin["lat"].to_numpy(), act_cin["lon"].to_numpy(), tw_cin.station_f_lat, tw_cin.station_f_lon)
    emp_hr_cin = act_cin.groupby("st_idx")["dur_hr"].sum().reindex(range(tw_cin.S_f), fill_value=0.0).to_numpy()
    emp_rho_cin = emp_hr_cin / (hrs_cin * np.maximum(1, tw_cin.cap_f))

    cal_cin_p0 = _cal_metrics(emp_rho_cin, d_cin_p0["station_rho_f"])
    cal_cin_hmf0 = _cal_metrics(emp_rho_cin, h_cin_p0.station_rho_f)
    occ_summary["Cincinnati"] = {
        "validation_type": "nearest_station_catchment_proxy_fire_only",
        "n_stations": int(tw_cin.S_f),
        "cad_clock": "dispatch_time_primary_unit -> closed_time_incident (non-medical catchment proxy, no unit_id in public CAD, 2025)",
        "fire_catchment_vs_des_p0": cal_cin_p0,
        "fire_catchment_vs_hmf_p0": cal_cin_hmf0,
        "des_vs_hmf_p0_r": float(np.corrcoef(d_cin_p0["station_rho_f"], h_cin_p0.station_rho_f)[0, 1]),
    }
    for s in range(tw_cin.S_f):
        occ_rows.append({
            "city": "Cincinnati", "validation_type": "catchment_proxy_fire_only", "station_id_or_idx": s,
            "n_units": int(tw_cin.cap_f[s]),
            "emp_cad_rho_f": float(emp_rho_cin[s]),
            "emp_cad_fire_only_rho_f": float(emp_rho_cin[s]),
            "des_rho_f": float(d_cin_p1["station_rho_f"][s]),
            "des_p0_rho_f": float(d_cin_p0["station_rho_f"][s]),
            "hmf_rho_f": float(h_cin_p0.station_rho_f[s]),
        })

    # 3. Four Connecticut NFIRS Cities
    ct = pq.read_table(RAW / "ct" / "ct_4cities_2018_2022.parquet").to_pandas()
    ct_map = {
        "New Haven": ("NEW HAVEN FIRE DEPARTMENT", "new_haven"),
        "Hartford": ("HARTFORD FIRE DEPARTMENT", "hartford"),
        "Waterbury": ("WATERBURY FIRE DEPARTMENT", "waterbury"),
        "Bridgeport": ("CITY OF BRIDGEPORT FIRE DEPT", "bridgeport"),
    }
    for idx_ct, (cname, (raw_dept, slug)) in enumerate(ct_map.items()):
        sub = ct[ct["fire_department_name"] == raw_dept].copy()
        sub["t0"] = pd.to_datetime(sub["alarm_date_and_time"], errors="coerce")
        sub["t1"] = pd.to_datetime(sub["arrival_date_and_time"], errors="coerce")
        sub["year"] = sub["t0"].dt.year
        ext = sub["location"].astype(str).str.extract(r"\((-?\d+\.\d+),\s*(-?\d+\.\d+)\)")
        sub["lat"] = pd.to_numeric(ext[0], errors="coerce")
        sub["lon"] = pd.to_numeric(ext[1], errors="coerce")
        mlat, mlon = sub["lat"].median(), sub["lon"].median()
        sub = sub[sub["t0"].notna() & (sub["lat"] - mlat).abs().lt(0.18) & (sub["lon"] - mlon).abs().lt(0.22)].copy()
        c1 = sub["incident_type_code"].astype(str).str.strip().str[:1]
        sub["is_med"] = c1 == "3"
        sub["is_fire"] = c1.isin(["1", "2", "4", "5", "6", "7"])
        ty = int(sub["year"].max())
        te = sub[sub["year"] == ty]
        hrs_ct = max(24.0, (te["t0"].max() - te["t0"].min()).total_seconds() / 3600.0)
        f_te = te[te["is_fire"]]
        m_te = te[te["is_med"]]
        rtf = ((f_te["t1"] - f_te["t0"]).dt.total_seconds() / 60.0).dropna(); rtf = rtf[(rtf > 0.1) & (rtf <= 30.0)]
        rtm = ((m_te["t1"] - m_te["t0"]).dt.total_seconds() / 60.0).dropna(); rtm = rtm[(rtm > 0.1) & (rtm <= 30.0)]

        tw_ct = TwinModel3Tier.from_npz(TWINS / f"{slug}.npz")
        d_ct = _des_5seed_summary(tw_ct, 1, (len(f_te) / hrs_ct) / tw_ct.Lambda_f, (len(m_te) / hrs_ct) / tw_ct.Lambda_m, 3020 + 10 * idx_ct)
        vp = val_prev[cname]["blind_validation"]
        city_rows.append({
            "city": cname, "train_years": vp["train_years"], "test_year": vp["test_year"],
            "clock_definition": "alarm_date_and_time -> arrival_date_and_time",
            "n_test_fire_calls": int(len(rtf)), "n_test_amb_calls": int(len(rtm)),
            "obs_fire_mean_min": float(rtf.mean()), "obs_fire_p50_min": float(np.quantile(rtf, 0.50)), "obs_fire_p90_min": float(np.quantile(rtf, 0.90)),
            "des_fire_mean_min": vp["des_fire_resp_min"], "hmf_fire_mean_min": vp["hmf_fire_resp_min"], "des_fire_p90_min": d_ct["fire_p90"],
            "obs_fire_gt6m_pct": vp["obs_fire_gt6m_pct"], "des_fire_gt6m_pct": vp["des_fire_gt6m_pct"],
            "abs_tail_err_pp": abs(float(vp["des_fire_gt6m_pct"]) - float(vp["obs_fire_gt6m_pct"])),
            "obs_amb_mean_min": float(rtm.mean()), "obs_amb_p50_min": float(np.quantile(rtm, 0.50)), "obs_amb_p90_min": float(np.quantile(rtm, 0.90)),
            "des_amb_mean_min": vp["des_amb_resp_min"], "station_des_hmf_r": vp["station_rho_f_des_hmf_r"],
        })

    df_c = pd.DataFrame(city_rows)
    df_c.to_csv(RESULTS / "step3b_6city_tail_and_occ_audit.csv", index=False)
    pd.DataFrame(occ_rows).to_csv(RESULTS / "step3b_station_occ_validation.csv", index=False)

    tail_errs = df_c["abs_tail_err_pp"].to_numpy()
    mean_errs = np.abs(df_c["des_fire_mean_min"] - df_c["obs_fire_mean_min"]).to_numpy()
    summary = {
        "cities": city_rows,
        "aggregate_6city": {
            "mean_abs_fire_mean_err_min": float(np.mean(mean_errs)),
            "mean_abs_fire_tail_err_pp": float(np.mean(tail_errs)),
            "max_abs_fire_tail_err_pp": float(np.max(tail_errs)),
            "fire_mean_r": float(stats.pearsonr(df_c["obs_fire_mean_min"], df_c["des_fire_mean_min"])[0]),
            "fire_gt6m_r": float(stats.pearsonr(df_c["obs_fire_gt6m_pct"], df_c["des_fire_gt6m_pct"])[0]),
            "amb_mean_r": float(stats.pearsonr(df_c["obs_amb_mean_min"], df_c["des_amb_mean_min"])[0]),
        },
        "empirical_cad_station_occupancy": occ_summary,
    }
    (RESULTS / "step3b_6city_tail_and_occ_audit.json").write_text(json.dumps(summary, indent=2))
    print("[STEP 3B] Saved 6-city tail/quantile audit + aligned SF ENGINE primary, ET64 sensitivity & Cincinnati proxy!", flush=True)
    sf_eg = occ_summary["San Francisco"]["engine_all_vs_des_p1"]
    sf_eg0 = occ_summary["San Francisco"]["engine_fire_only_vs_des_p0"]
    sf_et = occ_summary["San Francisco"]["et64_all_vs_des_p1"]
    sf_f0 = occ_summary["San Francisco"]["et64_fire_only_vs_des_p0"]
    cin_p0 = occ_summary["Cincinnati"]["fire_catchment_vs_des_p0"]
    print(f"  SF ENGINE Primary (N={occ_summary['San Francisco']['n_matched_stations_eng']} stn, {occ_summary['San Francisco']['total_perm_engine_units']}u, cap={occ_summary['San Francisco']['model_cap_f_eng']}) vs DES P1: r={sf_eg['pearson_r']:.3f}, rho={sf_eg['spearman_rho']:.3f}, slope={sf_eg['cal_slope']:.3f}, MAE={sf_eg['mae']:.4f}, emp={sf_eg['emp_mean_rho']:.4f} vs des={sf_eg['pred_mean_rho']:.4f}", flush=True)
    print(f"  SF ENGINE Fire-Only vs DES P0: r={sf_eg0['pearson_r']:.3f}, slope={sf_eg0['cal_slope']:.3f}, emp={sf_eg0['emp_mean_rho']:.4f} vs des={sf_eg0['pred_mean_rho']:.4f}", flush=True)
    print(f"  SF ET64 Sensitivity (N={occ_summary['San Francisco']['n_matched_stations_et64']} stn, {occ_summary['San Francisco']['total_perm_et_units']}u, cap={occ_summary['San Francisco']['model_cap_f_et64']}) vs DES P1: r={sf_et['pearson_r']:.3f}, slope={sf_et['cal_slope']:.3f}, MAE={sf_et['mae']:.4f}, emp={sf_et['emp_mean_rho']:.4f} vs des={sf_et['pred_mean_rho']:.4f}", flush=True)
    print(f"  SF ET64 Fire-Only vs DES P0: r={sf_f0['pearson_r']:.3f}, slope={sf_f0['cal_slope']:.3f}, emp={sf_f0['emp_mean_rho']:.4f} vs des={sf_f0['pred_mean_rho']:.4f}", flush=True)
    print(f"  Cincinnati Fire Catchment Proxy (N={occ_summary['Cincinnati']['n_stations']}) vs DES P0: r={cin_p0['pearson_r']:.3f}, rho={cin_p0['spearman_rho']:.3f}, slope={cin_p0['cal_slope']:.3f}, emp={cin_p0['emp_mean_rho']:.4f} vs des={cin_p0['pred_mean_rho']:.4f}", flush=True)


if __name__ == "__main__":
    main()
