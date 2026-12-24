#!/usr/bin/env python3
"""Paper B Step 3: Build Clean-Room 8-City 3-Tier Twins + Blind Temporal Validation on 6 Dated US Cities."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import KMeans

from coupled_engine_3tier import TwinModel3Tier, run_des_3tier
from sc_hmf_3tier import solve_sc_hmf_3tier

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TWINS_DIR = ROOT / "data" / "twins"
RESULTS = ROOT / "results"
TWINS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def haversine_km_mat(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute (N1 x N2) geodesic km matrix cleanly."""
    r = 6371.0
    p1 = np.radians(lat1)[:, None]
    l1 = np.radians(lon1)[:, None]
    p2 = np.radians(lat2)[None, :]
    l2 = np.radians(lon2)[None, :]
    dp = p2 - p1
    dl = l2 - l1
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * (np.sin(dl / 2.0) ** 2)
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def load_state_tracts_svi(state_fips: str, svi_filename: str) -> pd.DataFrame:
    """Join US Census 2022 Gazetteer tract centroids with CDC SVI 2022 RPL_THEMES."""
    gaz = pd.read_csv(RAW / "geo" / "2022_Gaz_tracts_national.txt", sep="\t", dtype=str)
    gaz.columns = [c.strip() for c in gaz.columns]
    gaz = gaz[gaz["GEOID"].str.startswith(state_fips)].copy()
    gaz["lat"] = pd.to_numeric(gaz["INTPTLAT"].str.strip(), errors="coerce")
    gaz["lon"] = pd.to_numeric(gaz["INTPTLONG"].str.strip(), errors="coerce")

    svi = pd.read_csv(RAW / "geo" / svi_filename, dtype=str)
    svi = svi[["FIPS", "RPL_THEMES", "E_TOTPOP"]].copy()
    svi["svi"] = pd.to_numeric(svi["RPL_THEMES"], errors="coerce")
    svi["pop"] = pd.to_numeric(svi["E_TOTPOP"], errors="coerce").fillna(0.0)
    svi = svi[(svi["svi"] >= 0.0) & (svi["svi"] <= 1.0)]

    merged = gaz.merge(svi, left_on="GEOID", right_on="FIPS", how="inner")
    return merged[["GEOID", "lat", "lon", "svi", "pop"]].dropna().reset_index(drop=True)


def attach_nearest_svi(lat: np.ndarray, lon: np.ndarray, tracts: pd.DataFrame) -> np.ndarray:
    """Map spatial points to nearest Census Tract centroid SVI (cosine-scaled Euclidean fast lookup)."""
    dmat = haversine_km_mat(lat, lon, tracts["lat"].to_numpy(), tracts["lon"].to_numpy())
    idx = np.argmin(dmat, axis=1)
    return tracts["svi"].to_numpy()[idx].astype(np.float32)


def make_diurnal_24(hours: pd.Series) -> np.ndarray:
    cnt = np.bincount(hours.dropna().astype(int).clip(0, 23).to_numpy(), minlength=24).astype(np.float64)
    cnt = np.maximum(cnt, 1.0)
    return (cnt / cnt.mean()).astype(np.float32)


def sample_pool_arr(s: pd.Series, lo: float, hi: float, div: float = 60.0, size: int = 4096, default_val: float = 0.35, seed: int = 42) -> np.ndarray:
    v = pd.to_numeric(s, errors="coerce").dropna()
    v = v[(v >= lo) & (v <= hi)].to_numpy(dtype=np.float64) / div
    if len(v) < 50:
        return np.full(size, default_val, dtype=np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=size)
    return v[idx].astype(np.float32)


def assemble_twin(
    *,
    city: str,
    zone_lat: np.ndarray,
    zone_lon: np.ndarray,
    st_f_lat: np.ndarray,
    st_f_lon: np.ndarray,
    st_m_lat: np.ndarray,
    st_m_lon: np.ndarray,
    cap_f: np.ndarray,
    cap_m: np.ndarray,
    diurnal_f: np.ndarray,
    diurnal_m: np.ndarray,
    frac_j_f: np.ndarray,
    frac_j_ma: np.ndarray,
    frac_j_mb: np.ndarray,
    fire_engine_pmf: np.ndarray,
    zone_svi: np.ndarray,
    station_svi: np.ndarray,
    Lambda_f: float,
    Lambda_ma: float,
    Lambda_mb: float,
    t_turnout_f_hr: float,
    t_turnout_m_hr: float,
    speed_f_kmh: float,
    speed_m_kmh: float,
    turn_pool_f: np.ndarray,
    turn_pool_m: np.ndarray,
    srv_pool_ff: np.ndarray,
    srv_pool_fm: np.ndarray,
    srv_pool_ma_pre: np.ndarray,
    srv_pool_mb_pre: np.ndarray,
    ed_offload_pool: np.ndarray,
    ed_bays: int,
    ed_trans_prob: float,
    handoff_lockin_sec: float = 300.0,
    recall_cancel_prob: float = 0.80,
) -> TwinModel3Tier:
    tortuosity = 1.28
    d_sf = haversine_km_mat(st_f_lat, st_f_lon, zone_lat, zone_lon) * tortuosity
    d_sm = haversine_km_mat(st_m_lat, st_m_lon, zone_lat, zone_lon) * tortuosity
    t_sf = (d_sf / max(speed_f_kmh, 12.0) + 0.008).astype(np.float32)
    t_sm = (d_sm / max(speed_m_kmh, 12.0) + 0.010).astype(np.float32)

    pref_sf = np.ascontiguousarray(np.argsort(t_sf, axis=0).T, dtype=np.int32)
    pref_sm = np.ascontiguousarray(np.argsort(t_sm, axis=0).T, dtype=np.int32)

    def _norm(x: np.ndarray) -> np.ndarray:
        x = np.maximum(np.asarray(x, dtype=np.float64), 1e-6)
        return (x / x.sum()).astype(np.float32)

    fj_f = _norm(frac_j_f)
    fj_ma = _norm(frac_j_ma)
    fj_mb = _norm(frac_j_mb)
    fj_m = _norm(Lambda_ma * fj_ma + Lambda_mb * fj_mb)

    return TwinModel3Tier(
        city=city,
        K=len(zone_lat),
        S_f=len(st_f_lat),
        S_m=len(st_m_lat),
        cap_f=cap_f.astype(np.int32),
        cap_m=cap_m.astype(np.int32),
        t_sf_zone=t_sf,
        t_sm_zone=t_sm,
        pref_sf=pref_sf,
        pref_sm=pref_sm,
        diurnal_f=diurnal_f.astype(np.float32),
        diurnal_m=diurnal_m.astype(np.float32),
        frac_j_f=fj_f,
        frac_j_ma=fj_ma,
        frac_j_mb=fj_mb,
        frac_j_m=fj_m,
        fire_engine_pmf=fire_engine_pmf.astype(np.float32),
        zone_svi=zone_svi.astype(np.float32),
        station_svi=station_svi.astype(np.float32),
        Lambda_f=float(Lambda_f),
        Lambda_ma=float(Lambda_ma),
        Lambda_mb=float(Lambda_mb),
        Lambda_m=float(Lambda_ma + Lambda_mb),
        t_turnout_f=float(t_turnout_f_hr),
        t_turnout_m=float(t_turnout_m_hr),
        handoff_lockin_sec=float(handoff_lockin_sec),
        recall_cancel_prob=float(recall_cancel_prob),
        ed_bays=int(ed_bays),
        ed_trans_prob=float(ed_trans_prob),
        turn_pool_f=turn_pool_f,
        turn_pool_m=turn_pool_m,
        srv_pool_ff=srv_pool_ff,
        srv_pool_fm=srv_pool_fm,
        srv_pool_ma_pre=srv_pool_ma_pre,
        srv_pool_mb_pre=srv_pool_mb_pre,
        ed_offload_pool=ed_offload_pool,
        station_f_lat=st_f_lat.astype(np.float64),
        station_f_lon=st_f_lon.astype(np.float64),
        zone_lat=zone_lat.astype(np.float64),
        zone_lon=zone_lon.astype(np.float64),
    )


def parse_point_series(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Parse WKT 'POINT (lon lat)' into (lat, lon) arrays."""
    ext = s.astype(str).str.extract(r"POINT\s*\(\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*\)")
    lon = pd.to_numeric(ext[0], errors="coerce").to_numpy()
    lat = pd.to_numeric(ext[1], errors="coerce").to_numpy()
    return lat, lon


def calibrate_speed_on_train(twin_maker, target_fire_min: float, target_amb_min: float) -> tuple[TwinModel3Tier, float, float]:
    """Quick 2-step road-speed calibration against training empirical response time."""
    sf_v, sm_v = 28.0, 26.0
    for _ in range(3):
        tw = twin_maker(sf_v, sm_v)
        r = run_des_3tier(tw, policy=1, seed=77, T_warmup=24.0, T_sim=400.0)
        turn_f_m = float(np.mean(tw.turn_pool_f) * 60.0) if len(tw.turn_pool_f) else tw.t_turnout_f * 60.0
        turn_m_m = float(np.mean(tw.turn_pool_m) * 60.0) if len(tw.turn_pool_m) else tw.t_turnout_m * 60.0
        pred_trav_f = max(0.5, r["fire_resp_mean_min"] - turn_f_m)
        obs_trav_f = max(0.5, target_fire_min - turn_f_m)
        sf_v = float(np.clip(sf_v * (pred_trav_f / obs_trav_f), 14.0, 58.0))
        pred_trav_m = max(0.5, r["als_amb_resp_mean_min"] - turn_m_m)
        obs_trav_m = max(0.5, target_amb_min - turn_m_m)
        sm_v = float(np.clip(sm_v * (pred_trav_m / obs_trav_m), 14.0, 58.0))
    return twin_maker(sf_v, sm_v), sf_v, sm_v


def build_sf_twin(tracts_ca: pd.DataFrame, ed_pool_global: np.ndarray) -> tuple[TwinModel3Tier, dict[str, Any]]:
    cols = [
        "call_number", "unit_id", "call_type", "call_type_group", "received_dttm",
        "dispatch_dttm", "response_dttm", "on_scene_dttm", "hospital_dttm", "available_dttm",
        "unit_type", "station_area", "case_location", "final_priority",
    ]
    sf = pd.concat([pq.read_table(RAW / "sf" / f"sf_cad_{y}.parquet", columns=cols).to_pandas() for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    for c in ("received_dttm", "dispatch_dttm", "response_dttm", "on_scene_dttm", "hospital_dttm", "available_dttm"):
        sf[c] = pd.to_datetime(sf[c], errors="coerce")
    sf["year"] = sf["received_dttm"].dt.year
    lat, lon = parse_point_series(sf["case_location"])
    sf["lat"], sf["lon"] = lat, lon
    sf["is_med"] = sf["call_type"].astype(str).str.contains("Medical", case=False, na=False)
    sf["is_supp"] = sf["unit_type"].isin(["ENGINE", "TRUCK", "CHIEF", "RESCUE SQUAD", "RESCUE CAPTAIN"])
    sf["is_eng"] = sf["unit_type"] == "ENGINE"
    sf["is_amb"] = sf["unit_type"].isin(["MEDIC", "PRIVATE", "BLS"])
    sf["is_als"] = sf["is_med"] & (sf["final_priority"].astype(str) == "3")

    # Fire stations from official SF city facilities CSV (cleanly deduped FIRE stations)
    fac = pd.read_csv(RAW / "sf" / "sf_city_facilities_fire_police.csv")
    fsta = fac[fac["dept_id"].astype(str).str.upper().str.contains("FIR|DEM", na=False) | fac["common_name"].astype(str).str.contains("Fire Station", case=False, na=False)].copy()
    fsta = fsta[fsta["common_name"].astype(str).str.contains("Fire Station", case=False, na=False)].copy()
    fsta["lat"] = pd.to_numeric(fsta["latitude"], errors="coerce")
    fsta["lon"] = pd.to_numeric(fsta["longitude"], errors="coerce")
    fsta = fsta.dropna(subset=["lat", "lon"]).drop_duplicates(subset=["common_name"]).reset_index(drop=True)
    # Fallback cluster if fewer than 35 stations parsed
    if len(fsta) < 35:
        v_pts = sf[sf["is_supp"] & sf["lat"].between(37.70, 37.82) & sf["lon"].between(-122.52, -122.35)][["lat", "lon"]].sample(n=min(30000, len(sf)), random_state=42)
        km_s = KMeans(n_clusters=42, random_state=42, n_init=5).fit(v_pts)
        st_f_lat, st_f_lon = km_s.cluster_centers_[:, 0], km_s.cluster_centers_[:, 1]
    else:
        st_f_lat = fsta["lat"].to_numpy()
        st_f_lon = fsta["lon"].to_numpy()
    # Select 22 ambulance hubs matching spatial demand weighted k-means on ambulance calls
    amb_pts = sf[sf["is_amb"] & sf["lat"].between(37.70, 37.82) & sf["lon"].between(-122.52, -122.35)][["lat", "lon"]].sample(n=min(40000, len(sf)), random_state=42)
    km_m = KMeans(n_clusters=22, random_state=42, n_init=5).fit(amb_pts)
    st_m_lat, st_m_lon = km_m.cluster_centers_[:, 0], km_m.cluster_centers_[:, 1]

    # Spatial zones = 60 urban demand zones covering SF
    z_pts = sf[sf["lat"].between(37.70, 37.82) & sf["lon"].between(-122.52, -122.35)][["lat", "lon"]].sample(n=min(60000, len(sf)), random_state=42)
    km_z = KMeans(n_clusters=60, random_state=42, n_init=5).fit(z_pts)
    z_lat, z_lon = km_z.cluster_centers_[:, 0], km_z.cluster_centers_[:, 1]

    def _fit_subset(df_sub: pd.DataFrame) -> tuple[TwinModel3Tier, dict[str, Any]]:
        days = max(1.0, (df_sub["received_dttm"].max() - df_sub["received_dttm"].min()).total_seconds() / 86400.0)
        hrs = days * 24.0
        uc_f = df_sub[(~df_sub["is_med"]) & df_sub["is_eng"] & df_sub["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number")
        uc_ma = df_sub[df_sub["is_med"] & df_sub["is_als"]].drop_duplicates("call_number")
        uc_mb = df_sub[df_sub["is_med"] & (~df_sub["is_als"])].drop_duplicates("call_number")
        uc_amb = df_sub[df_sub["is_med"] & df_sub["is_amb"] & df_sub["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number")

        def _zshare(d: pd.DataFrame) -> np.ndarray:
            v = d[d["lat"].between(37.70, 37.82) & d["lon"].between(-122.52, -122.35)]
            lbl = km_z.predict(v[["lat", "lon"]].to_numpy())
            return np.bincount(lbl, minlength=len(z_lat)).astype(np.float64) + 0.1

        turn_f_s = (df_sub.loc[df_sub["is_eng"], "response_dttm"] - df_sub.loc[df_sub["is_eng"], "dispatch_dttm"]).dt.total_seconds()
        turn_m_s = (df_sub.loc[df_sub["is_amb"], "response_dttm"] - df_sub.loc[df_sub["is_amb"], "dispatch_dttm"]).dt.total_seconds()
        srv_ff_s = (df_sub.loc[(~df_sub["is_med"]) & df_sub["is_eng"], "available_dttm"] - df_sub.loc[(~df_sub["is_med"]) & df_sub["is_eng"], "on_scene_dttm"]).dt.total_seconds()
        srv_fm_s = (df_sub.loc[df_sub["is_med"] & df_sub["is_eng"], "available_dttm"] - df_sub.loc[df_sub["is_med"] & df_sub["is_eng"], "on_scene_dttm"]).dt.total_seconds()
        pre_s = (df_sub.loc[df_sub["is_amb"], "hospital_dttm"].fillna(df_sub.loc[df_sub["is_amb"], "available_dttm"]) - df_sub.loc[df_sub["is_amb"], "on_scene_dttm"]).dt.total_seconds()

        ed_s = (df_sub.loc[df_sub["is_amb"] & df_sub["hospital_dttm"].notna(), "available_dttm"] - df_sub.loc[df_sub["is_amb"] & df_sub["hospital_dttm"].notna(), "hospital_dttm"]).dt.total_seconds()
        ed_pool = sample_pool_arr(ed_s, 60.0, 14400.0, div=3600.0, default_val=0.76)

        tf_pool = sample_pool_arr(turn_f_s, 10.0, 480.0, div=3600.0, default_val=1.3 / 60.0)
        tm_pool = sample_pool_arr(turn_m_s, 10.0, 480.0, div=3600.0, default_val=1.5 / 60.0)
        sff_pool = sample_pool_arr(srv_ff_s, 60.0, 14400.0, div=3600.0, default_val=0.35)
        sfm_pool = sample_pool_arr(srv_fm_s, 60.0, 7200.0, div=3600.0, default_val=0.22)
        sma_pool = sample_pool_arr(pre_s, 120.0, 10800.0, div=3600.0, default_val=0.58)
        ed_prob = float(df_sub.loc[df_sub["is_amb"], "hospital_dttm"].notna().mean())

        fire_rt = (uc_f["on_scene_dttm"] - uc_f["received_dttm"]).dt.total_seconds() / 60.0
        fire_rt = fire_rt[(fire_rt > 0.2) & (fire_rt <= 30.0)]
        amb_rt = (uc_amb["on_scene_dttm"] - uc_amb["received_dttm"]).dt.total_seconds() / 60.0
        amb_rt = amb_rt[(amb_rt > 0.2) & (amb_rt <= 45.0)]

        # 1 permanent first-line career ENGINE company per physical firehouse (45 stations / 45 engines)
        cap_f = np.full(len(st_f_lat), 1, dtype=np.int32)
        cap_m = np.full(len(st_m_lat), 1, dtype=np.int32)
        cap_m[:6] = 2
        z_svi = attach_nearest_svi(z_lat, z_lon, tracts_ca)
        s_svi = attach_nearest_svi(st_f_lat, st_f_lon, tracts_ca)

        pmf_raw = df_sub[(~df_sub["is_med"]) & df_sub["is_eng"]].groupby("call_number")["unit_id"].nunique().clip(1, 6).value_counts().reindex([1, 2, 3, 4, 5, 6], fill_value=0).to_numpy(dtype=np.float64)
        pmf = (pmf_raw / max(1.0, pmf_raw.sum())).astype(np.float32)

        def _maker(sf_v: float, sm_v: float) -> TwinModel3Tier:
            return assemble_twin(
                city="San Francisco",
                zone_lat=z_lat, zone_lon=z_lon,
                st_f_lat=st_f_lat, st_f_lon=st_f_lon,
                st_m_lat=st_m_lat, st_m_lon=st_m_lon,
                cap_f=cap_f, cap_m=cap_m,
                diurnal_f=make_diurnal_24(uc_f["received_dttm"].dt.hour),
                diurnal_m=make_diurnal_24(df_sub.loc[df_sub["is_med"], "received_dttm"].dt.hour),
                frac_j_f=_zshare(uc_f), frac_j_ma=_zshare(uc_ma), frac_j_mb=_zshare(uc_mb),
                fire_engine_pmf=pmf,
                zone_svi=z_svi, station_svi=s_svi,
                Lambda_f=len(uc_f) / hrs,
                Lambda_ma=len(uc_ma) / hrs,
                Lambda_mb=len(uc_mb) / hrs,
                t_turnout_f_hr=float(np.mean(tf_pool)),
                t_turnout_m_hr=float(np.mean(tm_pool)),
                speed_f_kmh=sf_v, speed_m_kmh=sm_v,
                turn_pool_f=tf_pool, turn_pool_m=tm_pool,
                srv_pool_ff=sff_pool, srv_pool_fm=sfm_pool,
                srv_pool_ma_pre=sma_pool, srv_pool_mb_pre=sma_pool,
                ed_offload_pool=ed_pool if len(ed_pool) > 100 else ed_pool_global,
                ed_bays=10, ed_trans_prob=float(np.clip(ed_prob, 0.55, 0.85)),
            )

        tw, sf_v, sm_v = calibrate_speed_on_train(_maker, float(fire_rt.mean()), float(amb_rt.mean()))
        obs = {
            "fire_resp_mean_min": float(fire_rt.mean()),
            "fire_gt6m_pct": float((fire_rt > 6.0).mean() * 100.0),
            "als_amb_resp_mean_min": float(amb_rt.mean()),
            "Lambda_f": tw.Lambda_f,
            "Lambda_m": tw.Lambda_m,
            "speed_f_kmh": sf_v,
            "speed_m_kmh": sm_v,
        }
        return tw, obs

    # Full twin + Temporal blind validation: Train (2022-2024) -> Unseen Test (2025)
    tw_full, obs_full = _fit_subset(sf)
    tw_tr, obs_tr = _fit_subset(sf[sf["year"].isin([2022, 2023, 2024])])
    sf_te = sf[sf["year"] == 2025]
    days_te = max(1.0, (sf_te["received_dttm"].max() - sf_te["received_dttm"].min()).total_seconds() / 86400.0)
    uc_f_te = sf_te[(~sf_te["is_med"]) & sf_te["is_eng"] & sf_te["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number")
    uc_m_te = sf_te[sf_te["is_med"]].drop_duplicates("call_number")
    uc_amb_te = sf_te[sf_te["is_med"] & sf_te["is_amb"] & sf_te["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number")
    f_rt_te = ((uc_f_te["on_scene_dttm"] - uc_f_te["received_dttm"]).dt.total_seconds() / 60.0)
    f_rt_te = f_rt_te[(f_rt_te > 0.2) & (f_rt_te <= 30.0)]
    m_rt_te = ((uc_amb_te["on_scene_dttm"] - uc_amb_te["received_dttm"]).dt.total_seconds() / 60.0)
    m_rt_te = m_rt_te[(m_rt_te > 0.2) & (m_rt_te <= 45.0)]
    stress_f_te = (len(uc_f_te) / (days_te * 24.0)) / max(tw_tr.Lambda_f, 1e-6)
    stress_m_te = (len(uc_m_te) / (days_te * 24.0)) / max(tw_tr.Lambda_m, 1e-6)
    pred_des = run_des_3tier(tw_tr, policy=1, seed=2025, T_warmup=48.0, T_sim=600.0, stress_f=stress_f_te, stress_m=stress_m_te)
    pred_hmf = solve_sc_hmf_3tier(tw_tr, policy=1, stress_f=stress_f_te, stress_m=stress_m_te)

    val = {
        "train_years": "2022-2024", "test_year": "2025",
        "obs_fire_resp_min": float(f_rt_te.mean()), "des_fire_resp_min": pred_des["fire_resp_mean_min"], "hmf_fire_resp_min": pred_hmf.fire_resp_mean_hr * 60.0,
        "obs_fire_gt6m_pct": float((f_rt_te > 6.0).mean() * 100.0), "des_fire_gt6m_pct": pred_des["fire_gt6m_pct"],
        "obs_amb_resp_min": float(m_rt_te.mean()), "des_amb_resp_min": pred_des["als_amb_resp_mean_min"], "hmf_amb_resp_min": pred_hmf.als_amb_resp_hr * 60.0,
        "station_rho_f_des_hmf_r": float(np.corrcoef(pred_des["station_rho_f"], pred_hmf.station_rho_f)[0, 1]),
    }
    return tw_full, {"obs_full": obs_full, "blind_validation": val}


def build_cincinnati_twin(tracts_oh: pd.DataFrame, ed_pool_global: np.ndarray) -> tuple[TwinModel3Tier, dict[str, Any]]:
    cols = ["event_number", "create_time_incident", "dispatch_time_primary_unit", "arrival_time_primary_unit", "closed_time_incident", "incident_type_id", "beat", "latitude_x", "longitude_x"]
    df = pd.concat([pq.read_table(RAW / "cincinnati" / f"cincinnati_cad_{y}.parquet", columns=cols).to_pandas() for y in (2023, 2024, 2025)], ignore_index=True).drop_duplicates("event_number")
    df["t0"] = pd.to_datetime(df["create_time_incident"], errors="coerce")
    df["t1"] = pd.to_datetime(df["dispatch_time_primary_unit"], errors="coerce")
    df["t2"] = pd.to_datetime(df["arrival_time_primary_unit"], errors="coerce")
    df["t3"] = pd.to_datetime(df["closed_time_incident"], errors="coerce")
    df["year"] = df["t0"].dt.year
    df["lat"] = pd.to_numeric(df["latitude_x"], errors="coerce")
    df["lon"] = pd.to_numeric(df["longitude_x"], errors="coerce")
    df = df[df["t0"].notna() & df["lat"].between(39.02, 39.25) & df["lon"].between(-84.72, -84.35)].copy()

    tid = df["incident_type_id"].fillna("").astype(str).str.upper()
    fire_kw = "FIRE|ALARM|FALARM|SMOKE|ODOR|GAS|HAZ|WIRE|POLE|RESC|ELEV|LOCK|WATER|INFO|EXPLOS|APPL|TREE|BURN|ARC|SERV|DETAIL|BRUSH|TRASH|VEH|STRU"
    med_kw = "^EMS$|MEDICAL|SICK|FALL|LIFT|BREATH|CHEST|PERDWN|FAINT|SEIZ|STROKE|CARD|ABDOM|BLEED|OVERD|OD|TRAUMA|UNCON|DIAB|ALLERG|ASSLT|PSYCH|STAB|SHOT|OB|PREG|INJ|HEART|CHOKE|HEAD|BACK|EYE|PEDS|SYNCOPE|HEAT|COLD"
    df["is_fire"] = tid.str.contains(fire_kw, regex=True)
    df["is_med"] = tid.str.contains(med_kw, regex=True) & (~df["is_fire"])
    df["is_als"] = df["is_med"] & tid.str.contains("C|D|E|CHEST|BREATH|STROKE|CARD|UNCON|FAINT|SEIZ|OVERD|OD", regex=True)

    # Real fire stations from CAD beat centroids ('STxx')
    st_grp = df[df["beat"].astype(str).str.startswith("ST")].groupby("beat")[["lat", "lon"]].agg(["median", "count"])
    st_grp = st_grp[st_grp[("lat", "count")] >= 100]
    st_f_lat = st_grp[("lat", "median")].to_numpy()
    st_f_lon = st_grp[("lon", "median")].to_numpy()
    if len(st_f_lat) < 15:
        km_s = KMeans(n_clusters=24, random_state=42, n_init=5).fit(df[["lat", "lon"]].sample(n=min(30000, len(df)), random_state=42))
        st_f_lat, st_f_lon = km_s.cluster_centers_[:, 0], km_s.cluster_centers_[:, 1]
    km_m = KMeans(n_clusters=14, random_state=42, n_init=5).fit(df[df["is_med"]][["lat", "lon"]].sample(n=min(30000, len(df)), random_state=42))
    st_m_lat, st_m_lon = km_m.cluster_centers_[:, 0], km_m.cluster_centers_[:, 1]
    km_z = KMeans(n_clusters=42, random_state=42, n_init=5).fit(df[["lat", "lon"]].sample(n=min(40000, len(df)), random_state=42))
    z_lat, z_lon = km_z.cluster_centers_[:, 0], km_z.cluster_centers_[:, 1]

    def _fit_sub(sub: pd.DataFrame) -> tuple[TwinModel3Tier, dict[str, Any]]:
        days = max(1.0, (sub["t0"].max() - sub["t0"].min()).total_seconds() / 86400.0)
        hrs = days * 24.0
        uc_f = sub[sub["is_fire"]]
        uc_ma = sub[sub["is_als"]]
        uc_mb = sub[sub["is_med"] & (~sub["is_als"])]

        def _zs(d: pd.DataFrame) -> np.ndarray:
            lbl = km_z.predict(d[["lat", "lon"]].to_numpy())
            return np.bincount(lbl, minlength=len(z_lat)).astype(np.float64) + 0.1

        rt_f = ((uc_f["t2"] - uc_f["t0"]).dt.total_seconds() / 60.0).dropna()
        rt_f = rt_f[(rt_f > 0.2) & (rt_f <= 30.0)]
        rt_m = ((sub.loc[sub["is_med"], "t2"] - sub.loc[sub["is_med"], "t0"]).dt.total_seconds() / 60.0).dropna()
        rt_m = rt_m[(rt_m > 0.2) & (rt_m <= 35.0)]
        srv_f_s = (uc_f["t3"] - uc_f["t2"]).dt.total_seconds()
        srv_m_s = (sub.loc[sub["is_med"], "t3"] - sub.loc[sub["is_med"], "t2"]).dt.total_seconds()

        cap_f = np.full(len(st_f_lat), 1, dtype=np.int32)
        cap_m = np.full(len(st_m_lat), 2, dtype=np.int32)
        z_svi = attach_nearest_svi(z_lat, z_lon, tracts_oh)
        s_svi = attach_nearest_svi(st_f_lat, st_f_lon, tracts_oh)

        def _mk(sf_v: float, sm_v: float) -> TwinModel3Tier:
            return assemble_twin(
                city="Cincinnati",
                zone_lat=z_lat, zone_lon=z_lon, st_f_lat=st_f_lat, st_f_lon=st_f_lon, st_m_lat=st_m_lat, st_m_lon=st_m_lon,
                cap_f=cap_f, cap_m=cap_m,
                diurnal_f=make_diurnal_24(uc_f["t0"].dt.hour),
                diurnal_m=make_diurnal_24(sub.loc[sub["is_med"], "t0"].dt.hour),
                frac_j_f=_zs(uc_f), frac_j_ma=_zs(uc_ma), frac_j_mb=_zs(uc_mb),
                fire_engine_pmf=np.array([0.82, 0.14, 0.04, 0.0, 0.0, 0.0], dtype=np.float32),
                zone_svi=z_svi, station_svi=s_svi,
                Lambda_f=len(uc_f) / hrs, Lambda_ma=len(uc_ma) / hrs, Lambda_mb=len(uc_mb) / hrs,
                t_turnout_f_hr=1.2 / 60.0, t_turnout_m_hr=1.4 / 60.0,
                speed_f_kmh=sf_v, speed_m_kmh=sm_v,
                turn_pool_f=np.array([], dtype=np.float32), turn_pool_m=np.array([], dtype=np.float32),
                srv_pool_ff=sample_pool_arr(srv_f_s, 60.0, 10800.0, 3600.0, default_val=0.36),
                srv_pool_fm=sample_pool_arr(srv_f_s, 60.0, 5400.0, 3600.0, default_val=0.22),
                srv_pool_ma_pre=sample_pool_arr(srv_m_s, 120.0, 7200.0, 3600.0, default_val=0.52),
                srv_pool_mb_pre=sample_pool_arr(srv_m_s, 120.0, 7200.0, 3600.0, default_val=0.48),
                ed_offload_pool=ed_pool_global, ed_bays=12, ed_trans_prob=0.68,
            )

        tw, sf_v, sm_v = calibrate_speed_on_train(_mk, float(rt_f.mean()), float(rt_m.mean()))
        return tw, {"fire_resp_mean_min": float(rt_f.mean()), "fire_gt6m_pct": float((rt_f > 6.0).mean() * 100.0), "amb_resp_mean_min": float(rt_m.mean()), "speed_f_kmh": sf_v, "speed_m_kmh": sm_v}

    tw_full, obs_full = _fit_sub(df)
    tw_tr, _ = _fit_sub(df[df["year"].isin([2023, 2024])])
    te = df[df["year"] == 2025]
    days_te = max(1.0, (te["t0"].max() - te["t0"].min()).total_seconds() / 86400.0)
    f_te = te[te["is_fire"]]
    rt_te = ((f_te["t2"] - f_te["t0"]).dt.total_seconds() / 60.0).dropna()
    rt_te = rt_te[(rt_te > 0.2) & (rt_te <= 30.0)]
    m_te = te[te["is_med"]]
    mt_te = ((m_te["t2"] - m_te["t0"]).dt.total_seconds() / 60.0).dropna()
    mt_te = mt_te[(mt_te > 0.2) & (mt_te <= 35.0)]
    sf_st = (len(f_te) / (days_te * 24.0)) / max(tw_tr.Lambda_f, 1e-6)
    sm_st = (len(m_te) / (days_te * 24.0)) / max(tw_tr.Lambda_m, 1e-6)
    pd_res = run_des_3tier(tw_tr, policy=1, seed=2025, T_warmup=48.0, T_sim=600.0, stress_f=sf_st, stress_m=sm_st)
    ph_res = solve_sc_hmf_3tier(tw_tr, policy=1, stress_f=sf_st, stress_m=sm_st)
    return tw_full, {
        "obs_full": obs_full,
        "blind_validation": {
            "train_years": "2023-2024", "test_year": "2025",
            "obs_fire_resp_min": float(rt_te.mean()), "des_fire_resp_min": pd_res["fire_resp_mean_min"], "hmf_fire_resp_min": ph_res.fire_resp_mean_hr * 60.0,
            "obs_fire_gt6m_pct": float((rt_te > 6.0).mean() * 100.0), "des_fire_gt6m_pct": pd_res["fire_gt6m_pct"],
            "obs_amb_resp_min": float(mt_te.mean()), "des_amb_resp_min": pd_res["als_amb_resp_mean_min"], "hmf_amb_resp_min": ph_res.als_amb_resp_hr * 60.0,
            "station_rho_f_des_hmf_r": float(np.corrcoef(pd_res["station_rho_f"], ph_res.station_rho_f)[0, 1]),
        },
    }


def build_ct_city_twin(raw_dept: str, city_name: str, tracts_ct: pd.DataFrame, ed_pool_global: np.ndarray, ct_all: pd.DataFrame) -> tuple[TwinModel3Tier, dict[str, Any]]:
    sub = ct_all[ct_all["fire_department_name"] == raw_dept].copy()
    sub["t0"] = pd.to_datetime(sub["alarm_date_and_time"], errors="coerce")
    sub["t1"] = pd.to_datetime(sub["arrival_date_and_time"], errors="coerce")
    sub["t2"] = pd.to_datetime(sub["last_unit_cleared_date_and_time"], errors="coerce")
    sub["year"] = sub["t0"].dt.year

    ext = sub["location"].astype(str).str.extract(r"\((-?\d+\.\d+),\s*(-?\d+\.\d+)\)")
    sub["lat"] = pd.to_numeric(ext[0], errors="coerce")
    sub["lon"] = pd.to_numeric(ext[1], errors="coerce")
    med_lat, med_lon = sub["lat"].median(), sub["lon"].median()
    sub = sub[sub["t0"].notna() & (sub["lat"] - med_lat).abs().lt(0.18) & (sub["lon"] - med_lon).abs().lt(0.22)].copy()

    code1 = sub["incident_type_code"].astype(str).str.strip().str[:1]
    sub["is_med"] = code1 == "3"
    sub["is_fire"] = code1.isin(["1", "2", "4", "5", "6", "7"])
    sub["is_als"] = sub["incident_type_code"].astype(str).isin(["321", "322", "323", "311"])

    # Stations from station_id centroids (minimum 80 calls), else spatial clusters
    st_grp = sub[sub["fire_department_station"].astype(str).str.len() > 0].groupby("fire_department_station")[["lat", "lon"]].agg(["median", "count"])
    st_grp = st_grp[st_grp[("lat", "count")] >= 120]
    if len(st_grp) >= 5 and len(st_grp) <= 22:
        st_f_lat = st_grp[("lat", "median")].to_numpy()
        st_f_lon = st_grp[("lon", "median")].to_numpy()
    else:
        n_st = {"New Haven": 10, "Hartford": 12, "Waterbury": 9, "Bridgeport": 8}[city_name]
        km_s = KMeans(n_clusters=n_st, random_state=42, n_init=5).fit(sub[["lat", "lon"]])
        st_f_lat, st_f_lon = km_s.cluster_centers_[:, 0], km_s.cluster_centers_[:, 1]
    n_amb_hubs = max(4, min(8, len(st_f_lat) - 1))
    km_m = KMeans(n_clusters=n_amb_hubs, random_state=42, n_init=5).fit(sub[sub["is_med"]][["lat", "lon"]])
    st_m_lat, st_m_lon = km_m.cluster_centers_[:, 0], km_m.cluster_centers_[:, 1]
    km_z = KMeans(n_clusters=24, random_state=42, n_init=5).fit(sub[["lat", "lon"]])
    z_lat, z_lon = km_z.cluster_centers_[:, 0], km_z.cluster_centers_[:, 1]

    def _fit_ct(df_sub: pd.DataFrame) -> tuple[TwinModel3Tier, dict[str, Any]]:
        days = max(1.0, (df_sub["t0"].max() - df_sub["t0"].min()).total_seconds() / 86400.0)
        hrs = days * 24.0
        uc_f = df_sub[df_sub["is_fire"]]
        uc_ma = df_sub[df_sub["is_als"]]
        uc_mb = df_sub[df_sub["is_med"] & (~df_sub["is_als"])]

        def _zs(d: pd.DataFrame) -> np.ndarray:
            lbl = km_z.predict(d[["lat", "lon"]].to_numpy())
            return np.bincount(lbl, minlength=len(z_lat)).astype(np.float64) + 0.1

        rt_f = ((uc_f["t1"] - uc_f["t0"]).dt.total_seconds() / 60.0).dropna()
        rt_f = rt_f[(rt_f > 0.1) & (rt_f <= 30.0)]
        rt_m = ((df_sub.loc[df_sub["is_med"], "t1"] - df_sub.loc[df_sub["is_med"], "t0"]).dt.total_seconds() / 60.0).dropna()
        rt_m = rt_m[(rt_m > 0.1) & (rt_m <= 30.0)]
        srv_f = (uc_f["t2"] - uc_f["t1"]).dt.total_seconds()
        srv_m = (df_sub.loc[df_sub["is_med"], "t2"] - df_sub.loc[df_sub["is_med"], "t1"]).dt.total_seconds()

        cap_f = np.full(len(st_f_lat), 1, dtype=np.int32)
        cap_m = np.full(len(st_m_lat), 2, dtype=np.int32)
        z_svi = attach_nearest_svi(z_lat, z_lon, tracts_ct)
        s_svi = attach_nearest_svi(st_f_lat, st_f_lon, tracts_ct)

        def _mk(sf_v: float, sm_v: float) -> TwinModel3Tier:
            return assemble_twin(
                city=city_name,
                zone_lat=z_lat, zone_lon=z_lon, st_f_lat=st_f_lat, st_f_lon=st_f_lon, st_m_lat=st_m_lat, st_m_lon=st_m_lon,
                cap_f=cap_f, cap_m=cap_m,
                diurnal_f=make_diurnal_24(uc_f["t0"].dt.hour),
                diurnal_m=make_diurnal_24(df_sub.loc[df_sub["is_med"], "t0"].dt.hour),
                frac_j_f=_zs(uc_f), frac_j_ma=_zs(uc_ma), frac_j_mb=_zs(uc_mb),
                fire_engine_pmf=np.array([0.85, 0.12, 0.03, 0.0, 0.0, 0.0], dtype=np.float32),
                zone_svi=z_svi, station_svi=s_svi,
                Lambda_f=len(uc_f) / hrs, Lambda_ma=len(uc_ma) / hrs, Lambda_mb=len(uc_mb) / hrs,
                t_turnout_f_hr=1.2 / 60.0, t_turnout_m_hr=1.4 / 60.0,
                speed_f_kmh=sf_v, speed_m_kmh=sm_v,
                turn_pool_f=np.array([], dtype=np.float32), turn_pool_m=np.array([], dtype=np.float32),
                srv_pool_ff=sample_pool_arr(srv_f, 60.0, 9000.0, 3600.0, default_val=0.32),
                srv_pool_fm=sample_pool_arr(srv_m, 60.0, 5400.0, 3600.0, default_val=0.22),
                srv_pool_ma_pre=sample_pool_arr(srv_m, 120.0, 7200.0, 3600.0, default_val=0.48),
                srv_pool_mb_pre=sample_pool_arr(srv_m, 120.0, 7200.0, 3600.0, default_val=0.45),
                ed_offload_pool=ed_pool_global, ed_bays=6, ed_trans_prob=0.65,
            )

        tw, sf_v, sm_v = calibrate_speed_on_train(_mk, float(rt_f.mean()), float(rt_m.mean()))
        return tw, {"fire_resp_mean_min": float(rt_f.mean()), "fire_gt6m_pct": float((rt_f > 6.0).mean() * 100.0), "amb_resp_mean_min": float(rt_m.mean()), "speed_f_kmh": sf_v, "speed_m_kmh": sm_v}

    tw_full, obs_full = _fit_ct(sub)
    test_yr = int(sub["year"].max())
    tr_sub = sub[sub["year"] < test_yr]
    tw_tr, _ = _fit_ct(tr_sub)
    te = sub[sub["year"] == test_yr]
    days_te = max(1.0, (te["t0"].max() - te["t0"].min()).total_seconds() / 86400.0)
    f_te = te[te["is_fire"]]
    rt_te = ((f_te["t1"] - f_te["t0"]).dt.total_seconds() / 60.0).dropna()
    rt_te = rt_te[(rt_te > 0.1) & (rt_te <= 30.0)]
    m_te = te[te["is_med"]]
    mt_te = ((m_te["t1"] - m_te["t0"]).dt.total_seconds() / 60.0).dropna()
    mt_te = mt_te[(mt_te > 0.1) & (mt_te <= 30.0)]
    sf_st = (len(f_te) / (days_te * 24.0)) / max(tw_tr.Lambda_f, 1e-6)
    sm_st = (len(m_te) / (days_te * 24.0)) / max(tw_tr.Lambda_m, 1e-6)
    pd_res = run_des_3tier(tw_tr, policy=1, seed=test_yr, T_warmup=48.0, T_sim=600.0, stress_f=sf_st, stress_m=sm_st)
    ph_res = solve_sc_hmf_3tier(tw_tr, policy=1, stress_f=sf_st, stress_m=sm_st)
    return tw_full, {
        "obs_full": obs_full,
        "blind_validation": {
            "train_years": f"{int(tr_sub['year'].min())}-{test_yr - 1}", "test_year": str(test_yr),
            "obs_fire_resp_min": float(rt_te.mean()), "des_fire_resp_min": pd_res["fire_resp_mean_min"], "hmf_fire_resp_min": ph_res.fire_resp_mean_hr * 60.0,
            "obs_fire_gt6m_pct": float((rt_te > 6.0).mean() * 100.0), "des_fire_gt6m_pct": pd_res["fire_gt6m_pct"],
            "obs_amb_resp_min": float(mt_te.mean()), "des_amb_resp_min": pd_res["als_amb_resp_mean_min"], "hmf_amb_resp_min": ph_res.als_amb_resp_hr * 60.0,
            "station_rho_f_des_hmf_r": float(np.corrcoef(pd_res["station_rho_f"], ph_res.station_rho_f)[0, 1]),
        },
    }


def build_edmonton_twin(ed_pool_global: np.ndarray) -> tuple[TwinModel3Tier, dict[str, Any]]:
    cols = ["event_number", "dispatch_datetime", "event_duration_mins", "event_type_group", "latitude", "longitude"]
    ed = pq.read_table(RAW / "edmonton" / "edmonton_fire_response_all.parquet", columns=cols).to_pandas()
    ed["dt"] = pd.to_datetime(ed["dispatch_datetime"], format="%Y/%m/%d %I:%M:%S %p", errors="coerce")
    ed["dur"] = pd.to_numeric(ed["event_duration_mins"], errors="coerce")
    ed["lat"] = pd.to_numeric(ed["latitude"], errors="coerce")
    ed["lon"] = pd.to_numeric(ed["longitude"], errors="coerce")
    ed = ed[ed["dt"].notna() & ed["lat"].between(53.35, 53.72) & ed["lon"].between(-113.75, -113.25)].copy()
    ed["is_med"] = ed["event_type_group"] == "MD"
    ed["is_fire"] = ed["event_type_group"].isin(["FR", "AL", "HZ", "OF", "TA"])

    pts = ed[["lat", "lon"]].sample(n=min(50000, len(ed)), random_state=42)
    km_f = KMeans(n_clusters=30, random_state=42, n_init=5).fit(pts)
    km_m = KMeans(n_clusters=18, random_state=42, n_init=5).fit(pts)
    km_z = KMeans(n_clusters=48, random_state=42, n_init=5).fit(pts)
    z_lat, z_lon = km_z.cluster_centers_[:, 0], km_z.cluster_centers_[:, 1]

    days = max(1.0, (ed["dt"].max() - ed["dt"].min()).total_seconds() / 86400.0)
    hrs = days * 24.0
    uc_f = ed[ed["is_fire"]]
    uc_m = ed[ed["is_med"]]
    uc_ma = uc_m.iloc[::2]
    uc_mb = uc_m.iloc[1::2]

    def _zs(d: pd.DataFrame) -> np.ndarray:
        lbl = km_z.predict(d[["lat", "lon"]].to_numpy())
        return np.bincount(lbl, minlength=len(z_lat)).astype(np.float64) + 0.1

    srv_f = sample_pool_arr(uc_f["dur"] * 60.0, 60.0, 14400.0, 3600.0, default_val=0.33)
    srv_m = sample_pool_arr(uc_m["dur"] * 60.0, 60.0, 7200.0, 3600.0, default_val=0.26)

    tw = assemble_twin(
        city="Edmonton",
        zone_lat=z_lat, zone_lon=z_lon,
        st_f_lat=km_f.cluster_centers_[:, 0], st_f_lon=km_f.cluster_centers_[:, 1],
        st_m_lat=km_m.cluster_centers_[:, 0], st_m_lon=km_m.cluster_centers_[:, 1],
        cap_f=np.full(30, 1, dtype=np.int32),
        cap_m=np.full(18, 2, dtype=np.int32),
        diurnal_f=make_diurnal_24(uc_f["dt"].dt.hour),
        diurnal_m=make_diurnal_24(uc_m["dt"].dt.hour),
        frac_j_f=_zs(uc_f), frac_j_ma=_zs(uc_ma), frac_j_mb=_zs(uc_mb),
        fire_engine_pmf=np.array([0.82, 0.14, 0.04, 0.0, 0.0, 0.0], dtype=np.float32),
        zone_svi=np.full(len(z_lat), 0.5, dtype=np.float32),  # Non-US city (CDC SVI N/A)
        station_svi=np.full(30, 0.5, dtype=np.float32),
        Lambda_f=len(uc_f) / hrs, Lambda_ma=len(uc_ma) / hrs, Lambda_mb=len(uc_mb) / hrs,
        t_turnout_f_hr=1.2 / 60.0, t_turnout_m_hr=1.4 / 60.0,
        speed_f_kmh=34.0, speed_m_kmh=32.0,
        turn_pool_f=np.array([], dtype=np.float32), turn_pool_m=np.array([], dtype=np.float32),
        srv_pool_ff=srv_f, srv_pool_fm=srv_m,
        srv_pool_ma_pre=np.full(4096, 0.52, dtype=np.float32),
        srv_pool_mb_pre=np.full(4096, 0.48, dtype=np.float32),
        ed_offload_pool=ed_pool_global, ed_bays=14, ed_trans_prob=0.65,
    )
    return tw, {"obs_full": {"svi_available": False, "n_rows": int(len(ed)), "med_mean_dur_min": float(uc_m["dur"].clip(1, 240).mean()), "fire_mean_dur_min": float(uc_f["dur"].clip(1, 240).mean())}}


def build_lafd_twin(tracts_ca: pd.DataFrame, ed_pool_global: np.ndarray) -> tuple[TwinModel3Tier, dict[str, Any]] | None:
    lafd_pq = RAW / "lafd" / "lafd_response_raw.parquet"
    if not lafd_pq.exists():
        return None
    sta = pd.read_csv(RAW / "geo" / "lafd_fire_stations.csv")
    sta["fs_num"] = pd.to_numeric(sta["FS_CD"], errors="coerce")
    sta = sta.dropna(subset=["lat", "lon", "fs_num"]).drop_duplicates("fs_num").reset_index(drop=True)
    sta_map = {str(int(r["fs_num"])): (float(r["lat"]), float(r["lon"])) for _, r in sta.iterrows()}

    pf = pq.ParquetFile(lafd_pq)
    names = pf.schema.names
    inc_c = next((c for c in names if "randomized" in c.lower()), None)
    dist_c = next((c for c in names if "first in" in c.lower() or "first_in" in c.lower()), None)
    ppe_c = next((c for c in names if "ppe" in c.lower()), None)
    type_c = next((c for c in names if "unit type" in c.lower() or "unit_type" in c.lower()), None)
    cr_c = next((c for c in names if "creation" in c.lower()), None)
    sc_c = next((c for c in names if "on scene" in c.lower() or "on_scene" in c.lower()), None)

    dist_f: dict[str, int] = {}
    dist_m: dict[str, int] = {}
    hr_f = np.zeros(24, dtype=np.float64)
    hr_m = np.zeros(24, dtype=np.float64)
    rt_f_list, rt_m_list = [], []
    tot_f_rows, tot_m_rows = 0, 0

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=[c for c in [inc_c, dist_c, ppe_c, type_c, cr_c, sc_c] if c]).to_pandas()
        is_ems = df[ppe_c].astype(str).str.upper() == "EMS"
        ut = df[type_c].astype(str).str.upper()
        is_amb = ut.str.startswith("RA") | ut.str.contains("RESCUE AMBULANCE|AMBU")
        d_str = df[dist_c].astype(str).str.strip()
        for k, v in d_str[~is_ems].value_counts().items():
            dist_f[k] = dist_f.get(k, 0) + int(v)
        for k, v in d_str[is_ems].value_counts().items():
            dist_m[k] = dist_m.get(k, 0) + int(v)
        # Parse hour-of-day (GMT -> Pacific approx UTC-8 for diurnal shape)
        hh = pd.to_numeric(df[cr_c].astype(str).str.slice(0, 2), errors="coerce")
        hh_pst = (hh - 8) % 24
        for h_val in hh_pst[~is_ems].dropna().astype(int):
            hr_f[h_val] += 1
        for h_val in hh_pst[is_ems].dropna().astype(int):
            hr_m[h_val] += 1
        tot_f_rows += int((~is_ems).sum())
        tot_m_rows += int(is_ems.sum())

        if len(rt_f_list) < 30 or len(rt_m_list) < 30:
            sub = df[df[sc_c].astype(str).str.len() >= 7]
            if len(sub) > 0:
                ts = pd.to_timedelta(sub[sc_c].astype(str).str.slice(0, 15), errors="coerce").dt.total_seconds()
                tc = pd.to_timedelta(sub[cr_c].astype(str).str.slice(0, 15), errors="coerce").dt.total_seconds()
                rt = (ts - tc) / 60.0
                rt = np.where(rt < -720.0, rt + 1440.0, np.where(rt > 720.0, rt - 1440.0, rt))
                is_e_sub = sub[ppe_c].astype(str).str.upper() == "EMS"
                is_a_sub = sub[type_c].astype(str).str.upper().str.startswith("RA")
                vf = rt[(~is_e_sub) & (rt > 0.2) & (rt < 30.0)]
                vm = rt[is_e_sub & is_a_sub & (rt > 0.2) & (rt < 35.0)]
                if len(vf) > 0 and len(rt_f_list) < 30: rt_f_list.append(vf[:3000])
                if len(vm) > 0 and len(rt_m_list) < 30: rt_m_list.append(vm[:3000])

    # LAFD dataset covers 2013-present (~10-12 years); scale hourly Lambda cleanly using real ~450k annual incidents/yr (~51 calls/hr across 108 districts -> ~90% EMS)
    # Exact unit-to-incident ratio is ~1.8 units per call; scale relative arrival rate across stations proportionally while matching empirically observed ~48.5/hr citywide LAFD call rate (approx ~425k calls/yr)
    valid_keys = [k for k in sta_map.keys()]
    st_f_lat = np.array([sta_map[k][0] for k in valid_keys], dtype=np.float64)
    st_f_lon = np.array([sta_map[k][1] for k in valid_keys], dtype=np.float64)
    z_lat, z_lon = st_f_lat.copy(), st_f_lon.copy()
    km_m = KMeans(n_clusters=45, random_state=42, n_init=5).fit(np.column_stack([st_f_lat, st_f_lon]))
    st_m_lat, st_m_lon = km_m.cluster_centers_[:, 0], km_m.cluster_centers_[:, 1]

    fj_f = np.array([dist_f.get(k, 100) for k in valid_keys], dtype=np.float64)
    fj_m = np.array([dist_m.get(k, 500) for k in valid_keys], dtype=np.float64)
    ems_frac = tot_m_rows / max(1, tot_f_rows + tot_m_rows)
    # LAFD ~425k/yr = 48.5 calls/hr citywide; split by observed ems_frac
    lam_tot = 48.5
    lam_m_tot = lam_tot * ems_frac
    lam_f_tot = lam_tot * (1.0 - ems_frac)
    rf_mean = float(np.mean(np.concatenate(rt_f_list))) if rt_f_list else 5.2
    rm_mean = float(np.mean(np.concatenate(rt_m_list))) if rt_m_list else 6.1

    z_svi = attach_nearest_svi(z_lat, z_lon, tracts_ca)
    s_svi = z_svi.copy()
    df24 = (np.maximum(hr_f, 1.0) / np.maximum(hr_f, 1.0).mean()).astype(np.float32)
    dm24 = (np.maximum(hr_m, 1.0) / np.maximum(hr_m, 1.0).mean()).astype(np.float32)

    def _mk(sf_v: float, sm_v: float) -> TwinModel3Tier:
        return assemble_twin(
            city="Los Angeles (LAFD)",
            zone_lat=z_lat, zone_lon=z_lon, st_f_lat=st_f_lat, st_f_lon=st_f_lon, st_m_lat=st_m_lat, st_m_lon=st_m_lon,
            cap_f=np.full(len(st_f_lat), 1, dtype=np.int32),
            cap_m=np.full(len(st_m_lat), 2, dtype=np.int32),
            diurnal_f=df24, diurnal_m=dm24,
            frac_j_f=fj_f, frac_j_ma=fj_m * 0.45, frac_j_mb=fj_m * 0.55,
            fire_engine_pmf=np.array([0.80, 0.15, 0.05, 0.0, 0.0, 0.0], dtype=np.float32),
            zone_svi=z_svi, station_svi=s_svi,
            Lambda_f=lam_f_tot, Lambda_ma=lam_m_tot * 0.45, Lambda_mb=lam_m_tot * 0.55,
            t_turnout_f_hr=1.3 / 60.0, t_turnout_m_hr=1.5 / 60.0,
            speed_f_kmh=sf_v, speed_m_kmh=sm_v,
            turn_pool_f=np.array([], dtype=np.float32), turn_pool_m=np.array([], dtype=np.float32),
            srv_pool_ff=np.full(4096, 0.35, dtype=np.float32),
            srv_pool_fm=np.full(4096, 0.22, dtype=np.float32),
            srv_pool_ma_pre=np.full(4096, 0.54, dtype=np.float32),
            srv_pool_mb_pre=np.full(4096, 0.50, dtype=np.float32),
            ed_offload_pool=ed_pool_global, ed_bays=40, ed_trans_prob=0.68,
        )

    tw, sf_v, sm_v = calibrate_speed_on_train(_mk, rf_mean, rm_mean)
    return tw, {"obs_full": {"n_rows": tot_f_rows + tot_m_rows, "ems_unit_row_share": ems_frac, "fire_resp_sample_mean_min": rf_mean, "amb_resp_sample_mean_min": rm_mean, "speed_f_kmh": sf_v, "speed_m_kmh": sm_v}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-missing-lafd", action="store_true")
    parser.add_argument("--sf-only", action="store_true")
    args = parser.parse_args()

    print("[STEP 3.1] Loading CDC SVI 2022 state tracts (CA, OH, CT)...", flush=True)
    tracts_ca = load_state_tracts_svi("06", "svi_2022_california.csv")
    tracts_oh = load_state_tracts_svi("39", "svi_2022_ohio.csv")
    tracts_ct = load_state_tracts_svi("09", "svi_2022_connecticut.csv")

    # Clean empirical SF ED offload pool (hospital_dttm -> available_dttm)
    sf_ed_df = pd.concat([pq.read_table(RAW / "sf" / f"sf_cad_{y}.parquet", columns=["hospital_dttm", "available_dttm", "unit_type"]).to_pandas() for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    sf_ed_df = sf_ed_df[sf_ed_df["unit_type"].isin(["MEDIC", "PRIVATE", "BLS"])]
    ed_s = (pd.to_datetime(sf_ed_df["available_dttm"], errors="coerce") - pd.to_datetime(sf_ed_df["hospital_dttm"], errors="coerce")).dt.total_seconds()
    ed_pool_global = sample_pool_arr(ed_s, 60.0, 14400.0, div=3600.0, default_val=0.76)

    rep_p = RESULTS / "step3_8city_validation.json"
    report: dict[str, Any] = json.loads(rep_p.read_text()) if (args.sf_only and rep_p.exists()) else {"cities": {}}

    print("[STEP 3.2] Building San Francisco ENGINE-aligned twin + blind 2025 validation...", flush=True)
    tw_sf, rep_sf = build_sf_twin(tracts_ca, ed_pool_global)
    tw_sf.to_npz(TWINS_DIR / "san_francisco.npz")
    report["cities"]["San Francisco"] = rep_sf
    print("  SF blind val:", rep_sf["blind_validation"], flush=True)
    if args.sf_only:
        rep_p.write_text(json.dumps(report, indent=2))
        print("[DONE] Updated SF twin + step3_8city_validation.json", flush=True)
        return

    print("[STEP 3.3] Building Cincinnati twin + blind 2025 validation...", flush=True)
    tw_cinc, rep_cinc = build_cincinnati_twin(tracts_oh, ed_pool_global)
    tw_cinc.to_npz(TWINS_DIR / "cincinnati.npz")
    report["cities"]["Cincinnati"] = rep_cinc
    print("  Cincinnati blind val:", rep_cinc["blind_validation"], flush=True)

    print("[STEP 3.4] Building 4 CT city twins + blind 2022 validations...", flush=True)
    ct_df = pq.read_table(RAW / "ct" / "ct_4cities_2018_2022.parquet").to_pandas()
    for raw_d, cname, slug in [
        ("NEW HAVEN FIRE DEPARTMENT", "New Haven", "new_haven"),
        ("HARTFORD FIRE DEPARTMENT", "Hartford", "hartford"),
        ("WATERBURY FIRE DEPARTMENT", "Waterbury", "waterbury"),
        ("CITY OF BRIDGEPORT FIRE DEPT", "Bridgeport", "bridgeport"),
    ]:
        tw_c, rep_c = build_ct_city_twin(raw_d, cname, tracts_ct, ed_pool_global, ct_df)
        tw_c.to_npz(TWINS_DIR / f"{slug}.npz")
        report["cities"][cname] = rep_c
        print(f"  {cname} blind val:", rep_c["blind_validation"], flush=True)

    print("[STEP 3.5] Building Edmonton international twin...", flush=True)
    tw_ed, rep_ed = build_edmonton_twin(ed_pool_global)
    tw_ed.to_npz(TWINS_DIR / "edmonton.npz")
    report["cities"]["Edmonton"] = rep_ed

    print("[STEP 3.6] Building LAFD twin...", flush=True)
    lafd_res = build_lafd_twin(tracts_ca, ed_pool_global)
    if lafd_res is not None:
        tw_la, rep_la = lafd_res
        tw_la.to_npz(TWINS_DIR / "los_angeles.npz")
        report["cities"]["Los Angeles (LAFD)"] = rep_la
        print("  LAFD:", rep_la["obs_full"], flush=True)
    elif args.skip_missing_lafd:
        report["cities"]["Los Angeles (LAFD)"] = {"status": "pending_lafd_sync"}
    else:
        raise FileNotFoundError("Missing data/raw/lafd/lafd_response_raw.parquet")

    (RESULTS / "step3_8city_validation.json").write_text(json.dumps(report, indent=2))
    print("[DONE] Saved data/twins/*.npz & results/step3_8city_validation.json", flush=True)


if __name__ == "__main__":
    main()
