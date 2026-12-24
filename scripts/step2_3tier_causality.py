#!/usr/bin/env python3
"""Paper B Step 2: Clean-Room 3-Tier Empirical Causality (SF IV/2SLS, 6-City 13-Lag Meta-Analysis, Edmonton & LAFD)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

LAGS_REL = [-6, -5, -4, -3, -2, 0, 1, 2, 3, 4, 5, 6]  # -1 is reference period
LAGS_ALL = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]


def twoway_demean(mat: np.ndarray, g1: np.ndarray, g2: np.ndarray, tol: float = 1e-8, max_iter: int = 40) -> np.ndarray:
    """Frisch-Waugh alternating projection demeaning for two high-dimensional fixed effects."""
    out = mat.astype(np.float64, copy=True)
    n1 = int(g1.max()) + 1
    n2 = int(g2.max()) + 1
    c1 = np.maximum(1, np.bincount(g1, minlength=n1))[:, None]
    c2 = np.maximum(1, np.bincount(g2, minlength=n2))[:, None]
    for _ in range(max_iter):
        prev = out.copy()
        s1 = np.zeros((n1, out.shape[1]), dtype=np.float64)
        np.add.at(s1, g1, out)
        out -= (s1 / c1)[g1]
        s2 = np.zeros((n2, out.shape[1]), dtype=np.float64)
        np.add.at(s2, g2, out)
        out -= (s2 / c2)[g2]
        if float(np.max(np.abs(out - prev))) < tol:
            break
    return out


def ols_day_clustered(y: np.ndarray, X: np.ndarray, cluster_id: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS on demeaned matrices with Cameron-Gelbach-Miller one-way (calendar day) cluster-robust SEs."""
    n, p = X.shape
    XtX = X.T @ X + 1e-10 * np.eye(p)
    XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    uniq, inv = np.unique(cluster_id, return_inverse=True)
    G = len(uniq)
    scores = X * resid[:, None]
    cluster_sums = np.zeros((G, p), dtype=np.float64)
    np.add.at(cluster_sums, inv, scores)
    meat = cluster_sums.T @ cluster_sums
    dof_adj = (G / max(1, G - 1)) * ((n - 1) / max(1, n - p))
    V = dof_adj * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 1e-16))
    return beta, se, V


def twoway_iv_2sls(y: np.ndarray, endog: np.ndarray, inst: np.ndarray, exog: np.ndarray, g1: np.ndarray, g2: np.ndarray, cluster_id: np.ndarray) -> dict[str, Any]:
    """Two-way FE 2SLS with day-clustered first-stage F and second-stage causal estimate."""
    M = np.column_stack([y, endog, inst, exog])
    Md = twoway_demean(M, g1, g2)
    yd, xd, zd, wd = Md[:, 0], Md[:, 1], Md[:, 2], Md[:, 3:]

    # First stage: xd ~ zd + wd
    Z1 = np.column_stack([zd, wd])
    b1, se1, _ = ols_day_clustered(xd, Z1, cluster_id)
    first_f = float((b1[0] / se1[0]) ** 2)
    x_hat = Z1 @ b1

    # Second stage: yd ~ x_hat + wd (SEs using true xd residuals)
    X2 = np.column_stack([x_hat, wd])
    b2, _, _ = ols_day_clustered(yd, X2, cluster_id)
    X_true = np.column_stack([xd, wd])
    resid2 = yd - X_true @ b2

    XtX_inv = np.linalg.inv(X2.T @ X2 + 1e-10 * np.eye(X2.shape[1]))
    uniq, inv = np.unique(cluster_id, return_inverse=True)
    G = len(uniq)
    cs = np.zeros((G, X2.shape[1]), dtype=np.float64)
    np.add.at(cs, inv, X2 * resid2[:, None])
    dof_adj = (G / max(1, G - 1)) * ((len(yd) - 1) / max(1, len(yd) - X2.shape[1]))
    V2 = dof_adj * (XtX_inv @ (cs.T @ cs) @ XtX_inv)
    se2 = float(np.sqrt(max(V2[0, 0], 1e-16)))
    coef2 = float(b2[0])
    z2 = coef2 / se2
    p2 = float(2.0 * (1.0 - stats.norm.cdf(abs(z2))))
    return {
        "first_stage_coef": float(b1[0]),
        "first_stage_se": float(se1[0]),
        "first_stage_F": first_f,
        "iv_coef": coef2,
        "iv_se": se2,
        "iv_p": p2,
        "n_hours": int(len(yd)),
        "n_days": int(G),
    }


def run_13lag_event_study(hourly: pd.DataFrame, outcome_col: str, shock_col: str, control_col: str = "fire_calls") -> dict[str, Any]:
    """Run standardized 13-lag (-6..+6, ref=-1) two-way FE event study on an hourly grid."""
    df = hourly.sort_values("hour_ts").copy()
    # Build continuous hourly grid so lags/leads align strictly in physical hours
    full_idx = pd.date_range(df["hour_ts"].min(), df["hour_ts"].max(), freq="1h")
    grid = pd.DataFrame({"hour_ts": full_idx}).merge(df, on="hour_ts", how="left")
    grid["g1"] = pd.factorize(grid["hour_ts"].dt.hour * 7 + grid["hour_ts"].dt.dayofweek)[0]
    grid["g2"] = pd.factorize(grid["hour_ts"].dt.year * 12 + grid["hour_ts"].dt.month)[0]
    grid["day_id"] = (grid["hour_ts"] - grid["hour_ts"].min()).dt.days

    # Standardize shock relative to cell residual variation (+1 SD abnormal medical demand surge)
    grid[shock_col] = grid[shock_col].fillna(0.0)
    grid[control_col] = grid[control_col].fillna(0.0)
    shock_res = twoway_demean(grid[[shock_col]].to_numpy(), grid["g1"].to_numpy(), grid["g2"].to_numpy())[:, 0]
    shock_sd = float(np.std(shock_res))
    grid["shock_z"] = grid[shock_col] / max(shock_sd, 1e-6)

    # Shift(k) where positive rel k means outcome at t responding to shock at t-k (so lag +k = shock.shift(+k))
    cols = []
    for k in LAGS_REL:
        cname = f"shock_lag_{k:+d}"
        grid[cname] = grid["shock_z"].shift(k)  # shift(+k): value from k hours earlier! shift(-2): 2h lead!
        cols.append(cname)

    sub = grid.dropna(subset=[outcome_col] + cols).copy()
    if len(sub) < 500:
        raise ValueError(f"Insufficient hours ({len(sub)}) for event study")

    Y = sub[[outcome_col]].to_numpy()
    X = sub[cols + [control_col]].to_numpy()
    g1 = pd.factorize(sub["g1"])[0]
    g2 = pd.factorize(sub["g2"])[0]
    days = sub["day_id"].to_numpy()

    M = twoway_demean(np.hstack([Y, X]), g1, g2)
    beta, se, V = ols_day_clustered(M[:, 0], M[:, 1:], days)

    n_lags = len(LAGS_REL)
    lag_map = {k: {"beta": float(beta[i]), "se": float(se[i]), "p": float(2 * (1 - stats.norm.cdf(abs(beta[i] / se[i]))))} for i, k in enumerate(LAGS_REL)}
    lag_map[-1] = {"beta": 0.0, "se": 0.0, "p": 1.0}

    # Joint chi2 pre-trend test on placebo leads [-6..-2] (indices 0..4)
    pre_b = beta[:5]
    pre_V = V[:5, :5]
    try:
        chi2_pre = float(pre_b.T @ np.linalg.solve(pre_V + 1e-12 * np.eye(5), pre_b))
        pre_p = float(1.0 - stats.chi2.cdf(chi2_pre, df=5))
    except np.linalg.LinAlgError:
        chi2_pre, pre_p = 0.0, 1.0

    # Cumulative 0..+2h impact
    idx_02 = [LAGS_REL.index(k) for k in (0, 1, 2)]
    cum_b = float(np.sum(beta[idx_02]))
    cum_se = float(math.sqrt(max(float(np.sum(V[np.ix_(idx_02, idx_02)])), 1e-16)))
    cum_p = float(2.0 * (1.0 - stats.norm.cdf(abs(cum_b / cum_se))))

    return {
        "n_hours": int(len(sub)),
        "n_days": int(len(np.unique(days))),
        "shock_1sd_units": shock_sd,
        "outcome_mean": float(sub[outcome_col].mean()),
        "lags": {str(k): lag_map[k] for k in LAGS_ALL},
        "lag0": lag_map[0],
        "cum_0_2h": {"beta": cum_b, "se": cum_se, "p": cum_p},
        "pretrend_chi2_5df": chi2_pre,
        "pretrend_p": pre_p,
    }


def dersimonian_laird_meta(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Random-effects DerSimonian-Laird Meta-Analysis across cities."""
    yi = np.array([x["beta"] for x in items], dtype=np.float64)
    sei = np.array([x["se"] for x in items], dtype=np.float64)
    wi = 1.0 / np.maximum(sei ** 2, 1e-16)
    mu_fe = float(np.sum(wi * yi) / np.sum(wi))
    Q = float(np.sum(wi * (yi - mu_fe) ** 2))
    df = max(1, len(yi) - 1)
    C = float(np.sum(wi) - np.sum(wi ** 2) / np.sum(wi))
    tau2 = max(0.0, (Q - df) / max(C, 1e-12))
    I2 = max(0.0, (Q - df) / max(Q, 1e-12)) * 100.0
    w_re = 1.0 / (sei ** 2 + tau2)
    mu_re = float(np.sum(w_re * yi) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    z_re = mu_re / max(se_re, 1e-16)
    p_re = float(2.0 * (1.0 - stats.norm.cdf(abs(z_re))))

    loo = {}
    for idx, it in enumerate(items):
        mask = np.ones(len(yi), dtype=bool)
        mask[idx] = False
        ym, sm = yi[mask], sei[mask]
        wm = 1.0 / np.maximum(sm ** 2, 1e-16)
        mfe = float(np.sum(wm * ym) / np.sum(wm))
        Qm = float(np.sum(wm * (ym - mfe) ** 2))
        Cm = float(np.sum(wm) - np.sum(wm ** 2) / np.sum(wm))
        t2m = max(0.0, (Qm - max(1, len(ym) - 1)) / max(Cm, 1e-12))
        wrm = 1.0 / (sm ** 2 + t2m)
        mre = float(np.sum(wrm * ym) / np.sum(wrm))
        ser = float(math.sqrt(1.0 / np.sum(wrm)))
        loo[it["city"]] = {"beta_re": mre, "se_re": ser}

    return {
        "k_cities": int(len(yi)),
        "beta_fe": mu_fe,
        "beta_re": mu_re,
        "se_re": se_re,
        "ci95_low": mu_re - 1.96 * se_re,
        "ci95_high": mu_re + 1.96 * se_re,
        "z": float(z_re),
        "p": p_re,
        "Q": Q,
        "I2_pct": I2,
        "tau2": tau2,
        "leave_one_out": loo,
    }


def ols_link(df: pd.DataFrame, ycol: str, xcols: list[str], g1_col: str = "g1", g2_col: str = "g2", day_col: str = "day_id") -> dict[str, Any]:
    """Run two-way FE OLS with day-clustered SEs and return focal coefficient statistics."""
    M = twoway_demean(df[[ycol] + xcols].to_numpy(), df[g1_col].to_numpy(), df[g2_col].to_numpy())
    b, se, _ = ols_day_clustered(M[:, 0], M[:, 1:], df[day_col].to_numpy())
    t_val = float(b[0] / max(se[0], 1e-16))
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_val))))
    return {"beta": float(b[0]), "se": float(se[0]), "t": t_val, "p": p_val, "n_hours": int(len(df))}


def analyze_sf_3tier() -> tuple[dict[str, Any], pd.DataFrame]:
    """San Francisco 2022-2025: 3-link ED offload -> Amb delay -> Fire Lock-In -> Fire >6m chain."""
    cols = [
        "call_number", "unit_id", "call_type", "call_type_group",
        "received_dttm", "dispatch_dttm", "on_scene_dttm",
        "hospital_dttm", "available_dttm", "unit_type",
    ]
    sf = pd.concat([pq.read_table(RAW / "sf" / f"sf_cad_{y}.parquet", columns=cols).to_pandas() for y in (2022, 2023, 2024, 2025)], ignore_index=True)

    for c in ("received_dttm", "dispatch_dttm", "on_scene_dttm", "hospital_dttm", "available_dttm"):
        sf[c] = pd.to_datetime(sf[c], errors="coerce")

    sf["is_med_call"] = sf["call_type"].astype(str).str.contains("Medical", case=False, na=False)
    sf["is_supp_unit"] = sf["unit_type"].isin(["ENGINE", "TRUCK", "CHIEF", "RESCUE SQUAD", "RESCUE CAPTAIN"])
    sf["is_amb_unit"] = sf["unit_type"].isin(["MEDIC", "PRIVATE", "BLS"])

    # Tier 3: Hospital ED offload (hospital_dttm -> available_dttm)
    ed = sf[sf["hospital_dttm"].notna() & sf["available_dttm"].notna() & sf["is_amb_unit"]].copy()
    ed["offload_min"] = (ed["available_dttm"] - ed["hospital_dttm"]).dt.total_seconds() / 60.0
    ed = ed[(ed["offload_min"] >= 1.0) & (ed["offload_min"] <= 240.0)]
    ed["hour_ts"] = ed["hospital_dttm"].dt.floor("1h")
    hr_ed = ed.groupby("hour_ts", as_index=False).agg(
        ed_offload_min=("offload_min", "mean"),
        ed_unit_hr=("offload_min", lambda s: float(s.sum() / 60.0)),
        ed_transports=("call_number", "count"),
        ed_gt45m_pct=("offload_min", lambda s: float((s > 45.0).mean() * 100.0)),
    )

    # Tier 2: Ambulance arrival latency on medical calls
    amb_med = sf[sf["is_med_call"] & sf["is_amb_unit"] & sf["received_dttm"].notna() & sf["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number").copy()
    amb_med["amb_rt_min"] = (amb_med["on_scene_dttm"] - amb_med["received_dttm"]).dt.total_seconds() / 60.0
    amb_med = amb_med[(amb_med["amb_rt_min"] > 0.2) & (amb_med["amb_rt_min"] <= 60.0)]
    amb_med["hour_ts"] = amb_med["received_dttm"].dt.floor("1h")
    hr_amb = amb_med.groupby("hour_ts", as_index=False).agg(amb_rt_mean=("amb_rt_min", "mean"))

    med_calls = sf[sf["is_med_call"] & sf["received_dttm"].notna()].drop_duplicates("call_number").copy()
    med_calls["hour_ts"] = med_calls["received_dttm"].dt.floor("1h")
    hr_med = med_calls.groupby("hour_ts", as_index=False).agg(med_calls=("call_number", "count"))

    # Co-dispatch fire lock-in duration on Medical calls + paired ambulance-minus-fire arrival gap
    med_fire = sf[sf["is_med_call"] & sf["is_supp_unit"] & sf["on_scene_dttm"].notna() & sf["available_dttm"].notna()].copy()
    med_fire["lock_min"] = (med_fire["available_dttm"] - med_fire["on_scene_dttm"]).dt.total_seconds() / 60.0
    med_fire = med_fire[(med_fire["lock_min"] > 0.5) & (med_fire["lock_min"] <= 180.0)]
    med_fire["hour_ts"] = med_fire["received_dttm"].dt.floor("1h")
    hr_fr = med_fire.groupby("hour_ts", as_index=False).agg(
        fr_lock_mean=("lock_min", "mean"),
        fr_unit_hr=("lock_min", lambda s: float(s.sum() / 60.0)),
    )

    fr_first = med_fire.sort_values("on_scene_dttm").drop_duplicates("call_number")[["call_number", "on_scene_dttm", "lock_min"]].rename(columns={"on_scene_dttm": "f_scene"})
    paired = fr_first.merge(amb_med[["call_number", "on_scene_dttm"]].rename(columns={"on_scene_dttm": "a_scene"}), on="call_number")
    paired["gap_min"] = (paired["a_scene"] - paired["f_scene"]).dt.total_seconds() / 60.0
    pv = paired[(paired["gap_min"] > -15.0) & (paired["gap_min"] < 60.0)]
    pv_pos = pv[pv["gap_min"] > 0.0]
    slope_lock, _, r_lock, p_lock, se_lock = stats.linregress(pv_pos["gap_min"], pv_pos["lock_min"])

    # Tier 1: Non-medical fire suppression calls (first suppression unit)
    fire_calls = sf[(~sf["is_med_call"]) & sf["is_supp_unit"] & sf["received_dttm"].notna() & sf["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number").copy()
    fire_calls["fire_resp_min"] = (fire_calls["on_scene_dttm"] - fire_calls["received_dttm"]).dt.total_seconds() / 60.0
    fire_calls = fire_calls[(fire_calls["fire_resp_min"] > 0.2) & (fire_calls["fire_resp_min"] <= 30.0)]
    fire_calls["hour_ts"] = fire_calls["received_dttm"].dt.floor("1h")
    hr_fire = fire_calls.groupby("hour_ts", as_index=False).agg(
        fire_calls=("call_number", "count"),
        fire_resp_min=("fire_resp_min", "mean"),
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

    sub = hr.dropna(subset=["fire_resp_min", "fire_gt6m_pct", "amb_rt_mean", "fr_lock_mean", "fr_unit_hr", "ed_unit_hr", "ed_unit_hr_lag1", "ed_offload_min", "fire_calls", "med_calls"]).copy()
    sub["g1"] = pd.factorize(sub["hour_ts"].dt.hour * 7 + sub["hour_ts"].dt.dayofweek)[0]
    sub["g2"] = pd.factorize(sub["hour_ts"].dt.year * 12 + sub["hour_ts"].dt.month)[0]
    sub["day_id"] = (sub["hour_ts"] - sub["hour_ts"].min()).dt.days

    link1_ed_uhr_to_amb = ols_link(sub, "amb_rt_mean", ["ed_unit_hr", "med_calls", "fire_calls"])
    link1_ed_mean_to_amb = ols_link(sub, "amb_rt_mean", ["ed_offload_min", "med_calls", "fire_calls"])
    link1_ed_lag1_to_amb = ols_link(sub, "amb_rt_mean", ["ed_unit_hr_lag1", "med_calls", "fire_calls"])
    link2_amb_to_fr_lock = ols_link(sub, "fr_lock_mean", ["amb_rt_mean", "med_calls", "fire_calls"])
    link2_ed_to_fr_uhr = ols_link(sub, "fr_unit_hr", ["ed_unit_hr", "fire_calls"])
    link3_fr_uhr_to_gt6 = ols_link(sub, "fire_gt6m_pct", ["fr_unit_hr", "fire_calls"])
    link3_fr_uhr_to_rt = ols_link(sub, "fire_resp_min", ["fr_unit_hr", "fire_calls"])

    iv_gt6 = twoway_iv_2sls(
        sub["fire_gt6m_pct"].to_numpy(),
        sub["fr_unit_hr"].to_numpy(),
        sub["ed_unit_hr_lag1"].to_numpy(),
        sub[["fire_calls"]].to_numpy(),
        sub["g1"].to_numpy(),
        sub["g2"].to_numpy(),
        sub["day_id"].to_numpy(),
    )
    iv_rt = twoway_iv_2sls(
        sub["fire_resp_min"].to_numpy(),
        sub["fr_unit_hr"].to_numpy(),
        sub["ed_unit_hr_lag1"].to_numpy(),
        sub[["fire_calls"]].to_numpy(),
        sub["g1"].to_numpy(),
        sub["g2"].to_numpy(),
        sub["day_id"].to_numpy(),
    )

    summary = {
        "city": "San Francisco",
        "years": "2022-2025",
        "n_unit_rows": int(len(sf)),
        "n_unique_calls": int(sf["call_number"].nunique()),
        "ed_offload_n": int(len(ed)),
        "ed_offload_mean_min": float(ed["offload_min"].mean()),
        "ed_offload_p50_min": float(ed["offload_min"].median()),
        "ed_offload_p90_min": float(ed["offload_min"].quantile(0.90)),
        "ed_offload_p99_min": float(ed["offload_min"].quantile(0.99)),
        "fire_fr_on_med_n": int(len(med_fire)),
        "fire_fr_on_med_mean_min": float(med_fire["lock_min"].mean()),
        "paired_codispatch_n": int(len(pv)),
        "paired_fire_first_gt05m_pct": float((pv["gap_min"] > 0.5).mean() * 100.0),
        "paired_gap_mean_min": float(pv["gap_min"].mean()),
        "call_level_lockin_slope_min_per_min": float(slope_lock),
        "call_level_lockin_se": float(se_lock),
        "call_level_lockin_r": float(r_lock),
        "call_level_lockin_p": float(p_lock),
        "call_level_lockin_n": int(len(pv_pos)),
        "fire_resp_mean_min": float(fire_calls["fire_resp_min"].mean()),
        "fire_gt6m_pct": float((fire_calls["fire_resp_min"] > 6.0).mean() * 100.0),
        "link1_ed_uhr_to_amb_rt_min": link1_ed_uhr_to_amb,
        "link1_ed_mean_to_amb_rt_min": link1_ed_mean_to_amb,
        "link1_ed_lag1_to_amb_rt_min": link1_ed_lag1_to_amb,
        "link2_amb_rt_to_fr_lock_min": link2_amb_to_fr_lock,
        "link2_ed_uhr_to_fr_uhr": link2_ed_to_fr_uhr,
        "link3_fr_uhr_to_fire_gt6m_pp": link3_fr_uhr_to_gt6,
        "link3_fr_uhr_to_fire_rt_min": link3_fr_uhr_to_rt,
        "iv_ed_lag1_to_fr_uhr_to_fire_gt6m_pp": iv_gt6,
        "iv_ed_lag1_to_fr_uhr_to_fire_rt_min": iv_rt,
    }
    return summary, hr


def analyze_cincinnati() -> tuple[dict[str, Any], pd.DataFrame]:
    cols = ["event_number", "create_time_incident", "dispatch_time_primary_unit", "arrival_time_primary_unit", "closed_time_incident", "incident_type_id", "cfd_incident_type_group"]
    df = pd.concat([pq.read_table(RAW / "cincinnati" / f"cincinnati_cad_{y}.parquet", columns=cols).to_pandas() for y in (2023, 2024, 2025)], ignore_index=True)
    df = df.drop_duplicates("event_number").copy()
    t0 = pd.to_datetime(df["create_time_incident"], errors="coerce")
    t1 = pd.to_datetime(df["arrival_time_primary_unit"], errors="coerce")
    df["hour_ts"] = t0.dt.floor("1h")
    df["rt_min"] = (t1 - t0).dt.total_seconds() / 60.0

    # Classify medical vs fire/alarms using MPDS/CFD incident_type_id
    tid = df["incident_type_id"].fillna("").astype(str).str.upper()
    fire_kw = "FIRE|ALARM|FALARM|SMOKE|ODOR|GAS|HAZ|WIRE|POLE|RESC|ELEV|LOCK|WATER|INFO|EXPLOS|APPL|TREE|BURN|ARC|SERV|DETAIL|BRUSH|TRASH|VEH|STRU"
    med_kw = "^EMS$|MEDICAL|SICK|FALL|LIFT|BREATH|CHEST|PERDWN|FAINT|SEIZ|STROKE|CARD|ABDOM|BLEED|OVERD|OD|TRAUMA|UNCON|DIAB|ALLERG|ASSLT|PSYCH|STAB|SHOT|OB|PREG|BURN|INJ|HEART|CHOKE|HEAD|BACK|EYE|PEDS|SYNCOPE|HEAT|COLD"
    is_fire_explicit = tid.str.contains(fire_kw, regex=True)
    is_med_explicit = tid.str.contains(med_kw, regex=True) & (~is_fire_explicit)
    df["is_med"] = is_med_explicit
    df["is_fire"] = is_fire_explicit

    med_hr = df[df["is_med"] & df["hour_ts"].notna()].groupby("hour_ts", as_index=False).agg(med_calls=("event_number", "count"))
    fire_valid = df[df["is_fire"] & df["hour_ts"].notna() & (df["rt_min"] > 0.2) & (df["rt_min"] < 30.0)].copy()
    fire_hr = fire_valid.groupby("hour_ts", as_index=False).agg(
        fire_calls=("event_number", "count"),
        fire_resp_min=("rt_min", "mean"),
        fire_gt6m_pct=("rt_min", lambda s: float((s > 6.0).mean() * 100.0)),
    )
    hr = fire_hr.merge(med_hr, on="hour_ts", how="outer").sort_values("hour_ts")
    return {
        "city": "Cincinnati",
        "years": "2023-2025",
        "n_rows": int(len(df)),
        "med_calls_n": int(df["is_med"].sum()),
        "fire_calls_valid_rt": int(len(fire_valid)),
        "fire_resp_mean_min": float(fire_valid["rt_min"].mean()),
        "fire_gt6m_pct": float((fire_valid["rt_min"] > 6.0).mean() * 100.0),
    }, hr


def analyze_ct_cities() -> list[tuple[str, dict[str, Any], pd.DataFrame]]:
    cols = ["fire_department_name", "incident_type_code", "alarm_date_and_time", "arrival_date_and_time", "last_unit_cleared_date_and_time"]
    ct = pq.read_table(RAW / "ct" / "ct_4cities_2018_2022.parquet", columns=cols).to_pandas()
    ct["t0"] = pd.to_datetime(ct["alarm_date_and_time"], errors="coerce")
    ct["t1"] = pd.to_datetime(ct["arrival_date_and_time"], errors="coerce")
    ct["hour_ts"] = ct["t0"].dt.floor("1h")
    ct["rt_min"] = (ct["t1"] - ct["t0"]).dt.total_seconds() / 60.0
    code1 = ct["incident_type_code"].astype(str).str.strip().str[:1]
    ct["is_med"] = code1 == "3"
    ct["is_fire"] = code1.isin(["1", "2", "4", "5", "6", "7"])

    city_map = {
        "NEW HAVEN FIRE DEPARTMENT": "New Haven",
        "HARTFORD FIRE DEPARTMENT": "Hartford",
        "WATERBURY FIRE DEPARTMENT": "Waterbury",
        "CITY OF BRIDGEPORT FIRE DEPT": "Bridgeport",
    }
    out = []
    for raw_name, short_name in city_map.items():
        sub = ct[ct["fire_department_name"] == raw_name]
        med_hr = sub[sub["is_med"] & sub["hour_ts"].notna()].groupby("hour_ts", as_index=False).agg(med_calls=("t0", "count"))
        fv = sub[sub["is_fire"] & sub["hour_ts"].notna() & (sub["rt_min"] > 0.1) & (sub["rt_min"] < 30.0)].copy()
        fire_hr = fv.groupby("hour_ts", as_index=False).agg(
            fire_calls=("t0", "count"),
            fire_resp_min=("rt_min", "mean"),
            fire_gt6m_pct=("rt_min", lambda s: float((s > 6.0).mean() * 100.0)),
        )
        hr = fire_hr.merge(med_hr, on="hour_ts", how="outer").sort_values("hour_ts")
        meta = {
            "city": short_name,
            "years": "2018-2022",
            "n_rows": int(len(sub)),
            "med_calls_n": int(sub["is_med"].sum()),
            "fire_calls_valid_rt": int(len(fv)),
            "fire_resp_mean_min": float(fv["rt_min"].mean()),
            "fire_gt6m_pct": float((fv["rt_min"] > 6.0).mean() * 100.0),
        }
        out.append((short_name, meta, hr))
    return out


def analyze_edmonton() -> dict[str, Any]:
    cols = ["event_number", "dispatch_year", "dispatch_datetime", "event_duration_mins", "event_type_group", "equipment_assigned"]
    ed = pq.read_table(RAW / "edmonton" / "edmonton_fire_response_all.parquet", columns=cols).to_pandas()
    ed["dur_min"] = pd.to_numeric(ed["event_duration_mins"], errors="coerce")
    ed["dt"] = pd.to_datetime(ed["dispatch_datetime"], format="%Y/%m/%d %I:%M:%S %p", errors="coerce")
    ed["is_med"] = ed["event_type_group"] == "MD"
    ed["is_fire_alarm"] = ed["event_type_group"].isin(["FR", "AL", "HZ", "OF"])

    # Compute occupied fire-unit-hours by medical vs fire/alarm calls
    unit_cnt = ed["equipment_assigned"].astype(str).str.findall(r"\((\d+)\)").apply(lambda xs: sum(int(x) for x in xs) if xs else 1)
    ed["unit_hrs"] = (ed["dur_min"].clip(lower=1, upper=240) / 60.0) * unit_cnt

    ed_v = ed[ed["dt"].notna() & (ed["dur_min"] > 0) & (ed["dur_min"] <= 240)].copy()
    ed_v["hour_ts"] = ed_v["dt"].dt.floor("1h")
    med_hr = ed_v[ed_v["is_med"]].groupby("hour_ts", as_index=False).agg(med_calls=("event_number", "count"))
    fa_hr = ed_v[ed_v["is_fire_alarm"]].groupby("hour_ts", as_index=False).agg(fire_calls=("event_number", "count"), fire_dur_min=("dur_min", "mean"))
    hr = fa_hr.merge(med_hr, on="hour_ts", how="outer").sort_values("hour_ts")
    es_dur = run_13lag_event_study(hr, outcome_col="fire_dur_min", shock_col="med_calls")

    return {
        "city": "Edmonton",
        "years": f"{ed['dispatch_year'].min()}-{ed['dispatch_year'].max()}",
        "n_rows": int(len(ed)),
        "medical_share_pct": float(ed["is_med"].mean() * 100.0),
        "medical_unit_hours_share_pct": float(ed.loc[ed["is_med"], "unit_hrs"].sum() / max(ed["unit_hrs"].sum(), 1e-6) * 100.0),
        "medical_mean_dur_min": float(ed.loc[ed["is_med"] & (ed["dur_min"] <= 240), "dur_min"].mean()),
        "fire_alarm_mean_dur_min": float(ed.loc[ed["is_fire_alarm"] & (ed["dur_min"] <= 240), "dur_min"].mean()),
        "event_study_med_surge_to_fire_dur_min": es_dur,
    }


def analyze_lafd() -> dict[str, Any]:
    lafd_pq = RAW / "lafd" / "lafd_response_raw.parquet"
    if not lafd_pq.exists():
        return {"status": "pending_lafd_sync"}

    pf = pq.ParquetFile(lafd_pq)
    names = pf.schema.names
    total_rows = 0
    inc_type_counts: dict[str, int] = {}
    ppe_counts: dict[str, int] = {}
    gap_vals = []
    amb_rt_vals = []
    fire_rt_vals = []
    co_dispatch_inc = 0
    fire_first_inc = 0

    inc_col = next((c for c in names if "randomized" in c.lower() and "incident" in c.lower()), None)
    grp_col = next((c for c in names if "dispatch" in c.lower() and "code" in c.lower()), None)
    ppe_col = next((c for c in names if "ppe" in c.lower()), None)
    type_col = next((c for c in names if "unit type" in c.lower() or "unit_type" in c.lower()), None)
    create_col = next((c for c in names if "creation" in c.lower()), None)
    scene_col = next((c for c in names if "on scene" in c.lower() or "on_scene" in c.lower()), None)

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        total_rows += len(df)
        if grp_col:
            for k, v in df[grp_col].value_counts().items():
                inc_type_counts[str(k)] = inc_type_counts.get(str(k), 0) + int(v)
        if ppe_col:
            for k, v in df[ppe_col].value_counts().items():
                ppe_counts[str(k)] = ppe_counts.get(str(k), 0) + int(v)
        if inc_col and type_col and scene_col:
            use_cols = [c for c in [inc_col, type_col, scene_col, create_col] if c]
            sub = df[use_cols].copy()
            sub = sub[sub[scene_col].astype(str).str.len() >= 7]
            if len(sub) > 0:
                td_scene = pd.to_timedelta(sub[scene_col].astype(str).str.slice(0, 15), errors="coerce").dt.total_seconds()
                sub = sub.assign(sec=td_scene).dropna(subset=["sec"])
                ut = sub[type_col].astype(str).str.upper()
                is_amb = ut.str.startswith("RA") | ut.str.contains("RESCUE AMBULANCE|PARAMEDIC AMBULANCE|\\bAMBU", regex=True)
                is_fire = (~is_amb) & (ut.str.startswith("E ") | ut.str.startswith("E-") | ut.str.startswith("T ") | ut.str.startswith("LF") | ut.str.contains("ENGINE|TRUCK|LIGHT FORCE", regex=True))
                sub = sub.assign(is_amb=is_amb, is_fire=is_fire)
                if create_col:
                    td_cr = pd.to_timedelta(sub[create_col].astype(str).str.slice(0, 15), errors="coerce").dt.total_seconds()
                    rt = (sub["sec"] - td_cr) / 60.0
                    rt = np.where(rt < -720.0, rt + 1440.0, np.where(rt > 720.0, rt - 1440.0, rt))
                    valid_rt = (rt > 0.2) & (rt < 30.0)
                    if len(amb_rt_vals) < 100 and np.any(is_amb & valid_rt):
                        amb_rt_vals.append(rt[is_amb & valid_rt][:5000])
                    if len(fire_rt_vals) < 100 and np.any(is_fire & valid_rt):
                        fire_rt_vals.append(rt[is_fire & valid_rt][:5000])
                amb_m = sub[sub["is_amb"]].groupby(inc_col)["sec"].min()
                fir_m = sub[sub["is_fire"]].groupby(inc_col)["sec"].min()
                both = pd.concat([fir_m.rename("f"), amb_m.rename("a")], axis=1).dropna()
                if len(both) > 0:
                    diff = (both["a"] - both["f"]) / 60.0
                    diff = np.where(diff < -720.0, diff + 1440.0, np.where(diff > 720.0, diff - 1440.0, diff))
                    valid = diff[(diff >= -20.0) & (diff <= 60.0)]
                    co_dispatch_inc += len(valid)
                    fire_first_inc += int(np.sum(valid > 0.5))
                    if len(gap_vals) < 200 and len(valid) > 0:
                        gap_vals.append(valid[: min(len(valid), 5000)])
    all_gaps = np.concatenate(gap_vals) if gap_vals else np.array([0.0])
    all_amb_rt = np.concatenate(amb_rt_vals) if amb_rt_vals else np.array([0.0])
    all_fire_rt = np.concatenate(fire_rt_vals) if fire_rt_vals else np.array([0.0])
    return {
        "city": "Los Angeles (LAFD)",
        "status": "complete",
        "n_unit_rows": int(total_rows),
        "schema_cols": names,
        "co_dispatch_paired_incidents": int(co_dispatch_inc),
        "fire_arrives_first_pct": float(100.0 * fire_first_inc / max(1, co_dispatch_inc)),
        "amb_minus_fire_gap_mean_min": float(np.mean(all_gaps)),
        "amb_minus_fire_gap_p50_min": float(np.median(all_gaps)),
        "amb_minus_fire_gap_p90_min": float(np.quantile(all_gaps, 0.90)),
        "amb_resp_sample_mean_min": float(np.mean(all_amb_rt)),
        "fire_resp_sample_mean_min": float(np.mean(all_fire_rt)),
        "ppe_level_counts": ppe_counts,
        "dispatch_group_top10": dict(sorted(inc_type_counts.items(), key=lambda x: -x[1])[:10]),
    }


def _direct_2fe_shock(df_hr: pd.DataFrame, outcome_col: str, shock_col: str, ctrl_col: str = "fire_calls") -> dict[str, Any]:
    """Contemporaneous two-way FE OLS on non-missing hours (for sparse strict-fire subgroups)."""
    df = df_hr.sort_values("hour_ts").dropna(subset=[outcome_col]).copy()
    df[shock_col] = df[shock_col].fillna(0.0)
    df[ctrl_col] = df[ctrl_col].fillna(0.0)
    g1 = pd.factorize(df["hour_ts"].dt.hour * 7 + df["hour_ts"].dt.dayofweek)[0]
    g2 = pd.factorize(df["hour_ts"].dt.year * 12 + df["hour_ts"].dt.month)[0]
    days = (df["hour_ts"] - df["hour_ts"].min()).dt.days.to_numpy()
    shock_res = twoway_demean(df[[shock_col]].to_numpy(), g1, g2)[:, 0]
    shock_sd = float(np.std(shock_res))
    df["shock_z"] = df[shock_col] / max(shock_sd, 1e-6)
    M = twoway_demean(df[[outcome_col, "shock_z", ctrl_col]].to_numpy(), g1, g2)
    b, se, _ = ols_day_clustered(M[:, 0], M[:, 1:], days)
    t_v = float(b[0] / max(se[0], 1e-16))
    p_v = float(2.0 * (1.0 - stats.norm.cdf(abs(t_v))))
    return {"beta": float(b[0]), "se": float(se[0]), "t": t_v, "p": p_v, "n_hours": int(len(df)), "shock_1sd_units": shock_sd}


def analyze_strict_fire_subgroups_and_clock_spec() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run strict fire / structure-fire / ENGINE+TRUCK subgroup checks and export 8-city clock/filter specs."""
    sub_rows: list[dict[str, Any]] = []

    # 1. San Francisco (2022-2025) strict subgroups
    cols_sf = [
        "call_number", "unit_id", "call_type", "call_type_group",
        "received_dttm", "on_scene_dttm", "available_dttm", "unit_type",
    ]
    sf = pd.concat([pq.read_table(RAW / "sf" / f"sf_cad_{y}.parquet", columns=cols_sf).to_pandas() for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    for c in ("received_dttm", "on_scene_dttm", "available_dttm"):
        sf[c] = pd.to_datetime(sf[c], errors="coerce")
    sf["is_med"] = sf["call_type"].astype(str).str.contains("Medical", case=False, na=False)
    sf["is_supp"] = sf["unit_type"].isin(["ENGINE", "TRUCK", "CHIEF", "RESCUE SQUAD", "RESCUE CAPTAIN"])
    sf["is_et"] = sf["unit_type"].isin(["ENGINE", "TRUCK"])

    med_calls = sf[sf["is_med"] & sf["received_dttm"].notna()].drop_duplicates("call_number").copy()
    med_calls["hour_ts"] = med_calls["received_dttm"].dt.floor("1h")
    hr_med = med_calls.groupby("hour_ts", as_index=False).agg(med_calls=("call_number", "count"))

    med_fire = sf[sf["is_med"] & sf["is_supp"] & sf["on_scene_dttm"].notna() & sf["available_dttm"].notna()].copy()
    med_fire["lock_min"] = (med_fire["available_dttm"] - med_fire["on_scene_dttm"]).dt.total_seconds() / 60.0
    med_fire = med_fire[(med_fire["lock_min"] > 0.5) & (med_fire["lock_min"] <= 180.0)]
    med_fire["hour_ts"] = med_fire["received_dttm"].dt.floor("1h")
    hr_fr = med_fire.groupby("hour_ts", as_index=False).agg(fr_unit_hr=("lock_min", lambda s: float(s.sum() / 60.0)))

    sf_masks = [
        ("SF_NonMed_EngineTruck", (~sf["is_med"]) & sf["is_et"], "Non-medical calls, ENGINE/TRUCK only"),
        ("SF_Strict_FireGroup_ET", (~sf["is_med"]) & sf["is_et"] & ((sf["call_type_group"] == "Fire") | sf["call_type"].isin(["Structure Fire / Smoke in Building", "Outside Fire"])), "Fire group + Structure/Outside Fire, ENGINE/TRUCK"),
        ("SF_Strict_StructureFire_ET", (~sf["is_med"]) & sf["is_et"] & (sf["call_type"] == "Structure Fire / Smoke in Building"), "Structure Fire / Smoke in Building, ENGINE/TRUCK"),
    ]
    for label, mask, desc in sf_masks:
        fc = sf[mask & sf["received_dttm"].notna() & sf["on_scene_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number").copy()
        fc["rt"] = (fc["on_scene_dttm"] - fc["received_dttm"]).dt.total_seconds() / 60.0
        fc = fc[(fc["rt"] > 0.2) & (fc["rt"] <= 30.0)].copy()
        fc["hour_ts"] = fc["received_dttm"].dt.floor("1h")
        hr_f = fc.groupby("hour_ts", as_index=False).agg(
            fire_calls=("call_number", "count"),
            fire_resp_min=("rt", "mean"),
            fire_gt6m_pct=("rt", lambda s: float((s > 6.0).mean() * 100.0)),
        )
        hr_m = hr_f.merge(hr_med, on="hour_ts", how="outer").merge(hr_fr, on="hour_ts", how="left").sort_values("hour_ts")
        hr_m["g1"] = pd.factorize(hr_m["hour_ts"].dt.hour * 7 + hr_m["hour_ts"].dt.dayofweek)[0]
        hr_m["g2"] = pd.factorize(hr_m["hour_ts"].dt.year * 12 + hr_m["hour_ts"].dt.month)[0]
        hr_m["day_id"] = (hr_m["hour_ts"] - hr_m["hour_ts"].min()).dt.days
        sub_l3 = hr_m.dropna(subset=["fire_gt6m_pct", "fire_resp_min", "fr_unit_hr", "fire_calls"]).copy()
        l3_gt6 = ols_link(sub_l3, "fire_gt6m_pct", ["fr_unit_hr", "fire_calls"])
        l3_rt = ols_link(sub_l3, "fire_resp_min", ["fr_unit_hr", "fire_calls"])
        es_g = run_13lag_event_study(hr_m, outcome_col="fire_gt6m_pct", shock_col="med_calls")
        es_r = run_13lag_event_study(hr_m, outcome_col="fire_resp_min", shock_col="med_calls")
        sub_rows.append({
            "subgroup": label, "city": "San Francisco", "filter_desc": desc,
            "n_calls": int(len(fc)), "n_hours_es": int(es_g["n_hours"]),
            "mean_rt_min": float(fc["rt"].mean()), "gt6m_pct": float((fc["rt"] > 6.0).mean() * 100.0),
            "shock_col": "med_calls (+1 SD) / Link3 FR unit-hr",
            "es_lag0_gt6m_pp": float(es_g["lag0"]["beta"]), "es_lag0_gt6m_se": float(es_g["lag0"]["se"]),
            "es_lag0_gt6m_p": float(es_g["lag0"]["p"]), "es_pretrend_p": float(es_g["pretrend_p"]),
            "es_lag0_rt_min": float(es_r["lag0"]["beta"]), "es_lag0_rt_se": float(es_r["lag0"]["se"]),
            "link3_gt6m_beta": float(l3_gt6["beta"]), "link3_gt6m_se": float(l3_gt6["se"]), "link3_gt6m_p": float(l3_gt6["p"]),
            "link3_rt_beta": float(l3_rt["beta"]), "link3_rt_p": float(l3_rt["p"]),
        })

    # 2. Cincinnati strict fire (excluding ALARM/SERV/DETAIL/INFO/LOCK/TREE/WATER)
    cols_cin = ["event_number", "create_time_incident", "arrival_time_primary_unit", "incident_type_id"]
    cin = pd.concat([pq.read_table(RAW / "cincinnati" / f"cincinnati_cad_{y}.parquet", columns=cols_cin).to_pandas() for y in (2023, 2024, 2025)], ignore_index=True).drop_duplicates("event_number")
    t0c = pd.to_datetime(cin["create_time_incident"], errors="coerce")
    t1c = pd.to_datetime(cin["arrival_time_primary_unit"], errors="coerce")
    cin["hour_ts"] = t0c.dt.floor("1h")
    cin["rt"] = (t1c - t0c).dt.total_seconds() / 60.0
    tid = cin["incident_type_id"].fillna("").astype(str).str.upper()
    fire_kw_all = "FIRE|ALARM|FALARM|SMOKE|ODOR|GAS|HAZ|WIRE|POLE|RESC|ELEV|LOCK|WATER|INFO|EXPLOS|APPL|TREE|BURN|ARC|SERV|DETAIL|BRUSH|TRASH|VEH|STRU"
    med_kw = "^EMS$|MEDICAL|SICK|FALL|LIFT|BREATH|CHEST|PERDWN|FAINT|SEIZ|STROKE|CARD|ABDOM|BLEED|OVERD|OD|TRAUMA|UNCON|DIAB|ALLERG|ASSLT|PSYCH|STAB|SHOT|OB|PREG|BURN|INJ|HEART|CHOKE|HEAD|BACK|EYE|PEDS|SYNCOPE|HEAT|COLD"
    cin_med = cin[tid.str.contains(med_kw, regex=True) & (~tid.str.contains(fire_kw_all, regex=True)) & cin["hour_ts"].notna()].groupby("hour_ts", as_index=False).agg(med_calls=("event_number", "count"))
    cin_strict = cin[tid.str.contains("FIRE|STRU|SMOKE|BRUSH|TRASH|VEH|BURN|EXPLOS", regex=True) & (~tid.str.contains("ALARM|FALARM|SERV|DETAIL|INFO|LOCK|TREE|WATER", regex=True)) & cin["hour_ts"].notna() & (cin["rt"] > 0.2) & (cin["rt"] < 30.0)].copy()
    hr_cs = cin_strict.groupby("hour_ts", as_index=False).agg(fire_calls=("event_number", "count"), fire_resp_min=("rt", "mean"), fire_gt6m_pct=("rt", lambda s: float((s > 6.0).mean() * 100.0)))
    hr_cin_m = hr_cs.merge(cin_med, on="hour_ts", how="outer").sort_values("hour_ts")
    res_cg = run_13lag_event_study(hr_cin_m, outcome_col="fire_gt6m_pct", shock_col="med_calls") if len(hr_cs) >= 500 else _direct_2fe_shock(hr_cin_m, "fire_gt6m_pct", "med_calls")
    res_cr = run_13lag_event_study(hr_cin_m, outcome_col="fire_resp_min", shock_col="med_calls") if len(hr_cs) >= 500 else _direct_2fe_shock(hr_cin_m, "fire_resp_min", "med_calls")
    sub_rows.append({
        "subgroup": "Cincinnati_Strict_Fire", "city": "Cincinnati", "filter_desc": "FIRE/STRU/SMOKE/BRUSH/VEH/BURN excl. ALARM/SERV/TREE",
        "n_calls": int(len(cin_strict)), "n_hours_es": int(res_cg["n_hours"]),
        "mean_rt_min": float(cin_strict["rt"].mean()), "gt6m_pct": float((cin_strict["rt"] > 6.0).mean() * 100.0),
        "shock_col": "med_calls (+1 SD)",
        "es_lag0_gt6m_pp": float(res_cg["lag0"]["beta"] if "lag0" in res_cg else res_cg["beta"]),
        "es_lag0_gt6m_se": float(res_cg["lag0"]["se"] if "lag0" in res_cg else res_cg["se"]),
        "es_lag0_gt6m_p": float(res_cg["lag0"]["p"] if "lag0" in res_cg else res_cg["p"]),
        "es_pretrend_p": float(res_cg.get("pretrend_p", np.nan)),
        "es_lag0_rt_min": float(res_cr["lag0"]["beta"] if "lag0" in res_cr else res_cr["beta"]),
        "es_lag0_rt_se": float(res_cr["lag0"]["se"] if "lag0" in res_cr else res_cr["se"]),
        "link3_gt6m_beta": np.nan, "link3_gt6m_se": np.nan, "link3_gt6m_p": np.nan, "link3_rt_beta": np.nan, "link3_rt_p": np.nan,
    })

    # 3. CT 4-City Pooled Strict NFIRS-100 Fire (incident_type_code starts with '1')
    ct = pd.read_parquet(RAW / "ct" / "ct_4cities_2018_2022.parquet", columns=["fire_department_name", "incident_type_code", "alarm_date_and_time", "arrival_date_and_time"])
    ct["t0"] = pd.to_datetime(ct["alarm_date_and_time"], errors="coerce")
    ct["t1"] = pd.to_datetime(ct["arrival_date_and_time"], errors="coerce")
    ct["hour_ts"] = ct["t0"].dt.floor("1h")
    ct["rt"] = (ct["t1"] - ct["t0"]).dt.total_seconds() / 60.0
    c1 = ct["incident_type_code"].astype(str).str.strip().str[:1]
    ct["is_med"] = c1 == "3"
    ct["is_nfirs1"] = c1 == "1"
    city_map = {"NEW HAVEN FIRE DEPARTMENT": "New Haven", "HARTFORD FIRE DEPARTMENT": "Hartford", "WATERBURY FIRE DEPARTMENT": "Waterbury", "CITY OF BRIDGEPORT FIRE DEPT": "Bridgeport"}
    pooled_frames = []
    n_ct_calls = 0
    ct_rts = []
    for raw_name, short_name in city_map.items():
        sub = ct[ct["fire_department_name"] == raw_name]
        mh = sub[sub["is_med"] & sub["hour_ts"].notna()].groupby("hour_ts", as_index=False).agg(med_calls=("t0", "count"))
        fv = sub[sub["is_nfirs1"] & sub["hour_ts"].notna() & (sub["rt"] > 0.1) & (sub["rt"] < 30.0)].copy()
        n_ct_calls += len(fv)
        ct_rts.append(fv["rt"].to_numpy())
        fh = fv.groupby("hour_ts", as_index=False).agg(fire_calls=("t0", "count"), fire_resp_min=("rt", "mean"), fire_gt6m_pct=("rt", lambda s: float((s > 6.0).mean() * 100.0)))
        hr_c = fh.merge(mh, on="hour_ts", how="inner").dropna(subset=["fire_gt6m_pct", "fire_resp_min"])
        hr_c["city"] = short_name
        # City-specific +1 SD residual medical surge
        g1c = pd.factorize(hr_c["hour_ts"].dt.hour * 7 + hr_c["hour_ts"].dt.dayofweek)[0]
        g2c = pd.factorize(hr_c["hour_ts"].dt.year * 12 + hr_c["hour_ts"].dt.month)[0]
        all_mh = mh.copy()
        mg1 = pd.factorize(all_mh["hour_ts"].dt.hour * 7 + all_mh["hour_ts"].dt.dayofweek)[0]
        mg2 = pd.factorize(all_mh["hour_ts"].dt.year * 12 + all_mh["hour_ts"].dt.month)[0]
        msd = float(np.std(twoway_demean(all_mh[["med_calls"]].to_numpy(), mg1, mg2)[:, 0]))
        hr_c["shock_z"] = hr_c["med_calls"] / max(msd, 1e-6)
        hr_c["g1"] = g1c
        hr_c["g2"] = g2c
        hr_c["day_key"] = hr_c["city"] + "_" + hr_c["hour_ts"].dt.strftime("%Y-%m-%d")
        pooled_frames.append(hr_c)
    ct_pool = pd.concat(pooled_frames, ignore_index=True)
    cg1 = pd.factorize(ct_pool["city"] + "_" + ct_pool["g1"].astype(str))[0]
    cg2 = pd.factorize(ct_pool["city"] + "_" + ct_pool["g2"].astype(str))[0]
    cdays = pd.factorize(ct_pool["day_key"])[0]
    Mp_g = twoway_demean(ct_pool[["fire_gt6m_pct", "shock_z", "fire_calls"]].to_numpy(), cg1, cg2)
    bp_g, sep_g, _ = ols_day_clustered(Mp_g[:, 0], Mp_g[:, 1:], cdays)
    Mp_r = twoway_demean(ct_pool[["fire_resp_min", "shock_z", "fire_calls"]].to_numpy(), cg1, cg2)
    bp_r, sep_r, _ = ols_day_clustered(Mp_r[:, 0], Mp_r[:, 1:], cdays)
    all_ct_rt = np.concatenate(ct_rts)
    sub_rows.append({
        "subgroup": "CT_4Cities_Pooled_NFIRS_100", "city": "CT 4 Cities (Pooled)", "filter_desc": "NFIRS Series 100 actual fires (incident_type_code 1xx), city x FE",
        "n_calls": int(n_ct_calls), "n_hours_es": int(len(ct_pool)),
        "mean_rt_min": float(np.mean(all_ct_rt)), "gt6m_pct": float(np.mean(all_ct_rt > 6.0) * 100.0),
        "shock_col": "med_calls (+1 SD within-city)",
        "es_lag0_gt6m_pp": float(bp_g[0]), "es_lag0_gt6m_se": float(sep_g[0]),
        "es_lag0_gt6m_p": float(2.0 * (1.0 - stats.norm.cdf(abs(bp_g[0] / sep_g[0])))),
        "es_pretrend_p": np.nan,
        "es_lag0_rt_min": float(bp_r[0]), "es_lag0_rt_se": float(sep_r[0]),
        "link3_gt6m_beta": np.nan, "link3_gt6m_se": np.nan, "link3_gt6m_p": np.nan, "link3_rt_beta": np.nan, "link3_rt_p": np.nan,
    })

    clock_specs = [
        {"city": "San Francisco", "years": "2022-2025", "raw_rows": 1429172, "response_clock": "received_dttm -> on_scene_dttm", "busy_clock": "dispatch_dttm -> available_dttm", "fire_filter": "Non-medical CAD calls (~call_type contains Medical), suppression units (ENGINE/TRUCK/CHIEF/RESCUE SQUAD/RESCUE CAPTAIN); ENGINE/TRUCK subgroup in sensitivity", "medical_filter": "call_type contains Medical; ambulance units MEDIC/PRIVATE/BLS"},
        {"city": "Los Angeles (LAFD)", "years": "2018-2025", "raw_rows": 9218156, "response_clock": "Incident Creation Time -> On Scene Time", "busy_clock": "N/A (timestamps mod 24h)", "fire_filter": "Non-ambulance suppression units (E/T/LF/ENGINE/TRUCK/LIGHT FORCE) matched to paired incidents", "medical_filter": "Rescue/Paramedic Ambulance (RA/AMBU)"},
        {"city": "Cincinnati", "years": "2023-2025", "raw_rows": 291177, "response_clock": "create_time_incident -> arrival_time_primary_unit", "busy_clock": "dispatch_time_primary_unit -> closed_time_incident (incident proxy; no unit_id)", "fire_filter": "Non-medical fire-service dispatch codes (FIRE/ALARM/SMOKE/GAS/HAZ/RESC/SERV); strict fire subgroup excludes ALARM/SERV/INFO/TREE", "medical_filter": "EMS/medical dispatch codes excluding fire/alarm"},
        {"city": "New Haven", "years": "2018-2022", "raw_rows": 125602, "response_clock": "alarm_date_and_time -> arrival_date_and_time", "busy_clock": "alarm_date_and_time -> last_unit_cleared_date_and_time", "fire_filter": "NFIRS Series 1,2,4,5,6,7 (all non-medical fire-service dispatches); Series 1xx sensitivity tested", "medical_filter": "NFIRS Series 3xx (Rescue & EMS)"},
        {"city": "Hartford", "years": "2018-2022", "raw_rows": 118493, "response_clock": "alarm_date_and_time -> arrival_date_and_time", "busy_clock": "alarm_date_and_time -> last_unit_cleared_date_and_time", "fire_filter": "NFIRS Series 1,2,4,5,6,7; Series 1xx sensitivity tested", "medical_filter": "NFIRS Series 3xx (Rescue & EMS)"},
        {"city": "Waterbury", "years": "2018-2022", "raw_rows": 98297, "response_clock": "alarm_date_and_time -> arrival_date_and_time", "busy_clock": "alarm_date_and_time -> last_unit_cleared_date_and_time", "fire_filter": "NFIRS Series 1,2,4,5,6,7; Series 1xx sensitivity tested", "medical_filter": "NFIRS Series 3xx (Rescue & EMS)"},
        {"city": "Bridgeport", "years": "2018-2022", "raw_rows": 65773, "response_clock": "alarm_date_and_time -> arrival_date_and_time", "busy_clock": "alarm_date_and_time -> last_unit_cleared_date_and_time", "fire_filter": "NFIRS Series 1,2,4,5,6,7; Series 1xx sensitivity tested", "medical_filter": "NFIRS Series 3xx (Rescue & EMS)"},
        {"city": "Edmonton", "years": "2011-2026", "raw_rows": 976232, "response_clock": "N/A (duration benchmark)", "busy_clock": "event_duration_mins (dispatch_datetime)", "fire_filter": "event_type_group in {FR, AL, HZ, OF}", "medical_filter": "event_type_group == MD"},
    ]
    pd.DataFrame(sub_rows).to_csv(RESULTS / "step2_strict_fire_subgroups.csv", index=False)
    pd.DataFrame(clock_specs).to_csv(RESULTS / "step2_city_clock_and_filter_spec.csv", index=False)
    return sub_rows, clock_specs


def main():
    print("[STEP 2.1] Analyzing San Francisco 4-year 3-tier causal chain...", flush=True)
    sf_meta, sf_hr = analyze_sf_3tier()
    print(f"  SF ED offload mean={sf_meta['ed_offload_mean_min']:.2f}m, p90={sf_meta['ed_offload_p90_min']:.2f}m, call-level gap->lock slope={sf_meta['call_level_lockin_slope_min_per_min']:.4f} (r={sf_meta['call_level_lockin_r']:.3f})")
    print(f"  SF Link1 ED->Amb t={sf_meta['link1_ed_uhr_to_amb_rt_min']['t']:.2f}, Link2 ED->FR t={sf_meta['link2_ed_uhr_to_fr_uhr']['t']:.2f}, Link3 FR->gt6m t={sf_meta['link3_fr_uhr_to_fire_gt6m_pp']['t']:.2f}")

    print("[STEP 2.2] Analyzing Cincinnati & 4 Connecticut cities...", flush=True)
    cinc_meta, cinc_hr = analyze_cincinnati()
    ct_list = analyze_ct_cities()

    cities_hr = [("San Francisco", sf_meta, sf_hr), ("Cincinnati", cinc_meta, cinc_hr)] + ct_list
    es_gt6_items, es_resp_items = [], []
    city_results = {}
    for cname, cmeta, chr_df in cities_hr:
        es_gt6 = run_13lag_event_study(chr_df, outcome_col="fire_gt6m_pct", shock_col="med_calls")
        es_resp = run_13lag_event_study(chr_df, outcome_col="fire_resp_min", shock_col="med_calls")
        city_results[cname] = {**cmeta, "event_study_gt6m_pp": es_gt6, "event_study_resp_min": es_resp}
        es_gt6_items.append({"city": cname, **es_gt6["lag0"]})
        es_resp_items.append({"city": cname, **es_resp["lag0"]})
        print(f"  {cname}: lag0 fire_gt6m={es_gt6['lag0']['beta']:+.3f}pp (SE={es_gt6['lag0']['se']:.3f}, p={es_gt6['lag0']['p']:.2e}), pretrend_p={es_gt6['pretrend_p']:.3f}", flush=True)

    meta_gt6 = dersimonian_laird_meta(es_gt6_items)
    meta_resp = dersimonian_laird_meta(es_resp_items)
    print(f"  [6-CITY META] RE gt6m={meta_gt6['beta_re']:+.4f} pp (95% CI [{meta_gt6['ci95_low']:+.4f}, {meta_gt6['ci95_high']:+.4f}], p={meta_gt6['p']:.2e}, I2={meta_gt6['I2_pct']:.1f}%)", flush=True)

    # Pooled lag-by-lag meta-analysis curve (-6..+6)
    pooled_lags_gt6 = {}
    pooled_lags_resp = {}
    for k in LAGS_ALL:
        ks = str(k)
        if k == -1:
            pooled_lags_gt6[ks] = {"beta_re": 0.0, "se_re": 0.0}
            pooled_lags_resp[ks] = {"beta_re": 0.0, "se_re": 0.0}
        else:
            pooled_lags_gt6[ks] = dersimonian_laird_meta([{"city": cn, **city_results[cn]["event_study_gt6m_pp"]["lags"][ks]} for cn in city_results])
            pooled_lags_resp[ks] = dersimonian_laird_meta([{"city": cn, **city_results[cn]["event_study_resp_min"]["lags"][ks]} for cn in city_results])

    print("[STEP 2.3] Analyzing Edmonton international & LAFD co-dispatch...", flush=True)
    edmonton_res = analyze_edmonton()
    lafd_res = analyze_lafd()
    print(f"  Edmonton med share={edmonton_res['medical_share_pct']:.1f}%, med_unit_hrs={edmonton_res['medical_unit_hours_share_pct']:.1f}%, lag0 dur={edmonton_res['event_study_med_surge_to_fire_dur_min']['lag0']['beta']:+.3f}m", flush=True)
    print(f"  LAFD status: {lafd_res.get('status')}", flush=True)

    print("[STEP 2.4] Running strict-fire / ENGINE+TRUCK subgroup checks & city clock spec export...", flush=True)
    strict_subgroups, city_clock_specs = analyze_strict_fire_subgroups_and_clock_spec()
    for sr in strict_subgroups:
        print(f"  [{sr['subgroup']}] n={sr['n_calls']}, lag0/direct gt6m={sr['es_lag0_gt6m_pp']:+.3f}pp (SE={sr['es_lag0_gt6m_se']:.3f}, P={sr['es_lag0_gt6m_p']:.3e}), Link3={sr['link3_gt6m_beta']}", flush=True)

    out = {
        "sf_3tier_chain": sf_meta,
        "dated_6city_results": city_results,
        "meta_analysis_6city": {
            "lag0_fire_gt6m_pp": meta_gt6,
            "lag0_fire_resp_min": meta_resp,
            "event_study_curve_gt6m_pp": pooled_lags_gt6,
            "event_study_curve_resp_min": pooled_lags_resp,
        },
        "edmonton_international": edmonton_res,
        "lafd_codispatch_audit": lafd_res,
        "strict_fire_subgroups": strict_subgroups,
        "city_clock_and_filter_specs": city_clock_specs,
    }
    (RESULTS / "step2_causality_summary.json").write_text(json.dumps(out, indent=2))
    print("[DONE] Saved results/step2_causality_summary.json", flush=True)


if __name__ == "__main__":
    main()
