#!/usr/bin/env python3
"""Independent empirical verification and analyses for:
'Cascading delays across coupled hospital, ambulance, and urban fire networks'.

Runs single-threaded, read-only on raw CAD archives placed under data/raw/:
  A1. San Francisco unit-level next-alarm conflict:
      - Primary cohort: 2022-2023 defines usual first-due engine -> test on 2024-2025
      - Reverse-time independent cohort replication: 2024-2025 defines -> test on 2022-2023
      - Year-by-year (2022, 2023, 2024, 2025), district x year-month FEs,
        2-min lag offset, engine+truck, strict fire, structure fire
      - Two-way (calendar day + station district) Cameron-Gelbach-Miller clustering
      - Complete 4-to-12-min exceedance profile (pre, post, pre-post, 1h-earlier placebo)
  A2. San Francisco accompanying-unit early-release check across arrival-gap brackets
  A3. San Francisco pre-alarm ambulance hospital turnaround stock check (day & two-way SEs)
  A4. Full-file midnight-safe Los Angeles co-dispatch arrival-gap audit (all 9,218,156 rows)
  A5. Six-city COMPLETE 13-lag distributed-lag association (all 13 lags estimated, NO omitted -1)
      with calendar-day (~24-h block) clustering + ERA5 weather & US federal holiday controls
      + Edmonton event-duration benchmark
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import stats

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ORIG_ROOT = Path(__file__).resolve().parents[1]
RAW = ORIG_ROOT / "data" / "raw"
sys.path.insert(0, str(ORIG_ROOT / "scripts"))

OUT = ORIG_ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

import step2_3tier_causality as s2  # noqa: E402

WEATHER_COLS = ["temp_max", "temp_min", "precip_mm", "rain_day", "wind_max", "is_holiday"]


def seconds(s: pd.Series) -> np.ndarray:
    return s.to_numpy(dtype="datetime64[s]").astype("int64")


def n_recent(events: np.ndarray, query: np.ndarray, window: int = 3600) -> np.ndarray:
    e = np.sort(events)
    return np.searchsorted(e, query) - np.searchsorted(e, query - window)


def n_busy(start: np.ndarray, end: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.sort(start), q) - np.searchsorted(np.sort(end), q)


def demean_multi(arr: np.ndarray, fe_cols: list[pd.Series], tol: float = 1e-8, max_iter: int = 250) -> np.ndarray:
    z = np.array(arr, dtype=np.float64, copy=True)
    gg = [pd.factorize(g)[0] for g in fe_cols]
    for g in gg:
        assert g.min() >= 0
    counts = [np.bincount(g).astype(np.float64)[:, None] for g in gg]
    for _ in range(max_iter):
        prev = z.copy()
        for g, cnt in zip(gg, counts):
            s = np.zeros((len(cnt), z.shape[1]), dtype=np.float64)
            np.add.at(s, g, z)
            z -= (s / cnt)[g]
        if float(np.max(np.abs(z - prev))) < tol:
            break
    return z


def ols_cov_clustered(y: np.ndarray, X: np.ndarray, cl_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X + 1e-10 * np.eye(p))
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    _, inv = np.unique(cl_ids, return_inverse=True)
    G = int(inv.max()) + 1
    scores = X * resid[:, None]
    cs = np.zeros((G, p), dtype=np.float64)
    np.add.at(cs, inv, scores)
    meat = cs.T @ cs
    dof = (G / max(1, G - 1)) * ((n - 1) / max(1, n - p))
    V = dof * (XtX_inv @ meat @ XtX_inv)
    return beta, V


def ols_twoway_clustered(y: np.ndarray, X: np.ndarray, cl1: np.ndarray, cl2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return beta, one-way cl1 covariance, and two-way CGM (cl1 + cl2 - cl1xcl2) covariance (PSD-floored)."""
    beta, V1 = ols_cov_clustered(y, X, cl1)
    _, V2 = ols_cov_clustered(y, X, cl2)
    pair = cl1.astype(np.int64) * 100000 + cl2.astype(np.int64)
    _, V12 = ols_cov_clustered(y, X, pair)
    Vtw = V1 + V2 - V12
    # Eigenvalue floor for PSD guarantee (Cameron-Gelbach-Miller)
    vals, vecs = np.linalg.eigh(0.5 * (Vtw + Vtw.T))
    vals = np.maximum(vals, 0.0)
    Vtw = vecs @ np.diag(vals) @ vecs.T
    return beta, V1, Vtw


def load_sf() -> pd.DataFrame:
    cols = (
        "call_number unit_id unit_type call_type call_type_group "
        "station_area received_dttm dispatch_dttm on_scene_dttm available_dttm hospital_dttm"
    ).split()
    sf = pd.concat(
        [pd.read_parquet(RAW / f"sf/sf_cad_{yr}.parquet", columns=cols, use_threads=False) for yr in range(2022, 2026)],
        ignore_index=True,
    )
    for c in ("received_dttm", "dispatch_dttm", "on_scene_dttm", "available_dttm", "hospital_dttm"):
        sf[c] = pd.to_datetime(sf[c], errors="coerce")
    sf["med"] = sf["call_type"].astype(str).str.contains("Medical", case=False, na=False)
    sf["ambulance"] = sf["unit_type"].isin(["MEDIC", "PRIVATE", "BLS"])
    sf["fire"] = sf["unit_type"].isin(["ENGINE", "TRUCK", "CHIEF", "RESCUE SQUAD", "RESCUE CAPTAIN"])
    sf["eng"] = sf["unit_type"] == "ENGINE"
    sf["rt"] = (sf["on_scene_dttm"] - sf["received_dttm"]).dt.total_seconds() / 60.0
    sf["lock"] = (sf["available_dttm"] - sf["on_scene_dttm"]).dt.total_seconds() / 60.0
    sf["turn"] = (sf["available_dttm"] - sf["hospital_dttm"]).dt.total_seconds() / 60.0
    return sf


def first_arr(sf: pd.DataFrame, mask: pd.Series, upper: float) -> pd.DataFrame:
    d = sf[mask & sf["on_scene_dttm"].notna() & sf["received_dttm"].notna()].sort_values("on_scene_dttm").drop_duplicates("call_number").copy()
    return d[(d["rt"] > 0.2) & (d["rt"] <= upper)].copy()


def build_scenes(sf: pd.DataFrame) -> pd.DataFrame:
    amb = first_arr(sf, sf["med"] & sf["ambulance"], 60.0)
    fire = sf[sf["fire"] & sf["med"] & (sf["lock"] > 0.5) & (sf["lock"] <= 180.0)].copy()
    return fire.merge(amb[["call_number", "on_scene_dttm"]].rename(columns={"on_scene_dttm": "A"}), how="left", on="call_number")


def _fit_panel(data: pd.DataFrame, ys: list[str], xs: list[str], fe_cols: list[str], exposures: list[str], cohort: str, spec: str) -> list[dict]:
    z = demean_multi(data[ys + xs].to_numpy(dtype=np.float64), [data[c] for c in fe_cols])
    k = len(ys)
    day_id = pd.factorize(data["day"])[0]
    area_id = pd.factorize(data["station_area"])[0]
    rows = []
    for l, v in enumerate(ys):
        b, V_day, V_tw = ols_twoway_clustered(z[:, l], z[:, k:], day_id, area_id)
        for j, name in enumerate(xs):
            if name not in exposures:
                continue
            se_d = float(math.sqrt(max(V_day[j, j], 0.0)))
            se_t = float(math.sqrt(max(V_tw[j, j], 0.0)))
            rows.append({
                "cohort": cohort, "spec": spec, "outcome": v, "exposure": name,
                "n": int(len(data)), "exposed": int(data[name].sum()),
                "b": float(b[j]),
                "se_day": se_d, "lo95_day": float(b[j] - 1.96 * se_d), "hi95_day": float(b[j] + 1.96 * se_d),
                "se_twoway": se_t, "lo95_twoway": float(b[j] - 1.96 * se_t), "hi95_twoway": float(b[j] + 1.96 * se_t),
            })
        if "pre" in xs and "post" in xs:
            j, k2 = xs.index("pre"), xs.index("post")
            diff = float(b[j] - b[k2])
            sd_d = float(math.sqrt(max(V_day[j, j] + V_day[k2, k2] - 2.0 * V_day[j, k2], 0.0)))
            sd_t = float(math.sqrt(max(V_tw[j, j] + V_tw[k2, k2] - 2.0 * V_tw[j, k2], 0.0)))
            rows.append({
                "cohort": cohort, "spec": spec, "outcome": v, "exposure": "pre_minus_post",
                "n": int(len(data)), "exposed": int(data["pre"].sum() + data["post"].sum()),
                "b": diff,
                "se_day": sd_d, "lo95_day": diff - 1.96 * sd_d, "hi95_day": diff + 1.96 * sd_d,
                "se_twoway": sd_t, "lo95_twoway": diff - 1.96 * sd_t, "hi95_twoway": diff + 1.96 * sd_t,
            })
    return rows


def _drop_singletons(df: pd.DataFrame, fe_cols: list[str]) -> pd.DataFrame:
    p = df.copy()
    while True:
        n0 = len(p)
        for v in fe_cols:
            p = p[p.groupby(v)["call_number"].transform("size") > 1]
        if len(p) == n0:
            break
    return p


def _prep_cohort(sf: pd.DataFrame, fm: pd.DataFrame, train_years: list[int], test_years: list[int], scope: str = "engine", offset: int = 0) -> pd.DataFrame:
    d_eng = first_arr(sf, (~sf["med"]) & sf["eng"], 30.0)
    d_eng = d_eng[d_eng["station_area"].notna() & d_eng["unit_id"].notna()].copy()
    d_eng["year"] = d_eng["received_dttm"].dt.year
    train = d_eng[d_eng["year"].isin(train_years)]
    freq = train.groupby(["station_area", "unit_id"]).size().rename("ct").reset_index()
    freq["total"] = freq.groupby("station_area")["ct"].transform("sum")
    top = freq[freq["total"] >= 100].sort_values(["ct", "unit_id"], ascending=[False, True]).drop_duplicates("station_area")
    top["share"] = top["ct"] / top["total"]

    if scope == "engine_truck":
        d_val = first_arr(sf, (~sf["med"]) & sf["unit_type"].isin(["ENGINE", "TRUCK"]), 30.0)
        d_val = d_val[d_val["station_area"].notna() & d_val["unit_id"].notna()].copy()
        d_val["year"] = d_val["received_dttm"].dt.year
    else:
        d_val = d_eng

    val = d_val[d_val["year"].isin(test_years)].merge(
        top[["station_area", "unit_id", "share"]].rename(columns={"unit_id": "usual"}), on="station_area"
    )
    val["other"] = 100.0 * (val["unit_id"] != val["usual"])
    val["secs"] = 60.0 * val["rt"]
    for thr in (4, 5, 6, 7, 8, 9, 10, 12):
        val[f"gt{thr}"] = 100.0 * (val["rt"] > thr)
    val["day"] = val["received_dttm"].dt.floor("D")
    val["hour"] = val["received_dttm"].dt.floor("h")
    val["type"] = val["call_type"].fillna("missing")
    val["strict"] = (val["call_type_group"] == "Fire") | val["call_type"].isin(["Structure Fire / Smoke in Building", "Outside Fire"])
    val["structure"] = val["call_type"] == "Structure Fire / Smoke in Building"
    val["area_month"] = val["station_area"].astype(str) + "-" + val["received_dttm"].dt.strftime("%Y-%m")
    for c in ("pre", "post", "other_med", "recent_med", "recent_fire", "earlier"):
        val[c] = 0

    med = sf[sf["med"] & sf["received_dttm"].notna()].drop_duplicates("call_number")
    nonmed = sf[(~sf["med"]) & sf["received_dttm"].notna()].drop_duplicates("call_number")

    for area, v in val.groupby("station_area"):
        u = v["usual"].iloc[0]
        e = fm[(fm["eng"]) & (fm["unit_id"] == u)]
        t = seconds(v["received_dttm"]) - offset
        fire_s = seconds(e["on_scene_dttm"])
        end_s = seconds(e["available_dttm"])
        amb_s = seconds(e["A"])
        matched = e["A"].notna().to_numpy()
        valid = matched & ((amb_s - fire_s) > -15 * 60) & ((amb_s - fire_s) < 60 * 60)
        pos = valid & (amb_s > fire_s)
        post_m = valid & (end_s > amb_s)
        active = n_busy(fire_s, end_s, t) > 0
        before = n_busy(fire_s[pos], np.minimum(end_s, amb_s)[pos], t) > 0
        after = n_busy(np.maximum(fire_s, amb_s)[post_m], end_s[post_m], t) > 0
        val.loc[v.index, "pre"] = before.astype(int)
        val.loc[v.index, "post"] = (after & ~before).astype(int)
        val.loc[v.index, "other_med"] = (active & ~before & ~after).astype(int)
        val.loc[v.index, "earlier"] = (n_busy(fire_s, end_s, t - 3600) > 0).astype(int)
        val.loc[v.index, "recent_med"] = n_recent(seconds(med.loc[med["station_area"] == area, "received_dttm"]), t)
        val.loc[v.index, "recent_fire"] = n_recent(seconds(nonmed.loc[nonmed["station_area"] == area, "received_dttm"]), t)
    val["any"] = val["pre"] + val["post"] + val["other_med"]
    return val


def run_a1_next_alarm(sf: pd.DataFrame, fm: pd.DataFrame) -> None:
    print("[A1] SF unit-level next-alarm conflict + reverse-time independent cohort replication...", flush=True)
    rows_main: list[dict] = []
    rows_cdf: list[dict] = []

    thr_ys = [f"gt{t}" for t in (4, 5, 6, 7, 8, 9, 10, 12)]

    for cname, tr, te in [("fwd_2024_2025", [2022, 2023], [2024, 2025]), ("rev_2022_2023", [2024, 2025], [2022, 2023])]:
        val = _prep_cohort(sf, fm, tr, te, scope="engine", offset=0)
        print(f"  {cname}: areas={val['station_area'].nunique()}, usual_units={val['usual'].nunique()}, raw_n={len(val)}, pre={int(val['pre'].sum())}, post={int(val['post'].sum())}", flush=True)

        # CDF profile across 4..12 min
        p_all = _drop_singletons(val, ["hour", "station_area", "type"])
        rows_cdf.extend(_fit_panel(p_all, thr_ys, ["pre", "post", "other_med", "earlier", "recent_med", "recent_fire"],
                                   ["hour", "station_area", "type"], ["pre", "post", "other_med", "earlier"], cname, "all"))
        # Main outcomes + specs
        specs = [
            ("all", val, ["hour", "station_area", "type"]),
            ("area_month", val, ["hour", "area_month", "type"]),
            ("strict", val[val["strict"]], ["hour", "station_area", "type"]),
            ("structure", val[val["structure"]], ["hour", "station_area", "type"]),
        ]
        for yr in te:
            specs.append((str(yr), val[val["year"] == yr], ["hour", "station_area", "type"]))
        for snm, sdf, fes in specs:
            p = _drop_singletons(sdf, fes)
            if len(p) < 300 or p["pre"].sum() < 10 or p["post"].sum() < 10:
                continue
            rows_main.extend(_fit_panel(p, ["gt6", "gt8", "secs", "other"],
                                        ["any", "earlier", "recent_med", "recent_fire"], fes, ["any", "earlier"], cname, snm))
            rows_main.extend(_fit_panel(p, ["gt6", "gt8", "secs", "other"],
                                        ["pre", "post", "other_med", "earlier", "recent_med", "recent_fire"],
                                        fes, ["pre", "post", "other_med", "earlier"], cname, snm))

        # Offset 120s and engine_truck checks
        val_off = _prep_cohort(sf, fm, tr, te, scope="engine", offset=120)
        p_off = _drop_singletons(val_off, ["hour", "station_area", "type"])
        rows_main.extend(_fit_panel(p_off, ["gt6", "gt8", "secs", "other"],
                                    ["pre", "post", "other_med", "earlier", "recent_med", "recent_fire"],
                                    ["hour", "station_area", "type"], ["pre", "post", "other_med", "earlier"], cname, "lag120s"))

        val_et = _prep_cohort(sf, fm, tr, te, scope="engine_truck", offset=0)
        p_et = _drop_singletons(val_et, ["hour", "station_area", "type"])
        rows_main.extend(_fit_panel(p_et, ["gt6", "gt8", "secs", "other"],
                                    ["pre", "post", "other_med", "earlier", "recent_med", "recent_fire"],
                                    ["hour", "station_area", "type"], ["pre", "post", "other_med", "earlier"], cname, "engine_truck"))

        # Summary means for reference
        g_stats = p_all.groupby(np.where(p_all["pre"] == 1, "pre", np.where(p_all["post"] == 1, "post", "unocc")))[["gt6", "gt8", "secs", "other"]].mean()
        print(f"  {cname} unadjusted means (n={len(p_all)}):\n{g_stats.round(2).to_string()}", flush=True)

    df_m = pd.DataFrame(rows_main)
    df_c = pd.DataFrame(rows_cdf)
    df_m.to_csv(OUT / "sf_next_alarm_full.csv", index=False)
    df_c.to_csv(OUT / "sf_next_alarm_cdf.csv", index=False)
    # Key printout
    sub = df_m[(df_m["spec"].isin(["all", "area_month", "lag120s", "engine_truck", "2022", "2023", "2024", "2025"]))
               & (df_m["outcome"].isin(["gt6", "secs", "other"]))
               & (df_m["exposure"] == "pre_minus_post")]
    print(sub[["cohort", "spec", "outcome", "n", "exposed", "b", "lo95_day", "hi95_day", "lo95_twoway", "hi95_twoway"]].round(2).to_string(index=False), flush=True)


def run_a2_early_release_allunits(sf: pd.DataFrame, fm: pd.DataFrame) -> None:
    print("[A2] SF accompanying-unit early-release check...", flush=True)
    # For each medical call with a valid first fire-ambulance pair, track ALL fire units on same call_number
    p = fm.sort_values("on_scene_dttm").drop_duplicates("call_number").copy()
    p["gap"] = (p["A"] - p["on_scene_dttm"]).dt.total_seconds() / 60.0
    p = p[(p["gap"] > -15.0) & (p["gap"] < 60.0)].copy()

    # Max available_dttm among ALL valid fire units on that call_number
    all_f = sf[sf["fire"] & sf["med"] & sf["on_scene_dttm"].notna() & sf["available_dttm"].notna()].copy()
    all_f = all_f[(all_f["lock"] > 0.5) & (all_f["lock"] <= 180.0)]
    call_agg = all_f.groupby("call_number").agg(
        n_fire_units=("unit_id", "nunique"),
        max_avail=("available_dttm", "max"),
    ).reset_index()
    p = p.merge(call_agg, on="call_number", how="left")
    p["first_cleared_before_amb"] = p["available_dttm"] < p["A"]
    p["all_cleared_before_amb"] = p["max_avail"] < p["A"]
    p["has_other_fire_on_scene"] = p["first_cleared_before_amb"] & (~p["all_cleared_before_amb"])
    p["lag_first"] = p["lock"] - p["gap"]

    rows = []
    # Summary brackets
    bins = [
        ("all_gt0", p["gap"] > 0.0),
        ("gt_0.5", p["gap"] > 0.5),
        ("0_to_2", (p["gap"] > 0.0) & (p["gap"] <= 2.0)),
        ("2_to_5", (p["gap"] > 2.0) & (p["gap"] <= 5.0)),
        ("5_to_10", (p["gap"] > 5.0) & (p["gap"] <= 10.0)),
        ("10_to_15", (p["gap"] > 10.0) & (p["gap"] <= 15.0)),
        ("gt_10", p["gap"] > 10.0),
        ("gt_15", p["gap"] > 15.0),
    ]
    for lbl, mask in bins:
        d = p[mask]
        slope = float(np.polyfit(d["gap"], d["lock"], 1)[0]) if len(d) > 20 else np.nan
        rows.append({
            "bracket": lbl,
            "n_calls": int(len(d)),
            "gap_mean_min": float(d["gap"].mean()),
            "first_cleared_n": int(d["first_cleared_before_amb"].sum()),
            "first_cleared_pct": float(d["first_cleared_before_amb"].mean() * 100.0),
            "all_cleared_n": int(d["all_cleared_before_amb"].sum()),
            "all_cleared_pct": float(d["all_cleared_before_amb"].mean() * 100.0),
            "another_fire_remained_n": int(d["has_other_fire_on_scene"].sum()),
            "another_fire_remained_pct_of_early": float(
                100.0 * d["has_other_fire_on_scene"].sum() / max(1, int(d["first_cleared_before_amb"].sum()))
            ),
            "multi_fire_call_pct": float((d["n_fire_units"] > 1).mean() * 100.0),
            "median_rel_minus_amb_min": float(d["lag_first"].median()),
            "slope_lock_vs_gap": slope,
        })
    df_er = pd.DataFrame(rows)
    df_er.to_csv(OUT / "sf_early_release_allunits.csv", index=False)
    print(df_er.round(2).to_string(index=False), flush=True)


def run_a3_prior_stock(sf: pd.DataFrame) -> None:
    print("[A3] SF pre-alarm ambulance hospital turnaround stock check (day & two-way SEs)...", flush=True)
    med = sf[sf["med"] & sf["received_dttm"].notna()].drop_duplicates("call_number")
    fire = sf[(~sf["med"]) & sf["received_dttm"].notna()].drop_duplicates("call_number")
    hosp = sf[sf["ambulance"] & sf["turn"].between(1.0, 240.0)].copy()
    s, e = seconds(hosp["hospital_dttm"]), seconds(hosp["available_dttm"])
    em, ef = seconds(med["received_dttm"]), seconds(fire["received_dttm"])
    out = []
    for name, mask in [("ambulance", sf["med"] & sf["ambulance"]), ("engine", (~sf["med"]) & sf["eng"]), ("all_fire_units", (~sf["med"]) & sf["fire"])]:
        z = first_arr(sf, mask, 60.0 if name == "ambulance" else 30.0)
        z = z[z["received_dttm"] >= pd.Timestamp("2022-01-02")].copy()
        z["day"] = z["received_dttm"].dt.floor("D")
        z["how"] = z["received_dttm"].dt.dayofweek * 24 + z["received_dttm"].dt.hour
        z["station_area"] = z["station_area"].fillna("missing")
        z["type"] = z["call_type"].fillna("missing")
        z["secs"] = z["rt"] * 60.0
        z["late"] = 100.0 * (z["rt"] > 6.0)
        z["late8"] = 100.0 * (z["rt"] > 8.0)
        ys = ["secs"] if name == "ambulance" else ["late", "late8", "secs"]
        q = seconds(z["received_dttm"])
        ctrl = []
        for key, rec in [("med", em), ("fire", ef), ("arrivals", s)]:
            for lo, hi in [(0, 15), (15, 30), (30, 60), (60, 120), (120, 240)]:
                vn = f"{key}_{lo}"
                z[vn] = n_recent(rec, q - 60 * lo, 60 * (hi - lo))
                ctrl.append(vn)
        for lower in (0, 30, 45):
            start = s + lower * 60
            keep = e > start
            z["busy"] = n_busy(start[keep], e[keep], q)
            res = _fit_panel(z, ys, ["busy"] + ctrl, ["day", "how", "station_area", "type"], ["busy"], "sf_2022_2025", f"clock_gt{lower}m")
            for r in res:
                r["scope"] = name
                r["clock_min"] = lower
                r["mean_records"] = float(z["busy"].mean())
            out.extend(res)
    df_ps = pd.DataFrame(out)
    df_ps.to_csv(OUT / "sf_prior_stock_verified.csv", index=False)
    print(df_ps[["scope", "outcome", "clock_min", "n", "b", "lo95_day", "hi95_day", "lo95_twoway", "hi95_twoway"]].round(3).to_string(index=False), flush=True)


def run_a4_lafd_fullfile() -> None:
    print("[A4] Full-file midnight-safe Los Angeles co-dispatch audit (all 9.22M rows)...", flush=True)
    lafd_pq = RAW / "lafd/lafd_response_raw.parquet"
    cols = [
        "Randomized Incident Number", "Unit Type", "PPE Level",
        "Incident Creation Time (GMT)", "On Scene Time (GMT)",
    ]
    df = pd.read_parquet(lafd_pq, columns=cols, use_threads=False)
    n_rows = int(len(df))
    # Year prefix check on Randomized Incident Number
    yr_pref = df["Randomized Incident Number"].astype(str).str.slice(0, 4).value_counts().sort_index().to_dict()
    n_inc_total = int(df["Randomized Incident Number"].nunique())

    # Filter to rows with valid On Scene Time
    sub = df[df["On Scene Time (GMT)"].astype(str).str.len() >= 7].copy()
    del df
    ut = sub["Unit Type"].astype(str).str.upper()
    is_amb = ut.str.startswith("RA") | ut.str.contains(r"RESCUE AMBULANCE|PARAMEDIC AMBULANCE|\bAMBU", regex=True)
    is_fire = (~is_amb) & (
        ut.str.startswith("E ") | ut.str.startswith("E-") | ut.str.startswith("T ")
        | ut.str.startswith("LF") | ut.str.contains("ENGINE|TRUCK|LIGHT FORCE", regex=True)
    )
    sub = sub[is_amb | is_fire].copy()
    sub["is_amb"] = is_amb[is_amb | is_fire].to_numpy()
    sub["is_fire"] = is_fire[is_amb | is_fire].to_numpy()

    def parse_hhmmss_sec(sr: pd.Series) -> np.ndarray:
        s = sr.astype(str).str.slice(0, 8)
        hh = pd.to_numeric(s.str.slice(0, 2), errors="coerce")
        mm = pd.to_numeric(s.str.slice(3, 5), errors="coerce")
        ss = pd.to_numeric(s.str.slice(6, 8), errors="coerce")
        return (hh * 3600.0 + mm * 60.0 + ss).to_numpy(dtype=np.float64)

    t_cr = parse_hhmmss_sec(sub["Incident Creation Time (GMT)"])
    t_sc = parse_hhmmss_sec(sub["On Scene Time (GMT)"])
    # Anchor each unit's arrival relative to Incident Creation Time with explicit midnight wrap
    dt_sc = t_sc - t_cr
    dt_sc = np.where(dt_sc < -43200.0, dt_sc + 86400.0, np.where(dt_sc > 43200.0, dt_sc - 86400.0, dt_sc))
    sub["rt_min"] = dt_sc / 60.0
    sub = sub[np.isfinite(sub["rt_min"]) & (sub["rt_min"] >= 0.0) & (sub["rt_min"] <= 120.0)].copy()

    # Global groupby (NO row-group chunk splitting!)
    amb_min = sub[sub["is_amb"]].groupby("Randomized Incident Number")["rt_min"].min()
    fir_min = sub[sub["is_fire"]].groupby("Randomized Incident Number")["rt_min"].min()
    both = pd.concat([fir_min.rename("f_rt"), amb_min.rename("a_rt")], axis=1).dropna()
    both["gap"] = both["a_rt"] - both["f_rt"]
    # Also restrict to EMS PPE incidents where possible
    ems_ids = set(sub.loc[sub["PPE Level"].astype(str).str.upper() == "EMS", "Randomized Incident Number"].unique())
    both["is_ems"] = both.index.isin(ems_ids)
    # Match window [-20, 60] min
    v_all = both[(both["gap"] >= -20.0) & (both["gap"] <= 60.0)]
    v_ems = v_all[v_all["is_ems"]]
    v_pos = v_all[v_all["gap"] > 0.0]

    # Exact midnight-crossing share (rows where raw t_sc < t_cr - 12h)
    midnight_wrap_n = int(np.sum((t_sc - t_cr) < -43200.0))

    res = {
        "n_unit_rows": n_rows,
        "n_unique_incidents": n_inc_total,
        "year_prefix_row_counts": {k: int(v) for k, v in yr_pref.items()},
        "midnight_wrapped_unit_rows": midnight_wrap_n,
        "paired_all_n": int(len(v_all)),
        "paired_all_fire_first_gt0_pct": float((v_all["gap"] > 0.0).mean() * 100.0),
        "paired_all_fire_first_gt30s_pct": float((v_all["gap"] > 0.5).mean() * 100.0),
        "paired_all_gap_mean_min": float(v_all["gap"].mean()),
        "paired_all_gap_p50_min": float(v_all["gap"].median()),
        "paired_all_gap_p90_min": float(v_all["gap"].quantile(0.90)),
        "paired_all_amb_rt_mean_min": float(v_all["a_rt"].mean()),
        "paired_all_fire_rt_mean_min": float(v_all["f_rt"].mean()),
        "paired_pos_n": int(len(v_pos)),
        "paired_pos_gap_mean_min": float(v_pos["gap"].mean()),
        "paired_pos_gap_p50_min": float(v_pos["gap"].median()),
        "paired_ems_n": int(len(v_ems)),
        "paired_ems_fire_first_gt0_pct": float((v_ems["gap"] > 0.0).mean() * 100.0),
        "paired_ems_fire_first_gt30s_pct": float((v_ems["gap"] > 0.5).mean() * 100.0),
        "paired_ems_gap_mean_min": float(v_ems["gap"].mean()),
        "paired_ems_gap_p50_min": float(v_ems["gap"].median()),
        "paired_ems_gap_p90_min": float(v_ems["gap"].quantile(0.90)),
    }
    (OUT / "lafd_fullfile_verified.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


def _run_13lag_complete(hourly: pd.DataFrame, weather_df: pd.DataFrame | None, city_name: str, outcome_col: str = "fire_gt6m_pct", shock_col: str = "med_calls") -> dict:
    """Estimate ALL 13 lags (-6..+6) simultaneously with NO omitted lag -1 reference point.
    Absorbs hour-of-week and year x month; calendar-day (~24-h block) clustered SEs.
    """
    df = hourly.sort_values("hour_ts").copy()
    full_idx = pd.date_range(df["hour_ts"].min(), df["hour_ts"].max(), freq="1h")
    grid = pd.DataFrame({"hour_ts": full_idx}).merge(df, on="hour_ts", how="left")
    grid["g1"] = pd.factorize(grid["hour_ts"].dt.hour * 7 + grid["hour_ts"].dt.dayofweek)[0]
    grid["g2"] = pd.factorize(grid["hour_ts"].dt.year * 12 + grid["hour_ts"].dt.month)[0]
    grid["day_id"] = (grid["hour_ts"] - grid["hour_ts"].min()).dt.days
    grid[shock_col] = grid[shock_col].fillna(0.0)
    grid["fire_calls"] = grid["fire_calls"].fillna(0.0)

    ctrl = ["fire_calls"]
    if weather_df is not None:
        w_map = weather_df[weather_df["city"] == city_name].set_index("date")
        grid["date"] = grid["hour_ts"].dt.strftime("%Y-%m-%d")
        for c in WEATHER_COLS:
            grid[c] = grid["date"].map(w_map[c]).astype(float)
            grid[c] = grid[c].fillna(grid[c].median())
            ctrl.append(c)

    shock_res = s2.twoway_demean(grid[[shock_col]].to_numpy(), grid["g1"].to_numpy(), grid["g2"].to_numpy())[:, 0]
    shock_sd = float(np.std(shock_res))
    grid["shock_z"] = grid[shock_col] / max(shock_sd, 1e-6)

    lags = list(range(-6, 7))
    lcols = []
    for k in lags:
        cn = f"shock_lag_{k:+d}"
        grid[cn] = grid["shock_z"].shift(k)  # +k = lag (k h earlier), -k = lead (k h later)
        lcols.append(cn)

    sub = grid.dropna(subset=[outcome_col] + lcols + ctrl).copy()
    g1 = pd.factorize(sub["g1"])[0]
    g2 = pd.factorize(sub["g2"])[0]
    days = sub["day_id"].to_numpy()
    M = s2.twoway_demean(sub[[outcome_col] + lcols + ctrl].to_numpy(dtype=np.float64), g1, g2)
    beta, se, V = s2.ols_day_clustered(M[:, 0], M[:, 1:], days)

    lag_res = {}
    for i, k in enumerate(lags):
        tval = float(beta[i] / max(se[i], 1e-16))
        lag_res[k] = {
            "beta": float(beta[i]), "se": float(se[i]),
            "p": float(2.0 * (1.0 - stats.norm.cdf(abs(tval)))),
        }
    # Joint Wald test across all 6 pre-lags (-6..-1)
    pre_idx = [lags.index(k) for k in range(-6, 0)]
    pb = beta[pre_idx]
    pV = V[np.ix_(pre_idx, pre_idx)]
    chi2_pre = float(pb.T @ np.linalg.solve(pV + 1e-12 * np.eye(6), pb))
    pre_p = float(1.0 - stats.chi2.cdf(chi2_pre, df=6))
    return {
        "city": city_name, "n_hours": int(len(sub)), "n_days": int(len(np.unique(days))),
        "shock_1sd_units": shock_sd, "pre_wald_chi2_6df": chi2_pre, "pre_wald_p_6df": pre_p,
        "lags": lag_res,
    }


def run_a5_six_city_full_13lag() -> None:
    print("[A5] Six-city COMPLETE 13-lag distributed-lag association + weather/holiday + Edmonton...", flush=True)
    wdf = pd.read_csv(RAW / "weather/weather_6cities_daily.csv")
    _, sf_hr = s2.analyze_sf_3tier()
    _, cinc_hr = s2.analyze_cincinnati()
    ct_list = s2.analyze_ct_cities()
    cities = [("San Francisco", sf_hr), ("Cincinnati", cinc_hr)] + [(cn, ch) for cn, _, ch in ct_list]

    all_rows = []
    pooled_rows = []
    for spec, wf in [("baseline", None), ("weather_holiday", wdf)]:
        by_lag: dict[int, list[dict]] = {k: [] for k in range(-6, 7)}
        for cn, hr in cities:
            r = _run_13lag_complete(hr, wf, cn, "fire_gt6m_pct", "med_calls")
            for k in range(-6, 7):
                d = r["lags"][k]
                all_rows.append({
                    "spec": spec, "city": cn, "n_hours": r["n_hours"], "n_days": r["n_days"],
                    "shock_1sd_units": r["shock_1sd_units"], "pre_wald_p_6df": r["pre_wald_p_6df"],
                    "lag": k, "beta": d["beta"], "se": d["se"], "p": d["p"],
                    "lo95": d["beta"] - 1.96 * d["se"], "hi95": d["beta"] + 1.96 * d["se"],
                })
                by_lag[k].append({"city": cn, **d})
        for k in range(-6, 7):
            meta = s2.dersimonian_laird_meta(by_lag[k])
            pooled_rows.append({
                "spec": spec, "lag": k,
                "beta_re": meta["beta_re"], "se_re": meta["se_re"],
                "ci95_low": meta["ci95_low"], "ci95_high": meta["ci95_high"],
                "p": meta["p"], "I2_pct": meta["I2_pct"], "Q": meta["Q"],
            })

    df_city = pd.DataFrame(all_rows)
    df_pool = pd.DataFrame(pooled_rows)
    df_city.to_csv(OUT / "six_city_13lag_full.csv", index=False)
    df_pool.to_csv(OUT / "six_city_pooled_13lag.csv", index=False)
    print("  Pooled lag-0, -3, -6:", flush=True)
    print(df_pool[df_pool["lag"].isin([-6, -3, -1, 0, 1, 2])].round(4).to_string(index=False), flush=True)
    print("  City lag-0 (baseline):", flush=True)
    print(df_city[(df_city["spec"] == "baseline") & (df_city["lag"] == 0)][["city", "n_hours", "n_days", "beta", "se", "p", "pre_wald_p_6df"]].round(4).to_string(index=False), flush=True)

    # Edmonton duration benchmark summary
    ed_res = s2.analyze_edmonton()
    (OUT / "edmonton_benchmark_verified.json").write_text(json.dumps(ed_res, indent=2))
    print(f"  Edmonton duration lag0: {ed_res['event_study_med_surge_to_fire_dur_min']['lag0']}", flush=True)


def main() -> None:
    sf = load_sf()
    fm = build_scenes(sf)
    run_a1_next_alarm(sf, fm)
    run_a2_early_release_allunits(sf, fm)
    run_a3_prior_stock(sf)
    del sf, fm
    run_a4_lafd_fullfile()
    run_a5_six_city_full_13lag()
    print("[ALL EMPIRICAL AUDITS COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
