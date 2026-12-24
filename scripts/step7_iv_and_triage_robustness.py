#!/usr/bin/env python3
"""Paper B Step 7: San Francisco 2SLS Instrumental Variable (IV) Causality
and 8-City C++20 DES 911 Triage Misclassification Sensitivity Analysis.

Generates:
- results/step7_iv_and_triage_summary.json
- results/step7_triage_sensitivity.csv
- updates source_data/Source_Data_Extended_Data.xlsx (preserving existing 4 sheets + 2 new sheets)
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
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TWINS = ROOT / "data" / "twins"
RESULTS = ROOT / "results"
SRC_DIR = ROOT / "source_data"
sys.path.insert(0, str(ROOT / "scripts"))

from coupled_engine_3tier import TwinModel3Tier, run_des_3tier  # noqa: E402
from sc_hmf_3tier import solve_sc_hmf_3tier  # noqa: E402
from step2_3tier_causality import analyze_sf_3tier, ols_day_clustered, twoway_demean  # noqa: E402
from step6_robustness_and_crisis_replay import WEATHER_COLS, _merge_weather  # noqa: E402


def multi_inst_2sls(
    y: np.ndarray,
    endog: np.ndarray,
    inst: np.ndarray,
    exog: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    cluster_id: np.ndarray,
) -> dict[str, Any]:
    """Two-way FE multi-instrument 2SLS with day-clustered first-stage F, AR test & SE."""
    if inst.ndim == 1:
        inst = inst[:, None]
    k_z = inst.shape[1]
    M = np.column_stack([y, endog, inst, exog])
    Md = twoway_demean(M, g1, g2)
    yd = Md[:, 0]
    xd = Md[:, 1]
    Zd = Md[:, 2 : 2 + k_z]
    Wd = Md[:, 2 + k_z :]

    # First stage: xd ~ Zd + Wd
    Z1 = np.column_stack([Zd, Wd])
    b1, se1, V1 = ols_day_clustered(xd, Z1, cluster_id)
    b_z = b1[:k_z]
    V_z = V1[:k_z, :k_z]
    chi2_fs = float(b_z.T @ np.linalg.solve(V_z + 1e-12 * np.eye(k_z), b_z))
    first_stage_f = chi2_fs / float(k_z)
    x_hat = Z1 @ b1

    # Reduced form Wald (Anderson-Rubin joint test on excluded instruments)
    b_rf, _, V_rf = ols_day_clustered(yd, Z1, cluster_id)
    rf_z = b_rf[:k_z]
    V_rf_z = V_rf[:k_z, :k_z]
    ar_chi2 = float(rf_z.T @ np.linalg.solve(V_rf_z + 1e-12 * np.eye(k_z), rf_z))
    ar_p = float(1.0 - stats.chi2.cdf(ar_chi2, df=k_z))

    # Second stage: yd ~ x_hat + Wd with residuals evaluated at true xd
    X2 = np.column_stack([x_hat, Wd])
    b2, _, _ = ols_day_clustered(yd, X2, cluster_id)
    X_true = np.column_stack([xd, Wd])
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
        "n_instruments": int(k_z),
        "first_stage_coefs": [float(v) for v in b_z],
        "first_stage_ses": [float(v) for v in se1[:k_z]],
        "first_stage_F": float(first_stage_f),
        "reduced_form_coefs": [float(v) for v in rf_z],
        "ar_chi2": float(ar_chi2),
        "ar_p": float(ar_p),
        "iv_coef": coef2,
        "iv_se": se2,
        "ci95_low": float(coef2 - 1.96 * se2),
        "ci95_high": float(coef2 + 1.96 * se2),
        "z": float(z2),
        "iv_p": p2,
        "n_hours": int(len(yd)),
        "n_days": int(G),
    }


def run_sf_2sls(wdf: pd.DataFrame) -> list[dict[str, Any]]:
    """Run SF hourly 2SLS specifications isolating hospital-driven FR lock-in."""
    _, sf_hr = analyze_sf_3tier()
    req_cols = [
        "fire_gt6m_pct", "fire_resp_min", "fr_unit_hr",
        "ed_unit_hr", "ed_unit_hr_lag1", "ed_offload_min",
        "fire_calls", "med_calls",
    ]
    sub = _merge_weather(sf_hr.dropna(subset=req_cols), wdf, "San Francisco")
    sub["g1"] = pd.factorize(sub["hour_ts"].dt.hour * 7 + sub["hour_ts"].dt.dayofweek)[0]
    sub["g2"] = pd.factorize(sub["hour_ts"].dt.year * 12 + sub["hour_ts"].dt.month)[0]
    sub["day_id"] = (sub["hour_ts"] - sub["hour_ts"].min()).dt.days

    g1 = sub["g1"].to_numpy()
    g2 = sub["g2"].to_numpy()
    days = sub["day_id"].to_numpy()

    specs = [
        {
            "spec_id": "IV_A_gt6m_ed_uhr",
            "outcome": "fire_gt6m_pct",
            "instruments": ["ed_unit_hr"],
            "exog": ["fire_calls"] + WEATHER_COLS,
            "description": "Outcome: Fire >6m (%); Inst: ED offload unit-hr; Controls: Fire calls + Weather + Holiday + 2FE",
        },
        {
            "spec_id": "IV_B_gt6m_ed_dwell_lag1",
            "outcome": "fire_gt6m_pct",
            "instruments": ["ed_offload_min", "ed_unit_hr_lag1"],
            "exog": ["med_calls", "fire_calls"] + WEATHER_COLS,
            "description": "Outcome: Fire >6m (%); Inst: Mean ED wall wait + 1h-lagged ED unit-hr; Controls: Med calls + Fire calls + Weather + Holiday + 2FE",
        },
        {
            "spec_id": "IV_C_rtmean_ed_uhr",
            "outcome": "fire_resp_min",
            "instruments": ["ed_unit_hr"],
            "exog": ["fire_calls"] + WEATHER_COLS,
            "description": "Outcome: Mean fire response (min); Inst: ED offload unit-hr; Controls: Fire calls + Weather + Holiday + 2FE",
        },
    ]

    out = []
    for sp in specs:
        res = multi_inst_2sls(
            y=sub[sp["outcome"]].to_numpy(),
            endog=sub["fr_unit_hr"].to_numpy(),
            inst=sub[sp["instruments"]].to_numpy(),
            exog=sub[sp["exog"]].to_numpy(),
            g1=g1,
            g2=g2,
            cluster_id=days,
        )
        res["spec_id"] = sp["spec_id"]
        res["outcome"] = sp["outcome"]
        res["instruments"] = ", ".join(sp["instruments"])
        res["description"] = sp["description"]
        out.append(res)
        print(
            f"  [{sp['spec_id']}] F={res['first_stage_F']:.1f}, IV beta={res['iv_coef']:+.4f} "
            f"(SE={res['iv_se']:.4f}, p={res['iv_p']:.4f}, N={res['n_hours']})",
            flush=True,
        )
    return out


def make_noisy_twin(tw: TwinModel3Tier, e_over: float, e_under: float) -> TwinModel3Tier:
    """Create observed-intake TwinModel under 911 MPDS/ProQA ALS/BLS misclassification."""
    lam_ma_obs = (1.0 - e_under) * tw.Lambda_ma + e_over * tw.Lambda_mb
    lam_mb_obs = (1.0 - e_over) * tw.Lambda_mb + e_under * tw.Lambda_ma
    w_ma_obs = (1.0 - e_under) * tw.Lambda_ma * tw.frac_j_ma + e_over * tw.Lambda_mb * tw.frac_j_mb
    w_mb_obs = (1.0 - e_over) * tw.Lambda_mb * tw.frac_j_mb + e_under * tw.Lambda_ma * tw.frac_j_ma
    f_ma = (w_ma_obs / max(float(w_ma_obs.sum()), 1e-9)).astype(np.float32)
    f_mb = (w_mb_obs / max(float(w_mb_obs.sum()), 1e-9)).astype(np.float32)

    return TwinModel3Tier(
        city=tw.city,
        K=tw.K,
        S_f=tw.S_f,
        S_m=tw.S_m,
        cap_f=tw.cap_f,
        cap_m=tw.cap_m,
        t_sf_zone=tw.t_sf_zone,
        t_sm_zone=tw.t_sm_zone,
        pref_sf=tw.pref_sf,
        pref_sm=tw.pref_sm,
        diurnal_f=tw.diurnal_f,
        diurnal_m=tw.diurnal_m,
        frac_j_f=tw.frac_j_f,
        frac_j_ma=f_ma,
        frac_j_mb=f_mb,
        frac_j_m=tw.frac_j_m,
        fire_engine_pmf=tw.fire_engine_pmf,
        zone_svi=tw.zone_svi,
        station_svi=tw.station_svi,
        Lambda_f=tw.Lambda_f,
        Lambda_ma=float(lam_ma_obs),
        Lambda_mb=float(lam_mb_obs),
        Lambda_m=float(lam_ma_obs + lam_mb_obs),
        t_turnout_f=tw.t_turnout_f,
        t_turnout_m=tw.t_turnout_m,
        handoff_lockin_sec=tw.handoff_lockin_sec,
        recall_cancel_prob=tw.recall_cancel_prob,
        ed_bays=tw.ed_bays,
        ed_trans_prob=tw.ed_trans_prob,
        turn_pool_f=tw.turn_pool_f,
        turn_pool_m=tw.turn_pool_m,
        srv_pool_ff=tw.srv_pool_ff,
        srv_pool_fm=tw.srv_pool_fm,
        srv_pool_ma_pre=tw.srv_pool_ma_pre,
        srv_pool_mb_pre=tw.srv_pool_mb_pre,
        ed_offload_pool=tw.ed_offload_pool,
        station_f_lat=tw.station_f_lat,
        station_f_lon=tw.station_f_lon,
        zone_lat=tw.zone_lat,
        zone_lon=tw.zone_lon,
    )


def run_triage_misclassification() -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run 8-city C++20 DES sensitivity sweep across MPDS triage error rates under acute ED surge."""
    twin_files = sorted(TWINS.glob("*.npz"))
    seeds = [101, 202, 303, 404, 505]
    noise_grid = [
        (0.00, 0.00, "Exact triage (0% / 0%)"),
        (0.15, 0.05, "Mild noise (15% over / 5% under)"),
        (0.25, 0.10, "Typical MPDS (25% over / 10% under)"),
        (0.25, 0.15, "Elevated miss (25% over / 15% under)"),
        (0.30, 0.20, "Severe noise (30% over / 20% under)"),
    ]

    city_rows = []
    for tf in twin_files:
        tw = TwinModel3Tier.from_npz(tf)
        city = tw.city
        bays = max(4, tw.ed_bays)
        cap_ed_rate = bays / max(float(np.mean(tw.ed_offload_pool)), 0.1)
        ems_ed = tw.Lambda_m * tw.ed_trans_prob
        ed_bg = max(0.0, 0.88 * cap_ed_rate - ems_ed * 1.05)
        stress_m = 1.05

        for e_over, e_under, noise_label in noise_grid:
            tw_n = tw if (e_over == 0.0 and e_under == 0.0) else make_noisy_twin(tw, e_over, e_under)
            h_ref = solve_sc_hmf_3tier(tw_n, policy=2, ed_bays=bays, ed_bg_rate_hr=ed_bg, ed_srv_scale=1.0, stress_m=stress_m)
            pi_ref = h_ref.shadow_pi_f

            arms = [
                ("Separate (P0)", 0, 0, 0.0),
                ("Full FR (P2)", 2, 0, 0.0),
                ("Coupled-SCOR (baseline)", 5, 2, 0.04),
                ("Coupled-SCOR (soft-triage)", 5, 2, 0.12),
            ]
            for arm_name, pol, res_k, bls_w in arms:
                runs = [
                    run_des_3tier(
                        tw_n,
                        policy=pol,
                        seed=sd,
                        T_warmup=36.0,
                        T_sim=420.0,
                        ed_bays=bays,
                        ed_bg_rate_hr=ed_bg,
                        ed_srv_scale=1.0,
                        stress_m=stress_m,
                        amb_als_reserve=res_k,
                        bls_clinical_weight=bls_w,
                        shadow_pi_f=pi_ref,
                    )
                    for sd in seeds
                ]
                obs_als_surv = float(np.mean([r["als_survival_mean"] for r in runs]))
                obs_bls_rt = float(np.mean([r["bls_first_resp_mean_min"] for r in runs]))
                # Conservative mean-time survival for under-triaged true ALS calls routed to BLS queue
                bls_as_als_surv = float(math.exp(-0.14 * max(0.0, obs_bls_rt - 1.0)))
                true_als_surv = (1.0 - e_under) * obs_als_surv + e_under * bls_as_als_surv

                city_rows.append({
                    "city": city,
                    "noise_label": noise_label,
                    "e_over": e_over,
                    "e_under": e_under,
                    "arm": arm_name,
                    "fire_gt6m_pct": float(np.mean([r["fire_gt6m_pct"] for r in runs])),
                    "obs_als_first_min": float(np.mean([r["als_first_resp_mean_min"] for r in runs])),
                    "obs_bls_first_min": obs_bls_rt,
                    "obs_als_survival": obs_als_surv,
                    "true_als_survival_est": float(true_als_surv),
                })

    df_city = pd.DataFrame(city_rows)
    agg_df = (
        df_city.groupby(["noise_label", "e_over", "e_under", "arm"], as_index=False)[
            ["fire_gt6m_pct", "obs_als_first_min", "obs_bls_first_min", "obs_als_survival", "true_als_survival_est"]
        ]
        .mean()
        .sort_values(["e_over", "e_under", "arm"])
    )
    return df_city, agg_df.to_dict(orient="records")


def main() -> None:
    wdf = pd.read_csv(RAW / "weather" / "weather_6cities_daily.csv")
    print("[STEP 7.1] Running San Francisco hourly 2SLS IV specifications...", flush=True)
    iv_results = run_sf_2sls(wdf)

    print("[STEP 7.2] Running 8-city C++20 DES 911 triage misclassification sensitivity...", flush=True)
    df_triage_city, triage_agg = run_triage_misclassification()
    df_triage_city.to_csv(RESULTS / "step7_triage_sensitivity.csv", index=False)

    for r in triage_agg:
        print(
            f"  [{r['noise_label']}] {r['arm']:26s}: fire>6m={r['fire_gt6m_pct']:.2f}%, trueALS_surv={r['true_als_survival_est']:.4f}",
            flush=True,
        )

    summary = {
        "sf_2sls_iv": iv_results,
        "triage_8city_mean": triage_agg,
    }
    (RESULTS / "step7_iv_and_triage_summary.json").write_text(json.dumps(summary, indent=2))

    # Re-write complete 6-sheet Source_Data_Extended_Data.xlsx cleanly
    d4 = json.loads((RESULTS / "step4_atlas_policies_summary.json").read_text())
    s6 = json.loads((RESULTS / "step6_robustness_crisis_summary.json").read_text())
    df_cr = pd.read_csv(RESULTS / "step6_sf_crisis_10days.csv")
    sd_path = SRC_DIR / "Source_Data_Extended_Data.xlsx"
    with pd.ExcelWriter(sd_path) as w:
        pd.DataFrame(d4["sensitivity"]["hyperparam_5x5"]).to_excel(w, sheet_name="SCOR_5x5", index=False)
        pd.DataFrame(d4["sensitivity"]["clinical_alpha_sweep"]).to_excel(w, sheet_name="Clinical_Alpha", index=False)
        pd.DataFrame(s6["meta_6city_robustness_and_placebo"]).to_excel(w, sheet_name="Weather_Placebo_Robustness", index=False)
        df_cr.to_excel(w, sheet_name="SF_Worst10_Crisis_Replay", index=False)
        pd.DataFrame(iv_results).to_excel(w, sheet_name="SF_2SLS_IV", index=False)
        pd.DataFrame(triage_agg).to_excel(w, sheet_name="Triage_Misclassification", index=False)

    print("[DONE] Step 7 IV + Triage robustness complete & Source Data updated!", flush=True)


if __name__ == "__main__":
    main()
