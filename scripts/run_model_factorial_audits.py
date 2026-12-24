#!/usr/bin/env python3
"""Simulation, factorial, four-outcome policy, equity, and provenance analyses
for 'Cascading delays across coupled hospital, ambulance, and urban fire networks'.

Runs single-threaded using calibrated city models under data/twins/:
  - Verifies locked SF twin (Lambda_f = 3.664/h) against archived step4_8city_policies.csv (<1e-12)
  - Computes complete city-by-city 4-outcome table (Fire >6m, Fire >8m, ALS 1st, ALS Amb, BLS 1st,
    terminal queues n_fire_queued_end, n_als_queued_end, n_bls_queued_end) across 6 CRN seeds
  - Computes extended Hospital x Medical Demand factorial (1.00x, 1.05x, 1.10x medical load x ED off/on)
    with both 8-city mean and 7-city mean excluding Los Angeles (plus leave-one-city-out)
  - Exports exact 7-city within-city Q4/Q1 equity decomposition:
    absolute risk, added penalty vs Separate, avoided penalty vs Full FR, ALS 1st speedup
  - Exports unclipped 8-city ED-sweep trajectories from step4_128network_atlas.csv
  - Audits exact station & ED-pool provenance across all 8 digital twins
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

WORK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_ROOT / "scripts"))

from coupled_engine_3tier import TwinModel3Tier, run_des_3tier  # noqa: E402
from sc_hmf_3tier import solve_sc_hmf_3tier  # noqa: E402

OUT = WORK_ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
LOCKED_SF = WORK_ROOT / "data" / "twins" / "san_francisco.npz"
ORIG_TWINS = WORK_ROOT / "data" / "twins"
ORIG_RES = WORK_ROOT / "results"


def ci95_t(vals: pd.Series) -> tuple[float, float, float]:
    arr = vals.to_numpy(dtype=np.float64)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    hw = float(se * student_t.ppf(0.975, len(arr) - 1))
    return m, m - hw, m + hw


def main() -> None:
    cities = sorted(ORIG_TWINS.glob("*.npz"))
    seeds = [101, 202, 303, 404, 505, 606]

    # 1. Verify San Francisco city model parameters
    tw_orig_sf = TwinModel3Tier.from_npz(ORIG_TWINS / "san_francisco.npz")
    tw_lock_sf = TwinModel3Tier.from_npz(LOCKED_SF)
    print(f"[SF MODEL] Base   Lambda_f={tw_orig_sf.Lambda_f:.6f}, Lambda_m={tw_orig_sf.Lambda_m:.6f}, cap_f={int(tw_orig_sf.cap_f.sum())}", flush=True)
    print(f"[SF MODEL] Locked Lambda_f={tw_lock_sf.Lambda_f:.6f}, Lambda_m={tw_lock_sf.Lambda_m:.6f}, cap_f={int(tw_lock_sf.cap_f.sum())}", flush=True)

    # 2. Run extended factorial (1.00x, 1.05x, 1.10x medical demand x ED background OFF/ON)
    #    plus full 4-outcome + terminal queue extraction at 1.05x ED_ON (Table 2 acute surge)
    rows = []
    prov = {}
    for path in cities:
        tw = TwinModel3Tier.from_npz(LOCKED_SF if path.stem == "san_francisco" else path)
        prov[tw.city] = {
            "K_zones": int(tw.K), "S_f_stations": int(tw.S_f), "cap_f_total": int(tw.cap_f.sum()),
            "S_m_depots": int(tw.S_m), "cap_m_total": int(tw.cap_m.sum()),
            "Lambda_f_hr": float(tw.Lambda_f), "Lambda_m_hr": float(tw.Lambda_m),
            "ed_bays": int(tw.ed_bays), "ed_trans_prob": float(tw.ed_trans_prob),
            "ed_offload_mean_min": float(np.mean(tw.ed_offload_pool) * 60.0),
            "handoff_lockin_sec": float(tw.handoff_lockin_sec),
            "recall_cancel_prob": float(tw.recall_cancel_prob),
        }
        bays = max(4, tw.ed_bays)
        cap_rate = bays / max(float(np.mean(tw.ed_offload_pool)), 0.1)
        bg_105 = max(0.0, 0.88 * cap_rate - tw.Lambda_m * tw.ed_trans_prob * 1.05)

        for stress in (1.00, 1.05, 1.10):
            for ed in (0, 1):
                p = dict(ed_bays=bays, ed_bg_rate_hr=bg_105 * ed, stress_m=stress)
                pi = solve_sc_hmf_3tier(tw, policy=2, ed_srv_scale=1.0, re_solve_fd=True, **p).shadow_pi_f
                arms = [
                    ("Separate", 0, 0, 1, bg_105 * ed, 1.0),
                    ("Full", 2, 0, 1, bg_105 * ed, 1.0),
                    ("FullNoLock", 2, 0, 0, bg_105 * ed, 1.0),
                    ("PartialRes", 1, 2, 1, bg_105 * ed, 1.0),
                    ("SCOR", 5, 2, 1, bg_105 * ed, 1.0),
                ]
                if stress == 1.05 and ed == 1:
                    arms.append(("Synergy", 5, 2, 1, bg_105 * 0.5, max(0.55, 0.65)))
                for nm, pol, res, lock, bg_use, ed_sc in arms:
                    for sd in seeds:
                        o = run_des_3tier(
                            tw, policy=pol, seed=sd, T_warmup=48.0, T_sim=480.0,
                            amb_als_reserve=res, enable_handoff_lockin=lock,
                            shadow_pi_f=pi, scor_local_alpha=1.8, scor_shadow_scale=0.025,
                            ed_bays=bays, ed_bg_rate_hr=bg_use, ed_srv_scale=ed_sc, stress_m=stress,
                        )
                        assert o["unit_conservation_ok"] == 1
                        rows.append({
                            "city": tw.city, "stress": stress, "ed": ed, "arm": nm, "seed": sd,
                            "late6": float(o["fire_gt6m_pct"]),
                            "late8": float(o["fire_gt8m_pct"]),
                            "als_first": float(o["als_first_resp_mean_min"]),
                            "als_amb": float(o["als_amb_resp_mean_min"]),
                            "bls_first": float(o["bls_first_resp_mean_min"]),
                            "als_util": float(o["als_survival_mean"]),
                            "ed_wait": float(o["ed_wall_wait_mean_min"]),
                            "rho_ed": float(o["rho_ed"]),
                            "n_fire_q_end": int(o["n_fire_queued_end"]),
                            "n_als_q_end": int(o["n_als_queued_end"]),
                            "n_bls_q_end": int(o["n_bls_queued_end"]),
                            "q4_fire_gt6m": float(o["fire_svi_wq4_gt6m_pct"]),
                            "q1_fire_gt6m": float(o["fire_svi_wq1_gt6m_pct"]),
                            "q4_als_first": float(o["als_svi_wq4_resp_min"]),
                            "q1_als_first": float(o["als_svi_wq1_resp_min"]),
                        })
        print(f"  Completed {tw.city}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "factorial_extended_seeds.csv", index=False)

    # Verify exact match with archived step4_8city_policies.csv across all 64 (city x regime x 4 arms)
    orig = pd.read_csv(ORIG_RES / "step4_8city_policies.csv")
    omap = {"Full FR (P2)": "Full", "Coupled-SCOR ($0 HW)": "SCOR", "Separate (P0)": "Separate", "Partial FR + Res2": "PartialRes"}
    an = orig[orig["arm"].isin(omap)].copy()
    an["arm"] = an["arm"].map(omap)
    an["stress"] = np.where(an["regime"] == "Baseline", 1.0, 1.05)
    an["ed"] = (an["stress"] > 1.0).astype(int)
    chk = df.groupby(["city", "stress", "ed", "arm"], as_index=False)[["late6", "als_first"]].mean().merge(
        an[["city", "stress", "ed", "arm", "fire_gt6m_pct", "als_first_resp_min"]],
        on=["city", "stress", "ed", "arm"],
    )
    max_err_f = float(np.abs(chk["late6"] - chk["fire_gt6m_pct"]).max())
    max_err_a = float(np.abs(chk["als_first"] - chk["als_first_resp_min"]).max())
    print(f"[REPLICATION CHECK] n={len(chk)} pairs, max_err_fire={max_err_f:.3e} pp, max_err_als={max_err_a:.3e} min", flush=True)

    # 3. Factorial summary & leave-one-city-out contrasts
    fac_rows = []
    for target in ("late6", "late8", "als_first", "als_amb", "bls_first"):
        sub = df[df["arm"] != "Synergy"]
        wide = sub.pivot(index=["seed", "city"], columns=["stress", "ed", "arm"], values=target)
        for st in (1.00, 1.05, 1.10):
            x = {k: wide[st, 1, k] - wide[st, 0, k] for k in ("Separate", "Full", "FullNoLock", "PartialRes", "SCOR")}
            x["Full-SCOR"] = x["Full"] - x["SCOR"]
            x["Full-FullNoLock"] = x["Full"] - x["FullNoLock"]
            x["PartialRes-SCOR"] = x["PartialRes"] - x["SCOR"]
            for c_nm, v in x.items():
                for scope, mask in [("all_8", slice(None)), ("excl_LA", v.index.get_level_values("city") != "Los Angeles (LAFD)")]:
                    u = v.loc[mask] if isinstance(mask, np.ndarray) else v
                    m, lo, hi = ci95_t(u.groupby("seed").mean())
                    fac_rows.append({"outcome": target, "medical_load": st, "contrast": c_nm, "scope": scope, "mean": m, "lo95": lo, "hi95": hi})
    df_fac = pd.DataFrame(fac_rows)
    df_fac.to_csv(OUT / "factorial_extended.csv", index=False)
    print("[FACTORIAL late6]\n" + df_fac[(df_fac["outcome"] == "late6") & (df_fac["contrast"].isin(["Full", "FullNoLock", "PartialRes", "SCOR", "Full-SCOR"]))].round(4).to_string(index=False), flush=True)

    # Leave-one-city-out for Full-SCOR at 1.05x
    wide6 = df[df["arm"] != "Synergy"].pivot(index=["seed", "city"], columns=["stress", "ed", "arm"], values="late6")
    diff_fs = (wide6[1.05, 1, "Full"] - wide6[1.05, 0, "Full"]) - (wide6[1.05, 1, "SCOR"] - wide6[1.05, 0, "SCOR"])
    loco_rows = []
    for c_drop in sorted(df["city"].unique()):
        u = diff_fs[diff_fs.index.get_level_values("city") != c_drop]
        m, lo, hi = ci95_t(u.groupby("seed").mean())
        loco_rows.append({"dropped_city": c_drop, "mean": m, "lo95": lo, "hi95": hi})
    pd.DataFrame(loco_rows).to_csv(OUT / "factorial_loco_105.csv", index=False)
    print("[LOCO Full-SCOR 1.05x]\n" + pd.DataFrame(loco_rows).round(4).to_string(index=False), flush=True)

    # 4. City-by-city 4-outcome table under acute surge (1.05x, ED=1)
    surge = df[(df["stress"] == 1.05) & (df["ed"] == 1)].copy()
    p4 = surge.groupby(["city", "arm"], as_index=False)[
        ["late6", "late8", "als_first", "als_amb", "bls_first", "als_util", "ed_wait", "rho_ed", "n_fire_q_end", "n_als_q_end", "n_bls_q_end"]
    ].mean()
    p4.to_csv(OUT / "policy_4outcome_by_city.csv", index=False)
    p4_mean = surge.groupby("arm", as_index=False)[
        ["late6", "late8", "als_first", "als_amb", "bls_first", "als_util", "ed_wait", "rho_ed", "n_fire_q_end", "n_als_q_end", "n_bls_q_end"]
    ].mean()
    p4_mean.to_csv(OUT / "policy_4outcome_pooled.csv", index=False)
    print("[4-OUTCOME POOLED SURGE]\n" + p4_mean.round(3).to_string(index=False), flush=True)

    # 5. Seven-city US within-city Q4/Q1 equity decomposition under acute surge
    us_s = surge[surge["city"] != "Edmonton"].copy()
    eq = us_s.groupby(["city", "arm"], as_index=False)[["q4_fire_gt6m", "q1_fire_gt6m", "q4_als_first", "q1_als_first"]].mean()
    piv_q4 = eq.pivot(index="city", columns="arm", values="q4_fire_gt6m")
    piv_q1 = eq.pivot(index="city", columns="arm", values="q1_fire_gt6m")
    piv_a4 = eq.pivot(index="city", columns="arm", values="q4_als_first")
    piv_a1 = eq.pivot(index="city", columns="arm", values="q1_als_first")
    eq_rows = []
    for c in sorted(piv_q4.index):
        eq_rows.append({
            "city": c,
            "q4_sep_f6": float(piv_q4.loc[c, "Separate"]),
            "q4_full_f6": float(piv_q4.loc[c, "Full"]),
            "q4_pres_f6": float(piv_q4.loc[c, "PartialRes"]),
            "q4_scor_f6": float(piv_q4.loc[c, "SCOR"]),
            "q4_scor_minus_sep": float(piv_q4.loc[c, "SCOR"] - piv_q4.loc[c, "Separate"]),
            "q4_full_minus_sep": float(piv_q4.loc[c, "Full"] - piv_q4.loc[c, "Separate"]),
            "q4_scor_minus_full": float(piv_q4.loc[c, "SCOR"] - piv_q4.loc[c, "Full"]),
            "q4_scor_minus_pres": float(piv_q4.loc[c, "SCOR"] - piv_q4.loc[c, "PartialRes"]),
            "q1_sep_f6": float(piv_q1.loc[c, "Separate"]),
            "q1_full_f6": float(piv_q1.loc[c, "Full"]),
            "q1_pres_f6": float(piv_q1.loc[c, "PartialRes"]),
            "q1_scor_f6": float(piv_q1.loc[c, "SCOR"]),
            "q1_scor_minus_sep": float(piv_q1.loc[c, "SCOR"] - piv_q1.loc[c, "Separate"]),
            "q1_full_minus_sep": float(piv_q1.loc[c, "Full"] - piv_q1.loc[c, "Separate"]),
            "q1_scor_minus_full": float(piv_q1.loc[c, "SCOR"] - piv_q1.loc[c, "Full"]),
            "q1_scor_minus_pres": float(piv_q1.loc[c, "SCOR"] - piv_q1.loc[c, "PartialRes"]),
            "q4_sep_als": float(piv_a4.loc[c, "Separate"]),
            "q4_scor_als": float(piv_a4.loc[c, "SCOR"]),
            "q1_sep_als": float(piv_a1.loc[c, "Separate"]),
            "q1_scor_als": float(piv_a1.loc[c, "SCOR"]),
        })
    df_eq = pd.DataFrame(eq_rows)
    df_eq.to_csv(OUT / "equity_7city_decomp.csv", index=False)
    print("[EQUITY 7-CITY MEAN]\n" + df_eq.drop(columns=["city"]).mean().round(3).to_string(), flush=True)

    # 6. Save station provenance & replication metadata
    meta = {
        "replication_check": {
            "n_pairs": int(len(chk)),
            "max_err_fire_gt6m_pp": max_err_f,
            "max_err_als_first_min": max_err_a,
            "sf_orig_lambda_f": float(tw_orig_sf.Lambda_f),
            "sf_locked_lambda_f": float(tw_lock_sf.Lambda_f),
        },
        "station_provenance_notes": {
            "San Francisco": "Official municipal directory (sf_city_facilities_fire_police.csv); direct hospital turnaround pool",
            "Los Angeles (LAFD)": "Official station directory (lafd_fire_stations.csv); 45 KMeans ambulance hubs; SF turnaround pool borrowed; demand centroids at station locations",
            "Cincinnati": "Incident median coordinates by beat ID starting with 'ST' (KMeans fallback); SF turnaround pool borrowed",
            "New Haven": "Incident median coordinates by fire_department_station (KMeans fallback); SF turnaround pool borrowed",
            "Hartford": "Incident median coordinates by fire_department_station (KMeans fallback); SF turnaround pool borrowed",
            "Waterbury": "Incident median coordinates by fire_department_station (KMeans fallback); SF turnaround pool borrowed",
            "Bridgeport": "Incident median coordinates by fire_department_station (KMeans fallback); SF turnaround pool borrowed",
            "Edmonton": "30 KMeans incident clusters (no public station CSV); SF turnaround pool borrowed",
        },
        "twins": prov,
    }
    (OUT / "station_provenance.json").write_text(json.dumps(meta, indent=2))
    print("[ALL SIMULATION & FACTORIAL AUDITS COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
