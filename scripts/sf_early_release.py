"""San Francisco fire-first calls and the early-release sensitivity in Table S13C.

Run after fetching 2022-25 DataSF CAD extracts. Only aggregate statistics and
simulation results are written. Availability timestamps are administrative
records and do not establish a physical departure or a clinical handover.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
PILOT = range(101, 607, 101)
EVALUATION = range(707, 3031, 101)
GAPS = ["0_to_2", "2_to_5", "5_to_10", "10_to_15", "gt_15"]
ARMS = {"Full": (2, 0), "SCOR": (5, 2)}
COLUMNS = "call_number unit_id unit_type call_type received_dttm on_scene_dttm available_dttm".split()


def pairs(year, raw):
    """Use the first eligible unit on each side, breaking arrival ties by unit ID."""
    path = raw / f"sf_cad_{year}.parquet"
    data = pd.read_parquet(path, columns=COLUMNS, use_threads=False)
    data = data.loc[data.call_type.str.contains("Medical", case=False, na=False)].copy()
    for col in COLUMNS[-3:]:
        data[col] = pd.to_datetime(data[col], errors="coerce", format="mixed")

    def first(rows):
        return rows.sort_values(["on_scene_dttm", "unit_id"]).drop_duplicates(
            "call_number").set_index("call_number")

    amb = first(data[data.unit_type.isin(["MEDIC", "PRIVATE", "BLS"])].dropna(
        subset=["received_dttm", "on_scene_dttm"]))
    response = (amb.on_scene_dttm - amb.received_dttm).dt.total_seconds()
    amb = amb.loc[(response > 12) & (response <= 3600), "on_scene_dttm"]

    scene = (data.available_dttm - data.on_scene_dttm).dt.total_seconds()
    fire = data.unit_type.isin(["ENGINE", "TRUCK", "CHIEF", "RESCUE SQUAD", "RESCUE CAPTAIN"])
    f = first(data[fire & (scene > 30) & (scene <= 10800)])
    f["ambulance"] = amb
    gap = (f.ambulance - f.on_scene_dttm).dt.total_seconds()
    lead = (f.ambulance - f.available_dttm).dt.total_seconds()
    frame = pd.DataFrame({"year": year, "gap": gap, "lead": lead})
    return frame.loc[(gap > 0) & (gap < 3600)]


def observations(raw, out):
    frame = pd.concat([pairs(y, raw) for y in range(2022, 2026)], verify_integrity=True)
    train = frame[frame.year <= 2023]
    test = frame[frame.year >= 2024]
    summary = []
    for years, data in [("2022-25", frame), ("2022-23", train), ("2024-25", test)]:
        count = (data.lead >= 300).sum()
        summary.append(dict(period=years, pairs=len(data), early=(data.lead > 0).sum(),
                            at_least_300_s=count, percent_at_least_300_s=100 * count / len(data)))
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "five_minute_check.csv", index=False)
    print(summary.to_string(index=False))

    def counts(rows):
        # Right-closed groups in seconds. Only the calibration target excludes
        # gaps <= 30 s, when the scene-duration filter precludes early release.
        cut = pd.cut(rows.gap, [0, 120, 300, 600, 900, 3600], labels=GAPS)
        stats = (rows.lead > 0).groupby(cut, observed=False).agg(["size", "sum"])
        return stats.to_numpy(dtype=float)

    return counts(train[train.gap > 30]), counts(test)


def compile_engine(work):
    """Apply the extension to an isolated copy. Leave the standard engine untouched."""
    scripts = work / "scripts"
    scripts.mkdir()
    for name in ("coupled_des_3tier.cpp", "coupled_engine_3tier.py", "sc_hmf_3tier.py"):
        shutil.copyfile(ROOT / "scripts" / name, scripts / name)
    patch = Path(__file__).resolve().with_name("sf_early_release.patch")
    subprocess.run(["patch", "-s", "-F", "0", "-p1", "-i", str(patch)],
                   cwd=work, check=True, stdin=subprocess.DEVNULL)
    # Load the patched engine before any modules in the repository scripts directory.
    sys.path.insert(0, str(scripts))
    import coupled_engine_3tier as engine
    from sc_hmf_3tier import solve_sc_hmf_3tier

    lib = engine.compile_and_load_engine(force=True)
    lib.set_release_rule.argtypes = [np.ctypeslib.ndpointer(np.float64, shape=(5,), flags="C")]
    lib.get_release_bins.argtypes = [np.ctypeslib.ndpointer(np.float64, shape=(5, 2), flags="C")]
    lib.set_release_rule.restype = lib.get_release_bins.restype = None
    return engine, solve_sc_hmf_3tier, lib


def simulate(work, train, test, out):
    engine, solve, lib = compile_engine(work)
    twin = engine.TwinModel3Tier.from_npz(ROOT / "data/twins/san_francisco.npz")
    bays = max(4, twin.ed_bays)
    # Match the factorial archive: convert the float32 pool mean before division.
    background = max(0., .88 * bays / max(float(np.mean(twin.ed_offload_pool)), .1)
                     - twin.Lambda_m * twin.ed_trans_prob * 1.05)
    params = {
        "baseline": dict(ed_bays=bays, ed_bg_rate_hr=0., stress_m=1.),
        "surge": dict(ed_bays=bays, ed_bg_rate_hr=background, stress_m=1.05),
    }
    prices = {reg: solve(twin, policy=2, ed_srv_scale=1., re_solve_fd=True, **cfg).shadow_pi_f
              for reg, cfg in params.items()}
    cdf = {"original": np.zeros(5)}

    def run(regime, arm, rule, seed):
        policy, reserve = ARMS[arm]
        lib.set_release_rule(cdf[rule])
        result = engine.run_des_3tier(
            twin, policy=policy, seed=seed, T_warmup=48., T_sim=480., amb_als_reserve=reserve,
            enable_handoff_lockin=1, shadow_pi_f=prices[regime], scor_local_alpha=1.8,
            scor_shadow_scale=.025, ed_srv_scale=1., **params[regime])
        if not result["unit_conservation_ok"]:
            raise RuntimeError(f"Unit conservation failed: {regime}, {arm}, {rule}, {seed}")
        bins = np.zeros((5, 2))
        lib.get_release_bins(bins)
        return result["fire_gt6m_pct"], bins

    # Use six archived seeds for a baseline replication check and for estimating
    # spontaneous clearance r. None contributes to the 24-seed paired intervals.
    archive = pd.read_csv(ROOT / "results/factorial_extended_seeds.csv")
    ref = archive[archive.city == twin.city].set_index(
        ["ed", "stress", "arm", "seed"], verify_integrity=True)
    pilot = np.zeros((5, 2))
    for ed, regime in enumerate(("baseline", "surge")):
        for arm in ARMS:
            for seed in PILOT:
                rate, bins = run(regime, arm, "original", seed)
                reference_rate = ref.at[(ed, params[regime]["stress_m"], arm, seed), "late6"]
                np.testing.assert_allclose(rate, reference_rate, rtol=0, atol=1e-7)
                if regime == "baseline" and arm == "Full":
                    pilot += bins

    # The target p is any clearance before ambulance arrival. The five-minute
    # statistic above is descriptive. Solve p = r + (1-r)q for the added clock.
    p = train[:, 1] / train[:, 0]
    r = pilot[:, 1] / pilot[:, 0]
    q = (p - r) / (1 - r)
    if not (0 <= q[0] <= q[-1] <= 1 and np.all(np.diff(q) >= 0)):
        raise ValueError("Calibration did not produce a valid cumulative distribution")
    cdf["residual"] = q
    checks = pd.DataFrame(dict(
        bracket=GAPS, eligible_train_n=train[:, 0].astype(int), train_rate=p,
        baseline_pilot_rate=r, additional_cdf=q, test_n=test[:, 0].astype(int),
        test_rate=test[:, 1] / test[:, 0]))
    for rule in cdf:
        bins = sum(run("baseline", "Full", rule, seed)[1] for seed in EVALUATION)
        checks[rule + "_n"] = bins[:, 0].astype(int)
        checks[rule + "_rate"] = bins[:, 1] / bins[:, 0]
    checks.to_csv(out / "validation_by_gap.csv", index=False)

    # Table S13C compares policies under surge in both rows. "Baseline 300-s
    # handoff" refers to the original release mechanism, not baseline demand.
    rows = []
    for rule in cdf:
        for seed in EVALUATION:
            rates = {arm: run("surge", arm, rule, seed)[0] for arm in ARMS}
            rows.append(dict(rule=rule, seed=seed, **rates, diff_pp=rates["Full"] - rates["SCOR"]))
    draws = pd.DataFrame(rows)
    draws.to_csv(out / "paired_seeds.csv", index=False)
    table = []
    for rule, group in draws.groupby("rule", sort=False):
        diff = group.diff_pp
        half = t.ppf(.975, len(diff) - 1) * diff.sem()
        table.append(dict(rule=rule, paired_seeds=len(diff), full_minus_scor_pp=diff.mean(),
                          lo95=diff.mean() - half, hi95=diff.mean() + half))
    table = pd.DataFrame(table)
    table.to_csv(out / "table_s13c.csv", index=False)
    print(table.to_string(index=False, float_format="{:.2f}".format))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/sf_supplement")
    parser.add_argument("--output", type=Path, default=ROOT / "results/sf_release")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    training, validation = observations(args.raw, args.output)
    with TemporaryDirectory(prefix="sf-release-") as tmp:
        simulate(Path(tmp), training, validation, args.output)
