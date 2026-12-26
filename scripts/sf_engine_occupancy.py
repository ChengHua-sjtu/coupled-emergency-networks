"""Table S4B. Engine occupancy per additional ambulance in hospital turnaround.

Run after fetching the 2022-2025 San Francisco CAD extracts. Only the three
aggregate, observational estimates and their pointwise intervals are written.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
CLOCKS = ["received_dttm", "on_scene_dttm", "available_dttm", "hospital_dttm"]
FIELDS = ["call_number", "unit_type", "call_type", "station_area"] + CLOCKS
OUTCOMES = ["total_s", "pre_s", "post_s"]


def load(raw):
    data = []
    for year in range(2022, 2026):
        part = pd.read_parquet(raw / f"sf_cad_{year}.parquet", columns=FIELDS)
        for clock in CLOCKS:
            part[clock] = pd.to_datetime(part[clock], errors="coerce", format="mixed")
        part["call_number"] = pd.to_numeric(part.call_number).astype("int64")
        data.append(part)
    sf = pd.concat(data, ignore_index=True)
    sf["medical"] = sf.call_type.str.contains("Medical", case=False, na=False)
    sf["ambulance"] = sf.unit_type.isin(["MEDIC", "PRIVATE", "BLS"])
    return sf


def match_calls(sf):
    # Preserve the original arrival-time sort, including its treatment of ties.
    amb = sf.loc[sf.medical & sf.ambulance & sf.received_dttm.notna() &
                 sf.on_scene_dttm.notna()].sort_values("on_scene_dttm", kind="quicksort")
    amb = amb.drop_duplicates("call_number")
    response = (amb.on_scene_dttm - amb.received_dttm).dt.total_seconds()
    # Drop the first day to allow prior demand histories.
    amb = amb.loc[(response > 12) & (response <= 3600) &
                  (amb.received_dttm >= "2022-01-02")].copy()

    duration = (sf.available_dttm - sf.on_scene_dttm).dt.total_seconds()
    engines = sf.loc[sf.medical & sf.unit_type.eq("ENGINE") &
                     (duration > 30) & (duration <= 10800)]
    engines = engines.sort_values("on_scene_dttm", kind="quicksort").drop_duplicates("call_number")
    engines = engines.loc[engines.received_dttm.notna()].set_index("call_number")
    z = amb.loc[amb.call_number.isin(engines.index)].copy()
    start = z.call_number.map(engines.on_scene_dttm)
    end = z.call_number.map(engines.available_dttm)
    # Include both arrival orders. The pre-arrival component cannot exceed engine occupancy.
    z["total_s"] = (end - start).dt.total_seconds()
    gap = (z.on_scene_dttm - start).dt.total_seconds()
    z["pre_s"] = gap.clip(lower=0, upper=z.total_s)
    z["post_s"] = z.total_s - z.pre_s
    z["date"] = z.received_dttm.dt.floor("D")
    z["hour_of_week"] = 24 * z.received_dttm.dt.dayofweek + z.received_dttm.dt.hour
    z["station_area"] = z.station_area.replace("", "missing").fillna("missing")
    return z


def seconds(series):
    return series.to_numpy(dtype="datetime64[s]").astype("int64")


def workload(sf, z):
    # Count hospital intervals in progress immediately before call receipt.
    # Cap elapsed time at four hours, including records without a clearance.
    h = sf.loc[sf.ambulance & (sf.received_dttm <= sf.hospital_dttm) &
               (sf.available_dttm.isna() | (sf.available_dttm > sf.hospital_dttm))]
    start = seconds(h.hospital_dttm)
    end = np.minimum(start + 14400, np.where(h.available_dttm.isna(), start + 14400,
                                           seconds(h.available_dttm)))
    q = seconds(z.received_dttm)
    z["stock"] = np.searchsorted(np.sort(start), q) - np.searchsorted(np.sort(end), q)
    # Five disjoint lookback windows for each of three event streams.
    calls = sf.loc[sf.received_dttm.notna()].drop_duplicates(["medical", "call_number"])
    streams = {"medical": seconds(calls.loc[calls.medical, "received_dttm"]),
               "other": seconds(calls.loc[~calls.medical, "received_dttm"]),
               "hospital": start}
    fields = ["stock"]
    for name, times in streams.items():
        times = np.sort(times)
        previous = np.searchsorted(times, q)
        for minutes in (15, 30, 60, 120, 240):
            index = np.searchsorted(times, q - 60 * minutes)
            field = f"{name}_{minutes}"
            z[field] = previous - index
            fields.append(field)
            previous = index
    return fields


def absorb(z, columns):
    # Alternating projections remove all four sets of fixed effects jointly.
    groups = [pd.factorize(z[key])[0] for key in ("date", "hour_of_week", "station_area", "call_type")]
    counts = [np.bincount(g) for g in groups]
    a = z[columns].to_numpy(dtype=float, copy=True)
    if not np.isfinite(a).all():
        raise ValueError("Missing or invalid regression data")
    for _ in range(250):
        error = 0.
        for group, count in zip(groups, counts):
            for col in a.T:
                means = np.bincount(group, weights=col) / count
                error = max(error, np.abs(means).max())
                col -= means[group]
        if error < 1e-8:
            return a, groups[0], groups[2]
    raise RuntimeError("Fixed effects did not converge")


def clustered(scores, inv, groups):
    g = pd.factorize(groups)[0]
    sums = np.stack([np.bincount(g, weights=col) for col in scores.T], axis=1)
    n, p = scores.shape
    k = len(sums)
    return k / (k - 1) * (n - 1) / (n - p) * (inv @ (sums.T @ sums) @ inv)


def estimate(sf):
    z = match_calls(sf)
    regressors = workload(sf, z)
    a, day, district = absorb(z, OUTCOMES + regressors)
    x = a[:, len(OUTCOMES):]
    gram = x.T @ x
    if np.linalg.matrix_rank(gram) != x.shape[1]:
        raise ValueError("Rank deficient design")
    inv = np.linalg.inv(gram + np.eye(x.shape[1]) * 1e-10)
    days, districts = day.max() + 1, district.max() + 1
    df = min(days, districts) - 1
    critical = t.ppf(0.975, df)
    rows = []
    for name, y in zip(OUTCOMES, a.T):
        beta = inv @ (x.T @ y)
        scores = x * (y - x @ beta)[:, None]
        # Two-way day and district clustering with covariance eigenvalue floor.
        cov = (clustered(scores, inv, day) + clustered(scores, inv, district)
               - clustered(scores, inv, day * districts + district))
        eig, u = np.linalg.eigh((cov + cov.T) / 2)
        se = np.sqrt((u[0] ** 2) @ np.maximum(eig, 0.))
        b = beta[0]
        rows.append(dict(endpoint=name, n=len(z), days=days, districts=districts, df=df,
                         b=b, se=se, lo95=b - critical * se, hi95=b + critical * se))
    if abs(rows[0]["b"] - rows[1]["b"] - rows[2]["b"]) > 1e-8:
        raise RuntimeError("Pre- and post-arrival coefficients do not sum to total occupancy")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/sf_supplement")
    parser.add_argument("--out", type=Path, default=ROOT / "results/sf_engine_occupancy.csv")
    args = parser.parse_args()
    results = estimate(load(args.raw))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    print(results.round(2).to_string(index=False))
