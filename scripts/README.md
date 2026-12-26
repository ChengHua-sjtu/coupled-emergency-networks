# San Francisco analyses for Tables S4B and S13C

Run these commands from the repository root. The Python packages are in
[requirements.txt](../requirements.txt). The downloader uses `curl`. The
simulation uses `patch` and the existing C++20 build command (`g++`).

```sh
python3 -m pip install -r requirements.txt
python3 scripts/fetch_sf_cad.py
python3 scripts/reproduce_sf_tables.py
```

The second command reads [DataSF Fire Department Calls for Service](https://data.sfgov.org/d/nuek-vuh3)
in calendar quarters and saves four local files under `data/raw/sf_supplement/`.
It skips existing years. For a fresh download, pass a new directory with
`--raw DIR` to both scripts. To use existing extracts, skip the download and run
`python3 scripts/reproduce_sf_tables.py --raw DIR`. Each file must be named
`sf_cad_YYYY.parquet` and contain the fields in [fetch_sf_cad.py](fetch_sf_cad.py).
The limited extracts omit locations and are separate from the full city model inputs.
Keep the raw files local.

The runner writes aggregate estimates and simulation draws under `results/`.
Use `--results DIR` for a separate output directory or `--check-only` to check
existing outputs. The reference extract contains 1,429,172 unit records.
DataSF revisions, record order for simultaneous arrivals, and numerical
library versions can affect exact reproduction. The reference run used Python
3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.18.1 and PyArrow 27.0.0.

## Table S4, Panel B

[sf_engine_occupancy.py](sf_engine_occupancy.py) analyzes 191,093 medical calls
attended by both an engine and an ambulance, including either arrival order.
It counts ambulances in hospital turnaround immediately before call receipt,
capping each interval at four hours. It adjusts for demand in five prior
time windows and absorbs calendar date, hour of week, station area and call
type. The pointwise 95% intervals use day and station-area clustering.

The file `results/sf_engine_occupancy.csv` reports associations in seconds per
additional ambulance in turnaround. The pre-arrival interval ends at engine
availability or ambulance arrival, whichever comes first, and is zero when
the ambulance arrives first. The post-arrival interval is the remainder.

| Engine occupancy | Estimate | 95% interval |
| --- | ---: | ---: |
| Total | 8.21 | [6.25, 10.17] |
| Before ambulance arrival | 7.95 | [6.87, 9.03] |
| After ambulance arrival | 0.26 | [−1.32, 1.83] |

These are observational associations. Administrative availability times do
not establish when a unit physically left a scene or handed over care.

## Table S13, Panel C

[sf_early_release.py](sf_early_release.py) applies [a small patch](sf_early_release.patch)
to a temporary copy of the engine. The standard simulation and build stay
unchanged. All files below are in `results/sf_release/`.

- **five_minute_check.csv** counts calls where the first eligible fire unit
  was recorded as available at least 300 seconds before ambulance arrival.
  In 2022–2025 this occurred in 4,425 of 161,246 fire-first calls (2.7%).
  Unit ID breaks ties for the earliest fire arrival.
- **validation_by_gap.csv** compares rates of *any* clearance before ambulance
  arrival. The 2022–2023 calibration cohort has 83,757 calls. The five groups
  use fire-to-ambulance arrival gaps of 0–2, 2–5, 5–10, 10–15 and 15–60 minutes.
  Upper endpoints are included except 60 minutes. The first calibration
  denominator excludes gaps of 30 seconds or less because eligible scenes
  last more than 30 seconds. The 2024–2025 comparison uses 77,489 calls.
  Only the release rule uses this time split. The city model stays fixed.
- **paired_seeds.csv** gives the percentage of fire responses over six minutes
  for each policy under surge and the Full FR minus SCOR difference per seed.
- **table_s13c.csv** gives the mean paired differences and two-sided 95%
  Student t intervals across 24 seeds (707 to 3030 in steps of 101).
  The intervals capture Monte Carlo variability at fixed model inputs.

For each group, six pilot seeds estimate the original early-clearance rate
`r` under full co-dispatch at baseline demand. Given the observed rate `p`,
the additional release clock has cumulative probability `(p - r) / (1 - r)`.
A separate random stream selects a checkpoint after fire arrival (31 seconds
or 2, 5, 10 or 15 minutes), or none. A unit can clear at the selected time
only if it is still active and the ambulance has yet to arrive. The model
does not use the future arrival gap to select that time. Compare simulated
and observed rates within groups because the mix of arrival gaps differs.

Both policy rows use the same surge settings, a 48-hour warmup and a 480-hour
run. The 300-second baseline handoff starts **after** ambulance arrival.
The five-minute statistic above describes observed clearances **before** arrival.

| Release mechanism | Full FR − SCOR (percentage points) | 95% interval |
| --- | ---: | ---: |
| Baseline 300-second handoff (`original`) | 6.13 | [5.83, 6.43] |
| Calibrated early release (`residual`) | 5.39 | [5.13, 5.64] |
