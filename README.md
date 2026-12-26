# Cascading Delays Across Coupled Hospital, Ambulance, and Urban Fire Networks

Reproducible code, calibrated city models, derived summary tables, and figure-generation pipeline for:

> **Cascading delays across coupled hospital, ambulance, and urban fire networks**

This repository provides:
- A fast C++20 discrete-event simulation kernel (`scripts/coupled_des_3tier.cpp`) with a `ctypes` Python wrapper (`scripts/coupled_engine_3tier.py`) linking hospital emergency department offload bays, ambulance transport, and fire-station first-responder dispatch.
- A self-consistent heterogeneous mean-field solver (`scripts/sc_hmf_3tier.py`) for rapid equilibrium occupancy, capacity ratio (`C_3`), and conditional fire-delay shadow-price computation (`Coupled-SCOR`).
- Empirical analysis scripts for public computer-aided dispatch (CAD) archives across eight North American cities.
- Calibrated spatial city models (`data/twins/*.npz`), small public boundary files (`data/geo/`), and derived summary tables (`results/`) sufficient to run the unit-test suite and regenerate all main and supplementary figures without downloading gigabytes of raw CAD logs.

## Repository Layout

```text
.
├── scripts/
│   ├── coupled_des_3tier.cpp              # C++20 three-tier discrete-event simulation kernel
│   ├── coupled_engine_3tier.py            # Python ctypes wrapper & model container
│   ├── sc_hmf_3tier.py                    # Self-consistent heterogeneous mean-field solver
│   ├── test_3tier_suite.py                # Unit & exact-queueing verification suite
│   ├── step1_acquire_data.py              # Public CAD & weather acquisition helper
│   ├── step2_3tier_causality.py           # Panel regressions & empirical timing checks
│   ├── step3_build_8city_twins.py         # City model calibration builder
│   ├── step3b_empirical_tail_and_occ_audit.py
│   ├── step4_atlas_and_policies.py        # 128-network atlas, CELF rollout & policy sweeps
│   ├── step6_robustness_and_crisis_replay.py
│   ├── step7_iv_and_triage_robustness.py
│   ├── extract_fig_microdata.py
│   ├── run_new_empirical_audits.py        # SF next-alarm, turnaround stock, LA & 6-city 13-lag audits
│   ├── run_model_factorial_audits.py      # Factorial, 4-outcome policy & 7-city equity audits
│   ├── fetch_sf_cad.py                   # Download DataSF extracts for Tables S4B and S13C
│   ├── reproduce_sf_tables.py            # Run and verify both San Francisco analyses
│   ├── sf_engine_occupancy.py            # Table S4, Panel B
│   ├── sf_early_release.py               # Table S13, Panel C
│   └── generate_science_figures.py        # Regenerates Figs. 1–4 and S1–S8 (+ overlap audit)
├── data/
│   ├── twins/                             # Calibrated 8-city models (*.npz)
│   └── geo/                               # SF census tracts GeoJSON & Natural Earth 50m land shapefile
├── results/                               # Derived CSV/JSON tables & atlas reference outputs
│   └── atlas_ref/
├── Makefile
├── requirements.txt
└── LICENSE
```

## Quickstart

Requires Python 3.9+ and a C++20 compiler (`g++` or Apple `clang++`).

```bash
python3 -m pip install -r requirements.txt

# 1. Compile the C++20 simulation kernel and run unit tests
make test

# 2. Regenerate all 4 main and 8 supplementary figures into figures/
make figures

# 3. Optional: re-run model factorial, 4-outcome policy & equity audits
make factorial
```

`generate_science_figures.py` automatically runs a pixel-level bounding-box overlap check (`audit_label_overlaps`) on every generated figure.

## San Francisco analyses for Tables S4 and S13

After installing the Python packages in [Quickstart](#quickstart), run both analyses from the repository root. The download requires `curl`. The simulation uses `patch` and a C++20 compiler available as `g++`. It patches a temporary copy of the engine automatically.

```bash
# Download the 2022–2025 DataSF records to data/raw/sf_supplement/
python3 scripts/fetch_sf_cad.py

# Run both analyses and check the estimates and 95% intervals against the paper
python3 scripts/reproduce_sf_tables.py
```

The downloader skips years already present. If you have compatible files named `sf_cad_2022.parquet` through `sf_cad_2025.parquet` elsewhere, skip the download and run `python3 scripts/reproduce_sf_tables.py --raw DIR`, replacing `DIR` with their directory.

To run either analysis separately with the default data directory, use the corresponding command below.

| Analysis | Command | Main output |
|---|---|---|
| Table S4, Panel B · Hospital turnaround and fire-engine occupancy before and after ambulance arrival | `python3 scripts/sf_engine_occupancy.py` | `results/sf_engine_occupancy.csv` |
| Table S13, Panel C · Full FR versus SCOR under surge demand, with and without calibrated early release | `python3 scripts/sf_early_release.py` | `results/sf_release/table_s13c.csv` |

For Table S13, `results/sf_release/five_minute_check.csv` reports how often the first fire unit was recorded as available at least five minutes before ambulance arrival (2.7% in 2022–2025). The simulation uses rates of *any* early release, calibrated on 2022–2023 records and checked against 2024–2025 records.

Run `python3 scripts/reproduce_sf_tables.py --check-only` to verify existing outputs from both analyses. See the [detailed reproduction guide](scripts/README.md) for input fields, reference estimates and results for all 24 paired simulation seeds.

## Public Raw Data Sources

Large raw CAD archives (12.3 million deduplicated records) are omitted from this repository and can be downloaded directly from official municipal portals under `data/raw/` to re-run `run_new_empirical_audits.py` and `step2`–`step3`:

| Jurisdiction | Period | Source |
|---|---|---|
| San Francisco | 2022–2025 | DataSF Fire Department Calls for Service (`nuek-vuh3`) |
| Los Angeles | 2016–2026 | LAFD Response Metrics Raw Data (`n44u-wxe4`) |
| Cincinnati | 2023–2025 | Open Data Cincinnati Fire Incidents |
| Connecticut (4 cities) | 2018–2022 | CT Open Data NFIRS (`qem9-rt8k`: New Haven, Hartford, Waterbury, Bridgeport) |
| Edmonton | 2011–2026 | City of Edmonton Fire Response (`7hsn-idqi`) |
| Vulnerability | 2022 | CDC/ATSDR Social Vulnerability Index (SVI 2022) |

## License

Released under the [MIT License](LICENSE).
