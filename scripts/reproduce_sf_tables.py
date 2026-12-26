"""Run both San Francisco analyses and compare outputs to the reported values."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent


def check(results):
    """Compare actual estimates at publication precision, including both CI endpoints."""
    occ = pd.read_csv(results / "sf_engine_occupancy.csv").set_index("endpoint", verify_integrity=True)
    occ = occ.loc[["total_s", "pre_s", "post_s"]]
    np.testing.assert_array_equal(occ.n, [191093] * 3)
    np.testing.assert_array_equal(
        occ[["b", "lo95", "hi95"]].round(2).to_numpy(),
        [[8.21, 6.25, 10.17], [7.95, 6.87, 9.03], [0.26, -1.32, 1.83]],
    )
    release = results / "sf_release"
    calls = pd.read_csv(release / "five_minute_check.csv").set_index("period", verify_integrity=True)
    calls = calls.loc[["2022-25", "2022-23", "2024-25"]]
    np.testing.assert_array_equal(calls.pairs, [161246, 83757, 77489])
    np.testing.assert_array_equal(calls.at_least_300_s, [4425, 2380, 2045])
    np.testing.assert_allclose(calls.percent_at_least_300_s, 100 * calls.at_least_300_s / calls.pairs)
    gaps = pd.read_csv(release / "validation_by_gap.csv")
    np.testing.assert_array_equal(gaps.test_n, [27588, 28132, 14736, 3520, 3513])
    draws = pd.read_csv(release / "paired_seeds.csv")
    paired = draws.pivot(index="seed", columns="rule", values="diff_pp")
    np.testing.assert_array_equal(paired.index, np.arange(707, 3031, 101))
    np.testing.assert_allclose(draws.diff_pp, draws.Full - draws.SCOR)
    table = pd.read_csv(release / "table_s13c.csv").set_index("rule", verify_integrity=True)
    table = table.loc[["original", "residual"]]
    np.testing.assert_array_equal(table.paired_seeds, [24, 24])
    np.testing.assert_allclose(paired[table.index].mean(), table.full_minus_scor_pp)
    np.testing.assert_array_equal(
        table[["full_minus_scor_pp", "lo95", "hi95"]].round(2).to_numpy(),
        [[6.13, 5.83, 6.43], [5.39, 5.13, 5.64]],
    )
    print("San Francisco occupancy, early-release counts and paired intervals match the paper.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/sf_supplement")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--check-only", action="store_true", help="Read previously generated CSVs")
    args = parser.parse_args()
    if not args.check_only:
        for year in range(2022, 2026):
            path = args.raw / f"sf_cad_{year}.parquet"
            if not path.is_file():
                parser.error(f"Missing {path}. Run scripts/fetch_sf_cad.py or pass --raw DIR.")
        for script, flag, dest in [
            ("sf_engine_occupancy.py", "--out", "sf_engine_occupancy.csv"),
            ("sf_early_release.py", "--output", "sf_release"),
        ]:
            subprocess.run([sys.executable, str(SCRIPTS / script), "--raw", str(args.raw),
                            flag, str(args.results / dest)], check=True)
    check(args.results)


if __name__ == "__main__":
    main()
