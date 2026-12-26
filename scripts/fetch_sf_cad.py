"""Fetch the limited DataSF extracts needed for Tables S4B and S13C.

No addresses, coordinates or patient names are requested. The source is public
and may be revised. Existing annual extracts are never overwritten.
"""
import argparse
import io
from pathlib import Path
import subprocess

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://data.sfgov.org/resource/nuek-vuh3.csv"
FIELDS = ("call_number unit_id unit_type call_type call_type_group station_area "
          "received_dttm dispatch_dttm on_scene_dttm available_dttm hospital_dttm").split()
LIMIT = 250000


def quarter(year, month):
    start = f"{year}-{month:02d}-01T00:00:00"
    end = f"{year + 1}-01-01T00:00:00" if month == 10 else f"{year}-{month+3:02d}-01T00:00:00"
    params = {
        "$select": ",".join(FIELDS),
        "$where": f"call_date >= '{start}' AND call_date < '{end}'",
        "$limit": str(LIMIT),
        "$order": "call_number,unit_id,rowid",
    }
    command = ["curl", "--fail", "--silent", "--show-error", "--location", "--compressed",
               "--retry", "3", "--max-time", "180", "--get", URL]
    for key, value in params.items():
        command.extend(["--data-urlencode", f"{key}={value}"])
    csv = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    frame = pd.read_csv(io.BytesIO(csv), dtype=str, keep_default_na=False)
    if list(frame.columns) != FIELDS or not 0 < len(frame) < LIMIT:
        raise ValueError(f"Unexpected schema or incomplete DataSF quarter starting {start}")
    print(start[:10], len(frame), "unit rows", flush=True)
    return frame


def fetch(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for year in range(2022, 2026):
        path = raw / f"sf_cad_{year}.parquet"
        if path.exists():
            print("Using existing", path)
            continue
        frame = pd.concat([quarter(year, month) for month in (1, 4, 7, 10)], ignore_index=True)
        payload = frame.to_parquet(engine="pyarrow", compression="zstd", index=False)
        with path.open("xb") as stream:
            stream.write(payload)
        print("Saved", year, len(frame), "unit rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/sf_supplement")
    fetch(parser.parse_args().raw)
