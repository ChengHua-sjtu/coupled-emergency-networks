#!/usr/bin/env python3
"""Clean-room Paper B data acquisition: LAFD, CT 4 cities, Edmonton, CDC SVI 2022, TIGER Tracts, SF Tracts."""
from __future__ import annotations

import hashlib
import io
import json
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
RAW.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; ResearchPipeline/1.0)"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_binary(url: str, dst: Path, timeout: int = 120) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    req = urllib.request.Request(url, headers=HEADERS)
    total = 0
    with urllib.request.urlopen(req, timeout=timeout) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            total += len(chunk)
    tmp.replace(dst)
    return total


def stream_csv_to_parquet(url: str, out_parquet: Path, dtype_spec=None, timeout: int = 300) -> dict:
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_parquet.with_suffix(".parquet.tmp")
    req = urllib.request.Request(url, headers=HEADERS)
    writer = None
    total_rows = 0
    cols = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text_stream = io.TextIOWrapper(resp, encoding="utf-8", errors="replace", newline="")
        for chunk in pd.read_csv(text_stream, chunksize=250_000, dtype=str, keep_default_na=False):
            if cols is None:
                cols = [c.strip() for c in chunk.columns]
            chunk.columns = cols
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table)
            total_rows += len(chunk)
            print(f"  [{out_parquet.name}] streamed {total_rows:,} rows...", flush=True)
    if writer is not None:
        writer.close()
    tmp.replace(out_parquet)
    return {"path": str(out_parquet.relative_to(ROOT)), "rows": total_rows, "cols": cols or [], "bytes": out_parquet.stat().st_size, "sha256": sha256_file(out_parquet)}


def fetch_ct_4cities(out_parquet: Path) -> dict:
    cities = [
        "NEW HAVEN FIRE DEPARTMENT",
        "HARTFORD FIRE DEPARTMENT",
        "WATERBURY FIRE DEPARTMENT",
        "CITY OF BRIDGEPORT FIRE DEPT",
    ]
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_parquet.with_suffix(".parquet.tmp")
    frames = []
    for city in cities:
        offset = 0
        limit = 50000
        city_rows = 0
        while True:
            where = f"fire_department_name='{city}' AND reporting_year>='2018'"
            url = (
                "https://data.ct.gov/resource/qem9-rt8k.csv?"
                + urllib.parse.urlencode({"$where": where, "$order": ":id", "$limit": limit, "$offset": offset})
            )
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as r:
                txt = r.read().decode("utf-8", errors="replace")
            df = pd.read_csv(io.StringIO(txt), dtype=str, keep_default_na=False)
            if df.empty:
                break
            frames.append(df)
            city_rows += len(df)
            print(f"  [CT:{city}] fetched +{len(df):,} (total {city_rows:,})", flush=True)
            if len(df) < limit:
                break
            offset += limit
    all_df = pd.concat(frames, ignore_index=True)
    table = pa.Table.from_pandas(all_df, preserve_index=False)
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_parquet)
    return {
        "path": str(out_parquet.relative_to(ROOT)),
        "rows": int(len(all_df)),
        "by_city": {k: int(v) for k, v in all_df["fire_department_name"].value_counts().items()},
        "cols": list(all_df.columns),
        "bytes": out_parquet.stat().st_size,
        "sha256": sha256_file(out_parquet),
    }


def main():
    manifest = {
        "step": "step1_clean_room_acquisition",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "isolation_policy": "Zero files or scripts imported from Team A (nature_cities_rebuild_20261208 / Nature_Cities_Overleaf). Zero city overlap with Team A 9 cities.",
        "datasets": {},
    }

    # 1. Geographic & Equity open data (CDC SVI 2022 + TIGER 2022 Tracts + SF GeoJSON)
    geo_dir = RAW / "geo"
    geo_dir.mkdir(parents=True, exist_ok=True)
    for state in ["California", "Ohio", "Connecticut"]:
        dst = geo_dir / f"svi_2022_{state.lower()}.csv"
        if not dst.exists() or dst.stat().st_size < 10000:
            sz = download_binary(f"https://svi.cdc.gov/Documents/Data/2022/csv/states/{state}.csv", dst)
            print(f"[OK] SVI {state}: {sz/1e6:.2f} MB")
        manifest["datasets"][f"svi_2022_{state.lower()}"] = {"path": str(dst.relative_to(ROOT)), "bytes": dst.stat().st_size, "sha256": sha256_file(dst)}

    sf_gj = geo_dir / "sf_census_tracts_2020.geojson"
    if not sf_gj.exists() or sf_gj.stat().st_size < 10000:
        sz = download_binary("https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/0/query?where=STATE%3D%2706%27+AND+COUNTY%3D%27075%27&outFields=GEOID,NAME,CENTLAT,CENTLON&outSR=4326&f=geojson", sf_gj)
        print(f"[OK] SF Tracts GeoJSON: {sz/1e6:.2f} MB")
    manifest["datasets"]["sf_tracts_geojson"] = {"path": str(sf_gj.relative_to(ROOT)), "bytes": sf_gj.stat().st_size, "sha256": sha256_file(sf_gj)}

    gaz_zip = geo_dir / "2022_Gaz_tracts_national.zip"
    if not gaz_zip.exists() or gaz_zip.stat().st_size < 100000:
        sz = download_binary("https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2022_Gazetteer/2022_Gaz_tracts_national.zip", gaz_zip)
        print(f"[OK] Census Gazetteer Zip: {sz/1e6:.2f} MB")
    gaz_txt = geo_dir / "2022_Gaz_tracts_national.txt"
    if not gaz_txt.exists():
        with zipfile.ZipFile(gaz_zip) as zf:
            zf.extract("2022_Gaz_tracts_national.txt", geo_dir)
    manifest["datasets"]["census_tracts_gazetteer_2022"] = {"path": str(gaz_txt.relative_to(ROOT)), "bytes": gaz_txt.stat().st_size, "sha256": sha256_file(gaz_txt)}

    # 2. CT 4 Independent Cities (2018-2022)
    ct_pq = RAW / "ct" / "ct_4cities_2018_2022.parquet"
    if not ct_pq.exists():
        print("[START] Downloading CT 4 cities (New Haven, Hartford, Waterbury, Bridgeport)...")
        manifest["datasets"]["ct_4cities"] = fetch_ct_4cities(ct_pq)
    else:
        pf = pq.ParquetFile(ct_pq)
        manifest["datasets"]["ct_4cities"] = {"path": str(ct_pq.relative_to(ROOT)), "rows": pf.metadata.num_rows, "bytes": ct_pq.stat().st_size, "sha256": sha256_file(ct_pq)}

    # 3. Edmonton Fire+Medical Response (Canada)
    ed_pq = RAW / "edmonton" / "edmonton_fire_response_all.parquet"
    if not ed_pq.exists():
        print("[START] Streaming Edmonton CAD CSV -> Parquet...")
        manifest["datasets"]["edmonton"] = stream_csv_to_parquet("https://data.edmonton.ca/api/views/7hsn-idqi/rows.csv?accessType=DOWNLOAD", ed_pq)
    else:
        pf = pq.ParquetFile(ed_pq)
        manifest["datasets"]["edmonton"] = {"path": str(ed_pq.relative_to(ROOT)), "rows": pf.metadata.num_rows, "bytes": ed_pq.stat().st_size, "sha256": sha256_file(ed_pq)}

    # 4. Los Angeles LAFD (~9.22M unit rows)
    la_pq = RAW / "lafd" / "lafd_response_raw.parquet"
    if not la_pq.exists():
        print("[START] Streaming LAFD 9.2M-row CSV -> Parquet...")
        manifest["datasets"]["lafd"] = stream_csv_to_parquet("https://data.lacity.org/api/views/n44u-wxe4/rows.csv?accessType=DOWNLOAD", la_pq, timeout=600)
    else:
        pf = pq.ParquetFile(la_pq)
        manifest["datasets"]["lafd"] = {"path": str(la_pq.relative_to(ROOT)), "rows": pf.metadata.num_rows, "bytes": la_pq.stat().st_size, "sha256": sha256_file(la_pq)}

    (REPORTS / "step1_mac_acquisition.json").write_text(json.dumps(manifest, indent=2))
    print("[DONE] Mac clean-room acquisition complete -> reports/step1_mac_acquisition.json")


if __name__ == "__main__":
    main()
