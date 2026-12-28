#!/usr/bin/env python
"""Step A1-A2: select the 72 Path B stations and write stations.txt + locations.csv.

Station selection:
  * load MLAI_PROJECT/data/processed/ground/station_master.csv (320 rows,
    preserves GNN node order) and clean_station_master_72.csv (72 rows);
  * match on exact station name (case-sensitive);
  * keep the 72 and sort by their position in station_master.csv (never alphabetize).

Outputs (default: MLAI_PROJECT/work/, gitignored):
  stations.txt  72 names, one per line
  locations.csv Location,Latitude,Longitude,Altitude (metres), same order

Usage (from any directory):
    python MLAI_PROJECT/gnn_ready_export/select_stations.py
    python MLAI_PROJECT/gnn_ready_export/select_stations.py --out-dir path_b_shared/01_early_drop
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
GROUND_DIR = REPO_ROOT / "MLAI_PROJECT" / "data" / "processed" / "ground"
WORK_DIR = REPO_ROOT / "MLAI_PROJECT" / "work"


def main() -> None:
    parser = argparse.ArgumentParser(description="A1-A2: select 72 stations, write stations.txt + locations.csv")
    parser.add_argument("--out-dir", default=str(WORK_DIR),
                        help="output directory (default: MLAI_PROJECT/work)")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(GROUND_DIR / "station_master.csv")
    clean72 = pd.read_csv(GROUND_DIR / "clean_station_master_72.csv")

    master_order = {name: i for i, name in enumerate(master["station_name"])}
    missing = [n for n in clean72["station_name"] if n not in master_order]
    assert not missing, f"station names missing from station_master.csv: {missing}"

    clean72 = clean72.copy()
    clean72["_master_pos"] = clean72["station_name"].map(master_order)
    clean72 = clean72.sort_values("_master_pos")
    stations = clean72["station_name"].tolist()

    assert len(stations) == 72, f"expected 72 stations, got {len(stations)}"
    assert len(set(stations)) == 72, "duplicate station names in selection"
    assert clean72[["latitude", "longitude", "elevation"]].notna().all().all(), "blank coordinates/elevation"

    (out_dir / "stations.txt").write_text("\n".join(stations) + "\n", encoding="utf-8")

    with open(out_dir / "locations.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Location", "Latitude", "Longitude", "Altitude"])
        for _, row in clean72.iterrows():
            writer.writerow([row["station_name"], row["latitude"], row["longitude"], row["elevation"]])

    lat = clean72["latitude"].astype(float)
    lon = clean72["longitude"].astype(float)
    alt = clean72["elevation"].astype(float)
    assert ((lat > 26.0) & (lat < 31.0)).all(), "latitude outside plausible Nepal range"
    assert ((lon > 80.0) & (lon < 89.0)).all(), "longitude outside plausible Nepal range"
    assert ((alt > 60.0) & (alt < 5000.0)).all(), "altitude outside plausible Nepal range"

    print(f"stations.txt:  {len(stations)} stations -> {out_dir / 'stations.txt'}")
    print(f"locations.csv:  {len(clean72)} rows -> {out_dir / 'locations.csv'}")
    print(f"latitude range:  {lat.min():.2f} .. {lat.max():.2f}")
    print(f"longitude range: {lon.min():.2f} .. {lon.max():.2f}")
    print(f"altitude range:  {alt.min():.1f} .. {alt.max():.1f} m")
    print(f"first/last station: {stations[0]} .. {stations[-1]}")


if __name__ == "__main__":
    main()
