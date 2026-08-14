"""Standalone CLI: parse QZS-3 SP3 ephemeris files and save the truth
positions to an Excel spreadsheet.

Two modes:
  - No --times-csv: dumps the raw SP3 epochs (every 15 min, whatever the
    loaded files cover) with their topocentric RA/DEC.
  - --times-csv given: interpolates the track to those exact timestamps
    instead (e.g. to match your angles.csv observation times).

Usage:
    python -m roo_pipeline.export_ephemeris --out ephemeris_data.xlsx
    python -m roo_pipeline.export_ephemeris --times-csv angles.csv --out ephemeris_data.xlsx
"""

import argparse
import glob
import os

import pandas as pd

from .config import EPHEMERIS_GLOB, QZS3_SATELLITE_ID
from .interpolate import interpolate_track
from .sp3 import load_satellite_track
from .topocentric import ecef_to_topocentric_radec


def run(sp3_glob: str, out_path: str, satellite_id: str = QZS3_SATELLITE_ID,
        times_csv: str | None = None, timestamp_col: str = "Date-obs_corrected_midexp") -> None:
    sp3_paths = sorted(glob.glob(sp3_glob))
    if not sp3_paths:
        raise FileNotFoundError(f"No SP3 files matched {sp3_glob}")
    track = load_satellite_track(sp3_paths, satellite_id)

    if times_csv:
        # Keep every original column (XPOS, YPOS, measured RA/DEC, etc.) and
        # just add the truth columns onto the end, so measured and truth
        # sit side by side in the same row, ready to compare in Excel.
        result = pd.read_excel(times_csv) if times_csv.lower().endswith((".xlsx", ".xls")) else pd.read_csv(times_csv)
        query_times = pd.to_datetime(result[timestamp_col])
        pos = interpolate_track(track, query_times)
    else:
        result = track[["time_utc", "x_km", "y_km", "z_km"]].reset_index(drop=True)
        query_times = result["time_utc"]
        pos = result[["x_km", "y_km", "z_km"]]

    ra, dec = ecef_to_topocentric_radec(pos["x_km"].values, pos["y_km"].values, pos["z_km"].values, query_times)
    result["Truth_RA"] = ra
    result["Truth_DEC"] = dec

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    result.to_excel(out_path, index=False, sheet_name="ephemeris")
    print(f"Wrote {len(result)} rows to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export QZS-3 ephemeris truth positions to Excel")
    parser.add_argument("--sp3-glob", default=EPHEMERIS_GLOB,
                         help="Glob for SP3 files, defaults to everything in data/ephemeris/")
    parser.add_argument("--satellite-id", default=QZS3_SATELLITE_ID)
    parser.add_argument("--times-csv", default=None,
                         help="Optional CSV with a timestamp column to interpolate to "
                              "(e.g. angles.csv). If omitted, dumps raw SP3 epochs instead.")
    parser.add_argument("--timestamp-col", default="Date-obs_corrected_midexp")
    parser.add_argument("--out", default="output/ephemeris_data.xlsx")
    args = parser.parse_args()

    run(args.sp3_glob, args.out, satellite_id=args.satellite_id,
        times_csv=args.times_csv, timestamp_col=args.timestamp_col)


if __name__ == "__main__":
    main()
