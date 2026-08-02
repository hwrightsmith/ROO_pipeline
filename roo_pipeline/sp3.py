"""Minimal SP3 (precise orbit) parser — just enough to pull one satellite's
ECEF position history out. Avoids georinex, which needs a manual source
patch to run (see roo_analysis2's README) and is overkill for reading one
satellite's P-records out of a handful of files.

SP3 format reference: epoch lines start with '*', satellite position
records start with 'P' + a 3-char satellite id (e.g. 'J07' for QZS-3),
followed by X, Y, Z in km and a clock offset we don't need.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

GPS_UTC_LEAP_SECONDS = 18


def _parse_epoch_line(line: str) -> datetime:
    # '*  2026  4 27  0  0  0.00000000'
    parts = line[1:].split()
    year, month, day, hour, minute = (int(p) for p in parts[:5])
    second = float(parts[5])
    return datetime(year, month, day, hour, minute) + timedelta(seconds=second)


def parse_sp3(path: str, satellite_id: str) -> pd.DataFrame:
    """Returns a DataFrame with columns time_utc, x_km, y_km, z_km for one satellite."""
    records = []
    current_epoch = None
    prefix = "P" + satellite_id

    with open(path) as f:
        for line in f:
            if line.startswith("*"):
                current_epoch = _parse_epoch_line(line)
            elif line.startswith(prefix):
                x, y, z = (float(v) for v in line[4:].split()[:3])
                records.append((current_epoch, x, y, z))

    if not records:
        raise ValueError(f"No records found for satellite '{satellite_id}' in {path}")

    df = pd.DataFrame(records, columns=["time_gps", "x_km", "y_km", "z_km"])
    df["time_utc"] = df["time_gps"] - pd.Timedelta(seconds=GPS_UTC_LEAP_SECONDS)
    return df.drop(columns="time_gps")


def load_satellite_track(paths: list[str], satellite_id: str) -> pd.DataFrame:
    """Parse and concatenate multiple SP3 files (e.g. adjacent days), sorted by time."""
    frames = [parse_sp3(p, satellite_id) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset="time_utc").sort_values("time_utc").reset_index(drop=True)
    return df
