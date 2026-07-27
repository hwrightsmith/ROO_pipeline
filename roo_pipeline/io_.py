"""Loaders for angles.csv and Overview.csv."""

import re

import pandas as pd

from .config import (
    ANGLES_COLUMNS,
    EXPOSURE_TIME_PATTERN,
    OVERVIEW_COLUMN_NAMES,
    OVERVIEW_SUMMARY_ROW_LABEL,
)


def load_angles(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[ANGLES_COLUMNS.timestamp] = pd.to_datetime(df[ANGLES_COLUMNS.timestamp])
    return df


def load_overview(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=OVERVIEW_COLUMN_NAMES)

    df = df[df["filename"] != OVERVIEW_SUMMARY_ROW_LABEL].copy()
    df["n_objects"] = df["n_objects"].astype(int)

    exposure = df["filename"].str.extract(EXPOSURE_TIME_PATTERN, expand=False)
    if exposure.isna().any():
        bad = df.loc[exposure.isna(), "filename"].tolist()
        raise ValueError(f"Could not parse exposure time from filenames: {bad[:5]}")
    df["exposure_time"] = exposure.astype(float)

    return df.reset_index(drop=True)
