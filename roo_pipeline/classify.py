"""Threshold-based KEEP / FLAG / REMOVE classification.

Thresholds can drift over the night (the satellite's on-sky track shifts,
so a fixed arcsec cutoff isn't right for the whole run). ThresholdSchedule
takes one or more (time, keep_arcsec, flag_arcsec) breakpoints and
interpolates between them; pass a single point for a constant threshold.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy import units as u


@dataclass
class ThresholdPoint:
    time: pd.Timestamp
    keep_arcsec: float
    flag_arcsec: float


class ThresholdSchedule:
    def __init__(self, points: list[ThresholdPoint]):
        if not points:
            raise ValueError("ThresholdSchedule needs at least one point")
        self._points = sorted(points, key=lambda p: p.time)
        self._epochs = np.array([p.time.timestamp() for p in self._points])
        self._keep = np.array([p.keep_arcsec for p in self._points])
        self._flag = np.array([p.flag_arcsec for p in self._points])

    @classmethod
    def constant(cls, keep_arcsec: float, flag_arcsec: float) -> "ThresholdSchedule":
        return cls([ThresholdPoint(pd.Timestamp.min, keep_arcsec, flag_arcsec)])

    def at(self, time: pd.Timestamp) -> tuple[float, float]:
        epoch = time.timestamp()
        keep = float(np.interp(epoch, self._epochs, self._keep))
        flag = float(np.interp(epoch, self._epochs, self._flag))
        return keep, flag

    def keep_series(self, times: pd.Series) -> pd.Series:
        epochs = times.map(lambda t: t.timestamp())
        return pd.Series(np.interp(epochs, self._epochs, self._keep), index=times.index)

    def flag_series(self, times: pd.Series) -> pd.Series:
        epochs = times.map(lambda t: t.timestamp())
        return pd.Series(np.interp(epochs, self._epochs, self._flag), index=times.index)


def angular_separation_arcsec(ra1, dec1, ra2, dec2) -> np.ndarray:
    c1 = SkyCoord(ra=np.asarray(ra1) * u.deg, dec=np.asarray(dec1) * u.deg)
    c2 = SkyCoord(ra=np.asarray(ra2) * u.deg, dec=np.asarray(dec2) * u.deg)
    return c1.separation(c2).arcsec


def classify(df: pd.DataFrame, timestamp_col: str, separation_col: str,
             schedule: ThresholdSchedule) -> pd.DataFrame:
    df = df.copy()
    keep_thresh = schedule.keep_series(df[timestamp_col])
    flag_thresh = schedule.flag_series(df[timestamp_col])

    sep = df[separation_col]
    df["keep_threshold_arcsec"] = keep_thresh
    df["flag_threshold_arcsec"] = flag_thresh

    df["classification"] = np.select(
        [sep <= keep_thresh, sep <= flag_thresh],
        ["KEEP", "FLAG"],
        default="REMOVE",
    )
    return df
