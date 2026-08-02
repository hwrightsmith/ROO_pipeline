"""Threshold-based KEEP / FLAG / REMOVE classification.

Thresholds can drift over the night (the satellite's on-sky track shifts,
so a fixed arcsec cutoff isn't right for the whole run). ThresholdSchedule
takes one or more (time, keep_arcsec, flag_arcsec) breakpoints and
interpolates between them; pass a single point for a constant threshold.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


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
    """Matches Kevin Yang's formula (ASRC paper eq. 4): sqrt(dRA^2 + dDEC^2) in
    arcsec, with no cos(DEC) scaling on the RA term. Technically not the true
    great-circle separation away from the celestial equator, but QZS-3 sits at
    ~5-6 deg DEC here (cos(6 deg) ~= 0.9945), so the gap from the correct
    formula is well under 1% for this target - kept for consistency with his
    established methodology. Flagged for Brett to confirm.
    """
    ra1, dec1, ra2, dec2 = np.asarray(ra1), np.asarray(dec1), np.asarray(ra2), np.asarray(dec2)
    d_ra_arcsec = (ra2 - ra1) * 3600
    d_dec_arcsec = (dec2 - dec1) * 3600
    return np.sqrt(d_ra_arcsec**2 + d_dec_arcsec**2)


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
