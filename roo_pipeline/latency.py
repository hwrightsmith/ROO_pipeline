"""Fit the camera-latency offset: the delay between the recorded shutter
command time and when the shutter actually opened.

For a grid of candidate offsets, we shift every observation timestamp by
that amount, evaluate the ephemeris there, and for each image take the
*smallest* separation among that image's candidate detections (on the
assumption the real satellite is present in most images and will be the
closest match to truth). The best offset minimizes the typical (median)
of those per-image best separations across the whole night.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .classify import angular_separation_arcsec
from .interpolate import interpolate_track
from .topocentric import ecef_to_topocentric_radec


@dataclass
class LatencyFitResult:
    best_offset_ms: float
    grid_ms: np.ndarray
    median_best_separation_arcsec: np.ndarray


def fit_camera_latency(matched: pd.DataFrame, track: pd.DataFrame,
                        timestamp_col: str, ra_col: str, dec_col: str,
                        offsets_ms=range(-3000, 3001, 100)) -> LatencyFitResult:
    offsets_ms = np.array(list(offsets_ms), dtype=float)
    medians = np.empty(len(offsets_ms))

    for i, offset_ms in enumerate(offsets_ms):
        shifted_times = matched[timestamp_col] + pd.to_timedelta(offset_ms, unit="ms")
        pos = interpolate_track(track, shifted_times)
        truth_ra, truth_dec = ecef_to_topocentric_radec(
            pos["x_km"].values, pos["y_km"].values, pos["z_km"].values, shifted_times
        )
        sep = angular_separation_arcsec(matched[ra_col], matched[dec_col], truth_ra, truth_dec)

        df = pd.DataFrame({"filename": matched["filename"].values, "sep": sep})
        best_per_image = df.groupby("filename")["sep"].min()
        medians[i] = best_per_image.median()

    best_idx = int(np.argmin(medians))
    return LatencyFitResult(
        best_offset_ms=float(offsets_ms[best_idx]),
        grid_ms=offsets_ms,
        median_best_separation_arcsec=medians,
    )
