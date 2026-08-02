"""Brett's original heuristic, done in pixel space instead of sky coordinates:
the real satellite barely moves in XPOS/YPOS from frame to frame (the camera
tracks it), while false positives (background stars, noise, cosmic rays)
land at essentially random, non-repeating pixel positions.

This scores every detection by how many *other* detections — from different
images, within a time window — land close to it in pixel space. The real
satellite should keep reappearing near the same spot and score high; false
positives are mostly one-offs and should score near zero. Doesn't touch the
ephemeris/latency chain at all — a fully independent signal.
"""

import numpy as np
import pandas as pd


def pixel_consistency_score(df: pd.DataFrame, timestamp_col: str, xpos_col: str, ypos_col: str,
                             filename_col: str = "filename",
                             time_window_minutes: float = 30.0,
                             pixel_radius: float = 20.0) -> pd.Series:
    t = df[timestamp_col].values.astype("datetime64[ns]").astype("int64") / 1e9
    x = df[xpos_col].values.astype(float)
    y = df[ypos_col].values.astype(float)
    filenames = df[filename_col].values
    window_s = time_window_minutes * 60

    n = len(df)
    scores = np.zeros(n, dtype=int)

    for i in range(n):
        dt = np.abs(t - t[i])
        candidate = (dt <= window_s) & (filenames != filenames[i])
        dist = np.hypot(x[candidate] - x[i], y[candidate] - y[i])
        scores[i] = int((dist <= pixel_radius).sum())

    return pd.Series(scores, index=df.index)
