"""Lagrange interpolation of the satellite's ECEF track to arbitrary UTC
timestamps, matching the order-9 fit used in roo_analysis2 — the SP3 epochs
are 15 minutes apart, so a high-order local fit through the surrounding
points tracks the smooth orbital motion much better than linear interp.
"""

import numpy as np
import pandas as pd


def _lagrange_at(x_known: np.ndarray, y_known: np.ndarray, x_query: float, order: int) -> float:
    n = order + 1
    idx = np.searchsorted(x_known, x_query)
    lo = max(0, idx - n // 2)
    hi = min(len(x_known), lo + n)
    lo = max(0, hi - n)

    xs = x_known[lo:hi]
    ys = y_known[lo:hi]

    total = 0.0
    for i in range(len(xs)):
        term = ys[i]
        for j in range(len(xs)):
            if j != i:
                term *= (x_query - xs[j]) / (xs[i] - xs[j])
        total += term
    return total


def interpolate_track(track: pd.DataFrame, query_times: pd.Series, order: int = 9) -> pd.DataFrame:
    """track: DataFrame with time_utc, x_km, y_km, z_km (sorted, from sp3.load_satellite_track).
    query_times: timestamps to interpolate to.
    """
    t_known = track["time_utc"].values.astype("datetime64[ns]").astype("int64") / 1e9
    t_query = pd.to_datetime(query_times).values.astype("datetime64[ns]").astype("int64") / 1e9

    if t_query.min() < t_known.min() or t_query.max() > t_known.max():
        raise ValueError(
            "Query timestamps fall outside the loaded SP3 track's time range — "
            "load more/adjacent SP3 files to cover the full observation night."
        )

    x = np.array([_lagrange_at(t_known, track["x_km"].values, t, order) for t in t_query])
    y = np.array([_lagrange_at(t_known, track["y_km"].values, t, order) for t in t_query])
    z = np.array([_lagrange_at(t_known, track["z_km"].values, t, order) for t in t_query])

    return pd.DataFrame({"x_km": x, "y_km": y, "z_km": z}, index=query_times.index if hasattr(query_times, "index") else None)
