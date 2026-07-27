"""The 'truth' track: confirmed real QZS-3 positions used to judge everything else.

Expects a simple CSV with columns time, ra, dec — e.g. points you've confirmed
by eye in AstroImageJ. Positions at arbitrary timestamps are found by linear
interpolation between the two nearest confirmed points, so the fact the
satellite's track drifts over the night is handled automatically as long as
your confirmed points are spread across the run.
"""

import numpy as np
import pandas as pd


class TruthTrack:
    def __init__(self, times: pd.Series, ra: pd.Series, dec: pd.Series):
        order = np.argsort(times.values)
        self._epochs = times.values[order].astype("datetime64[ns]").astype("int64") / 1e9
        self._ra = ra.values[order]
        self._dec = dec.values[order]

    def position_at(self, times: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        epochs = times.values.astype("datetime64[ns]").astype("int64") / 1e9
        out_of_range = (epochs < self._epochs.min()) | (epochs > self._epochs.max())
        if out_of_range.any():
            n = int(out_of_range.sum())
            raise ValueError(
                f"{n} timestamps fall outside the confirmed truth track's time range "
                f"({self._epochs.min()} - {self._epochs.max()}); add more confirmed points."
            )
        ra = np.interp(epochs, self._epochs, self._ra)
        dec = np.interp(epochs, self._epochs, self._dec)
        return ra, dec


def load_truth_track(path: str, time_col: str = "time", ra_col: str = "ra",
                      dec_col: str = "dec") -> TruthTrack:
    df = pd.read_csv(path)
    df[time_col] = pd.to_datetime(df[time_col])
    return TruthTrack(df[time_col], df[ra_col], df[dec_col])
