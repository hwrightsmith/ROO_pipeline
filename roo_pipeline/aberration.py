"""Apply the stellar-aberration correction (dRA/dDec) to measured RA/DEC."""

import pandas as pd

from .config import ANGLES_COLUMNS as C


def apply_aberration_correction(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["RA_corrected"] = df[C.ra] + df[C.d_ra]
    df["DEC_corrected"] = df[C.dec] + df[C.d_dec]
    return df
