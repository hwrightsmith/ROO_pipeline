"""Column names and settings tied to the actual angles.csv / Overview.csv schema."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AnglesColumns:
    timestamp: str = "Date-obs_corrected_midexp"
    xpos: str = "XPOS"
    ypos: str = "YPOS"
    ra: str = "RA"
    dec: str = "DEC"
    rms: str = "RMS"
    rmsx: str = "RMSX"
    rmsy: str = "RMSY"
    d_ra: str = "dRA"
    d_dec: str = "dDec"


ANGLES_COLUMNS = AnglesColumns()

# Overview.csv has no header row: filename, object_count
OVERVIEW_COLUMN_NAMES = ["filename", "n_objects"]

# e.g. "00100357_QZS-3__MICHIBIKI-3__#42917U_0.500secs_Light.fit"
EXPOSURE_TIME_PATTERN = r"(\d+\.\d+)secs"

# Overview.csv ends with a "Total,<n>" summary row — not real image data
OVERVIEW_SUMMARY_ROW_LABEL = "Total"
