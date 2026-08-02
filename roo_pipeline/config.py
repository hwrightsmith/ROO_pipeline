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

# Camera latency: delay between the shutter command and the shutter actually
# opening, added to observation timestamps before computing the ephemeris
# truth position. Two candidates, pending supervisor sign-off — swap which
# one is active by commenting/uncommenting.
CAMERA_LATENCY_MS = 810  # Gehly et al. 2019 — established value for this telescope
# CAMERA_LATENCY_MS = 300  # fitted from this night's data instead (see latency.py) —
#                            sweep converges here across exposure groups + both
#                            halves of the night, with sub-arcsec residual

QZS3_SATELLITE_ID = "J07"

# All SP3 ephemeris files under here get loaded automatically — for a new
# observation night, just download that night's QZF Orbit file(s) from
# https://sys.qzss.go.jp/dod/en/archives.html into this folder and rerun;
# no code or filename pattern needs to change. Old files from other nights
# can stay too, they just get ignored (interpolate.py only uses whichever
# SP3 epochs actually surround a given observation's timestamp).
EPHEMERIS_GLOB = "data/ephemeris/*.sp3"
