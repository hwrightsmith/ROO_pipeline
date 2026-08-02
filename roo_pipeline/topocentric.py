"""ECEF satellite position -> apparent topocentric RA/Dec, as seen from the
Remote Observatory. Uses Skyfield (not raw ITRS-frame astropy math) because
it correctly iterates for light-travel time and applies aberration — at
QZSS's ~36,000 km range those are sub-arcsecond-to-arcsecond effects that
matter at the precision we're thresholding on.
"""

import numpy as np
import pandas as pd
from skyfield.api import load, wgs84, Distance
from skyfield.toposlib import ITRSPosition

# Remote Observatory location, from roo_analysis2
ROO_LAT_DEG = -37.680589141
ROO_LON_DEG = 145.061634327
ROO_HEIGHT_M = 155.083

_planets = load("de421.bsp")
_earth = _planets["earth"]
_observer = _earth + wgs84.latlon(ROO_LAT_DEG, ROO_LON_DEG, ROO_HEIGHT_M)
_timescale = load.timescale()


def ecef_to_topocentric_radec(x_km: np.ndarray, y_km: np.ndarray, z_km: np.ndarray,
                               times_utc: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    times_utc = pd.to_datetime(times_utc)
    if times_utc.dt.tz is None:
        times_utc = times_utc.dt.tz_localize("UTC")

    sf_time = _timescale.from_datetimes(list(times_utc.dt.to_pydatetime()))
    sat_itrs = ITRSPosition(Distance(km=[np.asarray(x_km), np.asarray(y_km), np.asarray(z_km)])) + _earth
    ra, dec, _ = _observer.at(sf_time).observe(sat_itrs).apparent().radec()

    return np.asarray(ra._degrees), np.asarray(dec.degrees)
