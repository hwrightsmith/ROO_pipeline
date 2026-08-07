"""End-to-end pipeline: load -> match exposure groups -> aberration correct ->
clean (pick the real QZS-3 candidate per image) -> compare against ephemeris
truth -> write one CSV per exposure time.
"""

import argparse
import glob
import os

import pandas as pd

from .aberration import apply_aberration_correction
from .classify import angular_separation_arcsec
from .config import CAMERA_LATENCY_MS, EPHEMERIS_GLOB, QZS3_SATELLITE_ID
from .interpolate import interpolate_track
from .io_ import load_angles, load_overview
from .match import match_exposure_groups
from .pixel_track import pixel_consistency_score
from .select import select_best_candidate
from .sp3 import load_satellite_track
from .topocentric import ecef_to_topocentric_radec


def run(angles_path: str, overview_path: str, out_dir: str, sp3_glob: str = EPHEMERIS_GLOB) -> None:
    angles = load_angles(angles_path)
    overview = load_overview(overview_path)

    matched, missed_images = match_exposure_groups(angles, overview)
    matched = apply_aberration_correction(matched)

    # Each image usually has several candidate detections (real satellite +
    # false positives). Since the telescope tracks QZS-3, the real one stays
    # near the same XPOS/YPOS across nearby-in-time images, while false
    # positives (stray stars, noise, cosmic rays) don't repeat in the same
    # spot. pixel_score counts, for each detection, how many *other* images
    # (within a 30-minute window) had something within 20 pixels of it — a
    # high score means "this position keeps recurring", which is exactly
    # what a tracked satellite looks like and a one-off false positive
    # doesn't. For each image we then keep only the highest-scoring
    # candidate. If even the best candidate in an image scored below 3
    # (essentially no real corroboration — checked empirically, scores of
    # 1-2 turned out to be coincidental matches between two unrelated false
    # positives, not the satellite), we flag that image's pick as
    # low_confidence rather than trust it: most likely QZS-3 just wasn't
    # clearly detected in that image at all.
    matched["pixel_score"] = pixel_consistency_score(
        matched, "Date-obs_corrected_midexp", "XPOS", "YPOS"
    )
    cleaned = select_best_candidate(matched)

    os.makedirs(out_dir, exist_ok=True)

    if sp3_glob:
        sp3_paths = sorted(glob.glob(sp3_glob))
        if not sp3_paths:
            raise FileNotFoundError(f"No SP3 files matched {sp3_glob}")
        track = load_satellite_track(sp3_paths, QZS3_SATELLITE_ID)

        # separation_arcsec isn't used to filter anything here — the
        # pixel_score cleaning above already does that job. Truth_RA/Truth_DEC
        # and separation_arcsec are both written out as plain columns (not
        # just used internally) so the independently-computed true position
        # sits right next to the measured one in every output file — lets you
        # write your own Excel formula against real numbers and check it
        # against our value, rather than trusting a black-box column.
        shifted_times = cleaned["Date-obs_corrected_midexp"] + pd.to_timedelta(
            CAMERA_LATENCY_MS, unit="ms"
        )
        pos = interpolate_track(track, shifted_times)
        truth_ra, truth_dec = ecef_to_topocentric_radec(
            pos["x_km"].values, pos["y_km"].values, pos["z_km"].values, shifted_times
        )
        cleaned["Truth_RA"] = truth_ra
        cleaned["Truth_DEC"] = truth_dec
        cleaned["separation_arcsec"] = angular_separation_arcsec(
            cleaned["RA_corrected"], cleaned["DEC_corrected"], truth_ra, truth_dec
        )

    confirmed = cleaned[~cleaned["low_confidence"]]

    for exposure_time, group in confirmed.groupby("exposure_time"):
        out_path = os.path.join(out_dir, f"qzs3_confirmed_{exposure_time:.3f}s.csv")
        group.to_csv(out_path, index=False)

    cleaned[cleaned["low_confidence"]].to_csv(
        os.path.join(out_dir, "qzs3_low_confidence.csv"), index=False
    )
    missed_images.to_csv(os.path.join(out_dir, "missed_detections.csv"), index=False)

    print(f"{len(matched)} raw detections across {matched['filename'].nunique()} images "
          f"-> {len(cleaned)} images cleaned to one candidate each")
    print(f"{len(confirmed)} confirmed QZS-3 detections "
          f"({len(cleaned) - len(confirmed)} low-confidence, {len(missed_images)} zero-detection images)")
    for exposure_time, group in confirmed.groupby("exposure_time"):
        print(f"  {exposure_time}s: {len(group)} confirmed detections")


def main() -> None:
    parser = argparse.ArgumentParser(description="ROO satellite detection pipeline")
    parser.add_argument("angles_csv")
    parser.add_argument("overview_csv")
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--sp3-glob", default=EPHEMERIS_GLOB,
                         help="Glob for QZS-3 SP3 ephemeris files. Defaults to everything in "
                              "data/ephemeris/ — drop new nights' SP3 files there and this "
                              "picks them up automatically, no need to pass this flag.")
    args = parser.parse_args()

    run(args.angles_csv, args.overview_csv, args.out_dir, sp3_glob=args.sp3_glob)


if __name__ == "__main__":
    main()
