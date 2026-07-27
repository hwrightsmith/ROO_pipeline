"""End-to-end pipeline: load -> match exposure groups -> aberration correct ->
(optionally) classify against a truth track -> write one CSV per exposure time.
"""

import argparse
import os

from .aberration import apply_aberration_correction
from .classify import ThresholdSchedule, angular_separation_arcsec, classify
from .io_ import load_angles, load_overview
from .match import match_exposure_groups
from .truth import load_truth_track


def run(angles_path: str, overview_path: str, out_dir: str,
        truth_path: str | None = None,
        keep_arcsec: float = 2.0, flag_arcsec: float = 5.0) -> None:
    angles = load_angles(angles_path)
    overview = load_overview(overview_path)

    matched, missed_images = match_exposure_groups(angles, overview)
    matched = apply_aberration_correction(matched)

    os.makedirs(out_dir, exist_ok=True)

    if truth_path:
        truth = load_truth_track(truth_path)
        truth_ra, truth_dec = truth.position_at(matched["Date-obs_corrected_midexp"])
        matched["separation_arcsec"] = angular_separation_arcsec(
            matched["RA_corrected"], matched["DEC_corrected"], truth_ra, truth_dec
        )
        schedule = ThresholdSchedule.constant(keep_arcsec, flag_arcsec)
        matched = classify(matched, "Date-obs_corrected_midexp", "separation_arcsec", schedule)

    for exposure_time, group in matched.groupby("exposure_time"):
        out_path = os.path.join(out_dir, f"exposure_{exposure_time:.3f}s.csv")
        group.to_csv(out_path, index=False)

    missed_images.to_csv(os.path.join(out_dir, "missed_detections.csv"), index=False)

    print(f"Matched {len(matched)} detections across {matched['exposure_time'].nunique()} "
          f"exposure groups; {len(missed_images)} images had no detection.")
    if truth_path:
        counts = matched["classification"].value_counts().to_dict()
        print(f"Classification counts: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ROO satellite detection pipeline")
    parser.add_argument("angles_csv")
    parser.add_argument("overview_csv")
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--truth-csv", default=None,
                         help="CSV of confirmed real positions: time,ra,dec")
    parser.add_argument("--keep-arcsec", type=float, default=2.0)
    parser.add_argument("--flag-arcsec", type=float, default=5.0)
    args = parser.parse_args()

    run(args.angles_csv, args.overview_csv, args.out_dir,
        truth_path=args.truth_csv, keep_arcsec=args.keep_arcsec, flag_arcsec=args.flag_arcsec)


if __name__ == "__main__":
    main()
