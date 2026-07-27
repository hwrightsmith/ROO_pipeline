"""Join angles.csv rows to their source image in Overview.csv.

angles.csv has no exposure-time/filename column. Rows sharing the same
timestamp are all detections from one image; Overview.csv has one row per
image, in the same order, with the count of detections in that image. We
walk both in lock-step and validate the group sizes line up.
"""

import pandas as pd

from .config import ANGLES_COLUMNS


class ExposureMatchError(ValueError):
    pass


def match_exposure_groups(angles: pd.DataFrame, overview: pd.DataFrame) -> pd.DataFrame:
    ts_col = ANGLES_COLUMNS.timestamp

    # Consecutive-identical-timestamp blocks, in file order (do not sort).
    block_id = (angles[ts_col] != angles[ts_col].shift()).cumsum()
    groups = angles.groupby(block_id, sort=False)

    n_detected_groups = groups.ngroups
    n_zero_object_images = int((overview["n_objects"] == 0).sum())
    n_expected_groups = len(overview) - n_zero_object_images

    if n_detected_groups != n_expected_groups:
        raise ExposureMatchError(
            f"angles.csv has {n_detected_groups} timestamp-groups but "
            f"Overview.csv has {n_expected_groups} images with n_objects > 0. "
            "Check both files cover the same run/order before proceeding."
        )

    overview_hits = overview[overview["n_objects"] > 0].reset_index(drop=True)

    matched_blocks = []
    for (_, group), (_, image_row) in zip(groups, overview_hits.iterrows()):
        if len(group) != image_row["n_objects"]:
            raise ExposureMatchError(
                f"Timestamp {group[ts_col].iloc[0]} has {len(group)} detections "
                f"but {image_row['filename']} reports n_objects={image_row['n_objects']}"
            )
        block = group.copy()
        block["filename"] = image_row["filename"]
        block["exposure_time"] = image_row["exposure_time"]
        matched_blocks.append(block)

    matched = pd.concat(matched_blocks, ignore_index=True)

    missed_images = overview[overview["n_objects"] == 0][["filename", "exposure_time"]].copy()
    missed_images["reason"] = "no_object_detected"

    return matched, missed_images
