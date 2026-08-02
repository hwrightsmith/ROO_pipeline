"""Collapse each image's several candidate detections down to the one most
likely to be QZS-3, using the pixel-consistency score: the candidate that
keeps reappearing near the same spot across nearby-in-time frames.

If every candidate in an image scores 0 (no corroboration from any other
frame), we still have to pick one to keep row-per-image, but it's a guess —
those get flagged low_confidence rather than silently trusted.
"""

import pandas as pd


def select_best_candidate(df: pd.DataFrame, score_col: str = "pixel_score",
                           group_col: str = "filename", min_score: int = 3) -> pd.DataFrame:
    """min_score: below this, a "top" score is more likely a one-off coincidental
    match between two unrelated false positives than real corroboration — checked
    empirically (score 1-2 picks were wrong ~95% of the time; score >=3 essentially
    never was, in the confirmed subset).
    """
    idx = df.groupby(group_col)[score_col].idxmax()
    selected = df.loc[idx].copy()
    selected["low_confidence"] = selected[score_col] < min_score
    return selected.reset_index(drop=True)
