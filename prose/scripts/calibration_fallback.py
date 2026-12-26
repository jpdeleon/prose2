"""Search sibling night directories for calibration frames.

When a night's darks or flats for a band are missing, or present but not
exposure-matched (see ``calibrate_muscat2.select_darks_for_exposure``),
:func:`find_frames_in_other_nights` looks in nearby nights for a usable
replacement instead of failing or falling back to a mismatched local set.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from prose.utils import frames_from_obslog, scan_fits_headers

# Mirrors calibrate_muscat2.EXPOSURE_RTOL/EXPOSURE_ATOL: only exact exposure
# matches are trustworthy without a master bias.
EXPOSURE_RTOL = 1e-3
EXPOSURE_ATOL = 1e-2

NIGHT_DATE_FORMAT = "%y%m%d"

# Median sky [raw pixel units] below which a calibrated frame is suspicious.
# Bias drift within a night moves the sky by a few units only.
NEGATIVE_SKY_LIMIT = -20.0

# Increase when a change alters the pixels of calibrated frames, so that frames
# saved by an older version are calibrated again instead of reused.
# 2: unmatched darks are subtracted unscaled (#150).
CALIBRATION_VERSION = 2
CALIBRATION_VERSION_KEY = "CALVER"


def night_distance_days(night_a: str, night_b: str) -> int | None:
    """Absolute calendar distance in days between two ``YYMMDD`` night names.

    Returns ``None`` if either fails to parse, so callers (e.g. log
    formatting) can degrade gracefully instead of raising.
    """
    try:
        date_a = datetime.strptime(night_a, NIGHT_DATE_FORMAT)
        date_b = datetime.strptime(night_b, NIGHT_DATE_FORMAT)
    except ValueError:
        return None
    return abs((date_a - date_b).days)


def _nearby_nights(data_dir: Path, max_days: int) -> list[str]:
    """Sibling night directories under *data_dir*'s parent, nearest first."""
    try:
        target_date = datetime.strptime(data_dir.name, NIGHT_DATE_FORMAT)
    except ValueError:
        return []

    candidates: list[tuple[int, str]] = []
    for night_dir in data_dir.parent.iterdir():
        if not night_dir.is_dir() or night_dir.name == data_dir.name:
            continue
        try:
            night_date = datetime.strptime(night_dir.name, NIGHT_DATE_FORMAT)
        except ValueError:
            continue
        days = abs((night_date - target_date).days)
        if days <= max_days:
            candidates.append((days, night_dir.name))
    candidates.sort()
    return [name for _, name in candidates]


def find_frames_in_other_nights(
    data_dir: Path,
    band: str,
    kind: str,
    band_from: Callable[[str | None, int | None], str | None],
    exposure: float | None = None,
    exposure_rtol: float = EXPOSURE_RTOL,
    exposure_atol: float = EXPOSURE_ATOL,
    max_days: int = 90,
    instrument: str | None = None,
) -> tuple[list[str], str | None]:
    """Search sibling nights (by calendar distance) for *kind* frames in *band*.

    *kind* is ``"DARK"`` or ``"FLAT"`` (matched against the obslog ``OBJECT``
    column, case-insensitively). Only nights with obslog metadata are searched
    (see :func:`prose.utils.frames_from_obslog`), nearest first, within
    *max_days* of *data_dir*'s own night. When *exposure* is given, only frames
    within *exposure_rtol*/*exposure_atol* of it qualify; otherwise any frame
    of *kind* in *band* does.

    Returns ``(paths, source_night)``; ``([], None)`` when nothing qualifies
    within the search window.
    """
    data_dir = Path(data_dir)
    instrument = (instrument or data_dir.parent.name).lower()
    kind = kind.strip().upper()

    for night_name in _nearby_nights(data_dir, max_days):
        candidate_dir = data_dir.parent / night_name
        records = frames_from_obslog(candidate_dir, instrument)
        if not records:
            continue

        matches = []
        for rec in records:
            if rec["object"].strip().upper() != kind:
                continue
            if band_from(rec["filter"], rec["ccd"]) != band:
                continue
            if exposure is not None and (
                rec["exposure"] is None
                or not np.isclose(
                    rec["exposure"], exposure, rtol=exposure_rtol, atol=exposure_atol
                )
            ):
                continue
            matches.append(rec["path"])

        if matches:
            return sorted(set(matches)), night_name

    return [], None


def count_outdated_calibrated_frames(calib_dir: Path, raw_files: list) -> int:
    """Count saved calibrations of *raw_files* made by an older version.

    Every frame is checked because an interrupted recalibration leaves old and
    new frames side by side. Frames without a saved calibration are not counted.
    """
    expected = (Path(calib_dir) / f"{Path(f).stem}_calibrated.fits" for f in raw_files)
    headers = scan_fits_headers(
        [path for path in expected if path.is_file()],
        keys=(CALIBRATION_VERSION_KEY,),
        description="Checking calibrated frames",
    )
    current = str(CALIBRATION_VERSION)
    return sum(h.get(CALIBRATION_VERSION_KEY) != current for _, h in headers)


def warn_if_sky_negative(calibration, image, band: str, logger: logging.Logger) -> bool:
    """Warn when *calibration* leaves a clearly negative sky in *image*.

    This points to a dark that does not match the science frames. *image* is
    calibrated in place. *logger* is the caller's, so that the warning reaches
    the log file of the target. Returns whether the warning was logged.
    """
    calibration.run(image)
    sky = float(np.nanmedian(image.data))
    if not sky < NEGATIVE_SKY_LIMIT:
        return False
    logger.warning(
        f"[{band}] negative sky after calibration (median {sky:.0f}); "
        "check that the darks match the science frames"
    )
    return True
