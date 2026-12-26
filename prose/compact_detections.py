"""Detections too compact for their brightness, such as cosmic-ray hits (#86).

A star's thresholded area grows with its peak, roughly as a power law, so
log(area) against log(peak) is close to a line over a frame's detections. A
cosmic ray reaches a star-like peak in a few pixels, without PSF wings, and
falls far below that line. On the Sinistro reference in #86 the hit sits
19.6 robust sigma below the relation. No real source on that frame or its
two neighbours is lower than 3.1 sigma, nor on a TOI-942 Sinistro frame
(4.8 sigma).

The relation is fitted per frame with sigma clipping, so saturated stars
(flat peaks, wide areas) and the hits themselves do not pull the line. It
assumes a compact PSF: in defocused data a donut's peak no longer tracks its
area, so leave the cut off there.
"""

import numpy as np

MIN_FIT_REGIONS = 10  # below this many usable regions the fit is skipped
CLIP_SIGMA = 3.0  # residuals beyond this many sigma are left out of the next fit
CLIP_ITERATIONS = 3


def validate_min_area_sigma(value: float) -> float:
    """Return ``value`` as a float, raising ValueError unless finite and >= 0."""
    value = float(value)
    if not (np.isfinite(value) and value >= 0):
        raise ValueError(f"min_area_sigma must be finite and >= 0, got {value}")
    return value


def area_deficit_sigma(areas, peaks) -> np.ndarray | None:
    """Robust residual, in sigma, of each region's log area from the fitted
    log(area)-log(peak) line; negative means smaller than its peak implies.

    Regions with a non-positive or non-finite area or peak get NaN. Returns
    ``None`` when fewer than ``MIN_FIT_REGIONS`` regions are usable or their
    scatter about the line is zero, since no cut can then be made.
    """
    areas = np.asarray(areas, dtype=float)
    peaks = np.asarray(peaks, dtype=float)
    if areas.shape != peaks.shape:
        raise ValueError("areas and peaks differ in length")
    usable = np.isfinite(areas) & np.isfinite(peaks) & (areas > 0) & (peaks > 0)
    if usable.sum() < MIN_FIT_REGIONS:
        return None
    log_peak = np.log10(peaks[usable])
    log_area = np.log10(areas[usable])
    kept = np.ones(log_area.size, dtype=bool)
    sigma = 0.0
    for _ in range(CLIP_ITERATIONS):
        if kept.sum() < MIN_FIT_REGIONS:
            return None
        coef = np.polyfit(log_peak[kept], log_area[kept], 1)
        residual = log_area - np.polyval(coef, log_peak)
        centre = np.median(residual[kept])
        sigma = 1.4826 * np.median(np.abs(residual[kept] - centre))
        if not sigma > 0:
            return None
        kept = np.abs(residual - centre) < CLIP_SIGMA * sigma
    out = np.full(areas.shape, np.nan)
    out[usable] = (residual - centre) / sigma
    return out


def too_compact(areas, peaks, min_area_sigma: float) -> np.ndarray:
    """Mask of regions more than ``min_area_sigma`` sigma below the
    area-peak line. All False when the cut is off (0) or cannot be fitted."""
    flagged = np.zeros(np.shape(areas), dtype=bool)
    if min_area_sigma == 0:
        return flagged
    deficit = area_deficit_sigma(areas, peaks)
    if deficit is None:
        return flagged
    return np.nan_to_num(deficit, nan=0.0) < -min_area_sigma
