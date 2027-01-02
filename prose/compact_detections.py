"""Detections too compact for their brightness, such as cosmic-ray hits (#86).

A star's thresholded area grows with its peak, roughly as a power law, so
log(area) against log(peak) is close to a line over a frame's detections. A
cosmic ray reaches a star-like peak in a few pixels, without PSF wings, and
falls far below that line. On the Sinistro reference in #86 the hit sits
22.2 robust sigma below the relation. No real source on that frame or its
two neighbours is more than 4.3 sigma below, and on a TOI-942 Sinistro frame
the lowest is 6.3 sigma below.

The relation starts with a median-slope fit per frame, followed by sigma
clipping and refitting. The initial fit limits the influence of unusually
bright hits and saturated stars. It assumes a compact PSF: in defocused data
a donut's peak no longer tracks its area, so leave the cut off there.

Near the detection threshold a real star's area falls faster than the line, so
a faint star can sit far below it. A star still covers more pixels than
fainter stars do, and a hit covers fewer, so a region is rejected only if it
is also smaller than the typical fainter region. A hit with fewer than
``MIN_FAINTER_REGIONS`` fainter regions is therefore kept.
"""

import numpy as np
from scipy.stats import theilslopes

MIN_FIT_REGIONS = 10  # below this many usable regions the fit is skipped
MAX_SEED_REGIONS = 256  # bound the number of pairwise slopes in the initial fit
CLIP_SIGMA = 3.0  # residuals beyond this many sigma are left out of the next fit
CLIP_ITERATIONS = 3
MIN_FAINTER_REGIONS = 3  # fainter regions needed to judge a region's area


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
    if np.ptp(log_peak) == 0:
        return None
    seed = np.arange(log_peak.size)
    if seed.size > MAX_SEED_REGIONS:
        seed = np.argsort(log_peak, kind="stable")[
            np.linspace(0, seed.size - 1, MAX_SEED_REGIONS, dtype=int)
        ]
    fit = theilslopes(log_area[seed], log_peak[seed])
    coef = (fit.slope, fit.intercept)
    kept = np.ones(log_area.size, dtype=bool)
    roundoff = np.finfo(float).eps * np.max(np.abs(log_area))
    for iteration in range(CLIP_ITERATIONS + 1):
        residual = log_area - np.polyval(coef, log_peak)
        centre = np.median(residual[kept])
        sigma = 1.4826 * np.median(np.abs(residual[kept] - centre))
        if not sigma > roundoff:
            return None
        inliers = kept & (np.abs(residual - centre) < CLIP_SIGMA * sigma)
        if (
            iteration == CLIP_ITERATIONS
            or inliers.sum() < MIN_FIT_REGIONS
            or np.ptp(log_peak[inliers]) == 0
        ):
            break
        kept = inliers
        coef = np.polyfit(log_peak[kept], log_area[kept], 1)
    out = np.full(areas.shape, np.nan)
    out[usable] = (residual - centre) / sigma
    return out


def too_compact(areas, peaks, min_area_sigma: float) -> np.ndarray:
    """Mask of regions more than ``min_area_sigma`` sigma below the area-peak
    line and smaller than the median region fainter than them.

    All False when the cut is off (0) or the line cannot be fitted.
    """
    flagged = np.zeros(np.shape(areas), dtype=bool)
    if min_area_sigma == 0:
        return flagged
    deficit = area_deficit_sigma(areas, peaks)
    if deficit is None:
        return flagged
    areas = np.asarray(areas, dtype=float)
    peaks = np.asarray(peaks, dtype=float)
    usable = np.isfinite(deficit)
    for i in np.flatnonzero(usable & (deficit < -min_area_sigma)):
        fainter = areas[usable & (peaks < peaks[i])]
        flagged[i] = fainter.size >= MIN_FAINTER_REGIONS and areas[i] < np.median(
            fainter
        )
    return flagged
