"""PSF extent from the stacked reference star: enclosed-energy radii and cutout size.

A Gaussian fit describes in-focus stars well, but a defocused star is a ring
whose Gaussian-fit FWHM overstates where its light lies (99% of it falls within
about 0.6-0.9 FWHM). Aperture and sky geometry are therefore sized from the
radii that enclose 90% and 99% of the light in the median ePSF stamp, falling
back to the Gaussian values when the stamp cannot be measured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Radii enclosing 90% / 99% of a 2-D Gaussian, in FWHM units:
# sqrt(-2 ln(1 - f)) * sigma, with sigma = FWHM / 2.3548.
GAUSS_R90_FWHM = 0.9114
GAUSS_R99_FWHM = 1.2891

MIN_CUTOUT_SIZE = 35  # default star cutout side [pix], also the floor
MAX_CUTOUT_SIZE = 201  # largest automatic cutout side [pix]
CUTOUT_HALF_FWHM = 2.5  # automatic cutout half-width [FWHM]
# Light is measured inside LIGHT_RADIUS_FWHM and the sky between that and
# SKY_OUTER_FWHM, so neighbours further out in a large stamp do not count.
# The Gaussian-fit FWHM overstates a defocused ring, so 2 FWHM encloses both
# Gaussian (r99 = 1.29 FWHM) and ring-shaped stars.
LIGHT_RADIUS_FWHM = 2.0
SKY_OUTER_FWHM = 2.5
# When the stamp is smaller than that, use its outer 20% for the sky.
SKY_BORDER_FRACTION = 0.8
MIN_SKY_WIDTH_PIX = 2.0
# Border brighter than this fraction of the peak means the star fills the stamp.
TRUNCATION_LEVEL = 0.05
# A drop below this fraction of peak surface brightness identifies the outskirts.
# A later rise above it marks a separate source outside the stellar profile.
PROFILE_EDGE_LEVEL = 0.002


@dataclass(frozen=True)
class PsfExtent:
    """Radii [pix] enclosing 90% and 99% of the star's light."""

    r90: float
    r99: float
    source: str  # "epsf" (measured) or "gaussian" (from FWHM)


def gaussian_extent(fwhm: float) -> PsfExtent:
    """Enclosed-energy radii of a Gaussian PSF with this FWHM."""
    fwhm = float(fwhm)
    return PsfExtent(GAUSS_R90_FWHM * fwhm, GAUSS_R99_FWHM * fwhm, "gaussian")


def _stamp_radius(shape: tuple[int, int]) -> np.ndarray:
    y, x = np.indices(shape)
    return np.hypot(x - (shape[1] - 1) / 2, y - (shape[0] - 1) / 2)


def _measurement_radii(shape: tuple[int, int], fwhm: float) -> tuple[float, float]:
    """Light radius and outer sky radius [pix] for a stamp of this shape."""
    half = min(shape) / 2
    r_light = min(LIGHT_RADIUS_FWHM * fwhm, SKY_BORDER_FRACTION * half)
    r_sky = min(SKY_OUTER_FWHM * fwhm, half)
    if r_sky - r_light < MIN_SKY_WIDTH_PIX:
        r_sky = half
    return r_light, r_sky


def _background_subtracted(
    stamp: np.ndarray, r_light: float, r_sky: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Radii and sky-subtracted values inside ``r_light``, or ``None`` when the
    sky ring is unusable or the star reaches it."""
    r = _stamp_radius(stamp.shape)
    finite = np.isfinite(stamp)
    border = stamp[(r >= r_light) & (r <= r_sky) & finite]
    if border.size == 0 or not finite.any():
        return None
    sky = float(np.median(border))
    floor = float(np.nanpercentile(stamp, 1))
    peak = float(np.nanmax(stamp))
    if not peak > floor:
        return None
    if (sky - floor) / (peak - floor) > TRUNCATION_LEVEL:
        return None
    inside = (r < r_light) & finite
    return r[inside], stamp[inside] - sky


def enclosed_energy_radii(stamp: np.ndarray | None, fwhm: float) -> PsfExtent:
    """Radii enclosing 90% / 99% of the light in a centred PSF stamp.

    Light is summed inside ``LIGHT_RADIUS_FWHM`` FWHM and the sky level is the
    median between that and ``SKY_OUTER_FWHM`` FWHM (the outer
    ``1 - SKY_BORDER_FRACTION`` of a smaller stamp). Falls back to
    :func:`gaussian_extent` when the stamp is missing, not 2-D, has no positive
    light, or the star reaches the border (truncated stamp).
    """
    fallback = gaussian_extent(fwhm)
    if stamp is None:
        return fallback
    stamp = np.asarray(stamp, dtype=float)
    if stamp.ndim != 2 or min(stamp.shape) < 5:
        return fallback
    fwhm = float(fwhm)
    if not np.isfinite(fwhm) or fwhm <= 0:
        return fallback
    r_light, r_sky = _measurement_radii(stamp.shape, fwhm)
    measured = _background_subtracted(stamp, r_light, r_sky)
    if measured is None:
        return fallback
    growth = _growth_curve(*measured)
    if growth is None:
        return fallback
    radii, cum = growth
    r90, r99 = (float(radii[np.argmax(cum >= q * cum[-1])]) for q in (0.90, 0.99))
    if r99 >= 0.95 * r_light:
        return fallback
    return PsfExtent(max(r90, 1.0), max(r99, r90, 1.0), "epsf")


def _growth_curve(
    r: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Enclosed light vs outer radius from the azimuthal-mean profile.

    Sum sky-subtracted pixels, preserving the major-axis wings. Use the
    radial median to locate the outskirts and the mean to detect a resolved
    neighbour rising beyond a valley. Return None for an unmeasurable tail.
    """
    if not r.size:
        return None
    ring = np.floor(r).astype(int)
    counts = np.bincount(ring)
    flux = np.bincount(ring, weights=values)
    # Mean, not median: a ring's summed flux must include the major-axis wings
    # of elongated stars. The cost is that residual neighbours inside the
    # stellar profile count in full; the ePSF stack already suppresses them,
    # and sources beyond the profile edge are cut off below.
    profile = np.divide(flux, counts, out=np.zeros_like(flux), where=counts > 0)
    # Locate the target peak with the ring medians. A bright resolved
    # neighbour can dominate the mean of a distant ring. Keep using the
    # summed flux for the energy so elongated target wings still count.
    median_profile = np.array(
        [np.median(values[ring == k]) if counts[k] else 0.0 for k in range(len(counts))]
    )
    occupied = np.flatnonzero(counts)
    k_peak = int(occupied[np.argmax(median_profile[occupied])])
    if not profile[k_peak] > 0:
        return None
    threshold = PROFILE_EDGE_LEVEL * profile[k_peak]
    at_edge = (median_profile <= threshold) | (profile <= threshold)
    outskirts = occupied[(occupied >= k_peak) & at_edge[occupied]]
    if not outskirts.size:
        return None
    edge = outskirts[0]
    stop = len(flux)
    # A bright companion can start lifting the mean before the median
    # reaches the outskirts. Keep the lowest occupied ring since the peak.
    inner = occupied[(occupied >= k_peak) & (occupied <= edge)]
    valley = inner[np.argmin(profile[inner])]
    for k in occupied[occupied > edge]:
        if profile[k] <= profile[valley]:
            valley = k
        # Overlapping wings can put the valley above the sky threshold.
        # Require a doubling there to distinguish a second peak from small
        # fluctuations in the declining target profile.
        elif profile[k] > max(threshold, 2 * profile[valley]):
            stop = valley + 1
            break
    if stop == len(flux) and profile[valley] > threshold:
        # A dark ring median alone is insufficient for a long, narrow PSF.
        # Accept a faint residual tail only within the 1% r99 flux budget,
        # and include that tail in the sum. Otherwise report the fallback.
        tail_flux = np.maximum(flux[edge + 1 :], 0).sum()
        if tail_flux > 0.01 * flux.sum():
            return None
    cum = np.cumsum(flux[:stop])
    if not np.isfinite(cum[-1]) or cum[-1] <= 0:
        return None
    return np.arange(1, stop + 1, dtype=float), cum


def required_cutout_size(fwhm: float) -> int:
    """Odd cutout side [pix] spanning ``CUTOUT_HALF_FWHM`` FWHM each way,
    clipped to ``[MIN_CUTOUT_SIZE, MAX_CUTOUT_SIZE]``."""
    fwhm = float(fwhm)
    if not math.isfinite(fwhm) or fwhm <= 0:
        return MIN_CUTOUT_SIZE
    size = 2 * math.ceil(CUTOUT_HALF_FWHM * fwhm) + 1
    return int(min(max(size, MIN_CUTOUT_SIZE), MAX_CUTOUT_SIZE))
