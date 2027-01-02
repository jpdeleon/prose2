"""Find exposures broken by a telescope move or trail during the exposure (#156).

When the telescope moves during an exposure, every star is recorded twice
(or trailed). Alignment still succeeds, because one image of each star
matches the reference, and the frame's flux comes out wrong: on WASP-104,
MuSCAT2 g, 2020-02-27, frame ``MCT20_2002270428`` moved about 26 px, its
measured FWHM read 25.2 px against 8-10 px for the night, and the target's
differential flux was 1.12-1.23 instead of 1.

Neither sign alone is enough. The per-frame FWHM fit of a defocused star
often fails on single frames whose flux is fine (V1298 Tau, MuSCAT3,
2023-10-21: 22 such frames, none beyond 3.3 sigma in flux), and a single
flux outlier can be real. A frame is broken only when both agree: its FWHM
is far above the frames on *both* sides, so a real focus change (a step) or
a slow drift is never flagged, and its differential flux is a strong
outlier from the frames around it.
"""

from __future__ import annotations

import numpy as np

#: frames on each side that set a frame's local FWHM
FWHM_WINDOW = 5
#: a frame's FWHM is a spike above this many times the median of the frames
#: on each side
FWHM_SPIKE_FACTOR = 1.5
#: frames on each side that set a frame's local flux level and scatter
FLUX_WINDOW = 10
#: a frame's flux is an outlier beyond this many local robust sigmas
FLUX_OUTLIER_SIGMA = 5.0
#: fewest finite frames on each side for a frame to be judged
MIN_SIDE_FRAMES = 2
#: fewest finite frames around a frame, both sides together, for its flux to be
#: judged: the scatter of 4 frames calls 8% of pure noise a 5 sigma outlier,
#: that of 10 frames 1%
MIN_FLUX_NEIGHBOURS = 10
REASON = "fwhm_spike_and_flux_outlier"


def _sides(values: np.ndarray, i: int, window: int) -> tuple[np.ndarray, np.ndarray]:
    before = values[max(0, i - window) : i]
    after = values[i + 1 : i + 1 + window]
    return before[np.isfinite(before)], after[np.isfinite(after)]


def fwhm_spikes(fwhm, window: int = FWHM_WINDOW, factor: float = FWHM_SPIKE_FACTOR):
    """Frames whose FWHM exceeds ``factor`` times the median FWHM of the
    ``window`` frames before it *and* of the ``window`` frames after it."""
    fwhm = np.asarray(fwhm, dtype=float)
    spikes = np.zeros(len(fwhm), dtype=bool)
    for i, value in enumerate(fwhm):
        if not np.isfinite(value):
            continue
        before, after = _sides(fwhm, i, window)
        if len(before) < MIN_SIDE_FRAMES or len(after) < MIN_SIDE_FRAMES:
            continue
        spikes[i] = value > factor * np.median(before) and value > factor * np.median(
            after
        )
    return spikes


def flux_outliers(
    flux, window: int = FLUX_WINDOW, sigma: float = FLUX_OUTLIER_SIGMA
) -> np.ndarray:
    """Frames whose flux is more than ``sigma`` robust standard deviations
    from the median of the ``window`` frames on each side of it."""
    flux = np.asarray(flux, dtype=float)
    outliers = np.zeros(len(flux), dtype=bool)
    for i, value in enumerate(flux):
        if not np.isfinite(value):
            continue
        before, after = _sides(flux, i, window)
        if len(before) < MIN_SIDE_FRAMES or len(after) < MIN_SIDE_FRAMES:
            continue
        around = np.r_[before, after]
        if len(around) < MIN_FLUX_NEIGHBOURS:
            continue
        median = np.median(around)
        scatter = 1.4826 * np.median(np.abs(around - median))
        outliers[i] = scatter > 0 and abs(value - median) > sigma * scatter
    return outliers


def broken_frames(fwhm, flux) -> np.ndarray:
    """Frames whose FWHM is a spike and whose differential flux is an outlier."""
    fwhm = np.asarray(fwhm, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if fwhm.shape != flux.shape:
        raise ValueError(
            f"fwhm and flux differ in length ({fwhm.shape} vs {flux.shape})"
        )
    return fwhm_spikes(fwhm) & flux_outliers(flux)
