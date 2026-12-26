"""Cosmic-ray hits in photometric apertures, found by comparing exposures (#129).

A single image cannot reliably tell a cosmic-ray hit from sharp stellar
structure: L.A.Cosmic flags the cores of bright compact stars and the rims of
defocused ones. Across exposures the distinction is easy, which is how
multi-exposure rejection (e.g. HST CR-SPLIT, IRAF ``crreject``) works: a star
looks the same in neighbouring frames, a hit does not.

For every star and frame, the star's sky-subtracted stamp is compared with the
median of its stamps in the nearest frames, each aligned to the same
sub-pixel centre and normalized to unit flux. The reference is fitted to the
frame with a flux scale (which absorbs a flare), its Laplacian (a first-order
width change from seeing or focus) and its gradients (registration). A pixel
is hit when its residual is both significant and sharp (it stands out from its
3x3 median); smooth profile changes are neither.
A sample ``(aperture, star, frame)`` is flagged when the hit pixels inside the
aperture add more than ``aperture_sigma`` times the aperture's flux error.

Profiles must be sampled: below a FWHM of about ``MIN_FWHM_PIX`` a sub-pixel
shift cannot be interpolated, and the brightest stars' sharpest frames start
to be flagged (about 1 frame in 15 at 2 px on a 10^6 e- star, none at 3 px).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage

from prose.precision import _interpolate_flagged

# A star's reference profile is the median of ``2 CR_WINDOW`` frames: those
# whose profile width is closest to the frame's own, among the
# ``CR_SEARCH_FACTOR`` times as many frames nearest in time.
CR_WINDOW = 5
CR_SEARCH_FACTOR = 3
# Fewer neighbours than this give no reference; such samples are not flagged.
MIN_REFERENCE_FRAMES = 3
# A hit pixel's residual exceeds this many sigma, before and after removing
# its 3x3 median (sharpness).
CR_PIXEL_SIGMA = 5.0
# Neighbours of a hit pixel above this many sigma belong to the same hit.
CR_GROW_SIGMA = 2.5
# Profile mismatch between frames (focus, seeing, registration), as a
# fraction of the scaled reference, added to the pixel noise.
CR_SHAPE_FRACTION = 0.05
# A sample is flagged when its hit pixels add this many aperture errors.
CR_APERTURE_SIGMA = 2.0
# Extra stamp pixels beyond the largest aperture.
STAMP_MARGIN = 2
# Below this FWHM a star is undersampled for sub-pixel comparison.
MIN_FWHM_PIX = 3.0
# A larger fraction of hit target frames than this is not cosmic rays (even
# 300 s exposures put a hit in a few per cent of target apertures): the
# profile model is failing, so those frames are kept.
MAX_TARGET_HIT_FRACTION = 0.2


def stamp_half_size(max_radius_pix: float) -> int:
    """Half width of the stamps covering an aperture of ``max_radius_pix``."""
    if not np.isfinite(max_radius_pix) or max_radius_pix <= 0:
        raise ValueError("aperture radius must be positive and finite")
    return int(np.ceil(max_radius_pix)) + STAMP_MARGIN


def star_stamps(data: np.ndarray, xy: np.ndarray, half: int) -> np.ndarray:
    """``(star, 2 half + 1, 2 half + 1)`` stamps centred on each rounded ``xy``.

    Pixels beyond the image are NaN.
    """
    size = 2 * half + 1
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    out = np.full((len(xy), size, size), np.nan, dtype=np.float32)
    ny, nx = data.shape
    for j, (x, y) in enumerate(xy):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        ix, iy = int(np.round(x)), int(np.round(y))
        x0, y0 = ix - half, iy - half
        xs, ys = max(x0, 0), max(y0, 0)
        xe, ye = min(x0 + size, nx), min(y0 + size, ny)
        if xs >= xe or ys >= ye:
            continue
        out[j, ys - y0 : ye - y0, xs - x0 : xe - x0] = data[ys:ye, xs:xe]
    return out


def stack_stamps(stamps):
    """Align variable-width stamps on their central pixel; pad missing data."""
    size = max(stamp.shape[-1] for stamp in stamps)
    out = np.full(
        (len(stamps), stamps[0].shape[0], size, size), np.nan, dtype=np.float32
    )
    for t, stamp in enumerate(stamps):
        width = stamp.shape[-1]
        start = (size - width) // 2
        out[t, :, start : start + width, start : start + width] = stamp
    return out


def flag_cosmic_rays(
    stamps: np.ndarray,
    xy: np.ndarray,
    sky: np.ndarray,
    radii: np.ndarray,
    errors: np.ndarray,
    gain: float,
    read_noise: float,
    window: int = CR_WINDOW,
    pixel_sigma: float = CR_PIXEL_SIGMA,
    aperture_sigma: float = CR_APERTURE_SIGMA,
    workers: int | None = 1,
) -> np.ndarray:
    """``(aperture, star, time)`` mask of samples carrying a cosmic-ray hit.

    Parameters
    ----------
    stamps : (time, star, n, n) stamps from :func:`star_stamps`.
    xy : (time, star, 2) aperture centres in image pixels.
    sky : (time, star) background per pixel, in the stamps' units.
    radii : (time, aperture) aperture radii in pixels.
    errors : (aperture, star, time) aperture flux errors, in the same units.
    gain, read_noise : electrons per count and read noise in electrons.
    workers : threads over stars (``None``: one per CPU).
    """
    stamps = np.asarray(stamps, dtype=float)
    n_time, n_star, size, _ = stamps.shape
    radii = np.asarray(radii, dtype=float).reshape(n_time, -1)
    errors = np.asarray(errors, dtype=float)
    if not (np.isfinite(gain) and gain > 0):
        raise ValueError("gain must be positive and finite")
    xy = np.asarray(xy, dtype=float)
    sky = np.asarray(sky, dtype=float)

    def star_excess(j):
        return _star_hit_excess(
            stamps[:, j],
            xy[:, j],
            sky[:, j],
            radii,
            gain,
            read_noise,
            window,
            pixel_sigma,
        )

    # Stars are independent; scipy's interpolation releases the GIL.
    n_workers = max(1, min(int(workers or os.cpu_count() or 1), n_star))
    if n_workers > 1:
        with ThreadPoolExecutor(n_workers) as pool:
            excess = list(pool.map(star_excess, range(n_star)))
    else:
        excess = [star_excess(j) for j in range(n_star)]
    with np.errstate(invalid="ignore"):
        flags = np.stack(excess, axis=1) > aperture_sigma * errors
    return flags.reshape(radii.shape[1], n_star, n_time)


def fill_flagged(
    fluxes: np.ndarray, flagged: np.ndarray, stars: np.ndarray
) -> np.ndarray:
    """Replace ``flagged`` ``(aperture, star, time)`` samples, aperture by aperture.

    Each replaced sample follows the ensemble of ``stars``, as for clipped
    comparison samples (:func:`prose.precision._interpolate_flagged`).
    """
    fluxes = np.asarray(fluxes, dtype=float)
    flagged = np.asarray(flagged, dtype=bool)
    stars = np.asarray(stars, dtype=bool)
    if not stars.any():
        stars = np.ones(fluxes.shape[1], dtype=bool)
    out = fluxes.copy()
    for k in np.flatnonzero(flagged.any(axis=(1, 2))):
        out[k] = _interpolate_flagged(fluxes[k : k + 1], flagged[k], stars)[0]
    return out


def _star_hit_excess(
    stamps, xy, sky, radii, gain, read_noise, window, pixel_sigma
) -> np.ndarray:
    """``(aperture, time)`` flux of one star's hit pixels inside each aperture."""
    n_time, size, _ = stamps.shape
    half = size // 2
    frac = xy - np.round(xy)  # (time, (x, y)) offset from the stamp centre
    valid = np.all(np.isfinite(frac), axis=1)
    signal = stamps - sky[:, None, None]
    inside = np.isfinite(signal)
    norm_radius = np.nanmedian(radii[:, -1])
    yy, xx = np.indices((size, size)) - half
    shifter = _SplineShifter(signal)
    every = np.arange(n_time)
    centred = shifter.shifted(every, -np.nan_to_num(frac))
    disk = np.hypot(xx, yy) <= norm_radius
    flux = np.nansum(np.where(disk, centred, 0.0), axis=(1, 2))
    valid &= np.isfinite(flux) & (flux > 0)
    unit = centred / np.where(valid, flux, np.nan)[:, None, None]
    # second-moment width: frames of similar seeing make the reference
    width = np.nansum(
        np.where(disk, np.clip(unit, 0, None) * (xx**2 + yy**2), 0.0), axis=(1, 2)
    )

    excess = np.zeros((radii.shape[1], n_time))
    for t in np.flatnonzero(valid):
        neighbours = _neighbours(t, valid, window, width)
        if neighbours.size < MIN_REFERENCE_FRAMES:
            continue
        references = (
            shifter.shifted(neighbours, frac[t] - frac[neighbours])
            / flux[neighbours, None, None]
        )
        distance = np.hypot(xx - frac[t, 0], yy - frac[t, 1])
        hit, residual = _hit_pixels(
            signal[t],
            references,
            distance,
            sky[t],
            gain,
            read_noise,
            neighbours.size,
            pixel_sigma,
        )
        hit &= inside[t]
        if not hit.any():
            continue
        for k, radius in enumerate(radii[t]):
            in_aperture = hit & (distance <= radius + 0.5)
            excess[k, t] = residual[in_aperture].sum()
    return excess


def _hit_pixels(
    signal, references, distance, sky, gain, read_noise, n_reference, pixel_sigma
):
    """Hit mask and residual of one stamp against its fitted reference.

    The model is a least-squares combination of the reference frames' own
    profiles (as in LOCI PSF subtraction), plus the Laplacian and gradients
    of their median: the combination follows the frame's flux (a flare),
    seeing, focus and elongation, and the derivatives absorb what is left of
    a width change and of registration. What remains of a width change is a
    ring about the star, removed by subtracting the residual's median in each
    annulus of ``distance``; a hit covers a pixel or two of its annulus and
    stays. None of these terms is local, so none can reproduce a hit.
    """
    rings = np.maximum(np.round(distance).astype(int), 1)  # r < 1.5 pooled
    finite = np.isfinite(references)
    usable = np.isfinite(signal) & (finite.sum(axis=0) >= MIN_REFERENCE_FRAMES)
    if not finite.all():
        # Broader frames can have larger stamps. A shorter neighbouring
        # stamp should not veto the other measured profiles at this pixel.
        typical = np.ma.median(np.ma.array(references, mask=~finite), axis=0).filled(0)
        references = np.where(finite, references, typical)
    s = np.where(usable, signal, 0.0)
    refs = np.where(usable, references, 0.0)
    median = np.median(refs, axis=0)
    gy, gx = np.gradient(median)
    basis = np.concatenate([refs, [ndimage.laplace(median), gx, gy]])
    # Weight each pixel by its noise, so the faint wings constrain the fit
    # as much as the bright core does.
    # (floored at one electron, so a camera without read noise and a
    # pixel at or below the sky still gets a finite weight)
    pixel_variance = np.maximum(s + sky, 0.0) / gain + (read_noise / gain) ** 2
    weight = 1 / np.sqrt(np.maximum(pixel_variance, 1 / gain**2))
    keep = usable.copy()
    hit = np.zeros_like(usable)
    for _ in range(2):  # refit without the pixels a hit inflates
        coeffs, *_ = np.linalg.lstsq(
            (basis[:, keep] * weight[keep]).T, s[keep] * weight[keep], rcond=None
        )
        model = np.tensordot(coeffs, basis, axes=1)
        profile = np.maximum(model, 0.0)
        # Poisson and read noise of the frame, plus the median reference's
        # own noise (pi/2 per frame), plus a profile-mismatch term.
        poisson = np.maximum(model + sky, 0.0) / gain
        variance = (
            poisson * (1 + np.pi / (2 * n_reference))
            + (read_noise / gain) ** 2
            + (CR_SHAPE_FRACTION * profile) ** 2
        )
        sigma = np.sqrt(np.maximum(variance, 1 / gain**2))
        residual = _minus_ring_median(np.where(usable, s - model, 0.0), rings, keep)
        sharp = residual - ndimage.median_filter(residual, size=3, mode="nearest")
        hit = usable & (residual > pixel_sigma * sigma) & (sharp > pixel_sigma * sigma)
        hit |= (
            ndimage.binary_dilation(hit) & usable & (residual > CR_GROW_SIGMA * sigma)
        )
        keep = usable & ~hit
    return hit, residual


def _minus_ring_median(residual, rings, keep) -> np.ndarray:
    """``residual`` less its median over the ``keep`` pixels of each ring."""
    labels = np.unique(rings)
    medians = np.zeros(labels.max() + 1)
    counted = labels[np.isin(labels, rings[keep])]
    if counted.size:
        medians[counted] = ndimage.median(
            residual, labels=np.where(keep, rings, 0), index=counted
        )
    return residual - medians[rings]


def _neighbours(
    t: int, valid: np.ndarray, window: int, width: np.ndarray
) -> np.ndarray:
    """Reference frames for ``t``: of the valid frames nearest in time
    (``CR_SEARCH_FACTOR`` times ``2 window``), the ``2 window`` closest to
    its profile ``width``. Frame ``t`` itself is excluded."""
    frames = np.flatnonzero(valid)
    frames = frames[frames != t]
    by_time = np.argsort(np.abs(frames - t), kind="stable")
    candidates = frames[by_time[: 2 * window * CR_SEARCH_FACTOR]]
    by_width = np.argsort(np.abs(width[candidates] - width[t]), kind="stable")
    return np.sort(candidates[by_width[: 2 * window]])


class _SplineShifter:
    """Sub-pixel shifts of a stack of stamps by cubic-spline interpolation.

    Each stamp's spline coefficients are computed once and reused for every
    shift. Pixels within a pixel of missing data are NaN in a shifted stamp.
    """

    def __init__(self, stamps: np.ndarray):
        missing = ~np.isfinite(stamps)
        filled = np.where(missing, 0.0, stamps)
        self.coefficients = np.array(
            [ndimage.spline_filter(f, order=3, mode="nearest") for f in filled]
        )
        self.lost = ndimage.binary_dilation(
            missing, structure=np.ones((1, 3, 3), dtype=bool)
        )

    def shifted(self, frames: np.ndarray, offsets_xy: np.ndarray) -> np.ndarray:
        """Stamps ``frames`` moved by ``offsets_xy`` ((n, 2) or (2,), in x, y)."""
        frames = np.atleast_1d(np.asarray(frames))
        offsets = np.broadcast_to(np.asarray(offsets_xy, dtype=float), (frames.size, 2))
        out = np.empty((frames.size,) + self.coefficients.shape[1:])
        for n, (frame, (dx, dy)) in enumerate(zip(frames, offsets)):
            out[n] = ndimage.shift(
                self.coefficients[frame],
                (dy, dx),
                order=3,
                mode="nearest",
                prefilter=False,
            )
        return np.where(self.lost[frames], np.nan, out)
