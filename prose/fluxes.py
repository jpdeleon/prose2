import pickle
import warnings
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import interpolate

from prose import utils


def impute_nans(
    fluxes: np.ndarray, method: str = "linear", x: np.ndarray = None
) -> np.ndarray:
    """Impute NaN values in flux matrix using specified method.

    The Broeg et al. 2005 algorithm requires no NaNs in the flux matrix.
    This function handles realistic photometry NaN patterns (detector dropouts,
    cosmic rays masked, readout issues).

    Parameters
    ----------
    fluxes : np.ndarray
        Flux matrix with dimensions (star, flux) or (aperture, star, flux)
    method : str, optional
        Imputation method: "mean" (star-wise mean), "median" (star-wise median),
        "linear" (linear interpolation), "spline" (cubic spline),
        "forward_fill" (forward/backward fill). Default: "linear"
    x : np.ndarray, optional
        Sample positions (e.g. observation times) along the last axis, used by
        "linear" and "spline". Defaults to the frame index.

    Returns
    -------
    np.ndarray
        Imputed flux matrix (same shape as input)

    Notes
    -----
    "linear" and "spline" interpolate between observed samples only. Before
    the first or after the last observed sample the nearest observed value is
    held; values are never extrapolated.

    Completely masked stars (all NaNs) should be removed from the dataset
    in preprocessing, not imputed. This function handles partial gaps only.
    """
    if method not in ("mean", "median", "linear", "spline", "forward_fill"):
        raise ValueError(f"Unknown imputation method: {method}")

    result = fluxes.copy()
    x = np.arange(result.shape[-1], dtype=float) if x is None else np.asarray(x, float)
    if x.shape != (result.shape[-1],):
        raise ValueError("x must have one value per sample along the last axis")

    # Handle multi-dimensional (aperture, star, flux)
    if result.ndim == 3:
        for a in range(result.shape[0]):
            result[a, :, :] = impute_nans(result[a, :, :], method, x=x)
        return result

    # 2D (star, flux)
    for i in range(result.shape[0]):
        mask = np.isnan(result[i, :])
        if not np.any(mask):
            continue

        if method == "mean":
            mean_val = np.nanmean(result[i, :])
            if np.isfinite(mean_val):
                result[i, mask] = mean_val
        elif method == "median":
            median_val = np.nanmedian(result[i, :])
            if np.isfinite(median_val):
                result[i, mask] = median_val
        elif method in ("linear", "spline"):
            result[i, mask] = _interpolate_gaps(x, result[i, :], mask, method)
        elif method == "forward_fill":
            idx = np.where(~mask, np.arange(len(mask)), 0)
            idx = np.maximum.accumulate(idx)
            result[i, :] = result[i, idx]
            # Backward fill for leading NaNs
            mask = np.isnan(result[i, :])
            idx = np.where(~mask, np.arange(len(mask)), len(mask) - 1)
            idx = np.minimum.accumulate(idx[::-1])[::-1]
            result[i, mask] = result[i, idx[mask]]

    return result


def _interpolate_gaps(x, values, mask, method):
    """Values at ``x[mask]`` from the observed samples, holding edge values.

    Returns NaN for every gap when fewer than two samples are observed.
    """
    order = np.argsort(x[~mask], kind="stable")
    xo, yo = x[~mask][order], values[~mask][order]
    xq = x[mask]
    if len(xo) < 2:
        return np.full(len(xq), np.nan)
    # np.interp holds the first/last observed value outside [xo[0], xo[-1]].
    filled = np.interp(xq, xo, yo)
    if method == "spline" and len(xo) >= 4:
        inside = (xq > xo[0]) & (xq < xo[-1])
        try:
            filled[inside] = interpolate.CubicSpline(xo, yo)(xq[inside])
        except ValueError:
            pass  # duplicate sample positions: keep the linear values
    return filled


# Before estimating Broeg weights, each star's flux relative to the per-frame
# median of all stars is capped at this many robust (MAD) sigmas.
OUTLIER_CAP_SIGMA = 4.0
# The per-frame median needs this many stars to be robust to one hit star.
MIN_STARS_FOR_CAP = 3


def _cap_ensemble_outliers(dfluxes):
    """Normalized fluxes with each star's outliers capped, for weight estimation.

    Every star is divided by the per-frame median of all stars, a reference a
    minority of outlier-hit stars cannot move. Each ratio is capped at
    ``OUTLIER_CAP_SIGMA`` robust sigmas around its median, then multiplied back.

    The Broeg iteration builds its artificial light curve as a weighted mean,
    so uncapped outliers of any weighted star leak into every other star's
    light curve. With a robust scale (MAD) that shared noise makes all stars
    look alike, and faint stars hit by frequent cosmic rays keep as much weight
    as bright ones. With a plain std a single hit demotes a good star. Capping
    bounds each outlier but keeps it, so a star hit in many frames still gets
    a larger scatter. Only the weights see capped values; the differential
    light curves use the measured fluxes.
    """
    if dfluxes.shape[-2] < MIN_STARS_FOR_CAP:
        return dfluxes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frames
        ensemble = np.nanmedian(dfluxes, axis=-2, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = dfluxes / ensemble
        valid_ratio = np.isfinite(ensemble) & np.isfinite(ratio)
        ratio[~valid_ratio] = np.nan
        center, scatter = _robust_center_scatter(ratio)
        capped = np.clip(
            ratio,
            center - OUTLIER_CAP_SIGMA * scatter,
            center + OUTLIER_CAP_SIGMA * scatter,
        )
    # Keep the measured value wherever the cap is undefined.
    return np.multiply(capped, ensemble, out=dfluxes.copy(), where=np.isfinite(capped))


def weights(
    fluxes: np.ndarray, tolerance: float = 1e-3, max_iteration: int = 200, bins: int = 5
):
    """Returns the weights computed using Broeg 2005:
    https://ui.adsabs.harvard.edu/abs/2005AN....326..134B/abstract

    The weights are estimated on a copy of the fluxes in which each star's
    outliers against the per-frame median of all stars are capped at
    ``OUTLIER_CAP_SIGMA`` robust sigma (skipped below ``MIN_STARS_FOR_CAP``
    stars); see ``_cap_ensemble_outliers``. Stars that are constant or masked in
    the uncapped fluxes get zero weight.

    Parameters
    ----------
    fluxes : np.ndarray
        fluxes matrix with dimensions (star, flux)
    tolerance : float, optional
        the minimum standard deviation of weights difference to attain (meaning weights are stable), by default 1e-3
    max_iteration : int, optional
        maximum number of iterations to compute weights, by default 200
    bins : int, optional
        binning size (in number of points) to compute the white noise, by default 5

    Returns
    -------
    np.ndarray
        Broeg weights
    """

    # normalize, then cap outliers for the weight estimate only
    normalized = fluxes / np.expand_dims(np.nanmean(fluxes, -1), -1)
    dfluxes = _cap_ensemble_outliers(normalized)

    def weight_function(fluxes):
        # The larger of a robust (MAD) sigma and the std of the capped fluxes:
        # the MAD penalizes smooth variability (~1.05 x a sinusoid's amplitude,
        # against ~0.71 x for the std), the std penalizes frequent outliers.
        _, robust = _robust_center_scatter(fluxes)
        scale = np.fmax(robust[..., 0], np.nanstd(fluxes, axis=-1))
        # A zero scale (constant/masked star) yields inf here, which is converted
        # to a zero weight below; errstate only silences the divide-by-zero warning.
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1 / scale

    i = 0
    evolution = 1e25
    lcs = None
    weights = None
    last_weights = np.zeros(dfluxes.shape[0 : len(dfluxes.shape) - 1])

    # Broeg 2004 algorithm to find weights of comp stars:
    # https://ui.adsabs.harvard.edu/abs/2005AN....326..134B/abstract
    # --------------------------------------------------
    while evolution > tolerance and i < max_iteration:
        if i == 0:
            weights = weight_function(dfluxes)
            # Stars without scatter in the measured fluxes (constant or
            # masked) keep a zero weight; capping must not revive them.
            mask = np.where(~np.isfinite(weight_function(normalized)))
        else:
            # This metric is preferred from std to optimize over white noise and not red noise
            weights = weight_function(lcs)

        weights[~np.isfinite(weights)] = 0

        evolution = np.abs(
            np.nanmean(weights, axis=-1) - np.nanmean(last_weights, axis=-1)
        )

        last_weights = weights
        lcs, _ = diff(dfluxes, weights=weights)

        i += 1

    if weights.ndim == 1:
        weights[mask] = 0
    else:
        weights[0, mask] = 0

    return weights if weights.ndim == 1 else weights[0]


def _sum_other(values, axis=-1):
    """Sum all other entries, avoiding cancellation for dominant weights."""
    total = np.sum(values, axis=axis, keepdims=True)
    result = total - values
    risky = (np.abs(result) < 1e-8 * np.abs(total)) & (values != 0)
    if np.any(risky):
        # Stable exclusive sums retain small comparisons when one weight is
        # many orders of magnitude larger. No quadratic exclusion matrix.
        data = np.moveaxis(values, axis, -1)
        stable = np.zeros_like(data)
        stable[..., 1:] = np.cumsum(data[..., :-1], axis=-1)
        stable[..., :-1] += np.cumsum(data[..., :0:-1], axis=-1)[..., ::-1]
        result = np.where(risky, np.moveaxis(stable, -1, axis), result)
    return result


def diff(fluxes: np.ndarray, weights: np.ndarray = None, errors: np.ndarray = None):
    """Returns differential fluxes.

    If weights are specified, they are used to produce an artificial light curve by which all fluxes are differentiated (see Broeg 2005).
    https://ui.adsabs.harvard.edu/abs/2005AN....326..134B/abstract

    `fluxes` must not contain NaNs.

    Parameters
    ----------
    fluxes : np.ndarray
        fluxes matrix with dimensions (star, flux) or (aperture, star, flux)
    weights :np.ndarray, optional
        weights matrix with dimensions (star) or (aperture, star), by default None which simply returns normalized fluxes
    errors: np.ndarray, optionnal
        errors matrix with the same dimensions as fluxes, (star, flux) or (aperture, star, flux)

    Returns
    -------
    np.ndarray
        Differential fluxes if weights is provided, else normalized fluxes
    """
    diff_fluxes = fluxes / np.expand_dims(np.nanmean(fluxes, -1), -1)
    diff_errors = (
        errors / np.abs(np.expand_dims(np.nanmean(fluxes, -1), -1))
        if errors is not None
        else None
    )
    if weights is not None:
        # not to divide flux by itself
        weighted_fluxes = diff_fluxes * np.expand_dims(weights, -1)
        if weighted_fluxes.ndim == 2:
            weighted_fluxes = weighted_fluxes[None, ...]
        other_weights = _sum_other(weights)
        # see broeg 2005:
        # https://ui.adsabs.harvard.edu/abs/2005AN....326..134B/abstract
        # errstate silences the divide-by-zero warning when a star has no valid
        # comparison stars (all other weights zero); the result stays NaN as before.
        with np.errstate(divide="ignore", invalid="ignore"):
            artificial_light_curve = (
                _sum_other(weighted_fluxes, axis=-2)
            ) / np.expand_dims(other_weights, -1)
            diff_fluxes = diff_fluxes / artificial_light_curve
        if errors is not None:
            diff_errors = errors / np.expand_dims(np.nanmean(fluxes, -1), -1)
            weighted_errors = diff_errors**2 * np.expand_dims(weights, -1) ** 2
            if weighted_errors.ndim == 2:
                weighted_errors = weighted_errors[None, ...]
            with np.errstate(divide="ignore", invalid="ignore"):
                artificial_variance = _sum_other(
                    weighted_errors, axis=-2
                ) / np.expand_dims(other_weights**2, -1)
                # Propagate y = normalized_target / artificial_light_curve.
                # Treat the fitted weights and time-series means as fixed.
                diff_errors = np.sqrt(
                    diff_errors**2 + diff_fluxes**2 * artificial_variance
                ) / np.abs(artificial_light_curve)
        else:
            diff_errors = None

    return diff_fluxes, diff_errors


# A comparison at or below zero flux in more than this fraction of frames
# (off the detector, masked, or lost in the sky) cannot normalise the target:
# one such star made a whole light curve unusable (#146).
MAX_NONPOSITIVE_FRACTION = 0.10


def usable_comparisons(fluxes):
    """Stars of a ``(star, time)`` matrix that can serve as comparisons.

    A star must be finite on every frame, positive on average, and at or
    below zero on at most :data:`MAX_NONPOSITIVE_FRACTION` of the frames.
    Stars masked by ``Fluxes.mask_stars`` (set to -1) fail the last two.
    """
    fluxes = np.asarray(fluxes, dtype=float)
    finite = np.all(np.isfinite(fluxes), axis=-1)
    with np.errstate(invalid="ignore"):
        nonpositive = np.mean(fluxes <= 0, axis=-1)
        positive_mean = np.mean(fluxes, axis=-1) > 0
    return finite & positive_mean & (nonpositive <= MAX_NONPOSITIVE_FRACTION)


def auto_diff_1d(fluxes, i=None, errors=None):
    """
    Automatic differential photometry on a single light curve.

    Parameters
    ----------
    fluxes : np.ndarray
        fluxes matrix with dimensions (star, flux)
    i : int, optional
        index of target star, by default None
    errors : np.ndarray, optional
        errors matrix with the same dimensions as fluxes, by default None

    Returns
    -------
    np.ndarray
        Differential fluxes
    np.ndarray
        Weights of the comparison stars
    np.ndarray, optional
        Differential errors
    """
    w = weights(fluxes)

    # to retain minimal set of comparison stars
    if i is not None:
        # Rank comparisons only; the target must not consume a search slot.
        eligible = usable_comparisons(fluxes)
        eligible[i] = False
        if not np.any(eligible):
            raise ValueError("no valid comparison stars")
        if np.count_nonzero(eligible) == 1:
            w = eligible.astype(float)
        else:
            if not np.any(w[eligible] > 0):
                w = eligible.astype(float)
            idxs = np.array(
                [j for j in np.argsort(w)[::-1] if eligible[j] and w[j] > 0]
            )
            white_noise = utils.binned_nanstd(fluxes)
            best_noise = np.inf
            chosen = None
            for count in range(1, len(idxs) + 1):
                candidate = np.zeros_like(w)
                candidate[idxs[:count]] = w[idxs[:count]]
                candidate_flux, _ = diff(fluxes, candidate)
                noise = float(np.asarray(white_noise(candidate_flux))[0, i])
                if not np.isfinite(noise):
                    continue
                if noise < best_noise:
                    best_noise, chosen = noise, candidate
                else:
                    break
            if chosen is None:
                raise ValueError("no comparison ensemble yields finite target scatter")
            w = chosen

    df, derr = diff(fluxes, w, errors)
    df = df.reshape(fluxes.shape)

    if derr is not None:
        derr = derr.reshape(errors.shape)

    return df, w, derr


def auto_diff(fluxes: np.array, i: int = None, errors=None):
    """
    Differential photometry on an array of fluxes.

    Parameters
    ----------
    fluxes : np.array
        fluxes matrix with dimensions (star, flux)
    i : int, optional
        index of the target star
    errors : np.array, optional
        errors matrix with dimensions (star, flux)

    Returns
    -------
    fluxes : np.array
        Differential fluxes
    w : np.array
        weights
    errors : np.array, optional
        Differential errors
    """
    if errors is not None:
        if fluxes.ndim == 3:
            auto_diffs = [auto_diff_1d(f, i, e) for f, e in zip(fluxes, errors)]
            w = [a[1] for a in auto_diffs]
            fluxes = np.array([a[0] for a in auto_diffs])
            errors = np.array([a[2] for a in auto_diffs])
            return fluxes, np.array(w), errors
        else:
            return auto_diff_1d(fluxes, i, errors)
    else:
        if fluxes.ndim == 3:
            auto_diffs = [auto_diff_1d(f, i) for f in fluxes]
            w = [a[1] for a in auto_diffs]
            fluxes = np.array([a[0] for a in auto_diffs])
            return fluxes, np.array(w), None
        else:
            return auto_diff_1d(fluxes, i)


# Scale factor turning a median absolute deviation into a Gaussian sigma.
MAD_TO_SIGMA = 1.4826


def _robust_center_scatter(values, axis=-1):
    """NaN-ignoring median and MAD-based sigma along ``axis`` (kept as a dim)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        center = np.nanmedian(values, axis=axis, keepdims=True)
        scatter = MAD_TO_SIGMA * np.nanmedian(
            np.abs(values - center), axis=axis, keepdims=True
        )
    return center, scatter


def _inlier_frames(fluxes: np.ndarray, sigma: float) -> np.ndarray:
    """Frames where every aperture with data is finite and within ``sigma``
    robust standard deviations of its median, on either side.

    Apertures with no finite value at all are left out of the frame cut.
    """
    has_data = np.any(np.isfinite(fluxes), axis=-1)
    center, scatter = _robust_center_scatter(fluxes)
    with np.errstate(invalid="ignore"):
        within = np.abs(fluxes - center) <= sigma * scatter
    return np.all(within[has_data], axis=0)


# Aperture drift check (#153). An aperture's slow drift relative to the largest
# one is measured in bins of this length, or of DRIFT_MIN_FRAMES exposures when
# they take longer, and needs at least DRIFT_MIN_BINS bins.
DRIFT_BIN_DAYS = 10 / 60 / 24
DRIFT_MIN_FRAMES = 5
DRIFT_MIN_BINS = 4
# Reconsider the aperture when its drift exceeds this fraction of its
# point-to-point scatter. Smaller drifts are common and harmless.
DRIFT_TRIGGER = 0.5
# Weight of the drift against the scatter when reconsidering: unlike the
# scatter, the drift does not average down over a transit.
DRIFT_WEIGHT = 2.0
# Never accept more than this factor of extra scatter to reduce a drift.
DRIFT_MAX_SCATTER = 1.25
# Use the smallest aperture whose cost is within this fraction of the lowest:
# the cost is nearly flat once the light is enclosed, and larger apertures only
# add sky noise.
DRIFT_COST_TOLERANCE = 0.05
# A sky-level error changes the flux in an aperture of radius r by an amount
# proportional to its area, so the drift of r relative to the largest aperture R
# scales with R^2 - r^2. Light lost outside a small aperture falls off much
# faster with radius. A drift is attributed to light loss only when the drifts of
# the intermediate apertures are, at the median, below this fraction of the
# area scaling (light loss measured 0.29 to 0.65, sky-like drifts 0.87 to 1.07).
DRIFT_AREA_MAX = 0.75


def _drift_bins(time: np.ndarray) -> list[np.ndarray]:
    """Frame indices of each time bin used to measure drifts."""
    cadence = np.median(np.diff(time)) if len(time) > 1 else 0.0
    width = max(DRIFT_BIN_DAYS, DRIFT_MIN_FRAMES * cadence)
    index = ((time - time.min()) / width).astype(int)
    bins = [np.flatnonzero(index == i) for i in np.unique(index)]
    return [b for b in bins if len(b) >= DRIFT_MIN_FRAMES - 1]


def _relative_drifts(fluxes: np.ndarray, bins: list[np.ndarray]) -> np.ndarray:
    """RMS drift of each aperture relative to the last (largest) one.

    A transit, stellar variability and flares are the same in every aperture
    and cancel in the ratio. The white noise expected in the binned medians is
    subtracted.
    """
    ratio = fluxes / fluxes[-1]
    binned = np.array([np.median(ratio[:, b], axis=1) for b in bins]).T
    white = np.median(np.abs(np.diff(ratio, axis=1)), axis=1)
    white = MAD_TO_SIGMA * white / np.sqrt(2)
    # variance of a median of n Gaussian values: (pi / 2) sigma^2 / n
    expected = np.pi / 2 * white**2 * np.mean([1 / len(b) for b in bins])
    return np.sqrt(np.clip(binned.var(axis=1, ddof=1) - expected, 0, None))


def _drift_scales_with_area(drift: np.ndarray, radii: np.ndarray, index: int) -> bool:
    """Whether the drifts look like a sky-level error rather than light loss.

    True also when no aperture lies between ``index`` and the largest one, as
    the two cannot then be told apart.
    """
    between = np.arange(index + 1, len(radii) - 1)
    if len(between) == 0:
        return True
    largest = radii[-1] ** 2
    area = (
        drift[index] * (largest - radii[between] ** 2) / (largest - radii[index] ** 2)
    )
    return bool(np.median(drift[between] / area) > DRIFT_AREA_MAX)


def drift_stable_aperture(
    diff_fluxes, time, index: int, radii, sigma: float = 4
) -> int:
    """Aperture to use instead of ``index`` when its flux drifts with focus.

    The lowest point-to-point scatter says nothing about steps and slow drifts.
    When the focus changes, a small aperture can lose light the larger ones
    keep, which leaves a false step in an otherwise quiet light curve (#153).
    If the drift of aperture ``index`` relative to the largest one exceeds
    ``DRIFT_TRIGGER`` times its scatter, and the drift falls off with radius
    faster than a sky-level error would (``DRIFT_AREA_MAX``), the cost of each
    aperture is
    ``sqrt(scatter^2 + (DRIFT_WEIGHT * drift)^2)`` and the smallest aperture
    within ``DRIFT_COST_TOLERANCE`` of the lowest cost is returned instead,
    among those with at most ``DRIFT_MAX_SCATTER`` times the scatter of
    ``index``.

    Parameters
    ----------
    diff_fluxes : np.array
        differential fluxes of the target, shape (apertures, frames), with the
        apertures in increasing order
    time : np.array
        frame times in days
    index : int
        index of the aperture chosen on scatter
    radii : array-like
        radius of each aperture, in increasing order
    sigma : float, optional
        robust standard deviations beyond which a frame is ignored

    Returns
    -------
    int
        ``index`` when it does not drift, when the drift scales with aperture
        area, or when the series is too short to tell

    Raises
    ------
    ValueError
        if ``radii`` does not give one radius per aperture
    """
    fluxes = np.asarray(diff_fluxes, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if radii.shape != fluxes.shape[:1]:
        raise ValueError(
            f"radii has shape {radii.shape}, expected one radius per aperture "
            f"({fluxes.shape[0]})"
        )
    if time is None or len(fluxes) < 2 or not np.all(np.any(np.isfinite(fluxes), 1)):
        return index
    time = np.asarray(time, dtype=float)
    keep = _inlier_frames(fluxes, sigma) & np.isfinite(time) & np.all(fluxes > 0, 0)
    if not np.any(keep):
        return index
    fluxes = fluxes[:, keep]
    fluxes = fluxes / np.median(fluxes, axis=1, keepdims=True)
    bins = _drift_bins(time[keep])
    if len(bins) < DRIFT_MIN_BINS:
        return index
    scatter = utils.std_diff_metric(fluxes) / np.sqrt(2)
    drift = _relative_drifts(fluxes, bins)
    if drift[index] <= DRIFT_TRIGGER * scatter[index]:
        return index
    if _drift_scales_with_area(drift, radii, index):
        return index
    cost = np.hypot(scatter, DRIFT_WEIGHT * drift)
    cost[scatter > DRIFT_MAX_SCATTER * scatter[index]] = np.inf
    return int(np.flatnonzero(cost <= (1 + DRIFT_COST_TOLERANCE) * cost.min())[0])


def optimal_flux(diff_fluxes, method="stddiff", sigma=4):
    """
    Compute the optimal flux for a given array of differential fluxes.

    Parameters
    ----------
    diff_fluxes : np.array
        array of differential fluxes
    method : str, optional
        method to use to compute the optimal flux. Can be "binned", "stddiff", or "stability".
    sigma : float, optional
        number of standard deviations to use to reject outliers.

    Returns
    -------
    i : int
        index of the optimal flux

    Raises
    ------
    ValueError
        if method is not a valid method, or if no aperture yields a finite
        criterion (instead of silently returning index 0)
    """
    fluxes = np.asarray(diff_fluxes, dtype=float)
    # An aperture with no finite value has a NaN criterion and cannot be chosen.
    fluxes = fluxes[..., _inlier_frames(fluxes, sigma)]
    if method == "binned":
        white_noise = utils.binned_nanstd(fluxes)
        criterion = white_noise(fluxes)
    elif method == "stddiff":
        criterion = utils.std_diff_metric(fluxes)
    elif method == "stability":
        criterion = utils.stability_aperture(fluxes)
    else:
        raise ValueError("{} is not a valid method".format(method))

    criterion = np.asarray(criterion, dtype=float)
    if fluxes.shape[-1] == 0 or not np.any(np.isfinite(criterion)):
        raise ValueError(
            "no finite aperture-selection criterion: no frame has finite, "
            "non-outlier fluxes in every aperture"
        )
    return int(np.nanargmin(criterion))


def flux_sigma_clip_mask(
    time: np.ndarray,
    flux: np.ndarray,
    sigma: float = 5.0,
    degree: int = 2,
    iterations: int = 5,
) -> np.ndarray:
    """Boolean keep-mask from iteratively sigma-clipping a flux time series.

    A low-order polynomial is fitted against mean-centered time to remove a
    smooth trend before clipping, so the scatter used for the sigma threshold
    is not inflated by the trend itself. The polynomial is refitted at every
    iteration on the remaining frames only. Non-finite ``time``/``flux``
    entries are always rejected; when fewer than ``degree + 1`` finite points
    remain the flux is left fully unmasked (with a warning).

    This is the shared algorithm behind
    :meth:`Fluxes.sigma_clip_flux_poly`; it operates on plain arrays so it
    can also be applied to CSV light-curves (see
    ``prose.scripts.postprocess_lightcurves``).

    Parameters
    ----------
    time : np.ndarray
        1-D array of (typically BJD) timestamps; used directly for the fit.
    flux : np.ndarray
        1-D array of fluxes. ``flux[i]`` is the measurement at ``time[i]``.
    sigma : float, optional
        sigma threshold for residual clipping, by default 5.0
    degree : int, optional
        degree of the polynomial fitted against time, by default 2
    iterations : int, optional
        number of refit-and-clip passes, by default 5

    Returns
    -------
    np.ndarray
        boolean mask, ``True`` where the measurement is kept
    """
    if degree < 0:
        raise ValueError("degree must be >= 0")
    valid = np.isfinite(time) & np.isfinite(flux)
    mask = valid.copy()
    if valid.sum() <= degree:
        warnings.warn(
            f"fewer than {degree + 1} finite flux points to fit a "
            f"degree-{degree} polynomial; leaving flux unmasked",
            stacklevel=2,
        )
        return mask
    t = time - np.mean(time)  # centering improves polynomial fit conditioning
    resid = np.full_like(flux, np.nan)
    for _ in range(iterations):
        keep = mask & valid
        if keep.sum() <= degree:
            break
        try:
            coeffs = np.polyfit(t[keep], flux[keep], degree)
        except (ValueError, np.linalg.LinAlgError):
            break
        resid[valid] = flux[valid] - np.polyval(coeffs, t[valid])
        resid_kept = resid[keep]
        mean = np.mean(resid_kept)
        std = np.std(resid_kept)
        if std == 0 or not np.isfinite(std):
            break
        new_mask = mask & (np.abs(resid - mean) < sigma * std)
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return mask


@dataclass
class Fluxes:
    """Photometric fluxes, from single to multiple stars and apertures.

    Can hold other measurements time-series, errors and apertures properties.
    """

    fluxes: np.ndarray
    """Fluxes either as 1, 2, or 3 dimensional arrays, with following dimensions
        - 1: (time)
        - 2: (star, time)
        - 3: (aperture, star, time)
    """
    time: np.ndarray = None
    """Array of observed time"""
    errors: np.ndarray = None
    """Errors with same shape as :code:`fluxes`"""
    data: dict = None
    """A dict of data time-series, each with the same shape as :code:`time`"""
    apertures: np.ndarray = None
    """Apertures radii"""
    weights: np.ndarray = None
    """Fluxes weights (from differential photometry)"""
    target: int = None
    """Index of selected target"""
    aperture: int = None
    """Index of selected aperture"""
    metadata: dict = None
    """Metadata"""

    @property
    def _is_target_aperture_set(self):
        """Check if target and aperture are set depending on `fluxes` dimensions.

        Returns
        -------
        bool
            whether target and aperture are set
        """
        if self.ndim == 1:
            return True
        if self.ndim == 2:
            return self.target is not None
        else:
            return self.target is not None and self.aperture is not None

    def __post_init__(self):
        assert self.fluxes.ndim in [1, 2, 3], "fluxes must be 1, 2 or 3 dimensional"
        if self.data is None:
            self.data = {}
        if self.ndim == 1:
            self.target = 0
            self.aperture = 0
            self.fluxes = self.fluxes.copy()[None, None, :]
            if self.errors is not None:
                self.errors = self.errors.copy()[None, None, :]
        elif self.ndim == 2:
            self.aperture = 0
            self.fluxes = self.fluxes.copy()[None, :]
            if self.errors is not None:
                self.errors = self.errors.copy()[None, :]
        if self.metadata is None:
            self.metadata = {}

    def _target_attr(self, name, full=False):
        assert self.__dict__[name] is not None, f"{name} not provided"
        assert self.target is not None, "target must be set"
        if full:
            return self.__dict__[name][:, self.target]
        else:
            assert self.aperture is not None, "aperture must be set"
            return self.__dict__[name][self.aperture, self.target]

    @property
    def flux(self) -> np.array:
        """Main flux

        Returns
        -------
        np.array
            Main flux
        """
        return self._target_attr("fluxes")

    @property
    def error(self) -> np.array:
        """Error of the target flux"""
        return self._target_attr("errors")

    @property
    def shape(self):
        """shape of fluxes"""
        return self.fluxes.shape

    @property
    def ndim(self):
        """Number of dimensions of fluxes"""
        return self.fluxes.ndim

    @property
    def comparisons(self):
        """Comparison stars indices ordered from most to less weighted"""
        if self.weights is None:
            return None
        else:
            if self.aperture is None:
                raise ValueError("aperture must be set")

            idxs = np.argsort(self.weights[self.aperture])[::-1]
            return idxs[np.flatnonzero(self.weights[self.aperture][idxs] > 0.0)]

    def vander(consant=True, **kwargs):
        pass

    def diff(self, comps: np.ndarray = None):
        """Differential photometry. `Fluxes.fluxes` must not contain NaNs.

        Parameters
        ----------
        comps : np.ndarray, optional
            index of comparison stars, by default None

        Returns
        -------
        differential :code:`Fluxes`
        """
        if comps is not None:
            weights = np.zeros(self.fluxes.shape[0:2])
            weights[:, comps] = 1
        else:
            weights = None

        _new = deepcopy(self)
        _new.weights = weights

        diff_fluxes, diff_errors = diff(self.fluxes, weights, self.errors)
        _new.fluxes = diff_fluxes
        _new.errors = diff_errors
        _new.aperture = _new.best_aperture_index()

        return _new

    def autodiff(self, nan_imputation_method: str = "none"):
        """Automatic differential photometry with Broeg et al. 2005:
        https://ui.adsabs.harvard.edu/abs/2005AN....326..134B/abstract

        `Fluxes.fluxes` must not contain NaNs. Use nan_imputation_method to
        handle missing data before running autodiff.

        Parameters
        ----------
        nan_imputation_method : str, optional
            Method to impute NaN values: "none" (fail if NaNs present),
            "mean" (star-wise mean), "median" (star-wise median),
            "linear" (linear interpolation), "spline" (cubic spline),
            "forward_fill" (last-observation-carried-forward).
            Default: "none"

        Returns
        -------
        differential :code:`Fluxes`
        """
        # Impute NaNs if requested
        if nan_imputation_method != "none":
            imputed_fluxes = impute_nans(self.fluxes, method=nan_imputation_method)
        else:
            imputed_fluxes = self.fluxes

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            diff_fluxes, weights, diff_errors = auto_diff(
                imputed_fluxes, self.target, self.errors
            )

        _new = deepcopy(self)
        _new.fluxes = diff_fluxes
        _new.errors = diff_errors
        _new.weights = weights
        _new.aperture = _new.best_aperture_index()

        return _new

    def best_aperture_index(self, method="stddiff", sigma=4):
        """Find index of best aperture

        Parameters
        ----------
        method : str, optional
            Method to find best aperture, by default "stddiff"

        Returns
        -------
        int
            index of best aperture
        """
        i = optimal_flux(self._target_attr("fluxes", full=True), method, sigma=sigma)
        return i

    def estimate_best_aperture(
        self, target: int = None, method: str = "stddiff", sigma=4
    ):
        """Inplace setting of best aperture.

        Parameters
        ----------
        target : int, optional
            Index of target, by default None
        method : str, optional
            Method to find best aperture, by default "stddiff"
        """
        if target is None:
            target = self.target
        self.aperture = self.best_aperture_index(method=method, sigma=sigma)

    def _estimate_error(self):
        pass

    def plot(self, marker=".", color="0.8", ls="", ax=None, **kwargs):
        """Plot light curve

        Parameters
        ----------
        marker : str, optional
            Marker style, by default "."
        color : str, optional
            Marker color, by default "0.8"
        ls : str, optional
            Line style, by default ""
        ax : _type_, optional
            Matplotlib axis, by default None which takes :code:`plt.gca()`
        """
        if ax is None:
            ax = plt.gca()
        kwargs.update(dict(marker=marker, color=color, ls=ls))
        if self.time is None:
            ax.plot(self.flux, **kwargs)
        else:
            ax.plot(self.time, self.flux, **kwargs)

    def errorbar(self, color="k", fmt=".", **kwargs):
        """Error bar plot of the light curve

        Parameters
        ----------
        color : str, optional
            Marker color, by default "k"
        fmt : str, optional
            Error bar plot style, by default "."
        """
        kwargs.update(dict(color=color, fmt=fmt))
        plt.errorbar(self.time, self.flux, self.error, **kwargs)

    def bin(self, size: float, estimate_error: bool = False) -> "Fluxes":
        """Returns a :code:`Fluxes` instance with binned time series

        Parameters
        ----------
        size : float
            bin size in same unit as :code:`self.time`
        estimate_error : bool, optional
            whether to estimate error as the standard deviation of flux in each bin,
            by default False

        Returns
        -------
        _type_
            _description_
        """
        if isinstance(size, float):
            assert self.time is not None, (
                "using a float bin size requires time to be set"
            )

        time = self.time if self.time is not None else np.arange(self.fluxes.shape[-1])
        idxs = utils.index_binning(time, size)
        _new = deepcopy(self)

        _new.fluxes = np.array([np.mean(self.fluxes.T[i], 0) for i in idxs]).T

        if self.time is not None:
            _new.time = np.array([np.mean(self.time[i], 0) for i in idxs])
        if estimate_error:
            _new.errors = np.array(
                [np.std(self.fluxes.T[i], 0) / np.sqrt(len(i)) for i in idxs]
            ).T
        elif self.errors is not None:
            _new.errors = np.array(
                [
                    np.sqrt(np.sum(self.errors[..., i] ** 2, axis=-1)) / len(i)
                    for i in idxs
                ]
            ).transpose(1, 2, 0)

        _new.data = {
            key: np.array([np.mean(value[i], axis=0) for i in idxs])
            for key, value in self.data.items()
            if key != "frame"  # a bin can contain several science exposures
        }
        if self.apertures is not None and self.apertures.ndim > 1:
            _new.apertures = np.array(
                [np.mean(self.apertures[i], axis=0) for i in idxs]
            )
        return _new

    def save(self, path: Union[str, Path]):
        """Save fluxes to file

        Parameters
        ----------
        path : Union[str, Path]
            path of the file
        """
        with open(path, "wb") as f:
            pickle.dump(asdict(self), f)

    def load(path: Union[str, Path]):
        """Load fluxes from file"""
        with open(path, "rb") as f:
            return Fluxes(**utils.safe_pickle_load(f))

    def copy(self):
        """Deep copy of the object"""
        return deepcopy(self)

    @property
    def dataframe(self):
        """Pandas dataframe of the fluxes and associated measurements"""
        df_dict = self.data.copy()
        df_dict.update({"time": self.time})
        if self._is_target_aperture_set:
            df_dict.update({"flux": self.flux})

        return pd.DataFrame(df_dict)

    @property
    def df(self):
        """Pandas dataframe of the fluxes and associated measurements"""
        return self.dataframe

    def mask(self, array):
        """Mask time-dependant fluxes attributes (time, fluxes, errors, data)

        Parameters
        ----------
        m : np.array of bool
            mask

        Returns
        -------
        Fluxes
            masked Fluxes
        """
        _new = self.copy()
        _new.data = {key: value[array] for key, value in self.data.items()}
        if self.fluxes is not None:
            _new.fluxes = self.fluxes[..., array]
        if self.errors is not None:
            _new.errors = self.errors[..., array]
        if self.time is not None:
            _new.time = self.time[array]
        if self.apertures is not None:
            _new.apertures = self.apertures[array, ...]

        return _new

    def sigma_clipping_data(self, iterations: int = 5, **kwargs):
        """Return a Fluxes instance masked using iteratively sigma clipped data.

        Parameters
        ----------
        it : int, optional
            iterations, by default 5
        **kwargs: dict
            dict where keys are the names of the data to sigma clip and value are the
            sigma

        Returns
        -------
        Fluxes
            sigma clipped Fluxes

        Each criterion clips around its median using a MAD-based sigma, so a
        few large outliers cannot inflate their own threshold. A NaN value is
        not clipped by that criterion. A column that is constant or has no
        finite value is skipped with a warning instead of removing every frame.
        """
        mask = np.ones_like(self.time).astype(bool)
        skipped = set()
        for _ in range(iterations):
            for name, sigma in kwargs.items():
                value = np.asarray(self.data[name], dtype=float).copy()
                value[~mask] = np.nan
                center, scatter = _robust_center_scatter(value)
                if not (np.isfinite(scatter).all() and np.all(scatter > 0)):
                    skipped.add(name)
                    continue
                with np.errstate(invalid="ignore"):
                    outlier = np.abs(value - center) > sigma * scatter
                mask &= ~outlier
        if skipped:
            warnings.warn(
                f"sigma clipping skipped {sorted(skipped)}: constant or no "
                "finite values",
                RuntimeWarning,
                stacklevel=2,
            )
        return self.mask(mask)

    def sigma_clip_flux(self, iterations: int = 5, sigma: float = 4.0):
        """Return a Fluxes instance masked using iteratively sigma clipping.

        Parameters
        ----------
        it : int, optional
            iterations, by default 5
        sigma: float
            sigma, by default 4.0

        Returns
        -------
        Fluxes
            sigma clipped Fluxes
        """
        flux = self.flux.copy()
        mask = np.ones_like(self.time).astype(bool)
        for _ in range(iterations):
            mask &= np.abs(flux - np.nanmean(flux)) < np.nanstd(flux[mask]) * sigma
        return self.mask(mask)

    def sigma_clip_flux_poly(
        self,
        sigma: float = 5.0,
        degree: int = 2,
        iterations: int = 5,
        return_mask: bool = False,
    ):
        """Return a Fluxes instance masked by sigma clipping residuals of a
        polynomial fit to the target flux time series.

        A smooth low-order trend (airmass ramp, differential extinction, slow
        collimation drift) is removed before clipping so the scatter used for
        the sigma threshold is not inflated by the trend itself. Frames whose
        flux deviates by more than ``sigma`` standard deviations from their
        local trend are then rejected. Typical targets of this filter are
        satellite streaks, cosmic-ray hits on the target aperture and centroid
        jumps.

        The polynomial is refitted at every iteration using only the remaining
        frames, so the fit stays robust to the very outliers it is meant to
        remove. ``self.target`` and ``self.aperture`` must be set (see
        :meth:`Fluxes.estimate_best_aperture` for the latter).

        Parameters
        ----------
        sigma : float, optional
            sigma threshold for residual clipping, by default 5.0
        degree : int, optional
            degree of the polynomial fitted against time, by default 2
        iterations : int, optional
            number of refit-and-clip passes, by default 5
        return_mask : bool, optional
            if True, return the boolean frame mask instead of a masked
            :class:`Fluxes`, by default False

        Returns
        -------
        Fluxes or np.ndarray
            masked Fluxes or, if ``return_mask`` is True, the boolean mask
        """
        if self.target is None or self.aperture is None:
            raise ValueError("target and aperture must be set")
        if degree < 0:
            raise ValueError("degree must be >= 0")
        time = (
            np.asarray(self.time, dtype=float)
            if self.time is not None
            else np.arange(self.fluxes.shape[-1])
        )
        flux = np.asarray(self.flux, dtype=float)
        mask = flux_sigma_clip_mask(
            time, flux, sigma=sigma, degree=degree, iterations=iterations
        )
        return mask if return_mask else self.mask(mask)

    def mask_stars(self, mask: np.array, keep_indexing: bool = True):
        """Mask stars fluxes.

        In order to keep indexing, the fluxes are set to -1.

        Parameters
        ----------
        mask : np.array
            A boolean array of the same length as the number of stars, indicating which fluxes should be masked
        remove : bool, optional
            whether to keep indexing (recommended) and only set pixels to 1, by default False

        Returns
        -------
        Fluxes
            A new Fluxes instance with masked stars
        """
        copy = self.copy()
        if not keep_indexing:
            copy.fluxes = self.fluxes[..., mask, :]
            if copy.errors is not None:
                copy.errors = self.errors[..., mask, :]
            if copy.weights is not None:
                # weights are (star) or (aperture, star): stars are last
                copy.weights = self.weights[..., mask]
        else:
            copy.fluxes[:, ~mask] = -1
            if copy.errors is not None:
                copy.errors[:, ~mask] = -1
            if copy.weights is not None:
                copy.weights[..., ~mask] = 0
        return copy
