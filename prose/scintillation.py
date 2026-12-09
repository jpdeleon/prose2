"""Atmospheric scintillation noise for per-star flux errors.

The detector error model in :class:`prose.blocks.utils.GetFluxes` holds
photon, sky and read noise only. For bright stars in clear frames,
scintillation dominates, so those errors underestimate the real scatter.

:func:`scintillation_sigma` is the modified Young approximation of Osborn
et al. (2015, MNRAS 452, 1707, eq. 7), the relative flux scatter of one
exposure. ``coeff`` is their empirical correction C_Y; 1.5 is the median of
the observatories they studied (site values range from about 1.3 to 1.8).

Scintillation is largely uncorrelated between stars separated by more than
about an arcminute, so it is added to each star's error independently and
does not cancel in the comparison ensemble.
"""

from __future__ import annotations

import numpy as np

from prose.fluxes import Fluxes

DEFAULT_SCINTILLATION_COEFF = 1.5
"""Median empirical correction C_Y of Osborn et al. (2015)."""

ATMOSPHERE_SCALE_HEIGHT_M = 8000.0
YOUNG_VARIANCE_CONSTANT = 1e-5  # Osborn et al. (2015) eq. 7, SI units


def scintillation_sigma(
    diameter_m,
    exposure_s,
    airmass,
    altitude_m,
    coeff: float = DEFAULT_SCINTILLATION_COEFF,
):
    """Relative flux scatter of one exposure from scintillation.

    Parameters are the telescope diameter [m], exposure time [s], airmass,
    site altitude [m] and the empirical correction ``coeff``. Arrays
    broadcast, so a per-frame airmass gives a per-frame sigma.
    """
    diameter_m = np.asarray(diameter_m, dtype=float)
    exposure_s = np.asarray(exposure_s, dtype=float)
    airmass = np.asarray(airmass, dtype=float)
    altitude_m = np.asarray(altitude_m, dtype=float)
    if np.any(~np.isfinite(diameter_m) | (diameter_m <= 0)):
        raise ValueError("telescope diameter must be positive")
    if np.any(~np.isfinite(exposure_s) | (exposure_s <= 0)):
        raise ValueError("exposure time must be positive")
    if np.any(~np.isfinite(airmass) | (airmass < 1)):
        raise ValueError("airmass must be finite and at least one")
    if not np.all(np.isfinite(altitude_m)):
        raise ValueError("site altitude must be finite")
    if not np.isfinite(coeff) or coeff <= 0:
        raise ValueError("scintillation coefficient must be positive")
    variance = (
        YOUNG_VARIANCE_CONSTANT
        * coeff**2
        * diameter_m ** (-4 / 3)
        / exposure_s
        * airmass**3
        * np.exp(-2 * altitude_m / ATMOSPHERE_SCALE_HEIGHT_M)
    )
    return np.sqrt(variance)


def add_scintillation(fluxes: Fluxes, sigma) -> Fluxes:
    """Copy of ``fluxes`` with ``(sigma * flux)**2`` added to each variance.

    ``sigma`` is the relative scatter per frame (length ``n_time``). Negative
    net fluxes add nothing; NaN fluxes and errors stay NaN.
    """
    sigma = np.asarray(sigma, dtype=float)
    n_time = np.shape(fluxes.fluxes)[-1]
    if sigma.shape != (n_time,):
        raise ValueError(f"sigma must have one value per frame ({n_time})")
    flux = np.asarray(fluxes.fluxes, dtype=float)
    signal = np.where(np.isnan(flux), np.nan, np.maximum(flux, 0.0))
    out = fluxes.copy()
    out.errors = np.sqrt(
        np.asarray(fluxes.errors, dtype=float) ** 2 + (signal * sigma) ** 2
    )
    return out
