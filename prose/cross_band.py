"""Locate the target in one band from another camera's target (#126).

A multi-camera instrument (MuSCAT2/3/4) images the same field on separate
detectors, so a star's detector pixel differs between bands: on TOI-5012
MuSCAT4 260802 the z_narrow camera puts the target about 67 px from where the
other three cameras do. When a band's WCS cannot locate the target, copying
another band's target pixel therefore lands on the wrong spot.

Instead, the donor band's detected field is registered onto this band's
detections with prose's twirl quad matching (the solver frames are aligned
with, :class:`prose.blocks.geometry.ComputeTransformTwirl`), and the donor's
target is carried through the fitted affine transform. A registration counts
only when enough field stars agree, so an unrelated or sparse field gives
``None`` instead of a guess.

The same registration also gives a band without a trusted WCS the sky
positions of its stars through a donor's WCS, so the Gaia neighbour check can
still run there (#152).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

#: field stars that must land on a detection for a registration to count
MIN_REGISTERED_STARS = 6
#: a registered star matches a detection within this many pixels, or this
#: fraction of the FWHM for defocused fields, whichever is larger
MATCH_TOLERANCE_PX = 2.0
MATCH_TOLERANCE_FWHM = 0.25
#: brightest stars used to build twirl quads
TWIRL_STARS = 15
#: twirl needs four stars for a quad and a fifth to confirm it
MIN_DETECTIONS = 5


class ConflictingTargetsError(ValueError):
    """Registered donors identify different positions on the receiving camera."""


@dataclass(frozen=True)
class TargetDonor:
    """A band that helps others: its target and detected field, in that
    band's detector pixels (brightest first). ``target`` is ``None`` when the
    band offers only its WCS."""

    band: str
    target: np.ndarray | None
    field: np.ndarray
    #: the band's trusted WCS, which can give another band's stars sky
    #: positions through the registration (#152); ``None`` when not offered
    wcs: object | None = None


def match_tolerance(fwhm: float) -> float:
    """Pixel radius within which a registered star matches a detection."""
    fwhm = float(fwhm) if np.isfinite(fwhm) else 0.0
    return max(MATCH_TOLERANCE_PX, MATCH_TOLERANCE_FWHM * fwhm)


def _register(
    field: np.ndarray, coords: np.ndarray, fwhm: float
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Affine map from ``field`` pixels to ``coords`` pixels: its linear part,
    its shift and the field stars that land on a detection, or ``None`` when
    fewer than :data:`MIN_REGISTERED_STARS` agree."""
    from prose.blocks.geometry import ComputeTransformTwirl

    field = np.asarray(field, dtype=float).reshape(-1, 2)
    coords = np.asarray(coords, dtype=float).reshape(-1, 2)
    if min(len(field), len(coords)) < MIN_DETECTIONS:
        return None
    tolerance = match_tolerance(fwhm)
    reference = SimpleNamespace(sources=SimpleNamespace(coords=field), wcs=None)
    solver = ComputeTransformTwirl(reference, n=TWIRL_STARS)
    try:
        matrix = solver.solve(coords, tolerance=tolerance)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if matrix is None:
        return None
    linear, shift = matrix[:2, :2], matrix[:2, 2]
    distance, index = cKDTree(coords).query(field @ linear.T + shift)
    matched = int(np.unique(index[distance <= tolerance]).size)
    if matched < MIN_REGISTERED_STARS:
        return None
    return linear, shift, matched


def register_target(
    donor: TargetDonor, coords: np.ndarray, fwhm: float
) -> tuple[np.ndarray, int] | None:
    """Donor's target in ``coords``' pixels and the field stars that agree.

    ``coords`` are this band's detections, brightest first. Returns ``None``
    when the fields do not register with at least
    :data:`MIN_REGISTERED_STARS` matching stars.
    """
    registered = _register(donor.field, coords, fwhm)
    if registered is None:
        return None
    linear, shift, matched = registered
    target = linear @ np.asarray(donor.target, dtype=float) + shift
    return target, matched


def sky_coords_from_donors(
    donors: list[TargetDonor], coords: np.ndarray, fwhm: float
) -> Iterator[tuple[object, str, int]]:
    """Yield sky positions of this band's detections through each donor WCS.

    Each detection is carried back into the donor's pixels with the inverse
    of the registration and projected with the donor's WCS. Each result
    contains the finite positions (a ``SkyCoord``), the donor band and the
    number of matching field stars.
    """
    coords = np.asarray(coords, dtype=float).reshape(-1, 2)
    for donor in donors:
        if donor.wcs is None:
            continue
        registered = _register(donor.field, coords, fwhm)
        if registered is None:
            continue
        linear, shift, matched = registered
        try:
            donor_pixels = (coords - shift) @ np.linalg.inv(linear).T
            sky = donor.wcs.pixel_to_world(donor_pixels[:, 0], donor_pixels[:, 1])
            finite = np.all(np.isfinite(sky.ra.deg)) and np.all(
                np.isfinite(sky.dec.deg)
            )
        except (ValueError, np.linalg.LinAlgError, AttributeError):
            continue
        if finite:
            yield sky, donor.band, matched


def target_pixel_from_donors(
    donors: list[TargetDonor], coords: np.ndarray, fwhm: float
) -> tuple[np.ndarray, tuple[str, ...]] | None:
    """Median registered target pixel over the donors that register, and
    their bands; ``None`` when none does."""
    predictions, bands = [], []
    for donor in donors:
        if donor.target is None:
            continue
        result = register_target(donor, coords, fwhm)
        if result is not None:
            predictions.append(result[0])
            bands.append(donor.band)
    if not predictions:
        return None
    if np.any(pdist(predictions) > 2 * match_tolerance(fwhm)):
        raise ConflictingTargetsError(
            f"registered target positions from {', '.join(bands)} disagree"
        )
    return np.median(np.asarray(predictions), axis=0), tuple(bands)
