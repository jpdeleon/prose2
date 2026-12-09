"""Run the photometry pipeline on simulated nights, offline.

Shared by the simulated end-to-end test modules: Gaia and epoch propagation
are stubbed, so the automatic aperture geometry falls back to the measured
PSF alone and no test needs the network.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest

from prose.scripts import run_photometry as rp


@contextmanager
def offline_pipeline() -> Iterator[pytest.MonkeyPatch]:
    """No Gaia catalog or target propagation; usable at any fixture scope."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rp, "_frame_gaia_rows", lambda *args, **kwargs: None)
        mp.setattr(rp, "_gaia_field_coords", lambda *args, **kwargs: None)
        mp.setattr(rp, "resolve_target_at_epoch", lambda coord, _time: coord)
        yield mp


def reduce_night(night, **kwargs) -> dict:
    """``run_band`` on a simulated night with the first frame as reference."""
    options = dict(ccd_trim_size_yx=(0, 0), min_area=5, workers=1) | kwargs
    result = rp.run_band(
        night.spec.filter_name,
        night.science,
        night.science[0],
        night.target_coord,
        **options,
    )
    assert result is not None, "run_band produced no light curve"
    return result


def transit_depth(flux, in_transit) -> tuple[float, float]:
    """Box depth and its error from the out-of-transit scatter."""
    flux = np.asarray(flux, dtype=float)
    inside, outside = flux[in_transit], flux[~in_transit]
    depth = 1 - np.mean(inside) / np.mean(outside)
    error = np.std(outside) * np.sqrt(1 / inside.size + 1 / outside.size)
    return depth, error


def source_index(result: dict, xy) -> int:
    """Index of the detected reference source at ``xy`` (within 1 px)."""
    coords = result["ref"].sources.coords
    distances = np.linalg.norm(coords - np.asarray(xy, dtype=float), axis=1)
    index = int(np.argmin(distances))
    assert distances[index] < 1.0, f"no source detected within 1 px of {xy}"
    return index


def kept_frames(night, time) -> np.ndarray:
    """Boolean mask over the night's frames: which midpoints are in ``time``."""
    time = np.asarray(time, dtype=float)
    seconds = np.abs(night.midpoint_jd[:, None] - time[None, :]) * 86400
    return seconds.min(axis=1) < 1e-3


def ensemble_weights(diff) -> np.ndarray:
    """Comparison weights of the selected aperture."""
    weights = np.asarray(diff.weights)
    return weights[diff.aperture] if weights.ndim > 1 else weights
