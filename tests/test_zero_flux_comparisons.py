"""#146: a star at zero flux on most exposures is never a comparison."""

import logging

import numpy as np

from prose import precision
from prose.fluxes import Fluxes, auto_diff_1d, usable_comparisons
from prose.scripts import run_photometry as rp

N = 137
TARGET = 0
DEAD = 4


def _flux_matrix(seed=0):
    """(star, time) fluxes: five steady stars; star DEAD is zero on most frames."""
    rng = np.random.default_rng(seed)
    base = np.array([1.1e6, 4e5, 3e5, 2e5, 1.5e5])[:, None]
    trend = 1 + 0.01 * np.sin(np.linspace(0, 3, N))  # shared transparency
    flux = base * trend * (1 + rng.normal(0, 1e-3, (5, N)))
    # As in WASP-104 g: zero on 113 of 137 frames, a few hundred counts elsewhere.
    flux[DEAD, :113] = 0.0
    flux[DEAD, 113:] = 300.0
    return flux


def _fluxes(seed=0):
    flux = np.stack([_flux_matrix(seed)] * 2)  # two apertures
    return Fluxes(
        fluxes=flux,
        errors=np.sqrt(np.abs(flux)) + 1,
        time=2460000.0 + np.arange(N) / 1440.0,
    )


def test_usable_comparisons_rejects_a_star_at_zero_on_most_frames():
    usable = usable_comparisons(_flux_matrix())
    assert not usable[DEAD]
    assert usable[[1, 2, 3]].all()


def test_usable_comparisons_keeps_a_faint_star_with_a_few_nonpositive_frames():
    flux = _flux_matrix()
    flux[3, :5] = -10.0  # 4% of frames at or below zero: noisy, still usable
    assert usable_comparisons(flux)[3]


def test_precision_eligible_comparisons_rejects_the_dead_star():
    eligible = precision.eligible_comparisons(_flux_matrix(), TARGET)
    assert not eligible[[TARGET, DEAD]].any()
    assert eligible[[1, 2, 3]].all()


def test_auto_diff_1d_never_weights_the_dead_star():
    flux = _flux_matrix()
    diff, weights = auto_diff_1d(flux, i=TARGET)[:2]
    assert weights[DEAD] == 0
    assert np.all(np.abs(diff[TARGET] - 1) < 0.01)


def test_differential_photometry_excludes_the_dead_star_and_says_why(caplog):
    with caplog.at_level(logging.INFO, logger="prose_run_photometry"):
        diff = rp.differential_photometry(_fluxes(), TARGET)

    assert DEAD not in list(diff.comparisons)
    assert np.all(np.abs(diff.flux[diff.aperture] - 1) < 0.01)
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "at or below zero flux in more than 10% of frames: 4 (82%)" in messages


def test_explicit_dead_comparison_is_rejected(caplog):
    with caplog.at_level(logging.WARNING, logger="prose_run_photometry"):
        diff = rp.differential_photometry(_fluxes(), TARGET, cids=[2, DEAD])

    np.testing.assert_array_equal(np.flatnonzero(diff.weights[0]), [2])
    assert any(
        "rejecting explicit comparison ID(s) [4]" in r.getMessage()
        for r in caplog.records
    )


def test_explicit_comparison_is_rejected_when_gap_filling_adds_zeros(caplog):
    fluxes = _fluxes()
    fluxes.fluxes[:, DEAD] = fluxes.fluxes[:, 2]
    fluxes.fluxes[:, DEAD, :10] = np.nan
    fluxes.fluxes[:, DEAD, 10:20] = 0.0

    with caplog.at_level(logging.WARNING, logger="prose_run_photometry"):
        diff = rp.differential_photometry(fluxes, TARGET, cids=[DEAD])

    assert np.all(diff.weights[:, DEAD] == 0)
    assert np.all(np.isfinite(diff.flux[diff.aperture]))
    assert "rejecting explicit comparison ID(s) [4]" in caplog.text
