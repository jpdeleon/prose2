"""Broeg comparison weights under heavy-tailed (cosmic-ray-like) noise.

See benchmarks/upstream_comparison: with 1/MAD weights, faint stars hit by
frequent large outliers kept as much weight as bright comparisons, because the
MAD ignores outliers by design. They then dominated the artificial light curve.
"""

import numpy as np

from prose.fluxes import _cap_ensemble_outliers, auto_diff_1d, diff, weights

N_FRAMES = 200
N_BRIGHT = 3
N_FAINT = 8
BRIGHT_SIGMA = 0.002
FAINT_SIGMA = 0.008
OUTLIER_FRACTION = 0.1
DEPTH = 0.005


def _field(seed, target_depth=0.0):
    """Target, bright comparisons, then faint outlier-prone stars."""
    rng = np.random.default_rng(seed)
    phase = np.linspace(0, 1, N_FRAMES)
    transparency = 1 + 0.03 * np.sin(2 * np.pi * phase)
    transparency[90:96] *= 0.7  # a passing cloud
    in_transit = np.abs(phase - 0.5) < 0.15

    target = 1e5 * (1 - target_depth * in_transit)
    target = target * (1 + rng.normal(0, BRIGHT_SIGMA, N_FRAMES))
    bright = 1e5 * (1 + rng.normal(0, BRIGHT_SIGMA, (N_BRIGHT, N_FRAMES)))
    faint = 1e4 * (1 + rng.normal(0, FAINT_SIGMA, (N_FAINT, N_FRAMES)))
    hit = rng.random(faint.shape) < OUTLIER_FRACTION
    faint = faint * (1 + hit * rng.uniform(0.2, 0.5, faint.shape))
    fluxes = np.vstack([target, bright, faint]) * transparency
    return fluxes, in_transit


def test_bright_comparisons_outweigh_outlier_prone_faint_stars():
    fluxes, _ = _field(seed=1)

    w = weights(fluxes)

    bright = w[1 : 1 + N_BRIGHT]
    faint = w[1 + N_BRIGHT :]
    assert bright.min() > 2 * faint.max()


def test_single_outlier_does_not_demote_a_bright_comparison():
    rng = np.random.default_rng(2)
    fluxes = 1e5 * (1 + rng.normal(0, BRIGHT_SIGMA, (5, N_FRAMES)))
    fluxes[1, 40] *= 1.5  # one cosmic-ray frame on an otherwise good star

    w = weights(fluxes)

    others = np.delete(w, 1)
    assert w[1] > 0.8 * np.median(others)


def test_auto_diff_recovers_transit_among_outlier_prone_stars():
    errors = []
    for seed in range(5):
        fluxes, in_transit = _field(seed=10 + seed, target_depth=DEPTH)

        lc, w, _ = auto_diff_1d(fluxes, i=0)

        lc = np.ravel(lc[..., 0, :])
        lc = lc / np.median(lc[~in_transit])
        depth = 1 - np.median(lc[in_transit])
        errors.append(abs(depth - DEPTH))
        w = np.ravel(w)
        assert np.sum(w[1 + N_BRIGHT :]) < np.sum(w[1 : 1 + N_BRIGHT])
    assert max(errors) < 0.001


def test_weights_still_zero_for_constant_and_flat_stars():
    rng = np.random.default_rng(4)
    fluxes = 1e5 * (1 + rng.normal(0, BRIGHT_SIGMA, (4, N_FRAMES)))
    fluxes[2] = 1e5  # constant: no measurable scatter

    w = weights(fluxes)

    assert w[2] == 0
    assert np.all(np.isfinite(w))
    lc, _ = diff(fluxes, w)
    assert np.all(np.isfinite(lc[..., [0, 1, 3], :]))


def test_cap_clips_only_the_outlier_and_keeps_nan_frames():
    rng = np.random.default_rng(3)
    fluxes = 1 + 0.002 * rng.standard_normal((6, 200))
    fluxes[2, 50] = 1.5
    fluxes[3, 80] = np.nan

    capped = _cap_ensemble_outliers(fluxes)

    assert capped[2, 50] < 1.05
    assert np.isnan(capped[3, 80])
    untouched = np.ones_like(fluxes, dtype=bool)
    untouched[2, 50] = untouched[3, 80] = False
    np.testing.assert_allclose(capped[untouched], fluxes[untouched], atol=0.02)


def test_cap_is_skipped_below_the_minimum_star_count():
    fluxes = np.array([[1.0, 1.0, 1.5, 1.0], [1.0, 1.01, 0.99, 1.0]])

    np.testing.assert_array_equal(_cap_ensemble_outliers(fluxes), fluxes)


def test_cap_keeps_measured_flux_when_the_ensemble_median_is_zero():
    fluxes = np.ones((3, 10))
    fluxes[:, 4] = [0, 0, 7]

    np.testing.assert_array_equal(_cap_ensemble_outliers(fluxes), fluxes)


def test_weights_stay_finite_with_nan_frames_and_two_stars():
    rng = np.random.default_rng(4)
    fluxes = 1000 * (1 + 0.003 * rng.standard_normal((5, 150)))
    fluxes[1, 10:13] = np.nan

    many = np.ravel(weights(fluxes))
    two = np.ravel(weights(fluxes[[0, 2]]))

    assert np.all(np.isfinite(many)) and np.all(many > 0)
    assert np.all(np.isfinite(two)) and np.all(two > 0)
