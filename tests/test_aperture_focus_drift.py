"""Aperture selection when a focus change moves light out of small apertures (#153)."""

import numpy as np
import pytest

from prose.fluxes import Fluxes, drift_stable_aperture, optimal_flux
from prose.scripts import run_photometry as rp

N = 400
TIME = 2460000.0 + np.arange(N) * 30 / 86400  # 30 s cadence, 3.3 h
NOISE = np.array([2.2, 1.8, 2.0, 2.05, 2.1]) * 1e-3  # quietest: index 1
AFTER = TIME > TIME[N // 2]
RADII = np.array([15.0, 18.0, 21.0, 24.0, 27.0])


def _transit(depth=0.01):
    phase = np.abs(np.arange(N) - 0.5 * N)
    return 1 - depth * (phase < 0.2 * N)


def _apertures(step=(0.012, 0.006, 0.0003, 0.0, 0.0), signal=1.0, seed=153):
    """Light curves whose small apertures lose ``step`` after a focus change."""
    rng = np.random.default_rng(seed)
    white = rng.normal(0, 1, N) * NOISE[:, None]
    return signal * (1 - np.outer(step, AFTER)) + white


def test_scatter_alone_picks_the_aperture_with_the_step():
    assert optimal_flux(_apertures()) == 1


def test_focus_step_moves_the_choice_to_a_stable_aperture():
    fluxes = _apertures()
    chosen = drift_stable_aperture(fluxes, TIME, 1, RADII)
    step = np.median(fluxes[chosen, AFTER]) - np.median(fluxes[chosen, ~AFTER])
    assert chosen >= 2
    assert abs(step) < 1e-3


@pytest.mark.parametrize("seed", range(10))
def test_quiet_night_keeps_the_lowest_scatter_aperture(seed):
    fluxes = _apertures(step=np.zeros(5), seed=seed)
    assert drift_stable_aperture(fluxes, TIME, 1, RADII) == 1


def test_transit_and_stellar_variability_do_not_change_the_choice():
    # Astrophysical signals are the same in every aperture.
    signal = _transit(0.03) * (1 + 0.01 * np.sin(np.linspace(0, 6, N)))
    fluxes = _apertures(step=np.zeros(5), signal=signal)
    assert drift_stable_aperture(fluxes, TIME, 1, RADII) == 1


def test_transit_depth_survives_a_focus_step():
    fluxes = _apertures(signal=_transit())
    flux = fluxes[drift_stable_aperture(fluxes, TIME, 1, RADII)]
    inside = _transit() < 1
    depth = np.median(flux[~inside]) - np.median(flux[inside])
    assert depth == pytest.approx(0.01, abs=1e-3)


def test_smallest_of_the_equally_good_apertures_is_used():
    # Indices 2 to 4 are equally stable and differ only slightly in scatter.
    assert drift_stable_aperture(_apertures(), TIME, 1, RADII) == 2


def test_much_noisier_aperture_is_never_chosen():
    fluxes = _apertures(step=(0.012, 0.012, 0.012, 0.012, 0.0))
    fluxes[4] += np.random.default_rng(1).normal(0, 0.01, N)
    assert drift_stable_aperture(fluxes, TIME, 1, RADII) < 4


def test_a_few_bad_frames_do_not_trigger_a_change():
    fluxes = _apertures(step=np.zeros(5))
    fluxes[:2, 100:104] = 0.8
    fluxes[1, 200] = np.nan
    assert drift_stable_aperture(fluxes, TIME, 1, RADII) == 1


@pytest.mark.parametrize("n", [1, 5, 12])
def test_short_series_keeps_the_choice(n):
    assert drift_stable_aperture(_apertures()[:, :n], TIME[:n], 1, RADII) == 1


def test_single_aperture_and_missing_time_keep_the_choice():
    assert drift_stable_aperture(_apertures()[:1], TIME, 0, RADII[:1]) == 0
    assert drift_stable_aperture(_apertures(), None, 1, RADII) == 1


def test_long_cadence_still_detects_the_step():
    time = 2460000.0 + np.arange(N) * 240 / 86400
    assert drift_stable_aperture(_apertures(), time, 1, RADII) >= 2


def _sky_drift(at_index_1=0.006):
    """Drift relative to the largest aperture in proportion to aperture area."""
    area = RADII[-1] ** 2 - RADII**2
    return at_index_1 * area / area[1]


def test_drift_that_scales_with_aperture_area_keeps_the_choice():
    # A sky-level error, not light loss: the larger apertures drift too.
    fluxes = _apertures(step=_sky_drift())
    assert drift_stable_aperture(fluxes, TIME, 1, RADII) == 1


def test_light_loss_is_told_from_a_sky_drift_of_the_same_size():
    step = np.array([0.0, _sky_drift()[1], 0.0, 0.0, 0.0])
    step[0] = 2 * step[1]
    assert drift_stable_aperture(_apertures(step=step), TIME, 1, RADII) >= 2


def test_no_aperture_between_the_choice_and_the_largest_keeps_the_choice():
    step = (0.012, 0.006, 0.006, 0.006, 0.0)
    assert drift_stable_aperture(_apertures(step=step), TIME, 3, RADII) == 3


def test_radii_must_give_one_radius_per_aperture():
    with pytest.raises(ValueError, match="one radius per aperture"):
        drift_stable_aperture(_apertures(), TIME, 1, RADII[:4])


def _night(**kwargs):
    target = _apertures(**kwargs)
    rng = np.random.default_rng(7)
    comps = 1 + rng.normal(0, 2e-4, (5, 3, N))
    raw = np.concatenate([target[:, None], comps], axis=1) * 1e5
    night = Fluxes(raw, time=TIME, errors=np.full_like(raw, 100.0))
    night.apertures = np.tile(RADII, (N, 1))
    night.target = 0
    return night


@pytest.mark.parametrize("cids", [None, [1, 2, 3]])
def test_pipeline_avoids_the_step_and_warns(caplog, cids):
    with caplog.at_level("WARNING"):
        diff = rp.differential_photometry(_night(), 0, cids=cids)
    assert diff.aperture >= 2
    assert "flux drifts relative to larger apertures" in caplog.text
    radius = 15 + 3 * diff.aperture
    assert f"(radius {radius:.1f} instead of 18.0)" in caplog.text


def test_pipeline_keeps_the_choice_when_the_drift_scales_with_area(caplog):
    with caplog.at_level("WARNING"):
        diff = rp.differential_photometry(_night(step=_sky_drift()), 0, cids=[1, 2, 3])
    assert diff.aperture == 1
    assert "drifts" not in caplog.text


def test_pipeline_skips_the_check_without_aperture_radii(caplog):
    night = _night()
    night.apertures = None
    with caplog.at_level("WARNING"):
        diff = rp.differential_photometry(night, 0, cids=[1, 2, 3])
    assert diff.aperture == 1
    assert "drifts" not in caplog.text


def test_pipeline_keeps_the_choice_on_a_quiet_night(caplog):
    with caplog.at_level("WARNING"):
        diff = rp.differential_photometry(_night(step=np.zeros(5)), 0, cids=[1, 2, 3])
    assert diff.aperture == 1
    assert "drifts" not in caplog.text


def test_change_of_comparison_stars_is_not_taken_for_a_drift(caplog):
    # Aperture-dependent ensembles differ by the drift of star 3, while the
    # target itself loses no light in any aperture.
    night = _night(step=np.zeros(5))
    night.fluxes[:, 3] *= 1 + 0.02 * AFTER
    diff = night.diff(comps=np.array([1, 2]))
    diff.weights[3:, 3] = 1.0
    own, diff.errors = rp.ensemble_diff(night.fluxes, diff.weights, night.errors)
    diff.fluxes = own
    diff.aperture = 1
    assert drift_stable_aperture(own[:, 0], TIME, 1, RADII) != 1
    with caplog.at_level("WARNING"):
        rp._avoid_drifting_aperture(diff, night.fluxes, night.errors)
    assert diff.aperture == 1
    assert "drifts" not in caplog.text


def test_replacement_keeps_the_comparison_stars_of_the_first_choice():
    night = _night()
    diff = night.diff(comps=np.array([1, 2]))
    diff.weights[2:, 3] = 1.0
    diff.fluxes, diff.errors = rp.ensemble_diff(
        night.fluxes, diff.weights, night.errors
    )
    diff.aperture = 1
    rp._avoid_drifting_aperture(diff, night.fluxes, night.errors)
    assert diff.aperture >= 2
    assert sorted(diff.comparisons) == [1, 2]
    rebuilt, _ = rp.ensemble_diff(night.fluxes, diff.weights, night.errors)
    np.testing.assert_allclose(diff.flux, rebuilt[diff.aperture, 0])
