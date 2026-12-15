"""Unit tests for the upstream-vs-prose2 benchmark's own logic."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "upstream_comparison"


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"upstream_cmp_{name}", BENCH / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


diffphot = _load("diffphot")
analyze = _load("analyze")


def _raw(n_apertures=3, n_stars=4, n_frames=10):
    fluxes = np.ones((n_apertures, n_stars, n_frames))
    return {"fluxes": fluxes, "errors": 0.01 * fluxes.copy()}


def test_match_truth_maps_true_stars_to_detections_and_flags_missing():
    ref = np.array([[10.0, 10.0], [50.0, 50.0], [90.0, 20.0]])
    truth = np.array([[50.4, 49.8], [10.0, 10.2], [200.0, 200.0]])

    matched = diffphot.match_truth(ref, truth)

    np.testing.assert_array_equal(matched, [1, 0, -1])


def test_prepare_keeps_everything_when_all_fluxes_are_finite():
    raw = _raw()

    apertures, stars, frames, target = diffphot.prepare(raw, target=2)

    assert apertures.all() and stars.all() and frames.all()
    assert target == 2


def test_prepare_drops_a_comparison_with_any_invalid_flux():
    raw = _raw()
    raw["fluxes"][1, 3, 4] = np.nan

    _, stars, frames, target = diffphot.prepare(raw, target=1)

    np.testing.assert_array_equal(stars, [True, True, True, False])
    assert frames.all()
    assert target == 1


def test_prepare_drops_target_apertures_invalid_in_many_frames_and_their_frames():
    raw = _raw()
    raw["fluxes"][2, 0, :5] = np.nan  # largest aperture: half the night
    raw["fluxes"][1, 0, 7] = np.nan  # middle aperture: one frame

    apertures, stars, frames, _ = diffphot.prepare(raw, target=0)

    np.testing.assert_array_equal(apertures, [True, True, False])
    assert stars.all()
    np.testing.assert_array_equal(np.flatnonzero(~frames), [7])


def test_prepare_target_index_counts_only_kept_stars():
    raw = _raw()
    raw["errors"][0, 0, 0] = np.inf  # star 0 is excluded

    _, stars, _, target = diffphot.prepare(raw, target=2)

    assert not stars[0]
    assert target == 1


def test_prepare_refuses_a_target_invalid_in_every_aperture():
    raw = _raw()
    raw["fluxes"][:, 0, :] = np.nan

    with pytest.raises(ValueError, match="every aperture"):
        diffphot.prepare(raw, target=0)


def test_fit_depth_recovers_injected_depth_and_clips_an_outlier():
    rng = np.random.default_rng(3)
    box = np.zeros(200, bool)
    box[70:130] = True
    flux = 1.02 * (1 - 0.005 * box) + rng.normal(0, 0.001, 200)
    flux[10] += 0.2  # a cosmic-ray frame

    depth, depth_err, _, keep = analyze._fit_depth(flux, box)

    assert not keep[10]
    assert abs(depth - 0.005) < 3 * depth_err
    assert depth_err < 0.0005


def test_binned_rms_is_nan_with_too_few_bins():
    assert np.isnan(analyze._binned_rms(np.zeros(20), 10))
    assert analyze._binned_rms(np.arange(40.0), 10) > 0
