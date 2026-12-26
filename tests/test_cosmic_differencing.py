"""Cosmic-ray flags in differential photometry and the CLI switch (#129)."""

import logging

import numpy as np
import pytest

from prose import cosmic
from prose import precision as pr
from prose.fluxes import diff
from prose.scripts import run_photometry as rp
from tests.test_precision import N, TARGET, _fluxes

HIT_FRAME = 150
COMPARISON = 2
OPTIONS = pr.PrecisionOptions(ensemble="bright", min_flux_fraction=0.0)


def _no_hits(fluxes):
    return np.zeros(fluxes.fluxes.shape, dtype=bool)


def test_an_empty_mask_changes_nothing():
    f = _fluxes(seed=3)

    plain = rp.differential_photometry(f, TARGET, precision=OPTIONS)
    masked = rp.differential_photometry(f, TARGET, precision=OPTIONS, hits=_no_hits(f))

    np.testing.assert_array_equal(masked.flux, plain.flux)
    assert masked.metadata["cosmic_rays"] == {
        "target_frames": 0,
        "comparison_samples": 0,
    }


def test_a_hit_comparison_sample_leaves_its_frame_ensemble():
    clean = _fluxes(seed=3)
    hit = _fluxes(seed=3)
    hit.fluxes[:, COMPARISON, HIT_FRAME] *= 1.05
    hits = _no_hits(hit)
    hits[:, COMPARISON, HIT_FRAME] = True

    d = rp.differential_photometry(hit, TARGET, precision=OPTIONS, hits=hits)

    assert d.metadata["cosmic_rays"]["comparison_samples"] == 1
    w = d.weights.copy()
    w[:, COMPARISON] = 0.0
    expected, _ = diff(hit.fluxes, w, hit.errors)
    assert d.flux[HIT_FRAME] == pytest.approx(
        expected[d.aperture, TARGET, HIT_FRAME], rel=1e-12
    )
    reference = rp.differential_photometry(clean, TARGET, precision=OPTIONS)
    others = np.arange(N) != HIT_FRAME
    np.testing.assert_allclose(d.flux[others], reference.flux[others], rtol=1e-4)


def test_a_hit_target_frame_is_dropped():
    clean = _fluxes(seed=3)
    hit = _fluxes(seed=3)
    hit.fluxes[:, TARGET, HIT_FRAME] *= 1.05
    hits = _no_hits(hit)
    hits[:, TARGET, HIT_FRAME] = True

    d = rp.differential_photometry(hit, TARGET, precision=OPTIONS, hits=hits)

    assert d.metadata["cosmic_rays"]["target_frames"] == 1
    assert len(d.time) == N - 1 and hit.time[HIT_FRAME] not in d.time
    reference = rp.differential_photometry(clean, TARGET, precision=OPTIONS)
    others = np.arange(N) != HIT_FRAME
    np.testing.assert_allclose(d.flux, reference.flux[others], rtol=1e-4)


def test_too_many_target_flags_keep_the_frames(caplog):
    f = _fluxes(seed=3)
    hits = _no_hits(f)
    n_flagged = int(np.ceil(N * cosmic.MAX_TARGET_HIT_FRACTION)) + 5
    hits[:, TARGET, :n_flagged] = True

    with caplog.at_level(logging.WARNING):
        d = rp.differential_photometry(f, TARGET, precision=OPTIONS, hits=hits)

    assert len(d.time) == N
    assert d.metadata["cosmic_rays"]["target_frames"] == 0
    assert "more than cosmic rays can explain" in caplog.text


def test_a_mask_of_the_wrong_shape_is_rejected():
    f = _fluxes(seed=3)
    with pytest.raises(ValueError, match="cosmic mask shape"):
        rp.differential_photometry(f, TARGET, hits=np.zeros((1, 1, N), dtype=bool))


def _parse(*extra):
    return rp.parse_args(
        ["--target_name", "x", "--data_dir", ".", "--results_dir", ".", *extra]
    )


def test_cosmic_ray_rejection_is_off_by_default():
    assert rp.precision_options_from_args(_parse()).cosmic_rays is False


def test_cosmic_ray_rejection_flag_turns_it_on():
    for flag in ("--reject_cosmic_rays", "--reject-cosmic-rays"):
        assert rp.precision_options_from_args(_parse(flag)).cosmic_rays is True


def test_guard_keeps_measured_target_variation():
    f = _fluxes(seed=3)
    hits = _no_hits(f)
    hits[:, TARGET, 100:200] = True
    f.fluxes[:, TARGET, 100:200] *= 1.25
    plain = rp.differential_photometry(f, TARGET, precision=OPTIONS)
    guarded = rp.differential_photometry(f, TARGET, precision=OPTIONS, hits=hits)
    np.testing.assert_allclose(guarded.flux, plain.flux, rtol=1e-12)


def test_saved_cube_reproduces_the_retained_exposures_and_comparison_mask(tmp_path):
    from prose import datacube

    f = _fluxes(seed=3)
    hits = _no_hits(f)
    hits[:, TARGET, 150] = True
    hits[:, COMPARISON, 180] = True
    f.fluxes[:, COMPARISON, 180] *= 1.3
    d = rp.differential_photometry(
        f, TARGET, precision=OPTIONS, hits=hits, keep_datacube=True
    )
    cube = datacube.band_cube_from_reduction(
        "g", d, d.time, np.arange(len(d.weights)), "pix", TARGET
    )
    path = tmp_path / "cube.npz"
    datacube.save_datacube(path, [cube])
    cube = datacube.load_datacube(path).bands["g"]
    np.testing.assert_array_equal(cube.time, d.time)
    flux, errors = datacube.default_lightcurve(cube)
    np.testing.assert_allclose(flux, d.flux, rtol=2e-7)
    np.testing.assert_allclose(errors, d.error, rtol=2e-7)


def test_sole_hit_comparison_drops_its_exposure():
    f = _fluxes(seed=3)
    hits = _no_hits(f)
    hits[:, COMPARISON, HIT_FRAME] = True
    d = rp.differential_photometry(f, TARGET, cids=[COMPARISON], hits=hits)
    assert f.time[HIT_FRAME] not in d.time
    assert len(d.time) == N - 1


def _repeated_midpoint(seed=3):
    """Exposures HIT_FRAME and HIT_FRAME + 1 share one timestamp."""
    f = _fluxes(seed=seed)
    f.time = np.asarray(f.time, dtype=float).copy()
    f.time[HIT_FRAME + 1] = f.time[HIT_FRAME]
    return f


def test_a_hit_on_one_of_two_exposures_with_the_same_time_drops_only_it():
    """Review on #130: matching frames by time kept the hit exposure's twin
    ambiguous. Exposures are matched by index instead."""
    f = _repeated_midpoint()
    f.fluxes[:, TARGET, HIT_FRAME + 1] *= 1.05
    hits = _no_hits(f)
    hits[:, TARGET, HIT_FRAME + 1] = True

    d = rp.differential_photometry(f, TARGET, precision=OPTIONS, hits=hits)

    assert len(d.time) == N - 1
    assert int(np.sum(d.time == f.time[HIT_FRAME])) == 1
    clean = _repeated_midpoint()
    reference = rp.differential_photometry(clean, TARGET, precision=OPTIONS)
    kept = np.arange(N) != HIT_FRAME + 1
    np.testing.assert_allclose(d.flux, reference.flux[kept], rtol=1e-4)
    assert rp.FRAME_INDEX not in d.data


def test_a_saved_cube_handles_two_exposures_with_the_same_time(tmp_path):
    from prose import datacube

    f = _repeated_midpoint()
    hits = _no_hits(f)
    hits[:, TARGET, HIT_FRAME + 1] = True

    d = rp.differential_photometry(
        f, TARGET, precision=OPTIONS, hits=hits, keep_datacube=True
    )
    cube = datacube.band_cube_from_reduction(
        "g", d, d.time, np.arange(len(d.weights)), "pix", TARGET
    )
    path = tmp_path / "cube.npz"
    datacube.save_datacube(path, [cube])
    cube = datacube.load_datacube(path).bands["g"]

    np.testing.assert_array_equal(cube.time, d.time)
    flux, _ = datacube.default_lightcurve(cube)
    np.testing.assert_allclose(flux, d.flux, rtol=2e-7)


def test_comparison_clipping_and_cosmic_rays_together():
    """The clipped and hit samples both leave their frame's ensemble, and the
    drift check (#153) runs on what the light curve was differenced from."""
    f = _fluxes(seed=3)
    f.fluxes[:, COMPARISON, 40] *= 1.3  # an outlier for per-star clipping
    f.fluxes[:, COMPARISON, HIT_FRAME] *= 1.05
    hits = _no_hits(f)
    hits[:, COMPARISON, HIT_FRAME] = True
    hits[:, TARGET, 180] = True
    options = pr.PrecisionOptions(
        ensemble="bright", min_flux_fraction=0.0, clip_sigma=5.0
    )

    d = rp.differential_photometry(
        f, TARGET, precision=options, hits=hits, keep_datacube=True
    )

    assert d.metadata["cosmic_rays"] == {"target_frames": 1, "comparison_samples": 1}
    assert len(d.time) == N - 1
    assert np.all(np.isfinite(d.flux))
    cube = d.metadata["flux_datacube"]
    assert cube["fluxes"].shape[-1] == N - 1
