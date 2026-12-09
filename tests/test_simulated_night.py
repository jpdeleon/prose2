"""Fast end-to-end photometry on realistic simulated nights (runs in CI).

Each scenario writes a seeded night of FITS frames (see
``tests/simulated_night.py``) and reduces it with the same per-band pipeline
``run_photometry`` uses (:func:`run_band`), offline: Gaia is stubbed, so the
automatic aperture geometry falls back to the measured PSF alone. The tests
then check what a user relies on: frames kept, timestamps, covariates, the
recovered signal and an honest error model.

The last test follows the prose photometry tutorial block by block, with
bias, dark and flat frames, to cover calibration as well.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from prose import FITSImage, Sequence, blocks
from prose.scripts import run_photometry as rp
from tests.simulated_night import NightSpec, simulate_night

pytestmark = pytest.mark.simulation

DEPTH = 0.01
# A star-to-star median absolute deviation this many times the per-point error
# would mean the error model no longer describes the scatter.
NOISE_RATIO_BOUNDS = (0.6, 1.6)


@pytest.fixture(scope="module")
def offline():
    """No Gaia catalog: the geometry uses the reference PSF only."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rp, "_frame_gaia_rows", lambda *args, **kwargs: None)
        mp.setattr(rp, "_gaia_field_coords", lambda *args, **kwargs: None)
        mp.setattr(rp, "resolve_target_at_epoch", lambda coord, _time: coord)
        yield


def _reduce(night):
    result = rp.run_band(
        "sim",
        night.science,
        night.science[0],
        night.target_coord,
        ccd_trim_size_yx=(0, 0),
        min_area=5,
        workers=1,
    )
    assert result is not None, "run_band produced no light curve"
    return result


def _depth(flux, in_transit):
    inside, outside = flux[in_transit], flux[~in_transit]
    depth = 1 - np.mean(inside) / np.mean(outside)
    error = np.std(outside) * np.sqrt(1 / inside.size + 1 / outside.size)
    return depth, error


@pytest.fixture(scope="module")
def transit(offline, tmp_path_factory):
    night = simulate_night(
        NightSpec(seed=11, depth=DEPTH), tmp_path_factory.mktemp("t")
    )
    return night, _reduce(night)


@pytest.fixture(scope="module")
def cloudy(offline, tmp_path_factory):
    spec = NightSpec(seed=12, cloud=(8, 5, 0.4), drift_pix=(-4.0, 5.0))
    night = simulate_night(spec, tmp_path_factory.mktemp("c"))
    return night, _reduce(night)


@pytest.fixture(scope="module")
def variable_comparison(offline, tmp_path_factory):
    spec = NightSpec(seed=13, variable_comparison=0.05)
    night = simulate_night(spec, tmp_path_factory.mktemp("v"))
    return night, _reduce(night)


# ----------------------------------------------------------- transit night


def test_every_frame_is_kept_in_time_order(transit):
    night, result = transit
    diff = result["diff"]
    assert len(diff.time) == night.spec.n_frames
    assert np.all(np.diff(diff.time) > 0)


def test_timestamps_are_exposure_midpoints(transit):
    # Headers carry the exposure start with TIMEPIXR = 0.
    night, result = transit
    seconds = (np.asarray(result["diff"].time) - night.midpoint_jd) * 86400
    np.testing.assert_allclose(seconds, 0, atol=1e-3)


def test_target_is_the_central_star(transit):
    night, result = transit
    target = result["ref"].sources[result["target_index"]].coords
    assert np.hypot(*(target - night.target_xy)) < 1.0


def test_science_wcs_tracks_the_injected_target(transit):
    night, _ = transit
    for path, shift in zip(night.science, night.offsets):
        wcs = WCS(fits.getheader(path))
        pixel = wcs.world_to_pixel(night.target_coord)
        np.testing.assert_allclose(pixel, night.target_xy + shift, atol=1e-6, rtol=0)


def test_airmass_covariate_follows_the_headers(transit):
    night, result = transit
    np.testing.assert_allclose(result["diff"].data["airmass"], night.airmass, atol=1e-6)


def test_drift_covariates_track_the_field_shift(transit):
    # Dx/Dy are the translation mapping each frame back onto the reference,
    # so they mirror the injected shift of the stars, axis by axis.
    night, result = transit
    data = result["diff"].data
    for axis, key in enumerate(("dx", "dy")):
        measured = np.asarray(data[key], dtype=float)
        truth = night.offsets[:, axis]
        slope, intercept = np.polyfit(truth, measured, 1)
        assert slope == pytest.approx(-1.0, abs=0.05), key
        assert abs(intercept) < 0.2, key
        assert np.std(measured - (slope * truth + intercept)) < 0.1, key


def test_fwhm_and_aperture_follow_the_psf(transit):
    night, result = transit
    fwhm = np.asarray(result["diff"].data["fwhm"], dtype=float)
    assert np.median(fwhm) == pytest.approx(night.spec.fwhm, rel=0.25)
    radius = result["aper_radii"][result["diff"].aperture]
    assert 0.8 * night.spec.fwhm <= radius <= 4 * night.spec.fwhm
    assert result["rin"] > max(result["aper_radii"])


def test_transit_depth_is_recovered(transit):
    night, result = transit
    depth, error = _depth(np.asarray(result["diff"].flux), night.in_transit)
    assert abs(depth - DEPTH) < max(5 * error, 1e-3), (depth, error)


def test_error_model_matches_the_scatter(transit):
    night, result = transit
    diff = result["diff"]
    out = ~night.in_transit
    scatter = np.std(np.asarray(diff.flux)[out])
    error = np.median(np.asarray(diff.error)[out])
    assert NOISE_RATIO_BOUNDS[0] < scatter / error < NOISE_RATIO_BOUNDS[1]
    budget = result["noise_budget"]
    assert budget is not None
    assert NOISE_RATIO_BOUNDS[0] < budget["ratio"] < NOISE_RATIO_BOUNDS[1]


def test_elongated_target_transit_with_variable_resolved_neighbour(offline, tmp_path):
    spec = NightSpec(
        seed=11,
        depth=DEPTH,
        psf_axis_ratio=0.6,
        neighbour_distance=18.0,
        comparison_amplitudes=(9000, 18000, 15000, 22000, 12000),
    )
    curves = []
    neighbour_curves = []
    for label, amplitude in [("constant", 0.0), ("variable", 0.20)]:
        night = simulate_night(
            replace(spec, variable_comparison=amplitude), tmp_path / label
        )
        result = _reduce(night)
        diff = result["diff"]
        np.testing.assert_allclose(diff.time, night.midpoint_jd, rtol=0, atol=1e-8)
        coords = result["ref"].sources.coords
        assert np.linalg.norm(coords[result["target_index"]] - night.target_xy) < 1
        distances = np.linalg.norm(coords - night.comparison_xy[0], axis=1)
        neighbour = np.argmin(distances)
        assert distances[neighbour] < 1
        neighbour_curves.append(result["fluxes"].fluxes[0, neighbour])
        flux = np.asarray(diff.flux)
        depth, _ = _depth(flux, night.in_transit)
        assert depth == pytest.approx(DEPTH, abs=0.002)
        curves.append(flux)

    # Paired exposures isolate the response at the neighbour's injected frequency.
    phase = np.linspace(0, 1, spec.n_frames)
    template = np.sin(2 * np.pi * 1.5 * phase)
    modulation, _ = np.polyfit(template, neighbour_curves[1] / neighbour_curves[0], 1)
    assert modulation == pytest.approx(0.20, abs=0.025)
    imprint, _ = np.polyfit(template, curves[1] - curves[0], 1)
    assert abs(imprint) < 0.001  # less than one tenth of the injected transit depth


# ----------------------------------------------------------- flat targets


def test_passing_cloud_cancels_in_the_differential_light_curve(cloudy):
    night, result = cloudy
    diff = result["diff"]
    assert len(diff.time) == night.spec.n_frames
    first, n, _ = night.spec.cloud
    flux = np.asarray(diff.flux)
    error = np.median(np.asarray(diff.error))
    cloud = slice(first, first + n)
    assert np.all(np.abs(flux[cloud] - np.median(flux)) < 5 * error)


def test_flat_target_shows_no_spurious_transit(cloudy):
    night, result = cloudy
    depth, error = _depth(np.asarray(result["diff"].flux), night.in_transit)
    assert abs(depth) < max(4 * error, 1e-3), (depth, error)


def test_variable_comparison_does_not_imprint_on_the_target(variable_comparison):
    night, result = variable_comparison
    diff = result["diff"]
    flux = np.asarray(diff.flux)
    error = np.median(np.asarray(diff.error))
    # A 5% sinusoid in a comparison would show up at the per-cent level if it
    # dominated the ensemble; the target must stay within its own noise.
    assert np.std(flux) < NOISE_RATIO_BOUNDS[1] * error
    # The variable star itself carries no weight in the ensemble.
    ref_xy = result["ref"].sources.coords
    distances = np.linalg.norm(ref_xy - night.comparison_xy[0], axis=1)
    variable = int(np.argmin(distances))
    assert distances[variable] < 1.0
    weights = np.asarray(diff.weights)
    weights = weights[diff.aperture] if weights.ndim > 1 else weights
    assert weights[variable] == 0


# --------------------------------------------------- tutorial block sequence


def test_tutorial_sequence_with_calibration_recovers_the_transit(tmp_path):
    spec = NightSpec(seed=21, depth=DEPTH, calibration=True, n_frames=30)
    night = simulate_night(spec, tmp_path)

    calibration = Sequence(
        [
            blocks.Calibration(darks=night.darks, bias=night.bias, flats=night.flats),
            blocks.PointSourceDetection(n=20, min_area=5, min_separation=10),
            blocks.Cutouts(21),
            blocks.MedianEPSF(),
            blocks.psf.Moffat2D(),
        ]
    )
    ref = FITSImage(night.science[0])
    calibration.run(ref, show_progress=False)
    # Sky-only corner patches have the strongest injected vignetting. After
    # flat division they share the mean-normalized sky level of the full chip.
    for patch in (ref.data[:16, :16], ref.data[-16:, -16:]):
        assert np.median(patch) == pytest.approx(np.median(ref.data), rel=0.03)
    target = int(np.argmin(np.hypot(*(ref.sources.coords - night.target_xy).T)))

    photometry = Sequence(
        [
            *calibration,
            blocks.ComputeTransformTwirl(ref),
            blocks.AlignReferenceSources(ref),
            blocks.CentroidQuadratic(),
            blocks.AperturePhotometry(radii=np.linspace(0.5, 3, 10)),
            blocks.AnnulusBackground(),
            blocks.GetFluxes(),
        ]
    )
    photometry.run(night.science, loader=FITSImage, show_progress=False)

    raw = photometry[-1].fluxes
    assert raw.fluxes.shape[-1] == spec.n_frames
    raw.target = target
    diff = raw.autodiff()
    depth, error = _depth(np.asarray(diff.flux), night.in_transit)
    assert abs(depth - DEPTH) < max(5 * error, 1e-3), (depth, error)
    assert np.std(np.asarray(diff.flux)[~night.in_transit]) < 3e-3
