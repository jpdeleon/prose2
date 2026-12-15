"""Simulated nights with the hazards real nights bring (runs in CI).

Each scenario injects one class of trouble the clean-night suite
(``test_simulated_night.py``) leaves out, and checks the pipeline's own
remedy against the injected truth:

* bad frames: an opaque-cloud frame is dropped by alignment, a wind-shake
  defocus is removed by FWHM clipping (``--sig_fwhm``), and a satellite
  trail across a comparison star is left out of its frame's ensemble by
  per-star clipping (``--clip_star_sigma``);
* seeing that doubles through the night plus scintillation-dominated
  scatter, which the error model only describes with ``--scintillation``;
* a comparison star that saturates only after the seeing improves (the
  reference-frame screen cannot see it), and a target that saturates.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from prose.precision import PrecisionOptions
from prose.scripts import run_photometry as rp
from tests.simulated_night import NightSpec, simulate_night
from tests.simulated_pipeline import (
    ensemble_weights,
    kept_frames,
    offline_pipeline,
    reduce_night,
    source_index,
    transit_depth,
)

pytestmark = pytest.mark.simulation

DEPTH = 0.01
NOISE_RATIO_BOUNDS = (0.6, 1.6)
CLIP_SIGMA = 5.0
OPAQUE, DEFOCUS, TRAIL = 6, 14, 27
SATURATE = 45000.0


@pytest.fixture(scope="module")
def offline():
    with offline_pipeline() as mp:
        yield mp


def _depth_is_recovered(flux, in_transit):
    depth, error = transit_depth(flux, in_transit)
    assert abs(depth - DEPTH) < max(5 * error, 1e-3), (depth, error)


def _deviation(diff, frame_mask, frame) -> float:
    """Frame's offset from the median, in units of its own error."""
    position = int(np.cumsum(frame_mask)[frame]) - 1
    flux = np.asarray(diff.flux, dtype=float)
    return (flux[position] - np.median(flux)) / np.asarray(diff.error)[position]


# -------------------------------------------------------------- bad frames


@pytest.fixture(scope="module")
def bad_frames(offline, tmp_path_factory):
    spec = NightSpec(
        seed=31,
        depth=DEPTH,
        bad_frames=((OPAQUE, "opaque"), (DEFOCUS, "defocus"), (TRAIL, "trail")),
    )
    night = simulate_night(spec, tmp_path_factory.mktemp("bad"))
    offline.setattr(rp, "SIGMA_FWHM", 5.0)
    result = reduce_night(night, precision=PrecisionOptions(clip_sigma=CLIP_SIGMA))
    offline.setattr(rp, "SIGMA_FWHM", None)
    return night, result


def test_opaque_and_defocused_frames_are_dropped_and_the_rest_kept(bad_frames):
    night, result = bad_frames
    kept = kept_frames(night, result["diff"].time)
    assert np.flatnonzero(~kept).tolist() == [OPAQUE, DEFOCUS]
    assert len(result["diff"].time) == kept.sum()
    assert np.all(np.diff(result["diff"].time) > 0)


def test_defocused_frame_is_flagged_by_its_fwhm(bad_frames):
    # Photometry runs on every aligned frame; the FWHM covariate is what
    # identifies the shaken exposure, before --sig_fwhm clips it.
    night, result = bad_frames
    fwhm = np.asarray(result["fluxes"].data["fwhm"], dtype=float)
    measured = kept_frames(night, result["fluxes"].time)
    assert not measured[OPAQUE] and measured[DEFOCUS]
    defocused = fwhm[int(np.cumsum(measured)[DEFOCUS]) - 1]
    assert defocused > 2 * np.median(fwhm)


def _comparison_ids(night, result) -> list[int]:
    """Every simulated comparison star, including the trail-hit one.

    Fixing the ensemble keeps the trail tests about per-star clipping:
    automatic selection may leave the trail-hit star out by itself.
    """
    return [source_index(result, xy) for xy in night.comparison_xy]


def test_trail_frame_is_kept_and_cleaned_by_star_clipping(bad_frames):
    night, result = bad_frames
    kept = kept_frames(night, result["diff"].time)
    assert abs(_deviation(result["diff"], kept, TRAIL)) < 5
    diff = rp.differential_photometry(
        result["fluxes"],
        result["target_index"],
        cids=_comparison_ids(night, result),
        precision=PrecisionOptions(clip_sigma=CLIP_SIGMA),
    )
    assert abs(_deviation(diff, kept_frames(night, diff.time), TRAIL)) < 5


def test_trail_would_imprint_without_star_clipping(bad_frames):
    # The injected trail matters: differencing the same fluxes against an
    # ensemble that holds the trail-hit star, without per-star clipping,
    # leaves a deep false dip in that frame.
    night, result = bad_frames
    diff = rp.differential_photometry(
        result["fluxes"], result["target_index"], cids=_comparison_ids(night, result)
    )
    assert _deviation(diff, kept_frames(night, diff.time), TRAIL) < -10


def test_bad_frame_night_recovers_the_transit_with_honest_errors(bad_frames):
    night, result = bad_frames
    diff = result["diff"]
    kept = kept_frames(night, diff.time)
    flux = np.asarray(diff.flux, dtype=float)
    _depth_is_recovered(flux, night.in_transit[kept])
    out = ~night.in_transit[kept]
    ratio = np.std(flux[out]) / np.median(np.asarray(diff.error)[out])
    assert NOISE_RATIO_BOUNDS[0] < ratio < NOISE_RATIO_BOUNDS[1]


# ------------------------------------------------- seeing and scintillation


@pytest.fixture(scope="module")
def scintillating(offline, tmp_path_factory):
    """Short exposures of bright stars as the seeing degrades from 3 to 6 px:
    scintillation dominates the per-point scatter."""
    spec = NightSpec(
        seed=41,
        depth=DEPTH,
        exptime=5.0,
        cadence_s=30.0,
        fwhm=3.0,
        fwhm_end=6.0,
        target_amplitude=40000.0,
        comparison_amplitudes=(48000, 36000, 30000, 44000, 24000),
        scintillation=1.5,
    )
    night = simulate_night(spec, tmp_path_factory.mktemp("scint"))
    results = {
        coeff: reduce_night(night, precision=PrecisionOptions(scintillation=coeff))
        for coeff in (None, spec.scintillation)
    }
    return night, results


def _error_ratio(night, diff) -> float:
    out = ~night.in_transit
    return np.std(np.asarray(diff.flux)[out]) / np.median(np.asarray(diff.error)[out])


def test_fwhm_covariate_tracks_the_changing_seeing(scintillating):
    night, results = scintillating
    measured = np.asarray(results[None]["diff"].data["fwhm"], dtype=float)
    slope, intercept = np.polyfit(night.fwhm, measured, 1)
    assert slope == pytest.approx(1.0, abs=0.1)
    np.testing.assert_allclose(measured, night.fwhm, rtol=0.15)


def test_transit_survives_the_seeing_change(scintillating):
    night, results = scintillating
    _depth_is_recovered(results[1.5]["diff"].flux, night.in_transit)


def test_detector_only_errors_underestimate_scintillation(scintillating):
    night, results = scintillating
    assert _error_ratio(night, results[None]["diff"]) > NOISE_RATIO_BOUNDS[1]


def test_scintillation_term_restores_an_honest_error_model(scintillating):
    night, results = scintillating
    result = results[1.5]
    ratio = _error_ratio(night, result["diff"])
    assert NOISE_RATIO_BOUNDS[0] < ratio < NOISE_RATIO_BOUNDS[1]
    budget = result["noise_budget"]
    assert NOISE_RATIO_BOUNDS[0] < budget["ratio"] < NOISE_RATIO_BOUNDS[1]
    injected_ppt = 1e3 * np.median(night.scintillation_sigma)
    assert budget["scintillation_ppt"] == pytest.approx(injected_ppt, rel=0.01)


# --------------------------------------------------------------- saturation


def _saturated_fraction(night, star: int) -> float:
    """Fraction of frames where a pixel within 2 px of ``star`` hit SATURATE."""
    hits = []
    for path, shift in zip(night.science, night.offsets):
        data = fits.getdata(path)
        x, y = night.star_xy[star] + shift
        rows, cols = np.ogrid[: data.shape[0], : data.shape[1]]
        near = (cols - x) ** 2 + (rows - y) ** 2 <= 2**2
        hits.append(np.any(data[near] >= SATURATE))
    return float(np.mean(hits))


@pytest.fixture(scope="module")
def saturating_comparison(offline, tmp_path_factory):
    """Seeing sharpens from 4.5 to 3 px, so peaks grow 2.25x: the brightest
    comparisons cross the full well only late in the night."""
    spec = NightSpec(
        seed=51,
        depth=DEPTH,
        fwhm=4.5,
        fwhm_end=3.0,
        saturate=SATURATE,
        comparison_amplitudes=(30000, 18000, 15000, 22000, 12000),
    )
    night = simulate_night(spec, tmp_path_factory.mktemp("sat"))
    return night, reduce_night(night)


def test_late_saturating_comparisons_are_excluded(saturating_comparison):
    night, result = saturating_comparison
    n_comp = len(night.spec.comparison_amplitudes)
    fractions = {c: _saturated_fraction(night, 1 + c) for c in range(n_comp)}
    truth = {c for c, f in fractions.items() if f * night.spec.n_frames > 1}
    assert truth, "scenario must saturate at least one comparison"
    # The reference frame cannot reveal them: they start below the full well.
    assert all(night.peaks[1 + c, 0] < SATURATE for c in truth)
    flagged = {source_index(result, night.comparison_xy[c]) for c in truth}
    assert flagged == set(result["saturated_cids"])
    weights = ensemble_weights(result["diff"])
    assert all(weights[i] == 0 for i in flagged)


def test_unsaturated_target_keeps_its_transit(saturating_comparison):
    night, result = saturating_comparison
    assert result["target_saturated_fraction"] == 0
    _depth_is_recovered(result["diff"].flux, night.in_transit)


def test_saturating_target_is_reported(offline, tmp_path):
    spec = NightSpec(
        seed=52,
        depth=DEPTH,
        fwhm=4.5,
        fwhm_end=3.0,
        saturate=SATURATE,
        target_amplitude=26000.0,
    )
    night = simulate_night(spec, tmp_path)
    result = reduce_night(night)
    truth = _saturated_fraction(night, 0)
    assert 0.1 < truth < 0.5, "scenario must saturate the target in some frames"
    assert result["target_saturated_fraction"] == pytest.approx(truth, abs=0.1)
    # The pipeline keeps the target (and warns); the clipped peaks bias the
    # depth, which is why the fraction is reported.
    assert result["target_index"] == source_index(result, night.target_xy)
