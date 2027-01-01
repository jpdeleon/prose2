"""Frames broken by a telescope move during the exposure are dropped (#156).

A frame is broken only when its FWHM is a spike above the frames on both
sides *and* its differential flux is a strong local outlier, so a real focus
change, a single failed FWHM fit, or one flux outlier never drop a frame.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from prose import broken_frames as bf
from prose.scripts import run_photometry as rp

N = 120
DOUBLED = 60


def _night(seed=156):
    rng = np.random.default_rng(seed)
    fwhm = 8.6 + rng.normal(0, 0.3, N)
    flux = 1 + rng.normal(0, 0.0015, N)
    return fwhm, flux


def test_a_doubled_frame_is_broken():
    """WASP-104 frame 0428: FWHM 25.2 px on an 8.6 px night, flux 1.12."""
    fwhm, flux = _night()
    fwhm[DOUBLED], flux[DOUBLED] = 25.2, 1.115

    assert np.flatnonzero(bf.broken_frames(fwhm, flux)).tolist() == [DOUBLED]


def test_a_failed_fwhm_fit_with_normal_flux_is_kept():
    """V1298 Tau 231021: single frames read 30-95 px with normal flux."""
    fwhm, flux = _night()
    fwhm[[20, 50, 90]] = [34.6, 92.8, 42.5]

    assert bf.fwhm_spikes(fwhm)[[20, 50, 90]].all()
    assert not bf.broken_frames(fwhm, flux).any()


def test_a_flux_outlier_with_a_normal_fwhm_is_kept():
    fwhm, flux = _night()
    flux[DOUBLED] = 1.2

    assert bf.flux_outliers(flux)[DOUBLED]
    assert not bf.broken_frames(fwhm, flux).any()


@pytest.mark.parametrize("kind", ["step", "ramp"])
def test_a_focus_change_keeps_every_frame(kind):
    """A sudden (V1298 Tau 2022-11-28) or gradual focus change, with the
    flux jumping where the focus does."""
    fwhm, flux = _night()
    if kind == "step":
        fwhm[DOUBLED:] *= 2.5
        flux[DOUBLED:] += 0.02
    else:
        fwhm *= np.linspace(1, 3, N)

    assert not bf.fwhm_spikes(fwhm).any()
    assert not bf.broken_frames(fwhm, flux).any()


def test_edge_frames_and_nan_values_are_never_broken():
    fwhm, flux = _night()
    fwhm[0], flux[0] = 30.0, 1.2
    fwhm[[10, 11]] = np.nan

    assert not bf.broken_frames(fwhm, flux).any()


def test_lengths_must_match():
    with pytest.raises(ValueError, match="differ in length"):
        bf.broken_frames(np.ones(5), np.ones(6))


def _diff(fwhm, flux):
    names = np.array([f"MCT20_20022704{i:02d}_calibrated.fits" for i in range(N)])
    return SimpleNamespace(
        time=2458907.48 + np.arange(N) / 720,
        flux=flux,
        data={"fwhm": fwhm, "frame": names, "frame_index": np.arange(N)},
    )


def test_run_band_helpers_name_and_record_the_frame(caplog):
    fwhm, flux = _night()
    fwhm[DOUBLED], flux[DOUBLED] = 25.2, 1.115
    diff = _diff(fwhm, flux)

    with caplog.at_level("WARNING", logger="prose_run_photometry"):
        broken = rp._broken_frames_of("g", diff)

    assert np.flatnonzero(broken).tolist() == [DOUBLED]
    assert "[g] dropping 1 frame(s)" in caplog.text
    assert "MCT20_2002270460_calibrated.fits" in caplog.text


def test_a_clean_night_drops_nothing():
    assert not rp._broken_frames_of("g", _diff(*_night())).any()


def test_only_the_broken_exposure_is_dropped_when_a_timestamp_repeats():
    """Two exposures can share a midpoint. Only the broken one is dropped."""
    fwhm, flux = _night()
    fwhm[DOUBLED], flux[DOUBLED] = 25.2, 1.115
    diff = _diff(fwhm, flux)
    diff.time[DOUBLED - 1] = diff.time[DOUBLED]
    fluxes = SimpleNamespace(time=diff.time.copy(), data=dict(diff.data))

    kept = rp._frames_kept(fluxes, diff, rp._broken_frames_of("g", diff))

    assert np.flatnonzero(~kept).tolist() == [DOUBLED]


def test_rejection_uses_exposure_time_order():
    fwhm, flux = _night()
    fwhm[DOUBLED], flux[DOUBLED] = 25.2, 1.115
    diff = _diff(fwhm, flux)
    order = np.r_[DOUBLED, np.delete(np.arange(N), DOUBLED)]
    shuffled = SimpleNamespace(
        time=diff.time[order],
        flux=diff.flux[order],
        data={key: value[order] for key, value in diff.data.items()},
    )

    assert np.flatnonzero(rp._broken_frames_of("g", shuffled)).tolist() == [0]


def test_a_good_exposure_with_the_same_basename_is_kept():
    fwhm, flux = _night()
    fwhm[DOUBLED], flux[DOUBLED] = 25.2, 1.115
    diff = _diff(fwhm, flux)
    diff.data["frame"][0] = diff.data["frame"][DOUBLED]
    raw = SimpleNamespace(time=diff.time.copy(), data=dict(diff.data))

    kept = rp._frames_kept(raw, diff, rp._broken_frames_of("g", diff))

    assert np.flatnonzero(~kept).tolist() == [DOUBLED]
