import logging

import numpy as np
import pytest

from prose import precision as pr
from prose.fluxes import Fluxes
from prose.scintillation import (
    DEFAULT_SCINTILLATION_COEFF,
    add_scintillation,
    scintillation_sigma,
)
from prose.scripts import run_photometry as rp


def test_sigma_matches_osborn_2015_equation_7():
    # Osborn et al. (2015) eq. 7: sigma^2 = 1e-5 C^2 D^(-4/3) t^-1 X^3 exp(-2h/H)
    sigma = scintillation_sigma(
        diameter_m=1.52, exposure_s=30.0, airmass=1.2, altitude_m=2387.0, coeff=1.5
    )
    expected = np.sqrt(
        1e-5 * 1.5**2 * 1.52 ** (-4 / 3) / 30.0 * 1.2**3 * np.exp(-2 * 2387 / 8000)
    )
    assert sigma == pytest.approx(expected)
    assert 5e-4 < sigma < 8e-4  # about 0.6 ppt on a 1.5 m telescope


def test_sigma_scales_with_airmass_exposure_and_aperture():
    base = scintillation_sigma(2.0, 60.0, 1.0, 0.0)
    assert scintillation_sigma(2.0, 60.0, 2.0, 0.0) == pytest.approx(base * 2**1.5)
    assert scintillation_sigma(2.0, 240.0, 1.0, 0.0) == pytest.approx(base / 2)
    assert scintillation_sigma(1.0, 60.0, 1.0, 0.0) == pytest.approx(
        base * 2 ** (2 / 3)
    )


def test_default_coefficient_is_the_osborn_median():
    assert DEFAULT_SCINTILLATION_COEFF == 1.5
    assert scintillation_sigma(1.0, 10.0, 1.0, 0.0) == pytest.approx(
        scintillation_sigma(1.0, 10.0, 1.0, 0.0, coeff=1.5)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(diameter_m=0),
        dict(exposure_s=-1),
        dict(coeff=0),
        dict(diameter_m=np.nan),
        dict(exposure_s=np.inf),
        dict(coeff=np.inf),
        dict(airmass=0.5),
        dict(altitude_m=np.nan),
    ],
)
def test_sigma_rejects_unphysical_inputs(kwargs):
    args = dict(diameter_m=1.0, exposure_s=10.0, airmass=1.0, altitude_m=0.0)
    args.update(kwargs)
    with pytest.raises(ValueError):
        scintillation_sigma(**args)


def _fluxes(flux, err):
    n = flux.shape[-1]
    return Fluxes(
        fluxes=flux,
        errors=err,
        time=np.arange(n, dtype=float),
        data={"bkg": np.zeros(n)},
    )


def test_add_scintillation_adds_a_per_frame_term_in_quadrature():
    flux = np.array([[[1e5, 1e5, 1e5], [1e3, 1e3, 1e3]]])  # (aperture, star, time)
    err = np.full_like(flux, 100.0)
    sigma = np.array([1e-3, 2e-3, 0.0])

    out = add_scintillation(_fluxes(flux, err), sigma)

    expected = np.sqrt(100.0**2 + (flux * sigma) ** 2)
    np.testing.assert_allclose(out.errors, expected)
    np.testing.assert_array_equal(out.fluxes, flux)


def test_add_scintillation_never_modifies_its_input():
    flux = np.full((1, 2, 3), 1e5)
    err = np.full_like(flux, 100.0)
    fluxes = _fluxes(flux, err)

    add_scintillation(fluxes, np.full(3, 1e-3))

    np.testing.assert_array_equal(fluxes.errors, 100.0)


def test_add_scintillation_ignores_negative_net_flux_and_keeps_nan():
    flux = np.array([[[-50.0, np.nan]]])
    err = np.array([[[10.0, 10.0]]])

    out = add_scintillation(_fluxes(flux, err), np.array([1.0, 1.0]))

    assert out.errors[0, 0, 0] == pytest.approx(10.0)
    assert np.isnan(out.errors[0, 0, 1])


def test_add_scintillation_rejects_a_sigma_of_the_wrong_length():
    flux = np.ones((1, 1, 3))
    with pytest.raises(ValueError):
        add_scintillation(_fluxes(flux, flux.copy()), np.ones(2))


# ------------------------------------------------------- run_photometry wiring


def _parse(*extra):
    return rp.parse_args(
        ["--target_name", "x", "--data_dir", ".", "--results_dir", ".", *extra]
    )


def test_scintillation_is_off_by_default():
    assert rp.precision_options_from_args(_parse()).scintillation is None


def test_scintillation_flag_alone_uses_the_default_coefficient():
    options = rp.precision_options_from_args(_parse("--scintillation"))
    assert options.scintillation == DEFAULT_SCINTILLATION_COEFF


def test_scintillation_flag_takes_a_site_coefficient():
    options = rp.precision_options_from_args(_parse("--scintillation", "1.3"))
    assert options.scintillation == 1.3


@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan"])
def test_cli_rejects_a_nonpositive_coefficient(value):
    with pytest.raises(SystemExit):
        _parse(f"--scintillation={value}")


def test_precision_options_reject_a_nonpositive_coefficient():
    with pytest.raises(ValueError):
        pr.PrecisionOptions(scintillation=0)


class _Telescope:
    diameter = 152  # cm
    altitude = 2387  # m
    _default = False


class _Phot:
    def __init__(self, exptime):
        self.data = [type("Get", (), {"values": {"_exptime": exptime}})()]


def _night(airmass):
    n = len(airmass)
    flux = np.full((1, 2, n), 1e6)
    return Fluxes(
        fluxes=flux,
        errors=np.full_like(flux, 1e3),
        time=np.arange(n, dtype=float),
        data={"bkg": np.zeros(n), "airmass": np.asarray(airmass, dtype=float)},
    )


def test_apply_scintillation_uses_each_frame_airmass_and_exposure(caplog):
    airmass = [1.0, 1.5, 2.0]
    exptime = [30.0, 30.0, 60.0]
    with caplog.at_level(logging.INFO):
        out = rp._apply_scintillation(
            "g", _night(airmass), _Phot(exptime), _Telescope(), 1.5
        )
    sigma = scintillation_sigma(1.52, np.array(exptime), np.array(airmass), 2387, 1.5)
    np.testing.assert_allclose(out.errors[0, 0], np.sqrt(1e3**2 + (1e6 * sigma) ** 2))
    np.testing.assert_allclose(out.data["_scintillation_sigma"], sigma)
    assert "scintillation added" in caplog.text


def test_apply_scintillation_fills_a_missing_airmass_with_the_median():
    out = rp._apply_scintillation(
        "g", _night([1.2, np.nan, 1.4]), _Phot([30.0] * 3), _Telescope(), 1.5
    )
    sigma = scintillation_sigma(1.52, 30.0, np.array([1.2, 1.3, 1.4]), 2387, 1.5)
    np.testing.assert_allclose(out.errors[0, 1], np.sqrt(1e3**2 + (1e6 * sigma) ** 2))


def test_apply_scintillation_is_skipped_without_exposure_times(caplog):
    night = _night([1.2, 1.3])
    out = rp._apply_scintillation(
        "g", night, _Phot([np.nan, np.nan]), _Telescope(), 1.5
    )
    assert out is night
    assert "not applied: no valid exposure time" in caplog.text


def test_apply_scintillation_warns_on_a_default_telescope(caplog):
    class _Default(_Telescope):
        _default = True

    rp._apply_scintillation("g", _night([1.2]), _Phot([30.0]), _Default(), 1.5)
    assert "generic defaults" in caplog.text


def test_noise_budget_reports_the_scintillation_term():
    b = pr.noise_budget(
        1e6,
        sky=0,
        area=100,
        sky_area=500,
        gain=1,
        read_noise=0,
        diff_flux=np.ones(10),
        diff_error=np.full(10, 1.5e-3),
        scintillation=1e-3,
    )
    assert b["scintillation_ppt"] == pytest.approx(1.0)
    # photon 1 ppt and scintillation 1 ppt leave 1.5^2 - 2 for the comparisons
    assert b["comparison_ppt"] == pytest.approx(np.sqrt(1.5**2 - 2.0))


@pytest.mark.parametrize("field, value", [("diameter", None), ("altitude", "unknown")])
def test_missing_telescope_geometry_skips_term(field, value, caplog):
    telescope = _Telescope()
    setattr(telescope, field, value)
    night = _night([1.2, 1.3])
    assert rp._apply_scintillation("g", night, _Phot([30, 30]), telescope, 1.5) is night
    assert "not applied" in caplog.text


def test_budget_uses_only_exposures_retained_in_light_curve():
    night = _night([1.0] * 10 + [2.0] * 10)
    night.fluxes[:, 0, 10:] = np.nan
    corrected = rp._apply_scintillation("g", night, _Phot([30] * 20), _Telescope(), 1.5)
    result = rp.differential_photometry(corrected, 0, cids=[1])
    np.testing.assert_array_equal(result.time, night.time[:10])
    expected = scintillation_sigma(1.52, 30, 1.0, 2387)
    assert result.metadata["scintillation_sigma"] == pytest.approx(expected)
    assert "_scintillation_sigma" not in result.df.columns
