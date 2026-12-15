"""PSF model blocks report the FWHM of the profile they fit."""

import numpy as np
import pytest
from astropy.stats import gaussian_sigma_to_fwhm
from scipy.optimize import brentq

from prose import Image
from prose.blocks.psf import Gaussian2D, JAXMoffat2D, Moffat2D, moffat_fwhm

STAMP = 31


def _epsf_image(profile):
    image = Image(np.zeros((5, 5)))
    image.epsf = Image(profile / profile.max())
    return image


def _moffat_stamp(alpha, beta, axis_ratio=1.0):
    y, x = np.indices((STAMP, STAMP))
    c = (STAMP - 1) / 2
    r2 = ((x - c) / alpha) ** 2 + ((y - c) / (alpha * axis_ratio)) ** 2
    return (1 + r2) ** -beta


def _gaussian_stamp(sigma):
    y, x = np.indices((STAMP, STAMP))
    c = (STAMP - 1) / 2
    return np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2 * sigma**2))


@pytest.mark.parametrize(
    "alpha,beta,expected",
    [
        (1.0, 1.0, 2.0),  # half maximum at r = alpha when beta = 1
        (2.0, 4.0, 4 * np.sqrt(2**0.25 - 1)),
        (3.0, 2.5, 6 * np.sqrt(2**0.4 - 1)),
    ],
)
def test_moffat_fwhm_formula(alpha, beta, expected):
    assert moffat_fwhm(alpha, beta) == pytest.approx(expected)


@pytest.mark.parametrize("alpha,beta", [(2.5, 4.0), (4.0, 2.5), (3.0, 6.0)])
def test_moffat2d_reports_the_moffat_fwhm(alpha, beta):
    image = _epsf_image(_moffat_stamp(alpha, beta))

    Moffat2D().run(image)

    assert image.epsf.fwhm == pytest.approx(moffat_fwhm(alpha, beta), rel=0.03)
    assert image.fwhm == image.epsf.fwhm


def test_moffat2d_fwhm_matches_the_half_maximum_width_of_the_profile():
    alpha, beta = 3.0, 4.0

    def above_half(r):
        return (1 + (r / alpha) ** 2) ** -beta - 0.5

    half_width = brentq(above_half, 0.0, 10 * alpha)  # independent of the formula
    image = _epsf_image(_moffat_stamp(alpha, beta))

    Moffat2D().run(image)

    assert image.epsf.fwhm == pytest.approx(2 * half_width, rel=0.03)


def test_elliptical_moffat_reports_the_mean_axis_fwhm():
    image = _epsf_image(_moffat_stamp(2.5, 4.0, axis_ratio=1.4))

    Moffat2D().run(image)

    expected = moffat_fwhm(2.5 * (1 + 1.4) / 2, 4.0)
    assert image.epsf.fwhm == pytest.approx(expected, rel=0.03)


def test_gaussian2d_fwhm_is_unchanged():
    image = _epsf_image(_gaussian_stamp(2.0))

    Gaussian2D().run(image)

    assert image.epsf.fwhm == pytest.approx(gaussian_sigma_to_fwhm * 2.0, rel=0.02)


def test_jax_moffat2d_reports_the_moffat_fwhm():
    pytest.importorskip("jaxopt")
    image = _epsf_image(_moffat_stamp(2.5, 4.0))

    JAXMoffat2D().run(image)

    assert image.epsf.fwhm == pytest.approx(moffat_fwhm(2.5, 4.0), rel=0.03)


@pytest.mark.parametrize("sigma_x, sigma_y", [(-3.5, 2.5), (-3.5, -2.5)])
def test_jax_moffat2d_fwhm_uses_the_magnitude_of_each_axis(sigma_x, sigma_y):
    model = JAXMoffat2D()
    params = {"sigma_x": sigma_x, "sigma_y": sigma_y, "beta": 4.0}

    assert model.fwhm(params) == pytest.approx(moffat_fwhm(3.0, 4.0))
