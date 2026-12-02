"""A PSF model block reused across ePSF stamp sizes refits each stamp."""

import numpy as np
import pytest
from astropy.stats import gaussian_sigma_to_fwhm

from prose import Image
from prose.blocks.psf import Gaussian2D

SIGMA = 2.0


def _star(shape, sigma=SIGMA):
    """Normalized Gaussian star at the centre of a ``shape`` stamp."""
    y, x = np.indices(shape)
    cy, cx = (np.asarray(shape) - 1) / 2
    data = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))
    image = Image(np.zeros((5, 5)))
    image.epsf = Image(data / data.max())
    return image


def _fwhm(block, shape):
    image = _star(shape)
    block.run(image)
    return image.epsf.fwhm, image.epsf.params


@pytest.mark.parametrize("second", [(41, 41), (21, 41), (41, 21)])
def test_reused_block_refits_after_the_stamp_shape_changes(second):
    block = Gaussian2D()
    _fwhm(block, (21, 21))

    fwhm, params = _fwhm(block, second)

    assert fwhm == pytest.approx(gaussian_sigma_to_fwhm * SIGMA, rel=0.02)
    # model indices are (row, column) = (y, x) as in moments()
    assert params["x"] == pytest.approx((second[0] - 1) / 2, abs=0.1)
    assert params["y"] == pytest.approx((second[1] - 1) / 2, abs=0.1)


def test_reused_block_matches_a_fresh_block_after_a_size_change():
    reused = Gaussian2D()
    _fwhm(reused, (21, 21))

    fwhm_reused, _ = _fwhm(reused, (41, 41))
    fwhm_fresh, _ = _fwhm(Gaussian2D(), (41, 41))

    assert fwhm_reused == pytest.approx(fwhm_fresh, rel=1e-3)
