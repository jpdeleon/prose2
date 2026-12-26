"""Dark subtraction when dark and science exposures differ (issue #150).

Without a master bias the fixed bias level cannot be separated from the dark
current, so scaling a dark by exposure also scales the bias.
"""

import logging

import numpy as np
import pytest

from prose import Image, blocks
from prose.scripts.calibration_fallback import warn_if_sky_negative

SHAPE = (24, 24)
BIAS_LEVEL = 880.0
SKY_LEVEL = 80.0
DARK_EXPOSURE = 3.8
SCIENCE_EXPOSURE = 8.0


def _image(data, exposure):
    return Image(
        np.array(data, dtype=float),
        metadata={"exposure": exposure, "exposure_unit": "s"},
    )


def _flat_pattern():
    pattern = np.ones(SHAPE)
    pattern[:, : SHAPE[1] // 2] = 0.9
    return pattern / pattern.mean()


def _calibrate(calibration, image):
    try:
        calibration.run(image)
    finally:
        calibration.cleanup_shared()
    return image.data


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("dark_exposure", [1.0, DARK_EXPOSURE, 8.0, 10.6])
def test_unmatched_dark_is_subtracted_unscaled_without_bias(shared, dark_exposure):
    flat = _flat_pattern()
    darks = [_image(np.full(SHAPE, BIAS_LEVEL), dark_exposure)] * 3
    flats = [_image(30000 * flat + BIAS_LEVEL, 10.0)] * 3
    science = _image(SKY_LEVEL * flat + BIAS_LEVEL, SCIENCE_EXPOSURE)

    calibration = blocks.Calibration(
        darks=darks, flats=flats, shared=shared, verbose=False
    )
    result = _calibrate(calibration, science)

    np.testing.assert_allclose(result, SKY_LEVEL, atol=1e-2)


def test_master_dark_without_bias_is_the_measured_level():
    darks = [_image(np.full(SHAPE, BIAS_LEVEL), DARK_EXPOSURE)] * 3

    calibration = blocks.Calibration(darks=darks, verbose=False)

    np.testing.assert_allclose(calibration.get_master("dark"), BIAS_LEVEL)


@pytest.mark.parametrize("shared", [False, True])
def test_dark_current_is_scaled_when_a_bias_is_supplied(shared):
    rate = 5.0
    bias = [_image(np.full(SHAPE, BIAS_LEVEL), 0.0)] * 3
    darks = [_image(np.full(SHAPE, BIAS_LEVEL + rate * DARK_EXPOSURE), DARK_EXPOSURE)]
    science = _image(
        np.full(SHAPE, BIAS_LEVEL + rate * SCIENCE_EXPOSURE + SKY_LEVEL),
        SCIENCE_EXPOSURE,
    )

    calibration = blocks.Calibration(
        darks=darks, bias=bias, shared=shared, verbose=False
    )
    result = _calibrate(calibration, science)

    np.testing.assert_allclose(result, SKY_LEVEL, atol=1e-2)


@pytest.mark.parametrize("model", [blocks.Gaussian2D, blocks.Moffat2D])
@pytest.mark.parametrize("background", [-0.3, 0.05])
def test_psf_fit_recovers_width_on_negative_background(model, background):
    y, x = np.mgrid[:35, :35]
    sigma = 3.0
    star = np.exp(-((x - 17) ** 2 + (y - 17) ** 2) / (2 * sigma**2))
    image = Image(np.zeros((35, 35)))
    image.epsf = Image(star + background)

    model().run(image)

    assert image.fwhm == pytest.approx(2.355 * sigma, rel=0.05)


@pytest.mark.parametrize(
    "sky, expected", [(-880.0, True), (-2.0, False), (40.0, False)]
)
def test_warns_only_when_calibrated_sky_is_clearly_negative(caplog, sky, expected):
    calibration = blocks.Calibration(verbose=False)
    image = _image(np.full(SHAPE, sky), SCIENCE_EXPOSURE)

    with caplog.at_level(logging.WARNING):
        warned = warn_if_sky_negative(
            calibration, image, "rp", logging.getLogger("test")
        )

    assert warned is expected
    assert ("negative sky" in caplog.text) is expected
