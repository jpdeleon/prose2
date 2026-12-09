import numpy as np
import pytest

from prose import FITSImage, FitsManager, Telescope
from prose.simulations import ObservationSimulation


@pytest.mark.parametrize("model", ["moffat", "gaussian"])
def test_stars_are_drawn_at_their_subpixel_position(model):
    # positions are (x, y) = (column, row); the fractional parts must not swap.
    obs = ObservationSimulation(64, Telescope.from_name("sim", verbose=False))
    obs.set_psf((3.0, 3.0), 0, 4, model=model)
    true = np.array([30.2, 33.8])
    obs.add_stars(
        1,
        [0.0],
        positions=true[None, :, None],
        fluxes=np.array([[1000.0]]),
        atmosphere=None,
    )
    image = obs.field(0)
    y, x = np.indices(image.shape)
    centre = np.array([(image * x).sum(), (image * y).sum()]) / image.sum()
    np.testing.assert_allclose(centre, true, atol=0.02)


@pytest.mark.parametrize("model", ["moffat", "gaussian"])
def test_rendered_peak_and_width_after_an_edge_cutout_is_dropped(model):
    obs = ObservationSimulation(64, Telescope.from_name("sim", verbose=False))
    obs.set_psf((4.0, 6.0), 90, 4, model=model)
    obs.add_stars(
        2,
        [0.0],
        positions=np.array([[1, 1], [32, 32]])[:, :, None],
        fluxes=np.array([[500.0], [2000.0]]),
        atmosphere=None,
    )
    image = obs.field(0)
    assert image[32, 32] == pytest.approx(2000)
    assert image[34, 32] == pytest.approx(1000)
    assert image[32, 35] == pytest.approx(1000)


def test_additional_keywords(tmp_path):
    destination = str(tmp_path)
    obs = ObservationSimulation(600, Telescope.from_name("A"))
    obs.set_psf((3.5, 3.5), 45, 4)
    obs.add_stars(10, [0, 1])
    obs.save_fits(destination, POINT="30, 40", SITE="112, 30")

    fm = FitsManager(destination)
    for image in fm.all_images:
        im = FITSImage(image)
        assert im.header["POINT"] == "30, 40"
        assert im.header["SITE"] == "112, 30"
