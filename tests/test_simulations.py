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
