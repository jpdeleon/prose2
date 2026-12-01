"""FWHM-scaled automatic aperture grid and sky annulus."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from prose.scripts import run_photometry as rp


def _sky_to_aperture_area(radii, rin, rout):
    return (rout**2 - rin**2) / float(np.max(radii)) ** 2


# ---------------------------------------------------------------- gap


@pytest.mark.parametrize(
    "fwhm, expected", [(3.0, 10.0), (10.0, 10.0), (14.0, 14.0), (20.0, 20.0)]
)
def test_auto_gap_is_one_fwhm_with_ten_pixel_floor(fwhm, expected):
    assert rp._auto_gap_pix(fwhm) == expected


def test_explicit_gap_is_used_as_given():
    assert rp._auto_gap_pix(14.0, 3.0) == 3.0


# ------------------------------------------------- uncontaminated field


def test_default_grid_runs_from_one_to_three_fwhm_inclusive():
    radii, rin, rout = rp._auto_geometry_pix(5.0, np.array([]))

    np.testing.assert_allclose(radii, [5.0, 7.0, 9.0, 11.0, 13.0, 15.0])
    assert rin == 15.0 + 10.0
    assert rout == pytest.approx(np.sqrt(25.0**2 + rp.SKY_AREA_RATIO * 15.0**2))


@pytest.mark.parametrize("fwhm", [2.0, 5.0, 8.3, 12.0, 20.0])
def test_default_geometry_scales_with_fwhm(fwhm):
    radii, rin, rout = rp._auto_geometry_pix(fwhm, np.array([]))

    assert radii[0] == fwhm
    assert radii.max() <= rp.APER_MAX_FWHM * fwhm + 1e-9
    assert radii.max() > rp.APER_MAX_FWHM * fwhm - rp.APER_STEP_PIX
    assert rin - radii.max() == pytest.approx(rp._auto_gap_pix(fwhm))
    assert rout - rin >= rp.MIN_ANNULUS_WIDTH_PIX
    assert _sky_to_aperture_area(radii, rin, rout) >= rp.SKY_AREA_RATIO - 1e-9


def test_defocused_star_gets_wider_ring_than_focused_star():
    _, rin_small, rout_small = rp._auto_geometry_pix(4.0, np.array([]))
    _, rin_big, rout_big = rp._auto_geometry_pix(12.0, np.array([]))

    assert rin_big > rin_small
    assert rout_big - rin_big > rout_small - rin_small


def test_small_fwhm_ring_keeps_minimum_width():
    _, rin, rout = rp._auto_geometry_pix(2.0, np.array([]))

    assert rout - rin == pytest.approx(rp.MIN_ANNULUS_WIDTH_PIX)


def test_explicit_gap_moves_ring():
    radii, rin, _ = rp._auto_geometry_pix(12.0, np.array([]), gap=3.0)

    assert rin == pytest.approx(radii.max() + 3.0)


def test_distant_contaminant_leaves_default_geometry():
    assert np.array_equal(
        rp._auto_geometry_pix(5.0, np.array([80.0]))[0],
        rp._auto_geometry_pix(5.0, np.array([]))[0],
    )


# ---------------------------------------------------- contaminated field


def test_contaminant_shrinks_apertures_but_keeps_sky_area_and_gap():
    radii, rin, rout = rp._auto_geometry_pix(5.0, np.array([35.0]))

    np.testing.assert_allclose(radii, [5.0, 7.0, 9.0, 11.0])
    assert rout <= 35.0 - rp.CONTAM_MARGIN_PIX
    assert rin - radii.max() == pytest.approx(10.0)
    assert _sky_to_aperture_area(radii, rin, rout) >= rp.SKY_AREA_RATIO - 1e-9


def test_tight_neighbour_relaxes_sky_area_before_gap():
    radii, rin, rout = rp._auto_geometry_pix(12.0, np.array([37.0]))

    np.testing.assert_allclose(radii, [12.0])
    assert rin == pytest.approx(24.0)  # 12 px gap kept
    assert rout == pytest.approx(rin + rp.MIN_ANNULUS_WIDTH_PIX)
    assert rout <= 37.0 - rp.CONTAM_MARGIN_PIX


def test_very_tight_neighbour_reduces_gap_to_single_aperture():
    radii, rin, rout = rp._auto_geometry_pix(5.0, np.array([22.0]))

    np.testing.assert_allclose(radii, [5.0])
    assert rout <= 22.0 - rp.CONTAM_MARGIN_PIX
    assert rout - rin >= 5.0
    assert rin - radii.max() >= rp.APER_STEP_PIX


def test_impossible_ring_raises():
    with pytest.raises(ValueError, match="uncontaminated sky annulus"):
        rp._auto_geometry_pix(20.0, np.array([25.0]))


# ------------------------------------------------- gaia_aperture_radii


class _Reference:
    fwhm = 5.0
    header = {"PIXSCALE": 0.4}
    telescope = SimpleNamespace(pixel_scale=0.4)


@pytest.fixture
def no_gaia(monkeypatch):
    monkeypatch.setattr(rp, "_gaia_catalog_df", lambda *a, **k: None)


def test_gaia_radii_default_uses_fwhm_scaled_geometry(no_gaia):
    radii, rin, rout = rp.gaia_aperture_radii(_Reference(), 0, None)
    exp_radii, exp_rin, exp_rout = rp._auto_geometry_pix(5.0, np.array([]))

    np.testing.assert_array_equal(radii, exp_radii)
    assert (rin, rout) == (exp_rin, exp_rout)


def test_gaia_radii_explicit_gap(no_gaia):
    radii, rin, _ = rp.gaia_aperture_radii(_Reference(), 0, None, annulus_gap=19.0)

    assert rin == pytest.approx(radii.max() + 19.0)


def test_gaia_radii_manual_annulus_is_unchanged(no_gaia):
    radii, rin, rout = rp.gaia_aperture_radii(
        _Reference(), 0, None, annulus_pix=(30.0, 50.0), annulus_gap=19.0
    )

    assert (rin, rout) == (30.0, 50.0)
    np.testing.assert_array_equal(radii, np.arange(5.0, 30.0, rp.APER_STEP_PIX))


def test_gaia_radii_warns_when_sky_area_is_relaxed(monkeypatch, caplog):
    monkeypatch.setattr(rp, "_gaia_catalog_df", lambda *a, **k: None)

    class Defocused(_Reference):
        fwhm = 12.0

    monkeypatch.setattr(
        rp, "_auto_geometry_pix", lambda *a, **k: (np.array([12.0]), 24.0, 34.0)
    )
    with caplog.at_level(logging.WARNING, logger="prose_run_photometry"):
        rp.gaia_aperture_radii(Defocused(), 0, None)

    assert "sky annulus area" in caplog.text


# ------------------------------------------------------------ CLI


BASE_ARGS = ["--target_name", "X", "--data_dir", "data", "--results_dir", "out"]


def test_cli_default_gap_is_automatic():
    assert rp.parse_args(BASE_ARGS).annulus_gap is None


# ------------------------------------------------- edge-aperture warning


@pytest.mark.parametrize(
    "apertures",
    [np.array([5.0, 7.0, 9.0]), np.array([[5.0, 7.0, 9.0], [5.1, 7.1, 9.1]])],
)
def test_warns_when_best_aperture_is_largest(apertures, caplog):
    diff = SimpleNamespace(apertures=apertures, aperture=2)

    with caplog.at_level(logging.WARNING, logger="prose_run_photometry"):
        assert rp._warn_if_edge_aperture("rp", diff) is True

    assert "largest aperture" in caplog.text


def test_no_warning_for_interior_aperture(caplog):
    diff = SimpleNamespace(apertures=np.array([5.0, 7.0, 9.0]), aperture=1)

    with caplog.at_level(logging.WARNING, logger="prose_run_photometry"):
        assert rp._warn_if_edge_aperture("rp", diff) is False

    assert caplog.text == ""


def test_single_aperture_grid_does_not_warn():
    diff = SimpleNamespace(apertures=np.array([5.0]), aperture=0)

    assert rp._warn_if_edge_aperture("rp", diff) is False


@pytest.mark.parametrize(
    "diff", [SimpleNamespace(aperture=0), SimpleNamespace(apertures=None, aperture=0)]
)
def test_missing_aperture_grid_does_not_warn(diff):
    assert rp._warn_if_edge_aperture("rp", diff) is False
