"""Automatic aperture grid, sky annulus and cutout size sized from the PSF light."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from prose.scripts import psf_extent as pe
from prose.scripts import run_photometry as rp


def _extent(r90, r99):
    return rp.PsfExtent(r90, r99, "epsf")


def _sky_to_aperture_area(radii, rin, rout):
    return (rout**2 - rin**2) / float(np.max(radii)) ** 2


def _donut_stamp(r_out, size, seeing=4.0):
    y, x = np.indices((size, size))
    c = (size - 1) / 2
    r = np.hypot(x - c, y - c)
    ring = ((r <= r_out) & (r >= 0.4 * r_out)).astype(float)
    return gaussian_filter(ring, seeing / 2.3548)


# ---------------------------------------------------------------- gap


@pytest.mark.parametrize(
    "r99, expected", [(6.0, 10.0), (20.0, 10.0), (30.0, 15.0), (50.0, 25.0)]
)
def test_auto_gap_is_half_r99_with_ten_pixel_floor(r99, expected):
    assert rp._auto_gap_pix(r99) == expected


def test_explicit_gap_is_used_as_given():
    assert rp._auto_gap_pix(40.0, 3.0) == 3.0


# ------------------------------------------------- uncontaminated field


def test_default_grid_runs_from_r90_to_two_r99_inclusive():
    radii, rin, rout = rp._auto_geometry_pix(_extent(4.0, 6.0), np.array([]))

    np.testing.assert_allclose(radii, [4.0, 6.0, 8.0, 10.0, 12.0])
    assert rin == 12.0 + 10.0
    assert rout == pytest.approx(np.sqrt(22.0**2 + rp.SKY_AREA_RATIO * 12.0**2))


@pytest.mark.parametrize(
    "r90, r99", [(2.0, 2.5), (4.6, 6.4), (10.6, 12.8), (19.7, 22.1), (29.1, 31.8)]
)
def test_default_geometry_follows_psf_light(r90, r99):
    radii, rin, rout = rp._auto_geometry_pix(_extent(r90, r99), np.array([]))

    assert radii[0] == r90
    assert radii.max() <= rp.APER_MAX_R99 * r99 + 1e-9
    assert radii.max() > rp.APER_MAX_R99 * r99 - rp.APER_STEP_PIX
    assert rin - radii.max() == pytest.approx(rp._auto_gap_pix(r99))
    assert rout - rin >= rp.MIN_ANNULUS_WIDTH_PIX
    assert _sky_to_aperture_area(radii, rin, rout) >= rp.SKY_AREA_RATIO - 1e-9


def test_donut_gets_smaller_geometry_than_gaussian_of_same_fwhm():
    fwhm = 17.0  # Gaussian-fit FWHM of a 10 px ring blurred by 4 px seeing
    donut = pe.enclosed_energy_radii(_donut_stamp(10.0, 81), fwhm)
    radii_d, rin_d, rout_d = rp._auto_geometry_pix(donut, np.array([]))
    radii_g, rin_g, rout_g = rp._auto_geometry_pix(
        pe.gaussian_extent(fwhm), np.array([])
    )

    assert donut.source == "epsf"
    assert radii_d.max() < radii_g.max()
    assert rout_d < rout_g


def test_small_psf_ring_keeps_minimum_width():
    _, rin, rout = rp._auto_geometry_pix(_extent(2.0, 2.5), np.array([]))

    assert rout - rin == pytest.approx(rp.MIN_ANNULUS_WIDTH_PIX)


def test_degenerate_extent_still_gives_one_aperture():
    radii, _, _ = rp._auto_geometry_pix(_extent(6.0, 2.0), np.array([]))

    np.testing.assert_allclose(radii, [6.0])


def test_explicit_gap_moves_ring():
    radii, rin, _ = rp._auto_geometry_pix(_extent(10.0, 13.0), np.array([]), gap=3.0)

    assert rin == pytest.approx(radii.max() + 3.0)


def test_distant_contaminant_leaves_default_geometry():
    extent = _extent(4.0, 6.0)

    np.testing.assert_array_equal(
        rp._auto_geometry_pix(extent, np.array([80.0]))[0],
        rp._auto_geometry_pix(extent, np.array([]))[0],
    )


# ---------------------------------------------------- contaminated field


def test_contaminant_shrinks_apertures_but_keeps_sky_area_and_gap():
    radii, rin, rout = rp._auto_geometry_pix(_extent(4.0, 6.0), np.array([33.0]))

    np.testing.assert_allclose(radii, [4.0, 6.0, 8.0, 10.0])
    assert rout <= 33.0 - rp.CONTAM_MARGIN_PIX
    assert rin - radii.max() == pytest.approx(10.0)
    assert _sky_to_aperture_area(radii, rin, rout) >= rp.SKY_AREA_RATIO - 1e-9


def test_tight_neighbour_relaxes_sky_area_before_gap():
    radii, rin, rout = rp._auto_geometry_pix(_extent(12.0, 16.0), np.array([35.0]))

    np.testing.assert_allclose(radii, [12.0])
    assert rin == pytest.approx(22.0)  # 10 px gap kept
    assert rout == pytest.approx(rin + rp.MIN_ANNULUS_WIDTH_PIX)
    assert rout <= 35.0 - rp.CONTAM_MARGIN_PIX


def test_very_tight_neighbour_reduces_gap_to_single_aperture():
    radii, rin, rout = rp._auto_geometry_pix(_extent(5.0, 7.0), np.array([22.0]))

    np.testing.assert_allclose(radii, [5.0])
    assert rout <= 22.0 - rp.CONTAM_MARGIN_PIX
    assert rout - rin >= 5.0
    assert rin - radii.max() >= rp.APER_STEP_PIX


def test_broad_psf_keeps_minimum_width_when_gap_is_reduced():
    radii, rin, rout = rp._auto_geometry_pix(_extent(20.0, 24.0), np.array([38.0]))

    np.testing.assert_array_equal(radii, [20.0])
    assert (rin, rout) == (26.0, 36.0)


@pytest.mark.parametrize("r90, sep", [(20.0, 25.0), (5.0, 16.0)])
def test_impossible_ring_raises(r90, sep):
    with pytest.raises(ValueError, match="uncontaminated sky annulus"):
        rp._auto_geometry_pix(_extent(r90, 25.0), np.array([sep]))


# ------------------------------------------------- gaia_aperture_radii


class _Reference:
    fwhm = 5.0
    header = {"PIXSCALE": 0.4}
    telescope = SimpleNamespace(pixel_scale=0.4)


@pytest.fixture
def no_gaia(monkeypatch):
    monkeypatch.setattr(rp, "_gaia_catalog_df", lambda *a, **k: None)


def test_reference_extent_falls_back_to_gaussian_without_epsf():
    assert rp._reference_psf_extent(_Reference()) == pe.gaussian_extent(5.0)


def test_reference_extent_measures_epsf_stamp():
    ref = SimpleNamespace(fwhm=17.0, epsf=SimpleNamespace(data=_donut_stamp(10.0, 81)))

    extent = rp._reference_psf_extent(ref)

    assert extent.source == "epsf"
    assert extent.r99 < pe.gaussian_extent(17.0).r99


def test_gaia_radii_default_uses_psf_light(no_gaia):
    radii, rin, rout = rp.gaia_aperture_radii(_Reference(), 0, None)
    expected = rp._auto_geometry_pix(pe.gaussian_extent(5.0), np.array([]))

    np.testing.assert_array_equal(radii, expected[0])
    assert (rin, rout) == expected[1:]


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
    monkeypatch.setattr(
        rp, "_auto_geometry_pix", lambda *a, **k: (np.array([12.0]), 24.0, 34.0)
    )

    with caplog.at_level(logging.WARNING, logger="prose_run_photometry"):
        rp.gaia_aperture_radii(_Reference(), 0, None)

    assert "sky annulus area" in caplog.text


# ------------------------------------------------- adaptive cutout size


def _truncating_refit(true_fwhm, calls):
    """Fake refit: a stamp of side ``size`` measures at most size / 2.5 px."""

    def refit(ref, size, centroid_method):
        calls.append(size)
        return SimpleNamespace(fwhm=min(true_fwhm, size / 2.5))

    return refit


def test_cutout_grows_until_defocused_star_fits(monkeypatch):
    calls = []
    monkeypatch.setattr(rp, "_refit_reference_psf", _truncating_refit(30.0, calls))
    ref = SimpleNamespace(fwhm=rp.CUTOUT_SIZE / 2.5)  # clipped at 35 px

    ref, size = rp.adapt_cutout_size(ref, None)

    assert calls == [71, 143, 151]
    assert size == 151
    assert ref.fwhm == 30.0


def test_cutout_shrinks_after_clipped_overestimate(monkeypatch):
    calls = []

    def refit(ref, size, centroid_method):
        calls.append(size)
        return SimpleNamespace(fwhm=34.2)

    monkeypatch.setattr(rp, "_refit_reference_psf", refit)

    _, size = rp.adapt_cutout_size(SimpleNamespace(fwhm=62.0), None)

    assert calls == [pe.MAX_CUTOUT_SIZE, 173]
    assert size == 173


def test_cutout_growth_stops_after_max_iterations(monkeypatch):
    calls = []
    monkeypatch.setattr(rp, "_refit_reference_psf", _truncating_refit(1e3, calls))

    _, size = rp.adapt_cutout_size(SimpleNamespace(fwhm=14.0), None)

    assert len(calls) <= rp.MAX_CUTOUT_ITERATIONS
    assert size <= pe.MAX_CUTOUT_SIZE


def test_focused_star_keeps_default_cutout(monkeypatch):
    calls = []
    monkeypatch.setattr(rp, "_refit_reference_psf", _truncating_refit(4.0, calls))
    ref = SimpleNamespace(fwhm=4.0)

    out, size = rp.adapt_cutout_size(ref, None)

    # One check in a larger cutout agrees, so the original fit is kept as is.
    assert (out, size) == (ref, rp.CUTOUT_SIZE)
    assert calls == [rp.CUTOUT_PROBE_SIZE]


def _collapsing_refit(true_fwhm, calls):
    """Fake refit of a defocused ring (#148): a stamp narrower than twice the
    ring fits a narrow core, 4.4 px, as KELT-9 z did at 35 px."""

    def refit(ref, size, centroid_method):
        calls.append(size)
        return SimpleNamespace(fwhm=4.4 if size < 2 * true_fwhm else true_fwhm)

    return refit


def test_ring_wider_than_the_first_cutout_is_measured_again_larger(monkeypatch):
    # The 35 px fit asks for 35 px, which used to end the search at once.
    calls = []
    monkeypatch.setattr(rp, "_refit_reference_psf", _collapsing_refit(35.0, calls))

    ref, size = rp.adapt_cutout_size(SimpleNamespace(fwhm=4.4), None)

    assert ref.fwhm == 35.0
    assert size == pe.required_cutout_size(35.0)
    assert calls[0] == rp.CUTOUT_PROBE_SIZE


def test_small_and_large_starting_cutouts_give_the_same_width(monkeypatch):
    monkeypatch.setattr(rp, "_refit_reference_psf", _collapsing_refit(35.0, []))

    small = rp.adapt_cutout_size(SimpleNamespace(fwhm=4.4), None)  # fit at 35 px
    large = rp.adapt_cutout_size(SimpleNamespace(fwhm=35.0), None)  # fit at 165 px

    assert small[0].fwhm == large[0].fwhm
    assert small[1] == large[1]


def test_real_ring_fit_can_keep_the_larger_probe():
    from prose import Image
    from prose.core.source import PointSource, Sources

    y, x = np.indices((241, 241))
    radius = np.hypot(x - 120, y - 120)
    ring = ((radius >= 32) & (radius <= 40)).astype(float)
    ring = gaussian_filter(ring, 4.0 / 2.3548)
    core = 0.04 * np.exp(-(radius**2) / 8)
    image = Image(100 + 2000 * (ring + core))
    image.sources = Sources([PointSource(coords=(120, 120))])
    small = rp._refit_reference_psf(image, rp.CUTOUT_SIZE, None)
    probe = rp._refit_reference_psf(image, rp.CUTOUT_PROBE_SIZE, None)
    assert pe.required_cutout_size(small.fwhm) == rp.CUTOUT_SIZE
    assert rp.CUTOUT_SIZE < pe.required_cutout_size(probe.fwhm) < rp.CUTOUT_PROBE_SIZE

    ref, size = rp.adapt_cutout_size(small, None)

    assert size == rp.CUTOUT_PROBE_SIZE
    assert ref.epsf.data.shape == (size, size)
    assert ref.fwhm == pytest.approx(probe.fwhm)


@pytest.mark.parametrize("fwhm, warns", [(4.0, False), (20.0, True)])
def test_explicit_cutout_is_kept(monkeypatch, caplog, fwhm, warns):
    calls = []
    monkeypatch.setattr(rp, "_refit_reference_psf", _truncating_refit(fwhm, calls))

    with caplog.at_level(logging.WARNING, logger="prose_run_photometry"):
        _, size = rp.adapt_cutout_size(SimpleNamespace(fwhm=fwhm), 41)

    assert (size, calls) == (41, [])
    assert ("may clip stars" in caplog.text) is warns


# ------------------------------------------------------------ CLI


BASE_ARGS = ["--target_name", "X", "--data_dir", "data", "--results_dir", "out"]


def test_cli_default_gap_is_automatic():
    assert rp.parse_args(BASE_ARGS).annulus_gap is None


def test_cli_default_cutout_is_automatic():
    assert rp.parse_args(BASE_ARGS).cutout_size is None


def test_cli_explicit_cutout():
    assert rp.parse_args([*BASE_ARGS, "--cutout_size", "51"]).cutout_size == 51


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
    "diff",
    [SimpleNamespace(aperture=0), SimpleNamespace(apertures=None, aperture=0)],
)
def test_missing_aperture_grid_does_not_warn(diff):
    assert rp._warn_if_edge_aperture("rp", diff) is False


def test_resizing_cutouts_replaces_legacy_attribute_without_copying_old_stamps():
    from prose import Image, blocks

    class OldStamp:
        def __deepcopy__(self, memo):
            raise AssertionError("old cutouts were copied into a new stamp")

    ref = Image(np.ones((64, 64)))
    ref.sources = np.array([[24.0, 32.0], [40.0, 32.0]])
    ref.set("cutouts", [OldStamp()])
    ref.cutouts = []  # Earlier versions wrote an attribute over the computed map.
    blocks.Cutouts(shape=13).run(ref)
    assert ref.cutouts is ref.computed["cutouts"]
    assert [stamp.data.shape for stamp in ref.cutouts] == [(13, 13), (13, 13)]


@pytest.mark.parametrize(
    "late_width, expected",
    [(12.0, "10/40 (25.0%)"), (5.0, None), (10.0, None)],
)
def test_science_psf_warning_uses_ring_margin_and_valid_frames(
    late_width, expected, caplog
):
    widths = [4.0] * 30 + [late_width] * 10 + [np.nan, np.inf, 0, -1]
    rp._warn_if_science_psf_reaches_annulus("gp", widths, ref_fwhm=4, r99=8, rin=20)
    if expected is None:
        assert not caplog.records
    else:
        assert len(caplog.records) == 1
        message = caplog.records[0].getMessage()
        for detail in [
            "[gp]",
            expected,
            "3.00x",
            "2.50",
            "--aper_radii",
            "--annulus",
            "--refid",
        ]:
            assert detail in message


def test_science_psf_warning_ignores_a_single_outlier(caplog):
    rp._warn_if_science_psf_reaches_annulus("rp", [4] * 39 + [20], 4, 8, 20)
    assert not caplog.records


@pytest.mark.parametrize(
    "widths,ref,r99",
    [(None, 4, 8), ([np.nan, 0], 4, 8), ([12], 0, 8), ([12], 4, np.nan)],
)
def test_science_psf_warning_skips_unusable_measurements(widths, ref, r99, caplog):
    rp._warn_if_science_psf_reaches_annulus("rp", widths, ref, r99, 20)
    assert not caplog.records


@pytest.mark.parametrize("auto", [True, False])
def test_run_band_psf_diagnostic_preserves_light_curve_and_geometry(
    monkeypatch, caplog, auto
):
    from prose import Fluxes

    widths = np.repeat([4.0, 12.0], [30, 10])
    values = np.ones((1, 2, 40))
    fluxes = Fluxes(
        fluxes=values, errors=values * 0.01, time=np.arange(40.0), data={"fwhm": widths}
    )
    reference = dict(
        ref=SimpleNamespace(
            fwhm=4.0, sources=[0, 1], telescope=SimpleNamespace(jd_scale="jd")
        ),
        target_index=0,
        aper_radii=np.array([6.0]),
        rin=20.0,
        rout=32.0,
        scale=False,
        psf_extent=_extent(6, 8) if auto else None,
    )
    phot = SimpleNamespace(
        data=[SimpleNamespace(fluxes=fluxes)], run=lambda files: None
    )
    monkeypatch.setattr(rp, "build_reference", lambda *a, **k: reference)
    monkeypatch.setattr(rp, "photometry_sequence", lambda *a, **k: phot)
    monkeypatch.setattr(
        rp, "_screen_saturation_over_time", lambda *a: (None, [1], [], 0.0)
    )

    result = rp.run_band("gp", ["science.fits"], "ref.fits", None)
    messages = [m for m in caplog.messages if "science PSF" in m]
    assert len(messages) == int(auto)
    if auto:
        assert "10/40 (25.0%)" in messages[0]
    np.testing.assert_array_equal(result["diff"].time, fluxes.time)
    np.testing.assert_allclose(result["diff"].flux, 1.0)
    np.testing.assert_array_equal(result["aper_radii"], [6.0])
    assert (result["rin"], result["rout"]) == (20.0, 32.0)
