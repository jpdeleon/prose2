"""Enclosed-energy PSF radii and adaptive star-cutout size."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from prose.scripts import psf_extent as pe


def _radius(size):
    y, x = np.indices((size, size))
    c = (size - 1) / 2
    return np.hypot(x - c, y - c)


def _gaussian_stamp(fwhm, size=35, sky=0.0):
    sigma = fwhm / 2.3548
    return np.exp(-0.5 * (_radius(size) / sigma) ** 2) + sky


def _donut_stamp(r_out, size, seeing=4.0):
    r = _radius(size)
    ring = ((r <= r_out) & (r >= 0.4 * r_out)).astype(float)
    return gaussian_filter(ring, seeing / 2.3548)


# ------------------------------------------------- gaussian fallback


def test_gaussian_extent_matches_analytic_fractions():
    ext = pe.gaussian_extent(10.0)

    assert ext.r90 == pytest.approx(9.11, abs=0.01)
    assert ext.r99 == pytest.approx(12.89, abs=0.01)
    assert ext.source == "gaussian"


# ------------------------------------------------- measured radii


@pytest.mark.parametrize("sky", [0.0, 0.3])
def test_gaussian_stamp_radii_match_analytic(sky):
    ext = pe.enclosed_energy_radii(_gaussian_stamp(5.0, sky=sky), fwhm=5.0)

    assert ext.source == "epsf"
    assert ext.r90 == pytest.approx(0.911 * 5.0, abs=0.75)
    assert ext.r99 == pytest.approx(1.289 * 5.0, abs=0.75)


@pytest.mark.parametrize("angle", [0, 45, 90])
@pytest.mark.parametrize("offset", [0.0, 0.5])
def test_elongated_star_radii_match_enclosed_pixel_flux(angle, offset):
    y, x = np.indices((101, 101)) - 50
    x, y = x - offset, y - offset
    theta = np.deg2rad(angle)
    major = x * np.cos(theta) + y * np.sin(theta)
    minor = -x * np.sin(theta) + y * np.cos(theta)
    flux = np.exp(-0.5 * ((major / 8) ** 2 + (minor / 4) ** 2))
    r = np.hypot(x, y)
    extent = pe.enclosed_energy_radii(flux + 0.3, fwhm=6 * 2.3548)

    assert extent.source == "epsf"
    # Independent sums about the injected centroid, including the full stamp.
    # Compare on the estimator's one-pixel grid; a subpixel shift or finite
    # integration boundary can move a percentile across a bin boundary.
    order = np.argsort(r, axis=None)
    cumulative = np.cumsum(flux.ravel()[order])
    for radius, fraction in [(extent.r90, 0.9), (extent.r99, 0.99)]:
        pixel = order[np.searchsorted(cumulative, fraction * cumulative[-1])]
        expected_bin = np.floor(r.flat[pixel]) + 1
        tolerance = 0 if (angle, offset) == (0, 0) else 1
        assert abs(radius - expected_bin) <= tolerance


def test_donut_r99_tracks_ring_not_gaussian_fwhm():
    # Gaussian fit to this ring gives FWHM ~17 px (r99 ~22 px if Gaussian).
    ext = pe.enclosed_energy_radii(_donut_stamp(10.0, 81), fwhm=17.0)

    assert ext.source == "epsf"
    assert 11.0 <= ext.r99 <= 14.5
    assert ext.r90 < ext.r99


@pytest.mark.parametrize(
    "stamp",
    [np.zeros((35, 35)), np.full((35, 35), np.nan), np.ones(10), None],
)
def test_unusable_stamp_falls_back_to_gaussian(stamp):
    ext = pe.enclosed_energy_radii(stamp, fwhm=6.0)

    assert ext == pe.gaussian_extent(6.0)


def test_truncated_stamp_falls_back_to_gaussian():
    # a donut that fills the stamp leaves no sky border to measure against
    ext = pe.enclosed_energy_radii(_donut_stamp(20.0, 35), fwhm=30.0)

    assert ext == pe.gaussian_extent(30.0)


# ------------------------------------------------- cutout size


@pytest.mark.parametrize(
    "fwhm, expected",
    [
        (3.0, pe.MIN_CUTOUT_SIZE),
        (6.0, pe.MIN_CUTOUT_SIZE),
        (8.0, 41),
        (17.0, 87),
        (100.0, 201),
    ],
)
def test_required_cutout_size(fwhm, expected):
    assert pe.required_cutout_size(fwhm) == expected


@pytest.mark.parametrize("fwhm", [3.0, 8.7, 12.2, 17.0, 33.3])
def test_required_cutout_size_is_odd_and_covers_half_width(fwhm):
    size = pe.required_cutout_size(fwhm)

    assert size % 2 == 1
    assert size // 2 >= min(pe.CUTOUT_HALF_FWHM * fwhm, pe.MAX_CUTOUT_SIZE // 2)


@pytest.mark.parametrize("fwhm", [0.0, -1.0, np.nan, np.inf])
def test_required_cutout_size_invalid_fwhm_keeps_default(fwhm):
    assert pe.required_cutout_size(fwhm) == pe.MIN_CUTOUT_SIZE


def test_neighbour_beyond_profile_edge_is_excluded():
    stamp = _donut_stamp(10.0, 101)
    isolated = pe.enclosed_energy_radii(stamp, fwhm=17.0)
    assert isolated.source == "epsf"
    stamp[50, 79:82] += 0.8
    assert pe.enclosed_energy_radii(stamp, fwhm=17.0) == isolated


def test_neighbours_beyond_light_radius_do_not_inflate_r99():
    stamp = _donut_stamp(20.0, 201)
    stamp[100, 175:185] += 5.0  # neighbour ~80 px out, well past 2 FWHM
    ext = pe.enclosed_energy_radii(stamp, fwhm=34.0)

    assert ext.source == "epsf"
    assert 20.0 <= ext.r99 <= 25.0


@pytest.mark.parametrize("fwhm", [0.0, np.nan])
def test_invalid_fwhm_with_stamp_falls_back(fwhm):
    ext = pe.enclosed_energy_radii(_gaussian_stamp(5.0), fwhm=fwhm)

    assert ext.source == "gaussian"


def test_bright_resolved_neighbour_does_not_define_the_profile_peak():
    target = _donut_stamp(10.0, 101)
    y, x = np.indices(target.shape)
    neighbour = 50 * np.exp(-0.5 * ((x - 78) ** 2 + (y - 50) ** 2) / 1.5**2)
    extent = pe.enclosed_energy_radii(target, 17.0)
    assert extent.source == "epsf"
    assert pe.enclosed_energy_radii(target + neighbour, 17.0) == extent


def test_faint_asymmetric_tail_within_r99_budget_keeps_measured_extent():
    # Real MuSCAT3 ePSFs (TOI-3884, 2023-06-05) keep the ring *mean* above the
    # edge level out to the light radius because of asymmetric light, while
    # the ring median reaches it. That must not be mistaken for truncation and
    # replaced by a smaller Gaussian estimate.
    fwhm, size = 7.6, 41
    stamp = _gaussian_stamp(fwhm, size)
    r_light, _ = pe._measurement_radii(stamp.shape, fwhm)
    y, x = np.indices(stamp.shape)
    c = (size - 1) / 2
    # A faint wing over one quadrant inside the light radius: it lifts each
    # ring's mean above the edge level but leaves the ring median alone.
    wing = (x > c) & (y > c) & (_radius(size) < r_light)
    stamp[wing] += 0.012

    extent = pe.enclosed_energy_radii(stamp, fwhm)

    assert extent.source == "epsf"
    assert extent.r99 >= pe.gaussian_extent(fwhm).r99


def test_cutout_cap_does_not_turn_a_truncated_major_axis_into_a_measured_r99():
    sigma_x, sigma_y = 32, 6
    fwhm = 2.3548 * (sigma_x + sigma_y) / 2
    size = pe.required_cutout_size(fwhm)
    y, x = np.indices((size, size)) - size // 2
    stamp = np.exp(-0.5 * ((x / sigma_x) ** 2 + (y / sigma_y) ** 2))

    assert pe.enclosed_energy_radii(stamp, fwhm) == pe.gaussian_extent(fwhm)


@pytest.mark.parametrize("separation", [21, 23, 25])
@pytest.mark.parametrize("peak", [1, 4, 8])
def test_resolved_neighbour_with_overlapping_wings_preserves_target_radii(
    separation, peak
):
    target = _donut_stamp(10.0, 151)
    y, x = np.indices(target.shape) - 75
    neighbour = peak * np.exp(-0.5 * (((x - separation) / 2.5) ** 2 + (y / 2.5) ** 2))
    isolated = pe.enclosed_energy_radii(target, 17.0)

    assert isolated.source == "epsf"
    measured = pe.enclosed_energy_radii(target + neighbour, 17.0)
    assert measured.source == "epsf"
    np.testing.assert_allclose(
        [measured.r90, measured.r99],
        [isolated.r90, isolated.r99],
        atol=0 if (separation, peak) == (23, 4) else 1,
        rtol=0,
    )
