"""Cross-band target location by camera-to-camera registration (#126)."""

from types import SimpleNamespace

import numpy as np
import pytest

from prose import cross_band
from prose.scripts import run_photometry as rp

SHAPE = 1024  # detector side [px]
# MuSCAT4 z_narrow vs the other cameras on TOI-5012 260802: the same star
# sits about 67 px apart in detector pixels (#126).
CAMERA_OFFSET = np.array([-55.3, 38.9])
CAMERA_ROTATION_DEG = 0.4
CAMERA_SCALE = 1.003


def _field(rng, n=40):
    """Detector positions, brightest first, with the target at index 0."""
    return rng.uniform(60, SHAPE - 60, size=(n, 2))


def _to_other_camera(xy, offset=CAMERA_OFFSET, rotation_deg=CAMERA_ROTATION_DEG):
    angle = np.deg2rad(rotation_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    centre = SHAPE / 2
    return (xy - centre) @ (CAMERA_SCALE * rotation).T + centre + offset


def _donor(field, band="g"):
    return cross_band.TargetDonor(band=band, target=field[0], field=field)


def test_registration_follows_the_target_across_cameras():
    rng = np.random.default_rng(1)
    field = _field(rng)
    other = _to_other_camera(field) + rng.normal(0, 0.3, field.shape)

    result = cross_band.register_target(_donor(field), other, fwhm=5.0)

    assert result is not None
    pixel, matched = result
    assert np.linalg.norm(pixel - other[0]) < 1.0
    assert np.linalg.norm(field[0] - other[0]) > 60  # same pixel would miss
    assert matched >= 30


def test_registration_tolerates_partial_overlap_and_different_detections():
    rng = np.random.default_rng(2)
    field = _field(rng, n=50)
    other = _to_other_camera(field)
    # this camera misses a third of the stars and detects unrelated sources
    keep = np.r_[0, rng.choice(np.arange(1, 50), size=32, replace=False)]
    other = np.vstack([other[keep], rng.uniform(60, SHAPE - 60, size=(10, 2))])

    result = cross_band.register_target(_donor(field), other, fwhm=5.0)

    assert result is not None
    assert np.linalg.norm(result[0] - other[0]) < 0.5


def test_registration_refuses_fields_with_too_few_common_stars():
    rng = np.random.default_rng(3)
    field = _field(rng, n=12)
    other = np.vstack(
        [_to_other_camera(field[:4]), rng.uniform(60, SHAPE - 60, size=(20, 2))]
    )

    assert cross_band.register_target(_donor(field), other, fwhm=5.0) is None


def test_registration_refuses_an_unrelated_field():
    rng = np.random.default_rng(4)
    field, unrelated = _field(rng), _field(rng)

    assert cross_band.register_target(_donor(field), unrelated, fwhm=5.0) is None


def test_target_pixel_from_donors_combines_every_registered_band():
    rng = np.random.default_rng(5)
    field = _field(rng)
    other = _to_other_camera(field)
    donors = [
        _donor(field, "g"),
        _donor(field + rng.normal(0, 0.2, field.shape), "i"),
        _donor(_field(np.random.default_rng(6)), "Na_D"),  # does not register
    ]

    pixel, bands = cross_band.target_pixel_from_donors(donors, other, fwhm=5.0)

    assert np.linalg.norm(pixel - other[0]) < 0.5
    assert bands == ("g", "i")


def test_target_pixel_from_donors_without_a_registration_is_none():
    rng = np.random.default_rng(7)
    donors = [_donor(_field(rng))]

    assert cross_band.target_pixel_from_donors(donors, _field(rng), 5.0) is None
    assert cross_band.target_pixel_from_donors([], _field(rng), 5.0) is None


def test_defocused_fields_register_within_their_wider_tolerance():
    """V1298 Tau's defocused references (FWHM 20-26 px) register to ~1.5 px."""
    rng = np.random.default_rng(8)
    field = _field(rng, n=25)
    other = _to_other_camera(field) + rng.normal(0, 1.5, field.shape)

    result = cross_band.register_target(_donor(field), other, fwhm=24.0)

    assert result is not None
    assert np.linalg.norm(result[0] - other[0]) < 3.0


@pytest.mark.parametrize("bad", [np.zeros((0, 2)), np.zeros((3, 2))])
def test_registration_needs_enough_detections(bad):
    rng = np.random.default_rng(9)
    assert cross_band.register_target(_donor(_field(rng)), bad, fwhm=5.0) is None


# --- run_photometry integration ---------------------------------------------


def _ref(coords, fwhm=5.0):
    return SimpleNamespace(
        sources=[SimpleNamespace(coords=xy) for xy in coords], fwhm=fwhm
    )


def test_donor_pixel_replaces_the_other_cameras_raw_pixel():
    rng = np.random.default_rng(10)
    field = _field(rng)
    z_camera = _to_other_camera(field)

    pixel = rp._donor_target_pixel(_ref(z_camera), [_donor(field)], field[0])

    assert np.linalg.norm(pixel - z_camera[0]) < 0.5
    index, _distance = rp._nearest_source_index(_ref(z_camera), pixel)
    assert index == 0
    with pytest.raises(ValueError, match="from the nearest detected source"):
        rp._nearest_source_index(_ref(z_camera), field[0])  # the old guess


def test_donor_pixel_falls_back_to_the_raw_pixel_when_nothing_registers(caplog):
    rng = np.random.default_rng(11)
    raw = np.array([500.0, 500.0])

    pixel = rp._donor_target_pixel(_ref(_field(rng)), [_donor(_field(rng))], raw)

    assert np.array_equal(pixel, raw)
    assert "do not register" in caplog.text
    assert rp._donor_target_pixel(_ref(_field(rng)), [], raw) is raw


def test_a_band_that_disagrees_with_the_registered_target_is_not_offered():
    rng = np.random.default_rng(12)
    field = _field(rng)
    donors = [_donor(field, "g")]
    z_camera = _to_other_camera(field)

    rp._add_target_donor(donors, "z", _ref(z_camera), z_camera[0])
    assert [d.band for d in donors] == ["g", "z"]

    wrong = z_camera[5]  # a WCS match on another star
    rp._add_target_donor(
        donors, "i", _ref(_to_other_camera(field, rotation_deg=0)), wrong
    )
    assert [d.band for d in donors] == ["g", "z"]


def test_conflicting_donors_do_not_select_a_star_at_the_midpoint():
    rng = np.random.default_rng(441)
    a, b = rng.uniform(60, 960, (2, 7, 2))
    a[0], b[0] = [200, 200], [600, 600]
    donors = [_donor(a, "g")]
    assert rp._add_target_donor(donors, "i", _ref(b), b[0])
    ref = _ref(np.vstack([a, b, [400, 400]]))
    with pytest.raises(rp.TargetNotFoundError, match="disagree"):
        rp._donor_target_pixel(ref, donors, [400, 400])
    assert not rp._add_target_donor(donors, "z", ref, a[0])
