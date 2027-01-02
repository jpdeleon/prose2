"""Gaia neighbour check in a band without a usable WCS (#152).

A band whose reference has no usable WCS (e.g. BANZAI ``WCSERR=4``) used to
skip the Gaia neighbour check silently, so a blended comparison star rejected
in the solved bands could be selected there. Its stars now get sky positions
through a solved band's WCS, by registering the two fields, and the check
runs as usual; when that is impossible the log says the check was skipped.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

from prose import cross_band
from prose.scripts import run_photometry as rp

SHAPE = 1024
PIXEL_SCALE = 0.27  # arcsec / px, MuSCAT3
NEIGHBOUR_ARCSEC = 2.0
BLENDED = 7  # detected-source index with a bright Gaia neighbour
SEPARATION_ARCSEC = 5.0  # neighbour-check radius used in the tests


def _wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 20.0]
    wcs.wcs.crpix = [SHAPE / 2, SHAPE / 2]
    wcs.wcs.cdelt = [-PIXEL_SCALE / 3600, PIXEL_SCALE / 3600]
    return wcs


def _other_camera(xy, offset=(-55.3, 38.9), rotation_deg=0.4):
    angle = np.deg2rad(rotation_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return (xy - SHAPE / 2) @ rotation.T + SHAPE / 2 + np.asarray(offset)


def _ref(coords, wcs=None):
    sources = [SimpleNamespace(coords=np.asarray(c, dtype=float)) for c in coords]
    return SimpleNamespace(sources=sources, wcs=wcs, fwhm=5.0)


@pytest.fixture
def night():
    """A solved band, the same field on an unsolved camera, and Gaia: every
    star plus a bright neighbour 2 arcsec from star ``BLENDED``."""
    rng = np.random.default_rng(152)
    # a jittered 8x5 grid: no two stars closer than ~100 px (27 arcsec)
    grid = np.stack(np.meshgrid(np.arange(8), np.arange(5)), -1).reshape(-1, 2)
    field = 120 + grid * [110, 170] + rng.uniform(-10, 10, size=grid.shape)
    field = field[rng.permutation(len(field))]
    wcs = _wcs()
    sky = wcs.pixel_to_world(field[:, 0], field[:, 1])
    neighbour = sky[BLENDED].directional_offset_by(
        0 * u.deg, NEIGHBOUR_ARCSEC * u.arcsec
    )
    gaia = pd.DataFrame(
        {
            "ra": np.r_[sky.ra.deg, neighbour.ra.deg],
            "dec": np.r_[sky.dec.deg, neighbour.dec.deg],
            "phot_g_mean_mag": np.r_[np.linspace(10, 15, len(field)), 12.0],
        }
    )
    unsolved = _other_camera(field) + rng.normal(0, 0.2, field.shape)
    donor = cross_band.TargetDonor("gp", field[0], field, wcs)
    return SimpleNamespace(
        field=field, wcs=wcs, gaia=gaia, unsolved=unsolved, donor=donor
    )


@pytest.fixture
def gaia_rows(monkeypatch, night):
    monkeypatch.setattr(rp, "_frame_gaia_rows", lambda *a, **k: night.gaia)
    monkeypatch.setattr(rp, "_gaia_df_at_epoch", lambda df, t: df)
    monkeypatch.setattr(rp, "_observation_time", lambda ref: None)


def test_donor_wcs_gives_the_unsolved_band_sky_positions(night):
    [(sky, band, matched)] = cross_band.sky_coords_from_donors(
        [night.donor], night.unsolved, fwhm=5.0
    )
    truth = night.wcs.pixel_to_world(night.field[:, 0], night.field[:, 1])
    assert band == "gp"
    assert matched >= 30
    assert np.max(sky.separation(truth).arcsec) < 0.3


def test_a_donor_without_wcs_gives_no_sky_positions(night):
    donor = cross_band.TargetDonor("gp", night.field[0], night.field)

    assert list(cross_band.sky_coords_from_donors([donor], night.unsolved, 5.0)) == []


def test_unsolved_band_rejects_the_same_blended_star_as_the_solved_band(
    night, gaia_rows
):
    solved = rp._nearby_gaia_source_indices(
        _ref(night.field, night.wcs), night.gaia, SEPARATION_ARCSEC, target_index=0
    )
    ref = _ref(night.unsolved)
    gaia_df, coords, skipped = rp._transferred_gaia_neighbour_inputs(
        ref, [night.donor], None, PIXEL_SCALE
    )

    unsolved = rp._nearby_gaia_source_indices(
        ref, gaia_df, SEPARATION_ARCSEC, target_index=0, source_coords=coords
    )

    assert skipped is None
    assert solved == [BLENDED]
    assert unsolved == solved


def test_without_transferred_positions_the_unsolved_band_finds_no_gaia_neighbour(
    night,
):
    """The behaviour #152 reported: no WCS, so an empty list that looks the
    same as 'no neighbours'."""
    assert (
        rp._nearby_gaia_source_indices(
            _ref(night.unsolved), night.gaia, SEPARATION_ARCSEC, target_index=0
        )
        == []
    )


def test_no_solved_band_gives_a_skip_reason(night, gaia_rows):
    result = rp._transferred_gaia_neighbour_inputs(
        _ref(night.unsolved), [], None, PIXEL_SCALE
    )

    assert result[:2] == (None, None)
    assert "no band with a trusted WCS" in result[2]


def test_a_field_that_does_not_register_gives_a_skip_reason(night, gaia_rows):
    unrelated = np.random.default_rng(7).uniform(80, SHAPE - 80, size=(40, 2))

    result = rp._transferred_gaia_neighbour_inputs(
        _ref(unrelated), [night.donor], None, PIXEL_SCALE
    )

    assert result[:2] == (None, None)
    assert "do not register" in result[2]


def test_positions_that_miss_gaia_are_not_used(night, monkeypatch):
    """A registration that agrees in pixels but whose donor WCS is wrong for
    this field must not be used to reject stars."""
    shifted = night.gaia.assign(dec=night.gaia.dec + 10 / 3600)
    monkeypatch.setattr(rp, "_frame_gaia_rows", lambda *a, **k: shifted)
    monkeypatch.setattr(rp, "_gaia_df_at_epoch", lambda df, t: df)
    monkeypatch.setattr(rp, "_observation_time", lambda ref: None)

    result = rp._transferred_gaia_neighbour_inputs(
        _ref(night.unsolved), [night.donor], None, PIXEL_SCALE
    )

    assert result[:2] == (None, None)
    assert "match Gaia for only" in result[2]


def test_next_donor_is_tried_when_the_first_fails_gaia_validation(night, gaia_rows):
    target = night.wcs.pixel_to_world(*night.field[0])
    wrong_wcs = _wcs()
    wrong_wcs.wcs.crpix = night.field[0] + 1
    wrong_wcs.wcs.crval = [target.ra.deg, target.dec.deg]
    angle = np.deg2rad(5)
    wrong_wcs.wcs.pc = [
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ]
    wrong_donor = cross_band.TargetDonor("rp", night.field[0], night.field, wrong_wcs)
    ref = _ref(night.unsolved)

    gaia_df, coords, skipped = rp._transferred_gaia_neighbour_inputs(
        ref, [wrong_donor, night.donor], target, PIXEL_SCALE
    )

    assert skipped is None
    assert rp._nearby_gaia_source_indices(
        ref, gaia_df, SEPARATION_ARCSEC, target_index=0, source_coords=coords
    ) == [BLENDED]


def test_no_gaia_catalog_gives_a_skip_reason(night, monkeypatch):
    monkeypatch.setattr(rp, "_frame_gaia_rows", lambda *a, **k: None)

    result = rp._transferred_gaia_neighbour_inputs(
        _ref(night.unsolved),
        [night.donor],
        SkyCoord(150.0, 20.0, unit="deg"),
        PIXEL_SCALE,
    )

    assert result == (None, None, "no Gaia catalog")


def test_offered_donor_carries_its_wcs(night):
    donors = []
    ref = SimpleNamespace(
        sources=[SimpleNamespace(coords=c) for c in night.field],
        wcs=night.wcs,
        fwhm=5.0,
    )

    assert rp._add_target_donor(donors, "gp", ref, night.field[0])
    assert donors[0].wcs is night.wcs


def test_build_reference_logs_that_the_gaia_check_was_skipped(
    tmp_path, monkeypatch, caplog
):
    from tests.scripts.test_run_photometry import _patch_ref_seq, _write_minimal_fits

    _patch_ref_seq(monkeypatch)
    frame = _write_minimal_fits(tmp_path)
    monkeypatch.setattr(rp, "_wcs_can_project", lambda *a, **k: False)

    with caplog.at_level("WARNING", logger="prose_run_photometry"):
        rp.build_reference(
            frame,
            None,
            target_index_override=0,
            aper_radii=np.array([3.0, 4.0, 5.0]),
            rin=8.0,
            rout=12.0,
            avoid_nearby_star=5.0,
        )

    assert (
        "Gaia neighbour check for comparison stars skipped (reference has no "
        "usable WCS and no band with a trusted WCS to transfer from)" in caplog.text
    )


def test_a_wcs_only_donor_gives_sky_positions_but_never_the_target(night):
    donors = []
    target = night.wcs.pixel_to_world(*night.field[0])

    assert rp._add_wcs_donor(donors, "gp", _ref(night.field, night.wcs), target)
    assert not rp._add_wcs_donor(donors, "ip", _ref(night.unsolved), target)

    assert [d.band for d in donors] == ["gp"]
    assert cross_band.target_pixel_from_donors(donors, night.unsolved, 5.0) is None
    assert (
        len(list(cross_band.sky_coords_from_donors(donors, night.unsolved, 5.0))) == 1
    )


def test_tid_run_reduces_solved_bands_first_and_offers_their_wcs(
    tmp_path, monkeypatch, night
):
    """With --tID no band is identified by a WCS match, yet a solved band must
    still lend its WCS to an unsolved one listed before it."""
    from tests.test_audit55_fail_visibly import _run_two_band_main, _Stop

    offered = {}

    def run_band(band, *args, target_donors, outcome, **kwargs):
        offered[band] = [(d.band, d.target) for d in target_donors]
        outcome["identification_method"] = "explicit_index"
        wcs = night.wcs if band == "ip" else None
        return {"ref": _ref(night.field, wcs), "target_index": 0}

    argv = _run_two_band_main(tmp_path, monkeypatch, run_band)
    monkeypatch.setattr(
        rp, "_reference_file_has_usable_wcs", lambda f, c: Path(f).name == "i.fits"
    )
    monkeypatch.setattr(rp, "_wcs_can_project", lambda wcs, coord: wcs is not None)

    with pytest.raises(_Stop):
        rp.main([*argv, "--tID", "0", "--avoid_nearby_star"])

    assert list(offered) == ["ip", "gp"]
    assert offered == {"ip": [], "gp": [("ip", None)]}


@pytest.mark.parametrize("failure", ["exception", "non-finite", "no source"])
def test_a_failed_gaia_screening_is_not_logged_as_done(
    tmp_path, monkeypatch, caplog, night, failure
):
    from tests.scripts.test_run_photometry import _patch_ref_seq, _write_minimal_fits

    def finite(coords):
        if failure == "exception":
            raise ValueError("bad catalog")
        return failure != "non-finite"

    _patch_ref_seq(monkeypatch)
    gaia = night.gaia.iloc[:0] if failure == "no source" else night.gaia
    monkeypatch.setattr(rp, "_wcs_can_project", lambda *a, **k: True)
    monkeypatch.setattr(rp, "_gaia_catalog_df", lambda *a, **k: gaia)
    monkeypatch.setattr(rp, "_skycoord_has_finite_data", finite)
    monkeypatch.setattr(rp, "_nearby_detected_source_indices", lambda *a: [1])
    build_wcs = property(lambda self: night.wcs, lambda self, value: None)
    monkeypatch.setattr("prose.core.image.Image.wcs", build_wcs, raising=False)

    with caplog.at_level("INFO", logger="prose_run_photometry"):
        rp.build_reference(
            _write_minimal_fits(tmp_path),
            None,
            target_index_override=0,
            aper_radii=np.array([3.0, 4.0, 5.0]),
            rin=8.0,
            rout=12.0,
            avoid_nearby_star=5.0,
        )

    assert "Gaia neighbour check for comparison stars skipped" in caplog.text
    assert "px, detected)" in caplog.text
    assert "Gaia+detected" not in caplog.text
