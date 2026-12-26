"""Tests for the shared coordinate-keyed catalog cache in ``prose.utils``.

The cache backs both the Gaia (``run_photometry``) and SIMBAD queries: results
are written under ``CACHE_DIR/<subdir>`` and reused when a live query is
unavailable (offline fallback). These tests are deterministic and need no
network -- the SIMBAD query is monkeypatched.
"""

import threading
import time

import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord

from prose import utils as pu


def _coord(ra=10.12345678, dec=-20.87654321):
    return SkyCoord(ra, dec, unit="deg")


def test_binning_returns_mean_flux_and_standard_error():
    time = np.array([0.0, 0.1, 0.2, 0.3])
    flux = np.array([1.0, 3.0, 5.0, 7.0])

    bt, bf, be = pu.binning(time, flux, bins=2)

    np.testing.assert_allclose(bt, [0.05, 0.25])
    np.testing.assert_allclose(bf, [2.0, 6.0])
    np.testing.assert_allclose(be, [1 / np.sqrt(2), 1 / np.sqrt(2)])


def test_binning_propagates_supplied_errors():
    time = np.array([0.0, 0.1, 0.2, 0.3])
    flux = np.array([1.0, 3.0, 5.0, 7.0])
    error = np.ones(4)

    _, _, be = pu.binning(time, flux, bins=2, error=error, std=False)

    np.testing.assert_allclose(be, [1 / np.sqrt(2), 1 / np.sqrt(2)])


# --------------------------- coord_cache_path ---------------------------


def test_coord_cache_path_encodes_coord_and_key_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(pu, "CACHE_DIR", tmp_path)
    path = pu.coord_cache_path("gaia", _coord(), 200)
    assert path.parent == tmp_path / "gaia"
    assert path.name == "ra10.12346_dec-20.87654_200.csv"  # 5 dp + key part


def test_coord_cache_path_distinguishes_key_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(pu, "CACHE_DIR", tmp_path)
    gaia = pu.coord_cache_path("gaia", _coord(), 200)
    simbad = pu.coord_cache_path("simbad", _coord(), "muscat4", "5")
    assert gaia != simbad
    assert simbad.name == "ra10.12346_dec-20.87654_muscat4_5.csv"


# --------------------------- save / load round-trip ---------------------------


def test_save_then_load_df_roundtrip(tmp_path):
    df = pd.DataFrame(
        {"ra": [10.1, 10.2], "dec": [-20.8, -20.9], "phot_g_mean_mag": [12.0, 15.5]}
    )
    path = tmp_path / "nested" / "cat.csv"
    assert pu.save_cached_df(path, df) is True  # creates parent dirs
    assert path.is_file()
    pd.testing.assert_frame_equal(pu.load_cached_df(path), df)


def test_load_missing_returns_none(tmp_path):
    assert pu.load_cached_df(tmp_path / "absent.csv") is None


def test_save_to_unwritable_path_returns_false_without_raising(tmp_path):
    # a path whose parent is an existing *file* cannot be created
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    assert pu.save_cached_df(blocker / "cat.csv", pd.DataFrame({"a": [1]})) is False


# --------------------------- SIMBAD offline fallback ---------------------------


@pytest.fixture
def _isolated_simbad(monkeypatch, tmp_path):
    """Point the cache at tmp, clear the in-memory cache, neutralise votable
    field setup, and hand back the cache dir."""
    monkeypatch.setattr(pu, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(pu.Simbad, "add_votable_fields", lambda *a, **k: None)
    pu._simbad_cache.clear()
    return tmp_path


def _raise_offline(*a, **k):
    raise RuntimeError("network unreachable")


def test_get_simbad_data_falls_back_to_cache_when_query_fails(
    _isolated_simbad, monkeypatch
):
    coord = _coord()
    cached = pd.DataFrame({"RA": ["00 40 30"], "DEC": ["+41 00 00"], "OTYPE": ["G"]})
    # seed a previous run's cache at the exact path get_simbad_data will compute
    pu.save_cached_df(pu.coord_cache_path("simbad", coord, "muscat4", "5"), cached)
    monkeypatch.setattr(pu.Simbad, "query_region", _raise_offline)  # offline

    result = pu.get_simbad_data(coord, "muscat4", fov_arcmin=5)
    pd.testing.assert_frame_equal(result, pu.normalize_simbad_table(cached))


def test_get_simbad_data_returns_none_when_query_fails_and_no_cache(
    _isolated_simbad, monkeypatch
):
    monkeypatch.setattr(pu.Simbad, "query_region", _raise_offline)
    assert pu.get_simbad_data(_coord(), "muscat4", fov_arcmin=5) is None


def test_get_simbad_data_uses_cache_when_field_setup_fails(
    _isolated_simbad, monkeypatch, caplog
):
    # add_votable_fields contacts the server, so an outage raises there first
    coord = _coord()
    cached = pd.DataFrame({"RA": ["00 40 30"], "DEC": ["+41 00 00"], "OTYPE": ["G"]})
    pu.save_cached_df(pu.coord_cache_path("simbad", coord, "muscat4", "5"), cached)
    monkeypatch.setattr(pu.Simbad, "add_votable_fields", _raise_offline)

    with caplog.at_level("WARNING", logger="prose"):
        result = pu.get_simbad_data(coord, "muscat4", fov_arcmin=5)

    pd.testing.assert_frame_equal(result, pu.normalize_simbad_table(cached))
    assert "SIMBAD query unavailable" in caplog.text


def test_get_simbad_data_returns_none_when_field_setup_fails_and_no_cache(
    _isolated_simbad, monkeypatch, caplog
):
    monkeypatch.setattr(pu.Simbad, "add_votable_fields", _raise_offline)

    with caplog.at_level("WARNING", logger="prose"):
        assert pu.get_simbad_data(_coord(), "muscat4", fov_arcmin=5) is None

    assert "no cache available" in caplog.text


def test_get_simbad_data_field_setup_is_bounded_by_the_timeout(
    _isolated_simbad, monkeypatch
):
    release = threading.Event()
    monkeypatch.setattr(pu, "NETWORK_TIMEOUT_S", 0.1)
    monkeypatch.setattr(
        pu.Simbad, "add_votable_fields", lambda *a, **k: release.wait(10)
    )
    start = time.monotonic()
    try:
        assert pu.get_simbad_data(_coord(), "muscat4", fov_arcmin=5) is None
        assert time.monotonic() - start < 5
    finally:
        release.set()


def test_get_simbad_data_contacts_the_server_once_per_field(
    _isolated_simbad, monkeypatch
):
    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise RuntimeError("network unreachable")

    monkeypatch.setattr(pu.Simbad, "add_votable_fields", fail)
    for _ in range(2):
        assert pu.get_simbad_data(_coord(), "muscat4", fov_arcmin=5) is None
    assert len(calls) == 1


def test_get_simbad_data_no_sources_returns_none_without_caching(
    _isolated_simbad, monkeypatch
):
    monkeypatch.setattr(pu.Simbad, "query_region", lambda *a, **k: None)  # empty result
    coord = _coord()
    assert pu.get_simbad_data(coord, "muscat4", fov_arcmin=5) is None
    # a genuine "no sources" answer is not written to disk
    assert not pu.coord_cache_path("simbad", coord, "muscat4", "5").exists()


# --------------------------- get_saturation_from_header ---------------------------


def test_get_saturation_from_header_sinistro_central_2k_2x2():
    # 1. BANZAI-reduced header (GAIN = 1.0, SATURATE in electrons)
    h_reduced = {
        "TELID": "1m0a",
        "SITEID": "coj",
        "CONFMODE": "central_2k_2x2",
        "GAIN": 1.0,
        "SATURATE": 244000.0,
        "MAXLIN": 244000.0,
        "filter": "zs",
    }
    limits_reduced = pu.get_saturation_from_header(h_reduced)
    assert limits_reduced["zs"] == 244000.0

    # 2. Raw header: SATURATE already describes the stored ADU pixels.
    h_raw = {
        "TELID": "1m0a",
        "SITEID": "coj",
        "CONFMODE": "central_2k_2x2",
        "GAIN": 6.6,
        "SATURATE": 37000.0,
        "MAXLIN": 37000.0,
        "filter": "zs",
    }
    limits_raw = pu.get_saturation_from_header(h_raw)
    assert limits_raw["zs"] == 37000.0


def test_get_saturation_from_header_sinistro_sophia_all_schedulable_bands():
    # SOPHIA (ep60+, from 2026-10-12) adds up/Y/w to the sinistro filter set;
    # values below are from a real elp1m008-ep60-20261012-0106-e91 header.
    h = {
        "TELID": "1m0a",
        "SITEID": "elp",
        "INSTRUME": "ep60",
        "CONFMODE": "full_frame",
        "GAIN": 1.0,
        "SATURATE": 286000.0,
        "MAXLIN": 275000.0,
        "filter": "Y",
    }
    limits = pu.get_saturation_from_header(h)
    for band in ("up", "gp", "rp", "ip", "zs", "Y", "w"):
        assert limits[band] == 286000.0, band


def test_sinistro_telescope_file_lists_sophia_camera_names():
    # SOPHIA cameras are "epXX" (counting up from ep60) inside the same
    # 1M0-SCICAM-SINISTRO instrument; INSTRUME is matched against `names`
    # verbatim, so an unlisted epXX silently falls back to a default telescope.
    import yaml
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "sinistro.telescope"
    names = yaml.safe_load(path.read_text())["names"]
    assert "ep60" in names
    assert "fa03" in names  # legacy Sinistro cameras remain matched


# --------------------------- header_jd ---------------------------


def test_header_jd_prefers_mjd_strt():
    jd, source = pu.header_jd({"MJD-STRT": 60000.0, "MJD-OBS": 60000.5})
    assert jd == pytest.approx(60000.0 + 2_400_000.5)
    assert source == "MJD-STRT"


def test_header_jd_falls_back_to_mjd_obs():
    jd, source = pu.header_jd({"MJD-OBS": 60000.0})
    assert jd == pytest.approx(60000.0 + 2_400_000.5)
    assert source == "MJD-OBS"


def test_header_jd_falls_back_to_date_obs_with_time_component():
    jd, source = pu.header_jd({"DATE-OBS": "2025-04-16T00:00:00"})
    assert jd == pytest.approx(2460781.5)
    assert source == "DATE-OBS"


def test_header_jd_rejects_date_only_date_obs():
    # no time component and no MJD-*/JD keyword -- not usable as a truth JD
    jd, source = pu.header_jd({"DATE-OBS": "2025-04-16"})
    assert jd is None
    assert source == "none"


def test_header_jd_returns_none_without_any_usable_keyword():
    jd, source = pu.header_jd({"OBJECT": "TOI-6715"})
    assert jd is None
    assert source == "none"


# --------------------------------- pixel_unit ---------------------------------


@pytest.mark.parametrize(
    "header, expected",
    [
        ({"BUNIT": "electrons"}, "e-"),
        ({"BUNIT": "e-"}, "e-"),
        ({"BUNIT": "ADU"}, "ADU"),
        ({"BUNIT": "counts", "GAIN": 1.0, "SATURATE": 1e5}, "ADU"),
        ({"BUNIT": "Jy"}, "Jy"),
        # BANZAI-reduced LCO frame: normalized to electrons, GAIN=1.
        ({"GAIN": 1.0, "SATURATE": 120000.0}, "e-"),
        # Raw MuSCAT frame: real gain, pixels in ADU.
        ({"GAIN": 1.88, "SATURATE": 64000.0}, "ADU"),
        ({"GAIN": 1.0}, "ADU"),
        ({"GAIN": "n/a", "SATURATE": 1.0}, "ADU"),
        ({}, "ADU"),
    ],
)
def test_pixel_unit_from_header(header, expected):
    assert pu.pixel_unit(header) == expected
