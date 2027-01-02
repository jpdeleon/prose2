"""#105: one raw Gaia cone per target, reused across instruments and epochs,
propagated and trimmed to each frame at run time."""

import functools
import logging

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS

from prose import Image
from prose import gaia_cache as gc
from prose import utils as pu
from prose.scripts import run_photometry as rp

TARGET = SkyCoord(243.94088, 17.02390, unit="deg")
SCALE_ARCSEC = 1.0


def _catalog(n=400, radius_deg=0.5, seed=0):
    """Fake Gaia rows around TARGET, brightest first, each carrying its
    reference epoch (J2015.5 here, so the propagation tests read naturally)."""
    rng = np.random.default_rng(seed)
    sep = radius_deg * np.sqrt(rng.uniform(0, 1, n))
    pa = rng.uniform(0, 360, n)
    coords = TARGET.directional_offset_by(pa * u.deg, sep * u.deg)
    df = pd.DataFrame(
        {
            "DESIGNATION": [f"Gaia DR2 {i}" for i in range(n)],
            "source_id": np.arange(n),
            "ra": coords.ra.deg,
            "dec": coords.dec.deg,
            "pmra": rng.normal(0, 5, n),
            "pmdec": rng.normal(0, 5, n),
            "parallax": rng.uniform(0.1, 5, n),
            "phot_g_mean_mag": np.sort(rng.uniform(8, 20, n)),
            "ref_epoch": np.full(n, 2015.5),
        }
    )
    df.loc[0, ["ra", "dec"]] = TARGET.ra.deg, TARGET.dec.deg  # the target
    df.loc[1, ["pmra", "pmdec", "parallax"]] = np.nan  # two-parameter solution
    df.loc[1, ["ra", "dec"]] = TARGET.ra.deg + 30 / 3600, TARGET.dec.deg
    return df


class FakeGaia:
    """Stands in for ``gaia_query``: a cone of the fake catalog, or an outage."""

    def __init__(self, catalog=None, offline=False):
        self.catalog = _catalog() if catalog is None else catalog
        self.offline = offline
        self.radii_arcmin = []
        self.timeouts = []

    def __call__(self, center, fov, *args, limit=10000, after_source_id=None, **kwargs):
        if self.offline:
            raise TimeoutError("Gaia archive timeout")
        self.timeouts.append(kwargs["timeout"])
        radius = float(u.Quantity(fov, u.deg).value) / 2
        self.radii_arcmin.append(radius * 60)
        coords = SkyCoord(self.catalog.ra, self.catalog.dec, unit="deg")
        rows = self.catalog[coords.separation(center).deg <= radius]
        if after_source_id is not None:
            rows = rows[rows.source_id > after_source_id].sort_values("source_id")
        return Table.from_pandas(rows.head(limit))


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(pu, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(gc, "_memory", {})
    return tmp_path


# ------------------------------------------------------------ gaia_cone


def test_cone_is_queried_once_and_reused_for_a_smaller_request():
    gaia = FakeGaia()
    first = gc.gaia_cone(TARGET, 10.0, gaia)
    gc._memory.clear()  # a new process
    second = gc.gaia_cone(TARGET, 4.0, gaia)
    assert len(gaia.radii_arcmin) == 1
    assert gaia.radii_arcmin[0] > 10.0  # queried with a margin
    pd.testing.assert_frame_equal(first, second)


def test_cone_preserves_timeout_bound_by_the_caller():
    gaia = FakeGaia()

    gc.gaia_cone(TARGET, 4.0, functools.partial(gaia, timeout=300))

    assert gaia.timeouts == [300]


def test_a_wider_field_queries_again_and_then_serves_both():
    gaia = FakeGaia()
    gc.gaia_cone(TARGET, 4.0, gaia)  # MuSCAT2-sized field first
    gc._memory.clear()
    wide = gc.gaia_cone(TARGET, 19.0, gaia)  # Sinistro needs more
    gc._memory.clear()
    narrow = gc.gaia_cone(TARGET, 4.0, gaia)
    assert len(gaia.radii_arcmin) == 2  # the narrow request is still covered
    coords = SkyCoord(wide.ra, wide.dec, unit="deg")
    assert coords.separation(TARGET).arcmin.max() > 15.0
    assert 0 < len(narrow) < len(wide)  # served by the smallest covering cone


def test_cone_around_a_nearby_center_is_reused():
    gaia = FakeGaia()
    gc.gaia_cone(TARGET, 10.0, gaia)
    gc._memory.clear()
    moved = TARGET.directional_offset_by(45 * u.deg, 3 * u.arcsec)  # proper motion
    gc.gaia_cone(moved, 10.0, gaia)
    assert len(gaia.radii_arcmin) == 1


def test_offline_uses_the_widest_overlapping_cone_with_a_warning(caplog):
    gc.gaia_cone(TARGET, 4.0, FakeGaia())
    gc._memory.clear()
    with caplog.at_level(logging.WARNING):
        df = gc.gaia_cone(TARGET, 19.0, FakeGaia(offline=True))
    assert df is not None and len(df)
    assert "covers only" in caplog.text


def test_offline_without_any_cone_returns_none(caplog):
    with caplog.at_level(logging.WARNING):
        assert gc.gaia_cone(TARGET, 4.0, FakeGaia(offline=True)) is None
    assert "unavailable" in caplog.text
    assert "TimeoutError: Gaia archive timeout" in caplog.text


def test_empty_timeout_error_is_named_in_the_fallback_warning(caplog):
    from concurrent.futures import TimeoutError as FutureTimeoutError

    def timed_out(*args, **kwargs):
        raise FutureTimeoutError()

    with caplog.at_level(logging.WARNING):
        assert gc.gaia_cone(TARGET, 4.0, timed_out) is None

    assert "Gaia query unavailable (TimeoutError)" in caplog.text


def test_failed_query_is_not_repeated_within_a_process():
    gaia = FakeGaia(offline=True)
    gc.gaia_cone(TARGET, 4.0, gaia)
    gc.gaia_cone(TARGET, 4.0, gaia)
    gaia.offline = False
    assert gc.gaia_cone(TARGET, 4.0, gaia) is None
    assert gaia.radii_arcmin == []


def test_cone_file_is_written_atomically(_isolated_cache):
    gc.gaia_cone(TARGET, 4.0, FakeGaia())
    files = list((_isolated_cache / gc.GAIA_CONE_SUBDIR).iterdir())
    assert len(files) == 1 and files[0].suffix == ".csv"
    cone = gc.list_cones(_isolated_cache / gc.GAIA_CONE_SUBDIR)[0]
    assert cone.radius_arcmin > 4.0
    assert cone.center.separation(TARGET).arcsec < 0.1


@pytest.mark.parametrize("radius", [23.94, 23.96, 23.9, 66.05, 0.99])
def test_cone_name_never_overstates_the_queried_radius(_isolated_cache, radius):
    path = gc.cone_path(_isolated_cache, TARGET, radius)
    path.write_text("x")

    (cone,) = gc.list_cones(_isolated_cache)

    assert radius - 0.1 < cone.radius_arcmin <= radius


def test_later_pages_skip_a_stalled_service(monkeypatch):
    monkeypatch.setattr(gc, "CONE_PAGE_ROWS", 4)
    catalog = Table.from_pandas(_paged_catalog(23))
    esa_calls = []

    def stalled_esa(query):
        esa_calls.append(query)
        raise TimeoutError("ESA stalled")

    def ari(url, query):
        limit = int(query.split("top ")[1].split()[0])
        cursor = int(query.split("source_id > ")[1].split()[0])
        rows = catalog[catalog["source_id"] > cursor]
        rows.sort("source_id")
        return rows[:limit]

    monkeypatch.setattr(pu, "_query_esa", stalled_esa)
    monkeypatch.setattr(pu, "_query_tap", ari)

    df = gc.gaia_cone(TARGET, 4.0, pu.gaia_query)

    assert sorted(df.source_id) == sorted(catalog["source_id"])
    assert len(esa_calls) == 1


def test_esa_uppercase_source_id_can_page(monkeypatch):
    monkeypatch.setattr(gc, "CONE_PAGE_ROWS", 4)
    query = FakeGaia(_paged_catalog(10))

    def esa(*args, **kwargs):
        table = query(*args, **kwargs)
        table.rename_column("source_id", "SOURCE_ID")
        return table

    rows = gc.gaia_cone(TARGET, 4.0, esa)
    assert len(query.radii_arcmin) == 3
    assert (
        rows.source_id.tolist()
        == query.catalog.sort_values(
            ["phot_g_mean_mag", "source_id"]
        ).source_id.tolist()
    )


def test_unrelated_files_in_the_cache_dir_are_ignored(_isolated_cache):
    folder = _isolated_cache / gc.GAIA_CONE_SUBDIR
    folder.mkdir(parents=True)
    (folder / "notes.txt").write_text("x")
    (folder / "ra1_dec2_gaiadr2_rX.csv").write_text("x")
    assert gc.list_cones(folder) == []


# ----------------------------------------------------- pipeline consumers


def _reference(shape=(400, 600), date="2021-07-17"):
    ref = Image(data=np.zeros(shape))
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    wcs.wcs.crval = [TARGET.ra.deg, TARGET.dec.deg]
    wcs.wcs.cdelt = [-SCALE_ARCSEC / 3600, SCALE_ARCSEC / 3600]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    ref.wcs = wcs
    ref._test_date = Time(date)
    return ref


@pytest.fixture
def pipeline(monkeypatch):
    gaia = FakeGaia()
    monkeypatch.setattr(rp, "gaia_query", gaia)
    monkeypatch.setattr(rp, "_observation_time", lambda ref: ref._test_date)
    return gaia


def test_catalog_is_trimmed_to_the_frame_with_pixel_positions(pipeline):
    ref = _reference()
    df = rp._gaia_catalog_df(ref, 0, TARGET, SCALE_ARCSEC)
    h, w = ref.data.shape
    assert len(df) > 0
    assert df.x.between(0, w).all() and df.y.between(0, h).all()
    assert "id" in df and "phot_g_mean_mag" in df


def test_dense_cone_survives_tap_sync_limit(monkeypatch):
    catalog = Table.from_pandas(_catalog(n=2200, radius_deg=0.01))

    def sync_page(url, query):
        assert url == pu.ESA_TAP_URL
        cursor = int(query.split("source_id > ")[1].split()[0])
        rows = catalog[catalog["source_id"] > cursor][:2000]
        return rows

    monkeypatch.setattr(pu, "_query_tap", sync_page)
    gc.gaia_cone(TARGET, 4.0, pu.gaia_query)
    cached = gc.cached_gaia_cone(TARGET, 1.0)
    assert set(cached.source_id) == set(catalog["source_id"])


def _paged_catalog(n):
    """``n`` rows inside a small cone, ids shuffled against magnitude, with
    runs of equal magnitudes so ties straddle page boundaries."""
    catalog = _catalog(n=n, radius_deg=0.01)
    rng = np.random.default_rng(1)
    catalog["source_id"] = rng.permutation(n) * 7 + 1000
    catalog["phot_g_mean_mag"] = np.repeat(np.arange(n // 3 + 1) + 10.0, 3)[:n]
    return catalog


@pytest.mark.parametrize("n, page", [(23, 4), (24, 4), (5, 50)])
def test_dense_cone_is_read_completely_in_pages(monkeypatch, n, page):
    monkeypatch.setattr(gc, "CONE_PAGE_ROWS", page)
    catalog = _paged_catalog(n)
    gaia = FakeGaia(catalog)

    df = gc.gaia_cone(TARGET, 4.0, gaia)

    assert sorted(df.source_id) == sorted(catalog.source_id)
    assert len(gaia.radii_arcmin) == n // page + 1  # an exact multiple ends empty
    assert np.all(np.diff(df.phot_g_mean_mag) >= 0)  # brightest first


def test_cold_process_reloads_the_paged_cone_without_querying(monkeypatch):
    monkeypatch.setattr(gc, "CONE_PAGE_ROWS", 4)
    catalog = _paged_catalog(23)
    fetched = gc.gaia_cone(TARGET, 4.0, FakeGaia(catalog))
    gc._memory.clear()

    reloaded = gc.gaia_cone(TARGET, 4.0, FakeGaia(offline=True))

    assert list(reloaded.source_id) == list(fetched.source_id)
    assert list(reloaded.phot_g_mean_mag) == list(fetched.phot_g_mean_mag)


def test_cone_failing_mid_download_is_never_cached(monkeypatch):
    monkeypatch.setattr(gc, "CONE_PAGE_ROWS", 4)
    gaia = FakeGaia(_paged_catalog(23))
    real_call = gaia.__call__

    def fail_on_third_page(*args, **kwargs):
        if len(gaia.radii_arcmin) == 2:
            raise TimeoutError("Gaia archive timeout")
        return real_call(*args, **kwargs)

    assert gc.gaia_cone(TARGET, 4.0, fail_on_third_page) is None
    assert gc.cached_gaia_cone(TARGET, 1.0) is None
    assert not list(gc.cone_dir().glob("*"))


@pytest.mark.gaia_resolution
def test_cached_cone_resolves_moving_target_offline(monkeypatch):
    catalog = _catalog().iloc[:1].copy()
    catalog.loc[0, ["pmra", "pmdec"]] = [0.0, 1000.0]
    gc.gaia_cone(TARGET, 10.0, FakeGaia(catalog))
    gc._memory.clear()
    monkeypatch.setattr(rp, "gaia_query", pytest.fail)
    moved = rp.resolve_target_at_epoch(TARGET, Time(2025.5, format="jyear"))
    expected = TARGET.directional_offset_by(0 * u.deg, 10 * u.arcsec)
    assert moved.separation(expected).arcsec < 0.01


def test_two_parameter_solution_survives_propagation(pipeline):
    df = rp._gaia_catalog_df(_reference(), 0, TARGET, SCALE_ARCSEC)
    assert np.all(np.isfinite(df.ra)) and np.all(np.isfinite(df.dec))
    assert (df.source_id == 1).any()


def test_narrow_then_wide_instrument_gets_its_whole_field(pipeline):
    rp._gaia_catalog_df(_reference(shape=(450, 450)), 0, TARGET, SCALE_ARCSEC)
    gc._memory.clear()
    wide = rp._gaia_catalog_df(_reference(shape=(1600, 1600)), 0, TARGET, SCALE_ARCSEC)
    sep = SkyCoord(wide.ra, wide.dec, unit="deg").separation(TARGET).arcmin
    assert sep.max() > 10.0  # beyond the 7.5 arcmin field queried first


def test_another_epoch_reuses_the_cone_and_moves_the_stars(pipeline):
    first = rp._gaia_catalog_df(_reference(date="2021-07-17"), 0, TARGET, 1.0)
    gc._memory.clear()
    later = rp._gaia_catalog_df(_reference(date="2026-07-17"), 0, TARGET, 1.0)
    assert len(pipeline.radii_arcmin) == 1
    merged = first.merge(later, on="source_id")
    moved_mas = np.abs(merged.ra_x - merged.ra_y) * 3.6e6
    assert moved_mas.max() > 1.0  # pm ~5 mas/yr over 5 yr


@pytest.mark.gaia_field  # the real _gaia_field_coords, with gaia_query faked
def test_field_check_and_catalog_share_one_query(pipeline):
    ref = _reference()
    rp._gaia_catalog_df(ref, 0, TARGET, SCALE_ARCSEC)
    coords = rp._gaia_field_coords(ref, TARGET, SCALE_ARCSEC)
    assert len(pipeline.radii_arcmin) == 1
    assert coords is not None and len(coords) > 0


@pytest.mark.gaia_field
def test_field_check_keeps_the_brightest_stars_within_its_radius(pipeline, monkeypatch):
    monkeypatch.setattr(rp, "REFERENCE_WCS_GAIA_LIMIT", 5)
    ref = _reference()
    coords = rp._gaia_field_coords(ref, TARGET, SCALE_ARCSEC)
    assert len(coords) == 5
    radius = rp.REFERENCE_WCS_QUERY_RADIUS_DIAGONALS * np.hypot(*ref.data.shape)
    assert coords.separation(TARGET).arcsec.max() <= radius * SCALE_ARCSEC
