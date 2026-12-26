"""Gaia DR4 migration (#131): per-row epochs, release-tagged cache, IDs."""

import astropy.units as u
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time

from prose import gaia_cache as gc
from prose import utils as pu
from prose.blocks import catalogs
from prose.scripts import run_photometry as rp
from prose.target_epoch import (
    GAIA_DR2_EPOCH,
    GAIA_DR4_EPOCH,
    GAIA_RELEASE_EPOCHS,
    gaia_epochs,
    normalize_gaia_columns,
    select_gaia_target,
)

TARGET = SkyCoord(61.331754, 20.157093, unit="deg")
OBS = Time("2026-08-02")
PM_DEC = 1000.0  # mas/yr due north: 1 arcsec per year
# TOI-5012's DR4 source_id: 19 digits, beyond float64's 15-16 significant digits.
SOURCE_ID = 5967316205475394432


def _north(coord, arcsec):
    return coord.directional_offset_by(0 * u.deg, arcsec * u.arcsec)


def _rows(epoch_jyear, n_field=20, seed=0):
    """The moving target at its position on ``epoch_jyear`` plus field stars."""
    rng = np.random.default_rng(seed)
    at_epoch = _north(TARGET, epoch_jyear - 2000.0)  # at TARGET in J2000
    field = TARGET.directional_offset_by(
        rng.uniform(0, 360, n_field) * u.deg, rng.uniform(20, 300, n_field) * u.arcsec
    )
    return pd.DataFrame(
        {
            "source_id": np.r_[SOURCE_ID, 1000 + np.arange(n_field)],
            "ra": np.r_[at_epoch.ra.deg, field.ra.deg],
            "dec": np.r_[at_epoch.dec.deg, field.dec.deg],
            "pmra": np.zeros(n_field + 1),
            "pmdec": np.r_[PM_DEC, np.zeros(n_field)],
            "phot_g_mean_mag": np.r_[10.1, np.linspace(12, 19, n_field)],
            "ref_epoch": np.full(n_field + 1, epoch_jyear),
        }
    )


# ------------------------------------------------------------ epochs


def test_rows_propagate_from_their_own_epoch():
    """The same star from DR4 (J2017.5) and DR2 (J2015.5) lands on the same
    position tonight; assuming J2015.5 for DR4 rows would put it 2 arcsec off."""
    expected = _north(TARGET, OBS.jyear - 2000.0)
    for epoch in (GAIA_DR4_EPOCH.jyear, GAIA_DR2_EPOCH.jyear):
        match = select_gaia_target(TARGET, normalize_gaia_columns(_rows(epoch)), OBS)
        assert match is not None
        assert match.at(OBS).separation(expected).arcsec < 0.01, epoch
        assert match.epoch.jyear == pytest.approx(epoch)


def test_release_is_named_from_the_epoch():
    dr4 = select_gaia_target(TARGET, normalize_gaia_columns(_rows(2017.5)), OBS)
    dr2 = select_gaia_target(TARGET, normalize_gaia_columns(_rows(2015.5)), OBS)
    assert (dr4.release, dr2.release) == ("DR4", "DR2")


def test_rows_without_an_epoch_are_dr2():
    rows = _rows(2015.5).drop(columns="ref_epoch")
    assert np.allclose(gaia_epochs(rows).jyear, GAIA_DR2_EPOCH.jyear)
    assert np.allclose(normalize_gaia_columns(rows).ref_epoch, GAIA_DR2_EPOCH.jyear)


def test_target_source_id_keeps_every_digit():
    """A row of mixed int/float columns is upcast to float, which printed the
    target as 'Gaia DR2 5.967316205475395e+18'."""
    match = select_gaia_target(TARGET, normalize_gaia_columns(_rows(2017.5)), OBS)
    assert match.source_id == str(SOURCE_ID)


# ------------------------------------------------------------ gaia_query


def test_official_services_answer_dr4_and_vizier_dr2(monkeypatch):
    queries = []

    def official(*args):
        query = args[-1]
        queries.append(query)
        return Table({"source_id": [1], "ref_epoch": [2017.5]})

    monkeypatch.setattr(pu, "_query_esa", official)
    table = pu.gaia_query(TARGET, 0.1, "source_id", "ref_epoch")
    assert "from gaiadr4.gaia_source " in queries[-1]
    assert table.meta["gaia_release"] == "DR4"
    assert list(table["ref_epoch"]) == [2017.5]


def test_an_answer_without_an_epoch_column_gets_its_release_epoch(monkeypatch):
    monkeypatch.setattr(pu, "_query_esa", lambda q: Table({"source_id": [1]}))
    table = pu.gaia_query(TARGET, 0.1, "source_id")
    assert list(table["ref_epoch"]) == [2017.5]


# ------------------------------------------------------------ cone cache


class ReleaseGaia:
    """``gaia_query`` stand-in answering from one release per call."""

    def __init__(self, releases, rows=None):
        self.releases = list(releases)
        self.rows = _rows(2017.5) if rows is None else rows

    def __call__(self, center, fov, *args, limit=10000, after_source_id=None, **kw):
        release = self.releases.pop(0) if len(self.releases) > 1 else self.releases[0]
        rows = self.rows
        if after_source_id is not None:
            rows = rows[rows.source_id > after_source_id].sort_values("source_id")
        table = Table.from_pandas(rows.head(limit))
        table.meta["gaia_release"] = release
        return table


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(pu, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(gc, "_memory", {})
    return tmp_path


def test_dr4_cones_are_cached_in_v3(_isolated_cache):
    df = gc.gaia_cone(TARGET, 5.0, ReleaseGaia(["DR4"]))
    (cone,) = gc.list_cones(_isolated_cache / "gaia_cone" / "v3")
    assert "_gaiadr4_" in cone.path.name and cone.release == "dr4"
    assert np.allclose(df.ref_epoch, 2017.5)


def test_a_dr2_fallback_answer_is_used_but_not_cached(_isolated_cache, caplog):
    dr2 = _rows(2015.5)
    df = gc.gaia_cone(TARGET, 5.0, ReleaseGaia(["DR2"], rows=dr2))
    assert len(df) == len(dr2)
    assert not list((_isolated_cache / "gaia_cone").rglob("*.csv"))
    assert "not cached" in caplog.text


def test_a_release_change_mid_cone_rereads_it_from_the_new_service(
    monkeypatch, _isolated_cache, caplog
):
    """ESA answers page 1 (DR4), then only VizieR (DR2) is up: DR4 and DR2
    source_ids cannot be joined, so the cone is re-read from VizieR alone."""
    monkeypatch.setattr(gc, "CONE_PAGE_ROWS", 5)
    rows = _rows(2015.5)
    df = gc.gaia_cone(TARGET, 5.0, ReleaseGaia(["DR4", "DR2"], rows=rows))
    assert sorted(df.source_id) == sorted(rows.source_id)  # complete, no duplicates
    assert np.allclose(df.ref_epoch, 2015.5)
    assert "re-reading" in caplog.text
    assert not list((_isolated_cache / "gaia_cone").rglob("*.csv"))  # DR2: not cached


def test_a_cone_whose_release_keeps_changing_is_not_joined(
    monkeypatch, _isolated_cache, caplog
):
    monkeypatch.setattr(gc, "CONE_PAGE_ROWS", 5)
    df = gc.gaia_cone(TARGET, 5.0, ReleaseGaia(["DR4", "DR2", "DR4"]))
    assert df is None  # treated as a failed query, nothing cached
    assert "cannot be joined" in caplog.text
    assert not list((_isolated_cache / "gaia_cone").rglob("*.csv"))


def _legacy_cone(cache_dir, rows):
    folder = cache_dir / "gaia_cone" / "v2"
    folder.mkdir(parents=True)
    path = gc.cone_path(folder, TARGET, 20.0).name.replace("gaiadr4", "gaiadr2")
    rows.drop(columns="ref_epoch").to_csv(folder / path, index=False)


def test_old_dr2_cones_serve_only_when_gaia_is_unreachable(_isolated_cache, caplog):
    _legacy_cone(_isolated_cache, _rows(2015.5))

    def offline(*args, **kwargs):
        raise TimeoutError("Gaia archive timeout")

    df = gc.gaia_cone(TARGET, 5.0, offline)
    assert df is not None and np.allclose(df.ref_epoch, 2015.5)
    assert "cached Gaia DR2 cone" in caplog.text

    gc._memory.clear()
    live = gc.gaia_cone(TARGET, 5.0, ReleaseGaia(["DR4"]))
    assert np.allclose(live.ref_epoch, 2017.5)  # online, the DR4 query wins


def test_a_dr2_named_file_in_v3_is_not_a_dr4_cone(_isolated_cache):
    folder = _isolated_cache / "gaia_cone" / "v3"
    folder.mkdir(parents=True)
    name = gc.cone_path(folder, TARGET, 20.0).name.replace("gaiadr4", "gaiadr2")
    _rows(2015.5).to_csv(folder / name, index=False)
    assert gc.cached_gaia_cone(TARGET, 5.0) is None


def test_catalogue_epoch_ranking_uses_the_epoch_of_each_row():
    rows = _rows(2017.5, n_field=2)
    rows.loc[1:, "ref_epoch"] = 2015.5
    target = SkyCoord(rows.ra[0], rows.dec[0], unit="deg")
    rows.loc[1, ["ra", "dec"]] = [target.ra.deg, _north(target, 0.5).dec.deg]
    assert select_gaia_target(target, rows, OBS).source_id == str(SOURCE_ID)


def test_dr2_epoch_coordinate_matches_moving_target_in_dr4_rows():
    # A catalogue position at J2015.5 (e.g. NExScI's Gaia DR2 ra/dec) against
    # DR4 rows: the target sits 2" from it at J2017.5, a static neighbour 1.5".
    rows = _rows(2017.5, n_field=2)
    dr2_position = _north(TARGET, GAIA_DR2_EPOCH.jyear - 2000.0)
    neighbour = dr2_position.directional_offset_by(90 * u.deg, 1.5 * u.arcsec)
    rows.loc[1, ["ra", "dec"]] = [neighbour.ra.deg, neighbour.dec.deg]
    match = select_gaia_target(dr2_position, normalize_gaia_columns(rows), OBS)
    assert match is not None and match.source_id == str(SOURCE_ID)


@pytest.mark.gaia_resolution
def test_offline_target_uses_covering_legacy_cone(_isolated_cache, monkeypatch):
    from prose.scripts import run_photometry as rp

    _legacy_cone(_isolated_cache, _rows(2015.5))

    def offline(*args, **kwargs):
        raise TimeoutError("offline")

    monkeypatch.setattr(rp, "gaia_query", offline)
    result = rp.resolve_target_at_epoch(TARGET, OBS)
    assert result.separation(_north(TARGET, OBS.jyear - 2000)).arcsec < 0.01


def test_epoch_only_vizier_projection(monkeypatch):
    def tap(url, query):
        assert " Source from " in query
        return Table({"Source": [1, 2]})

    monkeypatch.setattr(pu, "_query_tap", tap)
    table = pu.gaia_query(TARGET, 0.1, "REF_EPOCH", prefer="VizieR")
    assert table.colnames == ["ref_epoch"]
    assert list(table["ref_epoch"]) == [2015.5, 2015.5]


def test_missing_epochs_in_dr4_answer_take_the_release_default():
    from astropy.table import MaskedColumn

    table = Table(
        {"ref_epoch": MaskedColumn([2018.0, np.nan, 0.0], mask=[False, False, True])}
    )
    pu._with_release(table, "DR4")
    np.testing.assert_array_equal(
        table["ref_epoch"].filled(np.nan), [2018.0, 2017.5, 2017.5]
    )


# ------------------------------------------------------------ review fixes


def test_release_is_named_for_any_known_epoch():
    dr3 = select_gaia_target(TARGET, normalize_gaia_columns(_rows(2016.0)), OBS)
    other = select_gaia_target(TARGET, normalize_gaia_columns(_rows(2019.0)), OBS)
    assert (dr3.release, other.release) == ("DR3", "J2019.0")


def test_release_epochs_have_a_single_source():
    assert pu.GAIA_EPOCH_JYEAR is GAIA_RELEASE_EPOCHS
    assert gc._RELEASE_EPOCH == {k.lower(): v for k, v in GAIA_RELEASE_EPOCHS.items()}
    assert GAIA_DR2_EPOCH.jyear == GAIA_RELEASE_EPOCHS["DR2"]
    assert GAIA_DR4_EPOCH.jyear == GAIA_RELEASE_EPOCHS["DR4"]


def test_moved_rows_record_their_new_epoch():
    """Rows moved to the observing date must say so, or a later propagation
    from their ``ref_epoch`` would move them a second time."""
    moved = rp._gaia_df_at_epoch(_rows(2017.5), OBS)
    assert np.allclose(moved.ref_epoch, OBS.jyear)
    again = rp._gaia_df_at_epoch(moved, OBS)
    assert np.allclose(again.ra, moved.ra) and np.allclose(again.dec, moved.dec)
    expected = _north(TARGET, OBS.jyear - 2000.0)
    star = SkyCoord(moved.ra.iloc[0], moved.dec.iloc[0], unit="deg")
    assert star.separation(expected).arcsec < 0.01


def test_image_gaia_query_moves_each_row_from_its_own_epoch(monkeypatch):
    """The same star from DR4 (J2017.5) and DR2 (J2015.5) lands on one
    position at the image date (GaiaCatalog, calibrate_muscat*)."""
    at_dr4, at_dr2 = (_north(TARGET, epoch - 2000.0) for epoch in (2017.5, 2015.5))
    table = Table(
        {
            "ra": [at_dr4.ra.deg, at_dr2.ra.deg] * u.deg,
            "dec": [at_dr4.dec.deg, at_dr2.dec.deg] * u.deg,
            "pmra": [0.0, 0.0] * u.mas / u.yr,
            "pmdec": [PM_DEC, PM_DEC] * u.mas / u.yr,
            "parallax": [10.0, 10.0] * u.mas,
            "ref_epoch": [2017.5, 2015.5],
        }
    )
    monkeypatch.setattr(catalogs, "gaia_query", lambda *a, **k: table.copy())
    image = SimpleNamespace(skycoord=TARGET, fov=0.1 * u.deg, date=OBS.datetime)
    out = catalogs.image_gaia_query(image, wcs=False)
    dr4, dr2 = SkyCoord(out["ra"], out["dec"])
    assert dr4.separation(dr2).arcsec < 0.01
    assert dr4.separation(_north(TARGET, OBS.jyear - 2000.0)).arcsec < 0.05
