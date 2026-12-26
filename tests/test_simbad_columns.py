"""#160: SIMBAD tables from astroquery >= 0.4.8 (lowercase, degrees) and from
older versions or their cache files (uppercase, sexagesimal hours) read alike."""

import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table

from prose import utils as pu

TARGET = SkyCoord(61.331754, 20.157093, unit="deg")  # V1298 Tau
# astroquery 0.4.11: basic.main_id, basic.ra, basic.dec in degrees, otype.
NEW = pd.DataFrame(
    {
        "main_id": ["V* V1298 Tau", "Far away"],
        "ra": [61.331629, 61.331754],
        "dec": [20.157101, 21.157093],  # 60' north: outside a 5' field
        "coo_err_maj": [0.0186, 0.02],
        "otype": ["TTau*", "Star"],
    }
)
# astroquery < 0.4.8 and every cache file written before this fix.
OLD = pd.DataFrame(
    {
        "MAIN_ID": ["V* V1298 Tau"],
        "RA": ["04 05 19.5909"],
        "DEC": ["+20 09 25.563"],
        "OTYPE": ["TTauri*"],
    }
)


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(pu, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(pu.Simbad, "add_votable_fields", lambda *a, **k: None)
    pu._simbad_cache.clear()
    return tmp_path


def _answer(df):
    return lambda *a, **k: Table.from_pandas(df)


def test_normalize_reads_the_new_lowercase_format_in_degrees():
    table = pu.normalize_simbad_table(NEW)
    assert {"MAIN_ID", "RA", "DEC", "OTYPE"} <= set(table.columns)
    assert table.RA.tolist() == pytest.approx([61.331629, 61.331754])
    assert table.OTYPE.tolist() == ["TTau*", "Star"]


def test_normalize_reads_the_old_sexagesimal_format():
    table = pu.normalize_simbad_table(OLD)
    assert table.RA.iloc[0] == pytest.approx(61.331629, abs=1e-5)
    assert table.DEC.iloc[0] == pytest.approx(20.157101, abs=1e-5)


def test_normalize_is_idempotent():
    once = pu.normalize_simbad_table(OLD)
    pd.testing.assert_frame_equal(pu.normalize_simbad_table(once), once)


def test_normalize_rejects_a_table_without_coordinates():
    with pytest.raises(ValueError, match="lacks"):
        pu.normalize_simbad_table(pd.DataFrame({"main_id": ["x"], "otype": ["Star"]}))


def test_simbad_coords_places_both_formats_at_the_same_position():
    new = pu.simbad_coords(pu.normalize_simbad_table(NEW).iloc[:1])
    old = pu.simbad_coords(OLD)
    assert new.separation(old)[0].arcsec < 0.1


def test_live_answer_in_the_new_format_is_kept_and_cached(isolated, monkeypatch):
    monkeypatch.setattr(pu.Simbad, "query_region", _answer(NEW))

    result = pu.get_simbad_data(TARGET, "muscat4", fov_arcmin=5)

    assert result.MAIN_ID.tolist() == ["V* V1298 Tau"]  # the far star is cut
    assert result.RA.iloc[0] == pytest.approx(61.331629)
    cached = pu.load_cached_df(pu.coord_cache_path("simbad", TARGET, "muscat4", "5"))
    assert cached.RA.iloc[0] == pytest.approx(61.331629)


def test_old_cache_file_is_read_when_offline(isolated, monkeypatch):
    pu.save_cached_df(pu.coord_cache_path("simbad", TARGET, "muscat4", "5"), OLD)

    def offline(*a, **k):
        raise RuntimeError("network unreachable")

    monkeypatch.setattr(pu.Simbad, "query_region", offline)

    result = pu.get_simbad_data(TARGET, "muscat4", fov_arcmin=5)

    assert result.RA.iloc[0] == pytest.approx(61.331629, abs=1e-5)
    assert result.OTYPE.tolist() == ["TTauri*"]


def test_empty_modern_answer_preserves_the_cache(isolated, monkeypatch):
    path = pu.coord_cache_path("simbad", TARGET, "muscat4", "5")
    pu.save_cached_df(path, OLD)
    monkeypatch.setattr(pu.Simbad, "query_region", _answer(NEW.iloc[:0]))

    assert pu.get_simbad_data(TARGET, "muscat4", fov_arcmin=5) is None
    pd.testing.assert_frame_equal(pu.load_cached_df(path), OLD)


def test_unreadable_answer_is_not_reported_as_an_outage(isolated, monkeypatch, caplog):
    bad = pd.DataFrame({"main_id": ["x"], "otype": ["Star"]})
    monkeypatch.setattr(pu.Simbad, "query_region", _answer(bad))

    with caplog.at_level("WARNING", logger="prose"):
        assert pu.get_simbad_data(TARGET, "muscat4", fov_arcmin=5) is None

    assert "SIMBAD answer could not be read" in caplog.text
    assert "SIMBAD query unavailable" not in caplog.text


def test_reference_plot_places_markers_from_the_new_format():
    coords = pu.simbad_coords(pu.normalize_simbad_table(NEW))
    assert np.allclose(coords.ra.deg, NEW.ra)
