"""``gaia_query`` service fallback, query form and result columns (#102)."""

from types import SimpleNamespace
import subprocess
import sys

import astropy.units as u
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astroquery.utils import tap

from prose import utils
from prose.blocks.catalogs import GaiaCatalog

ARI_URL = "https://gaia.ari.uni-heidelberg.de/tap"
VIZIER_URL = "https://tapvizier.u-strasbg.fr/TAPVizieR/tap"
CENTER = SkyCoord(150.0, 20.0, unit="deg")


def test_stalled_query_does_not_hold_photometry_process_open():
    script = """
import threading
from concurrent.futures import TimeoutError
from prose.utils import _run_with_timeout
try:
    _run_with_timeout(threading.Event().wait, 0.05)
except TimeoutError:
    print("photometry finished", flush=True)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=45,
        check=True,
    )
    assert "photometry finished" in completed.stdout.splitlines()


def _result(designation="designation"):
    return Table(
        {
            designation: ["Gaia DR2 1"],
            "ra": [150.0] * u.deg,
            "dec": [20.0] * u.deg,
            "pmra": [1.0] * u.mas / u.yr,
            "pmdec": [1.0] * u.mas / u.yr,
            "parallax": [2.0] * u.mas,
        }
    )


@pytest.fixture
def services(monkeypatch):
    """Fake the three TAP services; ``fail`` names the ones that raise."""
    state = SimpleNamespace(calls=[], fail=set(), designation="designation")

    def launch(name, query):
        state.calls.append((name, query))
        if name in state.fail:
            raise ConnectionError(f"{name} down")
        if name == "VizieR":
            table = Table(
                {
                    "DR2Name": ["Gaia DR2 1"],
                    "Source": [1],
                    "RA_ICRS": [150.0] * u.deg,
                    "DE_ICRS": [20.0] * u.deg,
                    "pmRA": [1.0] * u.mas / u.yr,
                    "pmDE": [1.0] * u.mas / u.yr,
                    "Plx": [2.0] * u.mas,
                    "Gmag": [12.0] * u.mag,
                }
            )
            fields = query.split(" from ")[0].split(maxsplit=3)[3]
            if fields != "*":
                table = table[fields.split(",")]
        else:
            table = _result(state.designation)
        return SimpleNamespace(get_results=lambda: table)

    class FakeTapPlus:
        def __init__(self, url):
            self.name = {ARI_URL: "ARI", VIZIER_URL: "VizieR"}[url]

        def launch_job(self, query):
            return launch(self.name, query)

    monkeypatch.setattr(
        utils,
        "_query_esa",
        lambda query: launch("ESA", query).get_results(),
    )
    monkeypatch.setattr(tap, "TapPlus", FakeTapPlus)
    return state


def _names(state):
    return [name for name, _ in state.calls]


@pytest.mark.parametrize(
    "down, expected",
    [
        (set(), ["ESA"]),
        ({"ESA"}, ["ESA", "ARI"]),
        ({"ESA", "ARI"}, ["ESA", "ARI", "VizieR"]),
    ],
)
def test_services_are_tried_in_order(services, down, expected):
    services.fail = down

    table = utils.gaia_query(CENTER, 0.1, "*")

    assert _names(services) == expected
    assert len(table) == 1


@pytest.mark.parametrize(
    "down, expected",
    [
        (set(), "ESA"),
        ({"ESA"}, "ARI"),
        ({"ESA", "ARI"}, "VizieR"),
    ],
)
def test_result_records_the_service_that_answered(services, down, expected):
    services.fail = down

    table = utils.gaia_query(CENTER, 0.1, "*")

    assert table.meta["gaia_service"] == expected


@pytest.mark.parametrize(
    "prefer, down, expected",
    [
        ("ARI", set(), ["ARI"]),
        ("VizieR", set(), ["VizieR"]),
        ("ARI", {"ARI"}, ["ARI", "ESA"]),
        ("ARI", {"ARI", "ESA"}, ["ARI", "ESA", "VizieR"]),
        ("unknown", set(), ["ESA"]),
    ],
)
def test_preferred_service_is_tried_first_then_the_usual_order(
    services, prefer, down, expected
):
    services.fail = down

    utils.gaia_query(CENTER, 0.1, "*", prefer=prefer)

    assert _names(services) == expected


def test_raises_the_last_error_when_every_service_fails(services):
    services.fail = {"ESA", "ARI", "VizieR"}

    with pytest.raises(ConnectionError, match="VizieR down"):
        utils.gaia_query(CENTER, 0.1, "*")


def test_each_failed_service_is_logged(services, caplog):
    services.fail = {"ESA", "ARI"}

    utils.gaia_query(CENTER, 0.1, "*")

    assert "ESA Gaia TAP query failed (ESA down)" in caplog.text
    assert "ARI Gaia TAP query failed (ARI down)" in caplog.text


def test_circular_query_uses_the_indexable_cone_form(services):
    services.fail = {"ESA", "ARI"}

    utils.gaia_query(CENTER, 0.1, "*")

    for name, query in services.calls:
        coords = "RA_ICRS, DE_ICRS" if name == "VizieR" else "ra, dec"
        assert (
            f"CONTAINS(POINT('ICRS', {coords}), CIRCLE('ICRS', 150.0, 20.0, 0.05))"
            in query
        ), name


def test_vizier_box_and_selected_fields(services):
    services.fail = {"ESA", "ARI"}
    table = utils.gaia_query(
        CENTER, 0.5, "source_id", "phot_g_mean_mag", circular=False, limit=2
    )
    assert services.calls[-1][1] == (
        'select top 2 Source,Gmag from "I/345/gaia2" where '
        "RA_ICRS BETWEEN 149.75 AND 150.25 AND DE_ICRS BETWEEN 19.75 AND 20.25 "
        "order by Gmag"
    )
    # VizieR serves DR2: its rows carry the DR2 epoch (#131)
    assert table.colnames == ["source_id", "phot_g_mean_mag", "ref_epoch"]
    assert table.meta["gaia_release"] == "DR2"
    assert list(table["ref_epoch"]) == [2015.5]
    assert table["source_id"][0] == 1
    assert table["phot_g_mean_mag"].quantity[0] == 12 * u.mag


def test_keyset_page_filters_and_orders_by_each_service_source_id(services):
    services.fail = {"ESA", "ARI"}

    utils.gaia_query(CENTER, 0.1, "source_id", limit=3, after_source_id=42)

    for name, query in services.calls:
        id_col = "Source" if name == "VizieR" else "source_id"
        assert query.startswith("select top 3 ")
        assert query.endswith(f"AND {id_col} > 42 order by {id_col}"), name


def test_ari_runs_the_official_query(services):
    services.fail = {"ESA"}

    utils.gaia_query(CENTER, 0.1, "*")

    (_, esa_query), (_, ari_query) = services.calls
    assert ari_query == esa_query
    assert "from gaiadr4.gaia_source " in ari_query


@pytest.mark.parametrize("spelling", ["designation", "DESIGNATION"])
def test_designation_column_has_one_spelling(services, spelling):
    services.designation = spelling

    table = utils.gaia_query(CENTER, 0.1, "*")

    assert "DESIGNATION" in table.colnames
    assert "designation" not in table.colnames


@pytest.mark.parametrize("down", [{"ESA"}, {"ESA", "ARI"}])
def test_gaia_catalog_accepts_mirror_results(services, down):
    services.fail = down
    image = SimpleNamespace(
        wcs=SimpleNamespace(pixel_to_world=lambda x, y: CENTER),
        shape=(100, 100),
        fov=[0.1, 0.1] * u.deg,
        date="2020-01-01T00:00:00",
    )

    table = GaiaCatalog().get_catalog(image)

    assert list(table["id"]) == ["Gaia DR2 1"]


def test_esa_uses_public_tap_without_importing_gaia_status_client(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "astroquery.gaia", None)
    calls = []

    def query_tap(url, query):
        calls.append((url, query))
        return _result()

    monkeypatch.setattr(utils, "_query_tap", query_tap)
    table = utils.gaia_query(CENTER, 0.1, "*")
    assert table.meta["gaia_service"] == "ESA"
    assert len(calls) == 1
    url, query = calls[0]
    assert url == "https://gea.esac.esa.int/tap-server/tap"
    assert "gaiadr4.gaia_source" in query
    assert capsys.readouterr().out == ""
