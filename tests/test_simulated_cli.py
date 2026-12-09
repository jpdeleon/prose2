"""``run_photometry`` command line on a simulated two-band night (runs in CI).

The other simulated suites call ``run_band`` directly. This one drives
``main()`` the way a user does: it scans a directory of mixed-filter frames,
reduces each band against its own reference, converts times to BJD_TDB and
writes the per-band CSVs and ``band_outcomes.json``. The checks are against
the injected truth, not against the pipeline's own intermediates.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import EarthLocation
from astropy.time import Time

from prose.scripts import release_benchmark as rb
from prose.scripts import run_photometry as rp
from tests.simulated_night import (
    TARGET_DEC_DEG,
    TARGET_RA_DEG,
    NightSpec,
    simulate_night,
)
from tests.simulated_pipeline import offline_pipeline, transit_depth

pytestmark = pytest.mark.simulation

DEPTH = 0.01
BANDS = ("gp", "rp")
# Built into astropy, so the BJD correction needs no site registry download.
SITE = "greenwich"
CSV_LEFT_COLUMNS = ["BJD_TDB", "Flux", "Err"]


@pytest.fixture(scope="module")
def cli_run(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    results = tmp_path_factory.mktemp("results")
    nights = {
        band: simulate_night(
            NightSpec(
                seed=61 + i, depth=DEPTH, filter_name=band, n_frames=30, site=SITE
            ),
            data,
        )
        for i, band in enumerate(BANDS)
    }
    argv = [
        "--target_name", "SIM-TARGET",
        "--target_coord", str(TARGET_RA_DEG), str(TARGET_DEC_DEG),
        "--data_dir", str(data),
        "--results_dir", str(results),
        "--bands", *BANDS,
        "--min_star_area", "5",
        "--plots", "none",
        "--workers", "1",
    ]  # fmt: skip
    with offline_pipeline():
        status = rp.main(argv)
    return nights, results, argv, status


def _curve(results, band) -> pd.DataFrame:
    curve, _meta = rb.band_outputs(results, band)
    assert curve is not None, f"{band}: expected exactly one light-curve CSV"
    return curve


def test_cli_reduces_every_band(cli_run):
    nights, results, _argv, status = cli_run
    assert status == 0
    report = json.loads((results / "band_outcomes.json").read_text())
    assert set(report["bands"]) == set(BANDS)
    for band in BANDS:
        record = report["bands"][band]
        assert record["outcome"] == "usable", record
        assert record["failure_reason"] is None
        assert record["identification_method"] == "wcs_match"


def test_csv_layout_and_one_row_per_exposure(cli_run):
    nights, results, _argv, _status = cli_run
    for band, night in nights.items():
        curve = _curve(results, band)
        assert curve.columns[:3].tolist() == CSV_LEFT_COLUMNS
        for column in ("GJD_UTC", "Airmass", "Dx(pix)", "Dy(pix)", "FWHM(pix)"):
            assert column in curve.columns, column
        assert len(curve) == night.spec.n_frames
        assert (curve["Err"] > 0).all()


def test_csv_times_are_midpoints_converted_to_bjd_tdb(cli_run):
    nights, results, _argv, _status = cli_run
    for band, night in nights.items():
        curve = _curve(results, band)
        gjd = curve["GJD_UTC"].to_numpy(float)
        np.testing.assert_allclose((gjd - night.midpoint_jd) * 86400, 0, atol=1e-3)
        midpoint = Time(
            night.midpoint_jd,
            format="jd",
            scale="utc",
            location=EarthLocation.of_site(SITE),
        )
        light_time = midpoint.light_travel_time(night.target_coord, kind="barycentric")
        expected = (midpoint.tdb + light_time).jd
        bjd = curve["BJD_TDB"].to_numpy(float)
        np.testing.assert_allclose((bjd - expected) * 86400, 0, atol=1e-3)
        assert np.all(np.abs(bjd - gjd) * 1440 < rp.MAX_TIME_OFFSET_MIN)


def test_csv_airmass_and_transit_depth(cli_run):
    nights, results, _argv, _status = cli_run
    for band, night in nights.items():
        curve = _curve(results, band)
        np.testing.assert_allclose(curve["Airmass"], night.airmass, atol=1e-6)
        depth, error = transit_depth(curve["Flux"], night.in_transit)
        assert abs(depth - DEPTH) < max(5 * error, 1e-3), (band, depth, error)


def test_rerun_refuses_to_overwrite_products(cli_run):
    _nights, results, argv, _status = cli_run
    before = {p.name: p.stat().st_mtime_ns for p in results.glob("*.csv")}
    with offline_pipeline():
        assert rp.main(argv) == 1
    after = {p.name: p.stat().st_mtime_ns for p in results.glob("*.csv")}
    assert after == before


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="compute_bjd_tdb logs 'BJD correction without site location' and "
    "then fails: astropy needs a location for the barycentric correction",
)
def test_bjd_without_a_site_keyword_or_known_instrument(tmp_path):
    night = simulate_night(NightSpec(seed=61, n_frames=3), tmp_path)

    class Diff:
        time = night.midpoint_jd

    bjd = rp.compute_bjd_tdb(Diff(), {}, night.target_coord, False, "unknown")
    assert np.all(np.abs(bjd - night.midpoint_jd) * 1440 < rp.MAX_TIME_OFFSET_MIN)
