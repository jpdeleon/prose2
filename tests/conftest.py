"""Shared test fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _no_gaia_target_resolution(request, monkeypatch):
    """Keep ``run_photometry.main`` offline: target identification queries
    Gaia (#55 A1). Tests of the resolver itself opt out with
    ``@pytest.mark.gaia_resolution``."""
    if request.node.get_closest_marker("gaia_resolution"):
        return
    from prose.scripts import run_photometry as rp

    monkeypatch.setattr(rp, "resolve_target_at_epoch", lambda coord, _time: coord)


@pytest.fixture(autouse=True)
def _no_gaia_reference_wcs_check(request, monkeypatch):
    """Keep the reference WCS check offline (#95): without a Gaia field the
    header WCS is used unverified, as before the check existed. Tests that
    supply a field patch ``_gaia_field_coords`` themselves; tests of the real
    query opt out with ``@pytest.mark.gaia_field``."""
    if request.node.get_closest_marker("gaia_field"):
        return
    from prose.scripts import run_photometry as rp

    monkeypatch.setattr(rp, "_gaia_field_coords", lambda *args, **kwargs: None)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "gaia_field: run the real reference-WCS Gaia field query"
    )
    config.addinivalue_line(
        "markers", "gaia_resolution: run the real resolve_target_at_epoch"
    )
    config.addinivalue_line(
        "markers",
        "benchmark: real-data release benchmark; skipped unless "
        "PROSE_BENCH_BASELINE and PROSE_BENCH_CANDIDATE are set",
    )
    config.addinivalue_line(
        "markers",
        "simulation: end-to-end photometry on seeded simulated nights (fast, CI)",
    )
    config.addinivalue_line(
        "markers",
        "realdata: end-to-end photometry on real nights checked against "
        "muscat.db; skipped unless PROSE_REALDATA=1",
    )
    config.addinivalue_line("markers", "slow: takes minutes to hours")
