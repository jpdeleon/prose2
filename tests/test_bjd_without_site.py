"""BJD_TDB for a camera with no SITE keyword and no known instrument site.

``compute_bjd_tdb`` used to log "BJD correction without site location" and
then raise inside astropy, which needs a location for the barycentric
correction, losing the whole run after photometry. Without a site the
correction is now made at the geocentre: the observatory's own offset from
the Earth's centre is at most one Earth radius of light travel, ~21 ms.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

from prose.scripts import run_photometry as rp

TIMES = 2460000.5 + np.linspace(0, 0.2, 5)
TARGET = SkyCoord(150.0, 20.0, unit="deg")
EARTH_RADIUS_LIGHT_S = 6.4e6 / 3e8


def _bjd_at(location) -> np.ndarray:
    t = Time(TIMES, format="jd", scale="utc", location=location)
    return (t.tdb + t.light_travel_time(TARGET, kind="barycentric")).jd


def _no_site(**kwargs):
    return rp.compute_bjd_tdb(
        SimpleNamespace(time=TIMES), {}, TARGET, instrument="unknown", **kwargs
    )


def test_bjd_without_site_is_the_geocentric_correction():
    geocentre = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)
    np.testing.assert_allclose(
        (_no_site(use_barycorrpy=False) - _bjd_at(geocentre)) * 86400, 0, atol=1e-6
    )


def test_bjd_without_site_is_within_an_earth_radius_of_a_real_site():
    # greenwich is built into astropy, so no site registry download.
    real = _bjd_at(EarthLocation.of_site("greenwich"))
    offset = np.abs(_no_site(use_barycorrpy=False) - real) * 86400
    assert np.all(offset <= EARTH_RADIUS_LIGHT_S)


def test_bjd_without_site_warns_that_the_geocentre_is_used(caplog):
    with caplog.at_level(logging.WARNING, logger=rp.logger.name):
        _no_site(use_barycorrpy=False)
    assert any("geocentre" in r.message for r in caplog.records)


def test_barycorrpy_still_requires_a_site():
    with pytest.raises(ValueError, match="observatory location"):
        _no_site(use_barycorrpy=True)
