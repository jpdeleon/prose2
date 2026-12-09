"""On-disk cache of raw Gaia DR2 cones, shared by every run of a target (#105).

A cone file holds the rows of one ``gaia_query`` at the catalog epoch
(J2015.5), unpropagated and untrimmed, so it serves any instrument, field and
observing date: callers propagate the rows to their frame's date and project
and trim them with the frame's WCS. The file name records the queried center
and radius::

    CACHE_DIR/gaia_cone/v2/ra243.94088_dec+17.02390_gaiadr2_r23.9am.csv

A request is served by any cached cone that contains it (center separation
plus requested radius within the cone radius), so a slightly different
center, such as a target moved by proper motion, still hits. A request no
cone covers queries a new, wider cone; existing files are never rewritten.
Files are written to a temporary name and renamed into place, since several
hosts share the cache directory.
"""

from __future__ import annotations

import logging
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import astropy.units as u
import pandas as pd
from astropy.coordinates import SkyCoord

from prose import utils

logger = logging.getLogger("prose_run_photometry")

GAIA_CONE_SUBDIR = "gaia_cone/v2"  # older sync cones can be silently truncated
#: columns kept in a cone: what frame catalogs, WCS checks and target
#: identification read, all available from ESA, ARI and VizieR
CONE_COLUMNS = (
    "designation",
    "source_id",
    "ra",
    "dec",
    "pmra",
    "pmdec",
    "phot_g_mean_mag",
)
#: a cone is downloaded in pages of this many rows, keyed on ``source_id``,
#: each page bounded by its own timeout, so dense fields arrive complete
CONE_PAGE_ROWS = 2000  # within the synchronous limit of all three services
CONE_PAGE_TIMEOUT_S = 30
#: a new cone is this much wider than the request, so later frames with a
#: little more rotation, offset or proper motion are still covered
QUERY_MARGIN_FRACTION = 0.1
QUERY_MARGIN_ARCMIN = 1.0
#: slack when testing containment, so float rounding in the name never misses
_CONTAIN_TOLERANCE_ARCMIN = 1e-3

_NAME = re.compile(
    r"^ra(?P<ra>\d+\.\d+)_dec(?P<dec>[+-]\d+\.\d+)_gaiadr2_r(?P<r>\d+\.\d+)am\.csv$"
)

#: per-process results, keyed by request, including failed queries (``None``)
#: so an outage costs one timeout per process, not one per band
_memory: dict[tuple, pd.DataFrame | None] = {}


@dataclass(frozen=True)
class Cone:
    """A cached cone: its center, radius and file."""

    center: SkyCoord
    radius_arcmin: float
    path: Path

    def margin_arcmin(self, center: SkyCoord) -> float:
        """Radius this cone covers around ``center`` (negative when outside)."""
        return self.radius_arcmin - float(self.center.separation(center).arcmin)

    def covers(self, center: SkyCoord, radius_arcmin: float) -> bool:
        return self.margin_arcmin(center) + _CONTAIN_TOLERANCE_ARCMIN >= radius_arcmin


def cone_dir() -> Path:
    """Cone cache folder (read at call time so ``CACHE_DIR`` can be redirected)."""
    return Path(utils.CACHE_DIR) / GAIA_CONE_SUBDIR


def cone_path(folder: Path, center: SkyCoord, radius_arcmin: float) -> Path:
    """File for a cone; the radius is rounded down so the name never claims
    coverage beyond what was queried."""
    recorded = math.floor(round(radius_arcmin * 10, 6)) / 10
    name = (
        f"ra{center.ra.deg:.5f}_dec{center.dec.deg:+.5f}_gaiadr2_r{recorded:.1f}am.csv"
    )
    return folder / name


def list_cones(folder: Path) -> list[Cone]:
    """Cones cached in ``folder``; files with other names are ignored."""
    if not folder.is_dir():
        return []
    cones = []
    for path in folder.iterdir():
        match = _NAME.match(path.name)
        if match is None:
            continue
        center = SkyCoord(float(match["ra"]), float(match["dec"]), unit="deg")
        cones.append(Cone(center, float(match["r"]), path))
    return cones


def _write_atomic(path: Path, df: pd.DataFrame) -> bool:
    """Write ``df`` to ``path`` through a temporary file in the same folder."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".csv")
        try:
            with os.fdopen(fd, "w") as handle:
                df.to_csv(handle, index=False)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return True
    except OSError as exc:
        logger.warning(f"could not cache Gaia cone {path.name} ({exc})")
        return False


def _read(cone: Cone) -> pd.DataFrame | None:
    try:
        return pd.read_csv(cone.path)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.warning(f"unreadable Gaia cone {cone.path.name} ({exc}); ignoring it")
        return None


def _query(center: SkyCoord, radius_arcmin: float, query: Callable) -> pd.DataFrame:
    """Every Gaia row of the cone, brightest first, read page by page."""
    diameter = (2 * radius_arcmin * u.arcmin).to(u.deg)
    pages = []
    after = -1
    service = None  # later pages start with the service that answered last
    while True:
        table = query(
            center,
            diameter,
            *CONE_COLUMNS,
            limit=CONE_PAGE_ROWS,
            timeout=CONE_PAGE_TIMEOUT_S,
            after_source_id=after,
            prefer=service,
        )
        service = getattr(table, "meta", {}).get("gaia_service", service)
        # The ESA TAP service returns SOURCE_ID even when ADQL asks for source_id.
        page = table.to_pandas().rename(columns={"SOURCE_ID": "source_id"})
        pages.append(page)
        if len(page) < CONE_PAGE_ROWS:
            break
        last = int(page.source_id.max())
        if last <= after:
            raise ValueError(f"Gaia page did not advance past source_id {after}")
        after = last
    df = pd.concat(pages, ignore_index=True)
    return df.sort_values(
        ["phot_g_mean_mag", "source_id"], kind="stable", na_position="last"
    ).reset_index(drop=True)


def _covering(cones: list[Cone], center: SkyCoord, radius_arcmin: float):
    """Cached frame of the smallest cone covering the request, else ``None``."""
    for cone in sorted(cones, key=lambda c: c.radius_arcmin):
        if cone.covers(center, radius_arcmin):
            df = _read(cone)
            if df is not None:
                return df
    return None


def cached_gaia_cone(center: SkyCoord, radius_arcmin: float):
    """Read a complete covering cone without issuing a query."""
    return _covering(list_cones(cone_dir()), center, radius_arcmin)


def _best_partial(cones, center, radius_arcmin, exc) -> pd.DataFrame | None:
    """Offline fallback: the cone covering the most of the request."""
    overlapping = [c for c in cones if c.margin_arcmin(center) > 0]
    for cone in sorted(overlapping, key=lambda c: -c.margin_arcmin(center)):
        df = _read(cone)
        if df is not None:
            logger.warning(
                f"Gaia query unavailable ({exc}); cached cone {cone.path.name} "
                f"covers only {cone.margin_arcmin(center):.1f} of the "
                f"{radius_arcmin:.1f} arcmin needed"
            )
            return df
    logger.warning(f"Gaia query unavailable ({exc}) and no cached cone covers it")
    return None


def gaia_cone(
    center: SkyCoord, radius_arcmin: float, query: Callable
) -> pd.DataFrame | None:
    """Raw Gaia DR2 rows (J2015.5, brightest first) covering a cone.

    Served from a cached cone containing the request when there is one;
    otherwise ``query`` (``gaia_query``'s signature) fetches a cone
    ``QUERY_MARGIN_*`` wider, which is cached. When the query fails the
    cached cone covering most of the request is returned with a warning, or
    ``None`` when none overlaps. Rows may extend beyond ``radius_arcmin``.
    """
    key = (round(center.ra.deg, 4), round(center.dec.deg, 4), round(radius_arcmin, 1))
    if key in _memory:
        return _memory[key]
    folder = cone_dir()
    cones = list_cones(folder)
    df = _covering(cones, center, radius_arcmin)
    if df is None:
        wide = radius_arcmin * (1 + QUERY_MARGIN_FRACTION) + QUERY_MARGIN_ARCMIN
        try:
            df = _query(center, wide, query)
        except Exception as exc:  # noqa: BLE001 - every Gaia service failed
            df = _best_partial(cones, center, radius_arcmin, exc)
        else:
            path = cone_path(folder, center, wide)
            if _write_atomic(path, df):
                logger.info(f"cached Gaia cone -> {path}")
    _memory[key] = df
    return df
