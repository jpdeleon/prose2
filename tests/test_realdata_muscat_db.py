"""Long end-to-end photometry on real nights, checked against muscat.db (host only).

Runs ``run_photometry`` on the BANZAI-reduced ``auto`` datasets of
``benchmarks/datasets.yaml`` (MuSCAT3, MuSCAT4, Sinistro) and validates each
band's light curve against the per-frame metadata in muscat.db: at least
90% of science exposures retained, BJD_TDB stamps consistent with the
exposure midpoints, airmass equal to the logged value, sane covariates, an
error model that describes the scatter, and no target-localization trouble.

The data and the database live on ut2, so the module is skipped unless asked::

    PROSE_REALDATA=1 TMPDIR=~/temp uv run pytest -m realdata \\
        tests/test_realdata_muscat_db.py

Optional environment:

* ``PROSE_MUSCAT_DB``: database path (default
  ``~/github/research/project/muscat-db/muscat.db``).
* ``PROSE_REALDATA_ONLY``: comma-separated dataset names to run.
* ``PROSE_REALDATA_WORKERS``: ``run_photometry --workers`` (default 4).
* ``PROSE_REALDATA_FRAMES``: reduce the first N science exposures per band,
  ordered by exposure start. Leave unset for the full night.
  The exposures are picked from muscat.db and linked into a temporary data
  directory; ``--test_run`` is not used because it writes no light curve.
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
from scipy.spatial import cKDTree

from prose import FITSImage, Image
from prose.blocks.geometry import ComputeTransformTwirl
from prose.precision import ptp_scatter
from prose.scripts import release_benchmark as rb
from prose.scripts import run_photometry as rp

pytestmark = [pytest.mark.realdata, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = Path("~/github/research/project/muscat-db/muscat.db").expanduser()
# The CSV keeps science exposures; acquisition snapshots are much shorter.
SCIENCE_EXPTIME_FRACTION = 0.5
MIN_RETAINED_FRACTION = 0.90
# CSV BJD_TDB vs an independent astropy BJD_TDB of the header midpoint.
BJD_ATOL_S = 0.05
AIRMASS_ATOL = 0.01
# Point-to-point scatter / median error. Scintillation, which dominates short
# exposures of bright stars on 2 m telescopes, is only in Err with --scintillation.
ERROR_RATIO_BOUNDS = (0.5, 5.0)


def _enabled() -> bool:
    return os.environ.get("PROSE_REALDATA") == "1"


def _database() -> Path:
    return Path(os.environ.get("PROSE_MUSCAT_DB", DEFAULT_DB)).expanduser()


def _datasets() -> list[rb.Dataset]:
    """BANZAI-reduced automatic datasets: no MuSCAT/MuSCAT2 calibration cache."""
    datasets = [
        d
        for d in rb.load_datasets(ROOT / "benchmarks/datasets.yaml")
        if d.kind == "auto" and d.calib_cache is None
    ]
    only = os.environ.get("PROSE_REALDATA_ONLY")
    if only:
        wanted = {name.strip() for name in only.split(",") if name.strip()}
        unknown = wanted - {d.name for d in datasets}
        if unknown or not wanted:
            raise pytest.UsageError(f"Invalid PROSE_REALDATA_ONLY selection: {only}")
        datasets = [d for d in datasets if d.name in wanted]
    return datasets


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def db_frames(dataset: rb.Dataset, band: str) -> pd.DataFrame:
    """The dataset's science exposures in ``band`` as logged in muscat.db."""
    instrument = dataset.data_dir.parent.name.lower()
    obsdate = dataset.data_dir.name
    uri = f"file:{_database()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        frames = pd.read_sql_query(
            "SELECT filename, object, jd_start, exptime, airmass FROM frames "
            "WHERE instrument = ? AND obsdate = ? AND filter = ?",
            connection,
            params=(instrument, obsdate, band),
        )
    frames = frames[frames.object.map(_normalize) == _normalize(dataset.target_name)]
    if frames.empty:
        return frames
    science = frames.exptime >= SCIENCE_EXPTIME_FRACTION * frames.exptime.median()
    return frames[science].sort_values(["jd_start", "filename"]).reset_index(drop=True)


def _skip_reason(dataset: rb.Dataset) -> str | None:
    if not _enabled():
        return "set PROSE_REALDATA=1 to run real-data photometry"
    if not _database().is_file():
        return f"{_database()} not found"
    if not dataset.data_dir.is_dir():
        return f"{dataset.data_dir} not found"
    return None


_DATASETS = _datasets() if _enabled() else []


def opening_window(frames: pd.DataFrame, n: int) -> pd.DataFrame:
    """First n science exposures from the time-ordered database result."""
    if n <= 0:
        raise pytest.UsageError("PROSE_REALDATA_FRAMES must be positive")
    return frames.head(n)


def _linked_subset(dataset, frames_by_band, root: Path) -> rb.Dataset:
    """A data directory holding links to the chosen exposures only.

    It keeps the instrument and night directory names of the original.
    """
    subset = root / dataset.data_dir.parent.name / dataset.data_dir.name
    subset.mkdir(parents=True)
    for frames in frames_by_band.values():
        for name in frames.filename:
            (subset / f"{name}.fits").symlink_to(dataset.data_dir / f"{name}.fits")
    return replace(dataset, data_dir=subset)


@pytest.fixture(scope="module", params=_DATASETS, ids=lambda d: d.name)
def reduction(request, tmp_path_factory):
    """Run ``run_photometry`` once per dataset; tests share its outputs.

    Returns the dataset, the run and, per band, the muscat.db exposures the
    run was given.
    """
    dataset = request.param
    reason = _skip_reason(dataset)
    if reason:
        pytest.skip(reason)
    frames_by_band = {band: db_frames(dataset, band) for band in dataset.bands}
    missing = [band for band, frames in frames_by_band.items() if frames.empty]
    if missing:
        pytest.fail(f"no {dataset.target_name} frames in muscat.db for {missing}")
    workdir = tmp_path_factory.mktemp(dataset.name)
    to_run = dataset
    limit = os.environ.get("PROSE_REALDATA_FRAMES")
    if limit:
        frames_by_band = {
            band: opening_window(frames, int(limit))
            for band, frames in frames_by_band.items()
        }
        to_run = _linked_subset(dataset, frames_by_band, workdir / "data")
    workers = int(os.environ.get("PROSE_REALDATA_WORKERS", "4"))
    run = rb.run_photometry(
        sys.executable,
        to_run,
        workdir / "results",
        workers,
        rb.telescope_files(ROOT / "data"),
    )
    assert run.returncode == 0, run.log[-3000:]
    return dataset, run, frames_by_band


def _band_curves(reduction):
    dataset, run, frames_by_band = reduction
    for band in dataset.bands:
        curve, _meta = rb.band_outputs(run.directory, band)
        assert curve is not None, f"{band}: no light curve written"
        yield band, curve, frames_by_band[band]


def _science_header(path: Path) -> fits.Header:
    with fits.open(path) as hdul:
        return next(hdu.header for hdu in hdul if "DATE-OBS" in hdu.header)


def expected_bjd_tdb(dataset: rb.Dataset, frames: pd.DataFrame) -> np.ndarray:
    """BJD_TDB of each exposure midpoint, computed with astropy.

    Independent of prose. The midpoint is ``DATE-OBS + EXPTIME / 2``, the
    documented convention, read from each header: LCO's ``MJD-OBS`` (the
    time muscat.db stores) can disagree with ``DATE-OBS`` by up to ~0.4 s
    on MuSCAT and ~11 s on Sinistro, so the database cannot arbitrate
    timestamps. The site comes from the header (``LATITUDE``, ``LONGITUD``,
    ``HEIGHT``) and the target from the dataset.
    """
    headers = [_science_header(dataset.data_dir / f"{n}.fits") for n in frames.filename]
    site = EarthLocation.from_geodetic(
        lon=headers[0]["LONGITUD"] * u.deg,
        lat=headers[0]["LATITUDE"] * u.deg,
        height=headers[0]["HEIGHT"] * u.m,
    )
    target = SkyCoord(*map(float, dataset.target_coord.split()), unit="deg")
    start = Time([h["DATE-OBS"] for h in headers], format="isot", scale="utc")
    midpoint = start + np.array([h["EXPTIME"] for h in headers]) / 2 * u.s
    light_time = midpoint.light_travel_time(target, location=site)
    return (midpoint.tdb + light_time).jd


def test_science_exposure_retention(reduction):
    for band, curve, frames in _band_curves(reduction):
        assert len(curve) >= MIN_RETAINED_FRACTION * len(frames), (
            f"{band}: {len(curve)} of {len(frames)} exposures in the light curve"
        )
        assert len(curve) <= len(frames), f"{band}: more rows than exposures"


def test_bjd_and_airmass_match_the_same_exposure(reduction):
    dataset = reduction[0]
    for band, curve, frames in _band_curves(reduction):
        bjd = curve["BJD_TDB"].to_numpy(float)
        assert np.isfinite(bjd).all() and np.all(np.diff(bjd) > 0), band
        expected = expected_bjd_tdb(dataset, frames)
        order = np.argsort(expected)
        nearest = pd.Index(expected[order]).get_indexer(bjd, method="nearest")
        matched = order[nearest]
        worst = np.max(np.abs(bjd - expected[matched])) * 86400
        assert worst < BJD_ATOL_S, f"{band}: BJD_TDB off by up to {worst:.3f} s"
        assert np.unique(matched).size == len(curve), f"{band}: duplicate exposure"
        logged = frames.airmass.to_numpy(float)[matched]
        np.testing.assert_allclose(
            curve["Airmass"].to_numpy(float),
            logged,
            atol=AIRMASS_ATOL,
            rtol=0,
            equal_nan=False,
            err_msg=band,
        )


def test_covariates_are_finite_and_physical(reduction):
    for band, curve, _frames in _band_curves(reduction):
        for column in ("Flux", "Err", "Dx(pix)", "Dy(pix)", "FWHM(pix)"):
            values = curve[column].to_numpy(float)
            assert np.isfinite(values).mean() >= 0.99, f"{band}: {column}"
        assert (curve["Err"] > 0).all(), band
        assert np.nanmedian(curve["FWHM(pix)"]) > 1.0, band
        assert curve["Flux"].median() == pytest.approx(1.0, abs=0.05), band


def test_error_model_describes_the_scatter(reduction):
    for band, curve, _frames in _band_curves(reduction):
        flux = curve["Flux"].to_numpy(float)
        ratio = float(ptp_scatter(flux)) / np.median(curve["Err"].to_numpy(float))
        low, high = ERROR_RATIO_BOUNDS
        assert low < ratio < high, f"{band}: point-to-point / error = {ratio:.2f}"


def test_target_was_located(reduction):
    _dataset, run, _ = reduction
    assert not rb._target_problems(run.log), rb._target_problems(run.log)


def test_toi5012_z_target_matches_independent_camera_registrations(reduction):
    dataset, run, frames = reduction
    if dataset.name != "toi5012_muscat4_260802":
        pytest.skip("specific to the TOI-5012 MuSCAT4 camera registration")

    # Use the actual per-band reference and exported target index. Recreate its
    # source list in detector coordinates without using a sky fit to register it.
    refs = re.findall(r"reference (\S+\.fits): FWHM ", run.log)
    fields = {}
    targets = {}
    with np.load(next(run.directory.glob("*.npz")), allow_pickle=False) as archive:
        for band in ("g_narrow", "i_narrow", "z_narrow"):
            names = set(frames[band].filename)
            (filename,) = [name for name in refs if Path(name).stem in names]
            ref = FITSImage(str(dataset.data_dir / filename))
            rp.reference_sequence(ccd_trim_size_yx=(0, 0)).run(ref, show_progress=False)
            coords = ref.sources.coords
            selected = int(archive[f"{band}__target_index"])
            assert 0 <= selected < len(coords), band
            targets[band] = coords[selected]
            fields[band] = np.delete(coords, selected, axis=0)
            if band != "z_narrow":
                sky = SkyCoord(*map(float, dataset.target_coord.split()), unit="deg")
                assert (
                    np.linalg.norm(targets[band] - ref.wcs.world_to_pixel(sky)) < 5
                ), band

    receiver = fields["z_narrow"]
    for band in ("g_narrow", "i_narrow"):
        donor = Image()
        donor.sources = fields[band]
        matrix = ComputeTransformTwirl(donor, n=15).solve(receiver)
        assert matrix is not None, band
        projected = fields[band] @ matrix[:2, :2].T + matrix[:2, 2]
        distance, index = cKDTree(receiver).query(projected)
        assert np.unique(index[distance <= 2]).size >= 8, band
        prediction = matrix[:2, :2] @ targets[band] + matrix[:2, 2]
        residual = np.linalg.norm(prediction - targets["z_narrow"])
        assert residual < 1.0, f"{band} predicts z_narrow target {residual:.2f} px away"
