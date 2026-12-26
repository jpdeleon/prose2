"""Calibrate raw MuSCAT2 data using darks and flats per band.

Given a raw data directory containing DARK, FLAT, and OBJECT frames
(identified from FITS ``OBJECT`` keyword), this script:

1. Groups calibration and science frames per CCD/band (g, r, i, z_s)
2. Builds master dark and master flat for each band
3. Calibrates all science frames (master-dark subtraction, flat division)
4. Optionally solves WCS astrometry per band (twirl+Gaia or astrometry.net)
5. Writes calibrated FITS files under ``<output_dir>/<band>/``

Example
-------
::

    python -m prose.scripts.calibrate_muscat2 \\
        --data_dir /data/MuSCAT2/250310 \\
        --target TOI00663.02 \\
        --output_dir /data/MuSCAT2/250310_calibrated

    python -m prose.scripts.calibrate_muscat2 \\
        --data_dir /data/MuSCAT2/250310 \\
        --target TOI00663.02 \\
        --output_dir /data/MuSCAT2/250310_calibrated \\
        --solve-wcs twirl
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from mpl_toolkits.axes_grid1 import make_axes_locatable

from prose import FITSImage, blocks, __version__ as PROSE_VERSION
from prose.console_utils import info
from prose.core.sequence import SequenceParallel
from prose.scripts.calibration_fallback import (
    CALIBRATION_VERSION,
    CALIBRATION_VERSION_KEY,
    find_frames_in_other_nights,
    night_distance_days,
    warn_if_sky_negative,
)
from prose.scripts.test_window import (
    DEFAULT_TEST_RUN_FRAMES,
    select_test_run_frames,
)
from prose.scripts.solve_wcs_astrometry import (
    add_local_solver_arguments,
    local_solver_options,
)
from prose.utils import frames_from_obslog, scan_fits_headers

logger = logging.getLogger("calibrate_muscat2")

CCD_BANDS = {0: "gp", 1: "rp", 2: "ip", 3: "zs"}
BAND_ORDER = ("gp", "rp", "ip", "zs")

FILTER_TO_BAND = {
    "g": "gp",
    "gp": "gp",
    "r": "rp",
    "rp": "rp",
    "i": "ip",
    "ip": "ip",
    "z": "zs",
    "z_s": "zs",
    "zs": "zs",
}


def _band_from(filter_value, ccd) -> str | None:
    """Resolve a canonical band from ``FILTER``, falling back to CCD index."""
    if filter_value is not None:
        band = FILTER_TO_BAND.get(str(filter_value).strip().lower())
        if band is not None:
            return band
    return CCD_BANDS.get(ccd)


# Exposure-time matching for dark selection. These nights have no master bias, so
# ``blocks.Calibration`` subtracts the master dark as measured, without scaling
# it by exposure. Exposure-matched darks remove the bias and the dark current
# exactly; unmatched darks remove the bias but leave a small dark-current error.
EXPOSURE_KEY = "EXPTIME"
EXPOSURE_RTOL = 1e-3
EXPOSURE_ATOL = 1e-2


MUSCAT2_SITE = "teide"  # Teide Observatory (TCS 1.52m), Tenerife


class SaveCalibratedFITS(blocks.Block):
    def __init__(self, output_dir, wcs=None, wcs_method=None, site=None, **kwargs):
        super().__init__(**kwargs)
        self.output_dir = output_dir
        self.wcs = wcs
        self.wcs_method = wcs_method
        self.site = site
        self._parallel_friendly = True

    def run(self, image):
        fp = image.metadata.get("path")
        if fp is None:
            return
        out_path = self.output_dir / f"{Path(fp).stem}_calibrated.fits"
        hdu = fits.PrimaryHDU(image.data.astype(np.float32))
        header = image.header.copy()
        if "BZERO" in header:
            del header["BZERO"]
        if "BSCALE" in header:
            del header["BSCALE"]
        # Strip any stale WCS keywords from raw header
        for k in (
            "WCSMTHD",
            "PRSVERS",
            "WCSAXES",
            "CTYPE1",
            "CTYPE2",
            "CRVAL1",
            "CRVAL2",
            "CRPIX1",
            "CRPIX2",
            "CD1_1",
            "CD1_2",
            "CD2_1",
            "CD2_2",
            "CDELT1",
            "CDELT2",
            "PC1_1",
            "PC1_2",
            "PC2_1",
            "PC2_2",
            "CUNIT1",
            "CUNIT2",
            "EQUINOX",
            "RADESYS",
            "A_ORDER",
            "A_0_0",
            "A_0_1",
            "A_0_2",
            "A_1_0",
            "A_1_1",
            "A_2_0",
            "B_ORDER",
            "B_0_0",
            "B_0_1",
            "B_0_2",
            "B_1_0",
            "B_1_1",
            "B_2_0",
            "CPDIS1",
            "CPDIS2",
            "DCLOG1",
            "DCLOG2",
            "DCRDR1",
            "DCRDR2",
            "DCRLG1",
            "DCRLG2",
        ):
            header.pop(k, None)
        hdu.header = header
        hdu.header["CALSTAGE"] = "calibrated"
        hdu.header[CALIBRATION_VERSION_KEY] = (
            CALIBRATION_VERSION,
            "prose calibration version",
        )
        hdu.header["WCSMTHD"] = self.wcs_method or ("twirl" if self.wcs else "none")
        hdu.header["PRSVERS"] = PROSE_VERSION
        if self.site is not None:
            hdu.header["SITE"] = (self.site, "Observatory site")
        if self.wcs is not None:
            hdu.header.update(self.wcs.to_header(relax=True))
        hdu.writeto(out_path, overwrite=True)


def find_frames(data_dir: Path, target: str | None = None) -> tuple[dict, dict, dict]:
    """Return ``(darks, flats, sciences)`` mapping canonical band to file paths.

    Resolution mirrors ``run_photometry``: the MuSCAT obslog is used when present
    (no FITS reads at all), otherwise a parallel header scan classifies frames by
    ``OBJECT``/``FILTER``. ``sciences`` stays empty when *target* is ``None``.
    """
    darks: dict[str, list[str]] = {b: [] for b in BAND_ORDER}
    flats: dict[str, list[str]] = {b: [] for b in BAND_ORDER}
    sciences: dict[str, list[str]] = {b: [] for b in BAND_ORDER}

    def _bucket(band: str | None, obj: str, path: str) -> None:
        if band is None:
            return
        if obj == "DARK":
            darks.setdefault(band, []).append(path)
        elif obj == "FLAT":
            flats.setdefault(band, []).append(path)
        elif target is not None and obj == target:
            sciences.setdefault(band, []).append(path)

    records = frames_from_obslog(data_dir)
    if records is not None:
        logger.info(f"obslog: {len(records)} frames (skipping header scan)")
        for rec in records:
            _bucket(
                _band_from(rec.get("filter"), rec.get("ccd")),
                rec["object"],
                rec["path"],
            )
        return darks, flats, sciences

    files = sorted(Path(data_dir).glob("MCT2?_*.fits"))
    for fp, header in scan_fits_headers(
        files, keys=("OBJECT", "FILTER"), description="Scanning calibration files"
    ):
        prefix = Path(fp).stem.split("_")[0]
        try:
            ccd = int(prefix[4])
        except (IndexError, ValueError):
            ccd = None
        _bucket(_band_from(header.get("FILTER"), ccd), header.get("OBJECT", ""), fp)
    return darks, flats, sciences


def find_files(data_dir: Path) -> tuple[dict, dict]:
    """Return ``(darks, flats)`` per band (thin wrapper over :func:`find_frames`)."""
    darks, flats, _ = find_frames(data_dir)
    return darks, flats


def find_science_files(data_dir: Path, target: str) -> dict[str, list[str]]:
    """Return science files per band for *target* (see :func:`find_frames`)."""
    _, _, sciences = find_frames(data_dir, target)
    return sciences


def _solve_wcs(image) -> object | None:
    """Solve WCS for a calibrated image using twirl + Gaia.

    Returns an ``astropy.wcs.WCS`` or *None* on failure.
    """
    import twirl
    import astropy.wcs.utils as wcsutils
    from astropy.coordinates import FK5, SkyCoord
    from astropy.time import Time
    from prose.core.image import str_to_astropy_unit

    from prose.blocks.catalogs import image_gaia_query
    from prose.blocks.detection import PointSourceDetection
    from twirl.geometry import sparsify

    try:
        detection = PointSourceDetection()
        detection.run(image)
    except Exception as e:
        logger.warning(f"WCS: source detection failed ({e})")
        return None

    if len(image.sources) < 5:
        logger.warning(f"WCS: too few sources ({len(image.sources)}); skipping")
        return None

    pixel_coords = image.sources.coords.copy()

    try:
        radius = image.fov.min() / 12
    except Exception as e:
        logger.warning(f"WCS: cannot compute FOV ({e}); skipping")
        return None

    stars: np.ndarray | None = None
    try:
        stars = (
            sparsify(
                pixel_coords * image.pixel_scale.to("arcmin").value,
                radius.to("arcmin").value,
            )
            / image.pixel_scale.to("arcmin").value
        )
    except Exception as e:
        logger.warning(f"WCS: sparsify failed ({e})")
        return None

    # Precess apparent coordinates to J2000 for Gaia query
    original_ra = image.metadata.get("ra")
    original_dec = image.metadata.get("dec")
    precessed = False
    try:
        jd_val = image.jd
        obstime = Time(jd_val, format="mjd" if jd_val < 2400000 else "jd")
        c_apparent = SkyCoord(image.ra, image.dec, frame=FK5(equinox=obstime))
        c_j2000 = c_apparent.icrs
        ra_unit = str_to_astropy_unit(image.metadata["ra_unit"])
        dec_unit = str_to_astropy_unit(image.metadata["dec_unit"])
        image.metadata["ra"] = c_j2000.ra.to(ra_unit).value
        image.metadata["dec"] = c_j2000.dec.to(dec_unit).value
        precessed = True
    except Exception as e:
        logger.warning(f"WCS: precession of apparent coordinates failed ({e})")

    try:
        table = image_gaia_query(
            image, wcs=False, circular=True, fov=image.fov.max() * 1.2
        ).to_pandas()
    except Exception as e:
        logger.warning(f"WCS: Gaia query failed ({e}); skipping")
        return None
    finally:
        # Restore original header coordinates in metadata if we precessed them
        if precessed:
            image.metadata["ra"] = original_ra
            image.metadata["dec"] = original_dec

    gaias = np.array([table.ra, table.dec]).T
    gaias = gaias[~np.any(np.isnan(gaias), 1)]

    if len(gaias) < 5:
        logger.warning(f"WCS: too few Gaia stars ({len(gaias)}); skipping")
        return None

    try:
        sparse_gaias = sparsify(gaias, radius.to("deg").value)
    except Exception as e:
        logger.warning(f"WCS: sparsify failed for Gaia stars ({e})")
        return None
    sparse_gaias = sparse_gaias[:30]

    try:
        wcs = twirl.compute_wcs(stars, sparse_gaias)
        if wcs is not None:
            scales = wcsutils.proj_plane_pixel_scales(wcs) * 3600.0
            if not (0.38 < scales[0] < 0.55 and 0.38 < scales[1] < 0.55):
                logger.warning(
                    f"WCS: solved pixel scales {scales} deviate significantly"
                    " from expected ~0.44 arcsec/pixel; rejecting WCS solution"
                )
                wcs = None
    except Exception as e:
        logger.warning(f"WCS: twirl.compute_wcs failed ({e})")
        wcs = None

    return wcs


def save_master_plots(
    masters: dict[str, list[tuple[str, np.ndarray]]],
    output_dir: Path,
) -> None:
    for master_type, items in masters.items():
        n = len(items)
        if n == 0:
            continue
        fig, axes = plt.subplots(1, n, figsize=(8 * n, 8), squeeze=False)
        for ax, (band, data) in zip(axes[0], items):
            vmin, vmax = np.nanpercentile(data, [1, 99])
            im = ax.imshow(data, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
            ax.set_title(f"Master {master_type} — {band}")
            ax.set_xlabel("x (pix)")
            ax.set_ylabel("y (pix)")
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            fig.colorbar(im, cax=cax)
        fig.savefig(
            output_dir / f"master_{master_type}.png",
            bbox_inches="tight",
            dpi=150,
        )
        plt.close(fig)


def read_exposures(paths: list[str]) -> dict[str, float | None]:
    """Map each FITS path to its exposure (float), or ``None`` if unresolved.

    Mirrors :func:`find_frames`: the obslog ``EXPTIME (s)`` column is preferred
    (no FITS reads), and a parallel header scan resolves only the frames the
    obslog does not cover.
    """
    exposures: dict[str, float | None] = {}
    if not paths:
        return exposures

    records = frames_from_obslog(Path(paths[0]).parent)
    obslog = (
        {rec["path"]: rec.get("exposure") for rec in records}
        if records is not None
        else {}
    )

    missing = [fp for fp in paths if obslog.get(fp) is None]
    for fp in paths:
        exposures[fp] = obslog.get(fp)

    if missing:
        for fp, header in scan_fits_headers(
            missing, keys=(EXPOSURE_KEY,), description="Reading exposure times"
        ):
            raw = header.get(EXPOSURE_KEY, "")
            try:
                exposures[fp] = float(raw)
            except (TypeError, ValueError):
                exposures[fp] = None
    return exposures


def group_by_exposure(
    paths: list[str], exposures: dict[str, float | None]
) -> dict[float | None, list[str]]:
    """Group *paths* by rounded exposure; unknown exposures bucket under ``None``."""
    groups: dict[float | None, list[str]] = defaultdict(list)
    for fp in paths:
        exp = exposures.get(fp)
        groups[None if exp is None else round(exp, 3)].append(fp)
    return groups


def select_darks_for_exposure(
    darks: list[str], science_exposure: float | None, band: str = "?"
) -> tuple[list[str], str]:
    """Return the darks whose exposure matches *science_exposure*.

    Falls back to all darks (with a warning) when the science exposure is unknown
    or no dark matches it. ``blocks.Calibration`` then subtracts them unscaled,
    because the bias level they contain does not depend on exposure.

    Returns ``(darks, status)`` where status is one of ``matched``, ``no-darks``,
    ``science-exposure-unknown`` or ``no-match``.
    """
    if not darks:
        return darks, "no-darks"

    exposures = read_exposures(darks)

    if science_exposure is None:
        logger.warning(
            f"[{band}] science exposure unknown; using all {len(darks)} darks "
            "without exposure matching"
        )
        return darks, "science-exposure-unknown"

    matched = [
        fp
        for fp in darks
        if exposures.get(fp) is not None
        and np.isclose(
            exposures[fp], science_exposure, rtol=EXPOSURE_RTOL, atol=EXPOSURE_ATOL
        )
    ]
    if matched:
        if len(matched) < len(darks):
            others = sorted(
                {
                    round(e, 3)
                    for e in exposures.values()
                    if e is not None
                    and not np.isclose(
                        e, science_exposure, rtol=EXPOSURE_RTOL, atol=EXPOSURE_ATOL
                    )
                }
            )
            info(
                f"[{band}] {len(matched)}/{len(darks)} darks match science exposure "
                f"{science_exposure:g}s (ignoring darks at {others}s)"
            )
        return matched, "matched"

    available = sorted({e for e in exposures.values() if e is not None})
    logger.warning(
        f"[{band}] no darks match science exposure {science_exposure:g}s "
        f"(dark exposures present: {available}s). The master dark will be "
        "subtracted unscaled, which removes the bias level but not any "
        "difference in dark current."
    )
    return darks, "no-match"


def _fallback_borrow_desc(
    band: str,
    exposure_desc: str,
    source_night: str,
    data_dir: Path,
) -> str:
    """One-line, table-style summary of a cross-night calibration borrow, for
    log messages: band, the exposure that was searched for, which night
    supplied it, and how far away that night is on the calendar.
    """
    days_away = night_distance_days(data_dir.name, source_night)
    days_desc = "unknown" if days_away is None else str(days_away)
    return (
        f"band={band} │ needed exposure={exposure_desc} │ "
        f"found on night={source_night} │ days away={days_desc}"
    )


def _select_darks_with_fallback(
    darks: list[str],
    exposure: float | None,
    band: str,
    data_dir: Path | None,
    fallback_days: int,
) -> tuple[list[str], str]:
    """Like :func:`select_darks_for_exposure`, but on a local mismatch, try
    borrowing exposure-matched darks from a nearby night (see
    ``calibration_fallback.find_frames_in_other_nights``) before falling back
    to the unmatched local set.
    """
    matched, status = select_darks_for_exposure(darks, exposure, band)
    if status == "matched" or not fallback_days or data_dir is None:
        return matched, status

    borrowed, source_night = find_frames_in_other_nights(
        data_dir, band, "DARK", _band_from, exposure=exposure, max_days=fallback_days
    )
    if borrowed:
        exp_desc = "unknown" if exposure is None else f"{exposure:g}s"
        info(
            f"[{band}] local darks don't match exposure {exp_desc} ({status}); "
            f"borrowed {len(borrowed)} exposure-matched darks "
            f"({_fallback_borrow_desc(band, exp_desc, source_night, data_dir)})"
        )
        return borrowed, "borrowed"
    return matched, status


def _fill_missing_calibration(
    frames: list[str],
    kind: str,
    band: str,
    data_dir: Path | None,
    fallback_days: int,
) -> list[str]:
    """Borrow *kind* (``"DARK"`` or ``"FLAT"``) frames from a nearby night when
    *frames* is empty locally."""
    if frames or not fallback_days or data_dir is None:
        return frames
    borrowed, source_night = find_frames_in_other_nights(
        data_dir, band, kind, _band_from, max_days=fallback_days
    )
    if borrowed:
        info(
            f"[{band}] no local {kind.lower()}s; borrowed {len(borrowed)} "
            f"({_fallback_borrow_desc(band, 'any', source_night, data_dir)})"
        )
    return borrowed


def _wcs_sidecar_path(output_dir: Path, band: str, method: str) -> Path:
    p = output_dir / ".wcs" / f"{band}_{method}.wcs.fits"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _calibrate_science_group(
    calib: "blocks.Calibration",
    group_sciences: list[str],
    output_dir: Path,
    band: str,
    solve_wcs: str | None,
    wcs: object | None,
) -> tuple[object | None, list[Path]]:
    """Run one exposure group's science frames through *calib*.

    For ``solve_wcs == "twirl"``, *wcs* is solved once per band (on the first
    exposure group that needs it) and reused for later groups, since pointing
    does not depend on exposure time. Returns ``(wcs, calibrated_paths)``.
    """
    if solve_wcs == "twirl":
        if wcs is None:
            info(f"[{band}] solving WCS on first science frame via twirl+Gaia")
            first = FITSImage(group_sciences[0])
            calib.run(first)
            wcs = _solve_wcs(first)
            if wcs is not None:
                info(f"[{band}] WCS solved successfully via twirl")
                sp = _wcs_sidecar_path(output_dir, band, "twirl")
                hdu = fits.PrimaryHDU()
                hdu.header.update(wcs.to_header(relax=True))
                hdu.writeto(str(sp), overwrite=True)
            else:
                info(
                    f"[{band}] WCS solving failed via twirl; continuing without astrometry"
                )
        seq = SequenceParallel(
            [
                calib,
                SaveCalibratedFITS(
                    output_dir, wcs=wcs, wcs_method="twirl", site=MUSCAT2_SITE
                ),
            ],
            name=f"[{band}] calibrating",
        )
        seq.run(group_sciences)
        return wcs, []

    if solve_wcs in ("astrometry.net", "astrometry-local"):
        seq = SequenceParallel(
            [
                calib,
                SaveCalibratedFITS(output_dir, wcs_method=solve_wcs, site=MUSCAT2_SITE),
            ],
            name=f"[{band}] calibrating",
        )
        seq.run(group_sciences)
        calibrated = [
            output_dir / f"{Path(fp).stem}_calibrated.fits" for fp in group_sciences
        ]
        return wcs, calibrated

    seq = SequenceParallel(
        [calib, SaveCalibratedFITS(output_dir, site=MUSCAT2_SITE)],
        name=f"[{band}] calibrating",
    )
    seq.run(group_sciences)
    return wcs, []


def _solve_astrometry_net(
    band: str,
    output_dir: Path,
    calibrated_paths: list[Path],
    target_radec: tuple[float, float] | None = None,
    *,
    method: str = "astrometry.net",
    **local_options,
) -> None:
    """Solve WCS once (retrying on the middle and last frame if the first
    fails) and inject it into every calibrated frame for *band* (pointing is
    shared across exposure groups). *method* is ``"astrometry.net"`` (nova)
    or ``"astrometry-local"``. *target_radec* (degrees), when given, is the
    position hint in place of the header pointing (#99). A frame whose
    injection fails is named, so the batch is never reported as complete
    while frames still lack a WCS."""
    info(f"[{band}] solving WCS via {method} (first, middle, last frame as needed)")
    from prose.scripts.solve_wcs_astrometry import (
        _api_key,
        inject_wcs_into_file,
        solve_first_valid,
    )

    api_key = None
    if method == "astrometry.net":
        try:
            api_key = _api_key()
        except RuntimeError as e:
            logger.warning(f"[{band}] {e}; skipping WCS")
            return

    calibrated_files = [fp for fp in calibrated_paths if fp.is_file()]
    if not calibrated_files:
        logger.warning(f"[{band}] no calibrated files found; skipping WCS")
        return

    if method == "astrometry-local":
        wcs = solve_first_valid(
            calibrated_files,
            None,
            "muscat2",
            target_radec=target_radec,
            backend="local",
            **local_options,
        )
    else:
        wcs = solve_first_valid(
            calibrated_files, api_key, "muscat2", target_radec=target_radec
        )
    if wcs is None:
        info(f"[{band}] WCS solving failed via {method}; continuing without astrometry")
        return

    def inject(fp: Path) -> bool:
        if method == "astrometry.net":
            return inject_wcs_into_file(fp, wcs)
        return inject_wcs_into_file(fp, wcs, method=method)

    failed = [fp for fp in calibrated_files if not inject(fp)]
    sp = _wcs_sidecar_path(output_dir, band, method)
    hdu = fits.PrimaryHDU()
    hdu.header.update(wcs.to_header(relax=True))
    hdu.writeto(str(sp), overwrite=True)
    injected = len(calibrated_files) - len(failed)
    if failed:
        logger.warning(
            f"[{band}] WCS solved via {method} but could not be written to "
            f"{len(failed)} of {len(calibrated_files)} files, which still need "
            f"WCS: {', '.join(fp.name for fp in failed)}"
        )
    info(
        f"[{band}] WCS solved via {method} and injected into "
        f"{injected} of {len(calibrated_files)} files"
    )


def calibrate_band(
    darks: list[str],
    flats: list[str],
    sciences: list[str],
    output_dir: Path,
    band: str,
    solve_wcs: str | bool | None = None,
    test_run: bool = False,
    test_run_frames: int = DEFAULT_TEST_RUN_FRAMES,
    test_run_center: int | None = None,
    data_dir: Path | None = None,
    fallback_calib_days: int = 30,
    local_astrometry: dict | None = None,
    target_radec: tuple[float, float] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Build master dark + flat and calibrate all science frames for one band.

    Science frames are grouped by exposure time (see ``group_by_exposure``) and
    each group is calibrated with its own exposure-matched darks — a night
    where the exposure changed mid-sequence (e.g. 10s then 5s) gets two master
    darks instead of forcing every frame through darks selected for whichever
    exposure the first frame happened to use.

    Parameters
    ----------
    solve_wcs:
        ``None`` = no WCS solving, ``"twirl"`` = twirl+Gaia, ``"astrometry.net"`` = nova, ``"astrometry-local"`` = offline solve-field.
    local_astrometry:
        Local executable/config/timeout/temp_dir keyword arguments for solve_local.
    data_dir:
        This band's raw night directory. Required (together with
        *fallback_calib_days* > 0) to borrow darks/flats from a nearby night
        when local ones are missing or exposure-mismatched — see
        ``calibration_fallback.find_frames_in_other_nights``.
    fallback_calib_days:
        Search window (in days) for cross-night calibration fallback, nearest
        night first. Defaults to 30 -- wide enough to have resolved the
        KOI-3510/260804 MuSCAT2 incident that motivated this fallback (the
        needed exposure-matched darks were 8-17 days away). Pass ``0`` to
        disable cross-night borrowing entirely and keep the pre-fallback
        behavior (skip the band, or use mismatched local darks with a
        logged warning).

    Returns ``(master_dark, master_flat)`` arrays for the first exposure group,
    or ``(None, None)`` if skipped.
    """
    if solve_wcs is True:  # backward compat: old bool True -> astrometry.net
        solve_wcs = "astrometry.net"
    if test_run:
        sciences = select_test_run_frames(sciences, test_run_frames, test_run_center)

    darks = _fill_missing_calibration(
        darks, "DARK", band, data_dir, fallback_calib_days
    )
    flats = _fill_missing_calibration(
        flats, "FLAT", band, data_dir, fallback_calib_days
    )

    if not darks or not flats:
        info(
            f"[{band}] missing calibration frames (darks={len(darks)} flats={len(flats)}); skipping"
        )
        return None, None
    if not sciences:
        info(f"[{band}] no science frames; skipping")
        return None, None

    info(
        f"[{band}] {len(darks)} darks, {len(flats)} flats, "
        f"{len(sciences)} science frames"
    )

    exposure_groups = group_by_exposure(sciences, read_exposures(sciences))
    ordered_exposures = sorted(exposure_groups, key=lambda exp: (exp is None, exp))
    if len(ordered_exposures) > 1:
        info(
            f"[{band}] science frames span exposures {ordered_exposures}s; "
            "calibrating each separately with exposure-matched darks"
        )

    master_dark: np.ndarray | None = None
    master_flat: np.ndarray | None = None
    wcs = None
    calibrated_paths: list[Path] = []

    for exposure in ordered_exposures:
        group_sciences = exposure_groups[exposure]
        group_darks, _ = _select_darks_with_fallback(
            darks, exposure, band, data_dir, fallback_calib_days
        )

        info(f"[{band}] building master calibration frames")
        calib = blocks.Calibration(
            darks=group_darks,
            flats=flats,
            shared=True,
            verbose=True,
        )
        try:
            md = calib.get_master("dark")
            mf = calib.get_master("flat")
            if master_dark is None:
                master_dark, master_flat = md, mf
            warn_if_sky_negative(calib, FITSImage(group_sciences[0]), band, logger)

            wcs, group_calibrated = _calibrate_science_group(
                calib, group_sciences, output_dir, band, solve_wcs, wcs
            )
            calibrated_paths.extend(group_calibrated)
        finally:
            calib.cleanup_shared()

    if solve_wcs in ("astrometry.net", "astrometry-local") and calibrated_paths:
        _solve_astrometry_net(
            band,
            output_dir,
            calibrated_paths,
            target_radec=target_radec,
            method=solve_wcs,
            **(local_astrometry or {}),
        )

    info(f"[{band}] done  ({len(sciences)} frames -> {output_dir})")

    return master_dark, master_flat


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--data_dir",
        "--data-dir",
        type=Path,
        required=True,
        help="Raw MuSCAT2 data directory (contains MCT2?_*.fits files)",
    )
    ap.add_argument(
        "--target",
        default=None,
        help="Object name (e.g. TOI00663.02). If omitted, only master calibration "
        "frames are built.",
    )
    ap.add_argument(
        "--output_dir",
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for calibrated FITS files",
    )
    ap.add_argument(
        "--test_run",
        "--test-run",
        action="store_true",
        help="Run on a small subset of science frames per band for quick validation "
        "(the first --test_run_frames, or a window around --test_run_center)",
    )
    ap.add_argument(
        "--test_run_frames",
        "--test-run-frames",
        type=int,
        default=DEFAULT_TEST_RUN_FRAMES,
        help="Frames per band calibrated under --test_run (default: %(default)s)",
    )
    ap.add_argument(
        "--test_run_center",
        "--test-run-center",
        type=int,
        default=None,
        help="Under --test_run, centre the frame window on this FITS frame "
        "number instead of taking the first frames; errors if the frame is absent",
    )
    ap.add_argument("--verbose", action="store_true", help="Log to console")
    ap.add_argument(
        "--bands",
        nargs="+",
        choices=sorted(set(CCD_BANDS.values())),
        default=None,
        help="Bands to calibrate. Defaults to all MuSCAT2 bands.",
    )
    ap.add_argument(
        "--solve_wcs",
        "--solve-wcs",
        nargs="?",
        const="twirl",
        choices=["twirl", "astrometry.net", "astrometry-local"],
        default=None,
        help="Solve WCS astrometry: 'twirl' (twirl+Gaia, default when flag is given "
        "without a value) or 'astrometry.net' (nova.astrometry.net, requires API key in "
        "$ASTROMETRY_NET_API_KEY), or astrometry-local (offline solve-field). "
        "The WCS is solved once per band and applied "
        "to all calibrated frames. Omit the flag entirely to skip WCS solving.",
    )
    ap.add_argument(
        "--target_coord",
        "--target-coord",
        nargs=2,
        type=float,
        default=None,
        metavar=("RA_DEG", "DEC_DEG"),
        help="Target RA Dec in degrees. Used as the astrometry.net position "
        "hint instead of the header pointing, which can be wrong.",
    )
    ap.add_argument(
        "--fallback_calib_days",
        "--fallback-calib-days",
        type=int,
        default=30,
        help="If a band's darks or flats are missing locally, or its darks don't "
        "exposure-match the science frames, search sibling night directories "
        "within this many days (nearest first) for a usable replacement. "
        "Defaults to 30 (wide enough to have resolved the KOI-3510/260804 "
        "MuSCAT2 incident that motivated this fallback). Pass 0 to disable "
        "cross-night fallback and keep the pre-fallback behavior.",
    )
    add_local_solver_arguments(ap)
    args = ap.parse_args(argv)
    if args.fallback_calib_days < 0:
        ap.error("--fallback_calib_days must be >= 0 (0 disables cross-night fallback)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO if args.verbose else logging.WARNING)
    logger.addHandler(handler)

    if not args.data_dir.is_dir():
        logger.error(f"data_dir not found: {args.data_dir}")
        return 1

    assert any(args.data_dir.glob("MCT2[0-3]_*.fits")), (
        f"data_dir {args.data_dir} contains no MuSCAT2 files matching MCT2[0-3]_*.fits. "
        "This script only supports MuSCAT2 data."
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    darks, flats, sciences = find_frames(args.data_dir, args.target)

    master_darks: list[tuple[str, np.ndarray]] = []
    master_flats: list[tuple[str, np.ndarray]] = []
    requested_bands = set(args.bands) if args.bands else None
    present_bands = set(darks) | set(flats) | set(sciences)
    ordered_bands = [b for b in BAND_ORDER if b in present_bands] + [
        b for b in sorted(present_bands) if b not in BAND_ORDER
    ]
    for band in ordered_bands:
        if requested_bands is not None and band not in requested_bands:
            continue
        md, mf = calibrate_band(
            darks.get(band, []),
            flats.get(band, []),
            sciences.get(band, []),
            args.output_dir,
            band,
            solve_wcs=args.solve_wcs,
            local_astrometry=local_solver_options(args),
            test_run=args.test_run,
            test_run_frames=args.test_run_frames,
            test_run_center=args.test_run_center,
            data_dir=args.data_dir,
            fallback_calib_days=args.fallback_calib_days,
            target_radec=args.target_coord,
        )
        if md is not None and mf is not None:
            master_darks.append((band, md))
            master_flats.append((band, mf))

    save_master_plots({"dark": master_darks, "flat": master_flats}, args.output_dir)
    info("calibration complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
