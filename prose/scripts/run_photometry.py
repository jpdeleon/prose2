#!/usr/bin/env python
"""End-to-end prose photometry pipeline for LCO MuSCAT3/4 (and Sinistro) data.

This script reproduces the reduction demonstrated in
``notebooks/prose_muscat34_template.ipynb`` as a command-line tool. Given a
directory of *calibrated* (LCO BANZAI-reduced, e.g. ``*-e91.fits``) science
frames for a single target, it:

1. groups frames per photometric band for the requested target,
2. builds a per-band reference image and detects sources,
3. identifies the target via WCS / catalog cross-match,
4. sizes star cutouts to the reference FWHM, then sets aperture radii and a sky
   annulus from the stacked star's r90/r99 light radii, avoiding Gaia
   contaminants (>=10% of target flux),
5. runs aperture photometry in parallel (``prose.SequenceParallel``),
6. performs automatic differential photometry (Broeg et al. 2005),
7. converts GJD-UTC to BJD-TDB, and
8. writes per-band CSV / PNG / GIF products and multi-band summary
   plots plus a single ``.npz`` archive.

The output file naming and product set follow the layout used by
``eloy/docs/test_run/multiband_parallel_pipeline.py`` (used only as a
structural reference; the reduction itself is pure ``prose``)::

    {target}_{inst}_{band}_{date}_ref.png
    {target}_{inst}_{band}_{date}_apertures.png
    {target}_{inst}_{band}_{date}_alignment.png
    {target}_{inst}_{band}_{date}_band_covariates.png
    {target}_{inst}_{band}_{date}.gif
    {target}_{inst}_{band}_{date}.csv
    {target}_{inst}_{bands}_{date}_lightcurves.png
    {target}_{inst}_{bands}_{date}_raw_flux.png
    {target}_{inst}_{bands}_{date}_covariates.png
    {target}_{inst}_{bands}_{date}_stacks.png
    {target}_{inst}_{bands}_{date}.npz
    {iso-timestamp}.log

Example
-------
::

    python -m prose.scripts.run_photometry \
        --target_name TOI-6715 \
        --data_dir /data/MuSCAT4/250416 \
        --results_dir ./TOI-6715_250416 \
        --bands gp rp ip zs --ref_band gp


TODO: 
* add --calibrated flag which checks if data was calibrated by BANZAI already or pipeline needs to start from scratch
* add cutout plots to see zoomed comparison stars. Label which is target
* cleanup and fix notebooks
* add the ability to ingest single-band sinistro dataset
* why prose is superior in-memory multiprocessing but not eloy?
"""

from __future__ import annotations

import argparse

import csv
import json
import logging
import os
import functools
import math
import re
import sys
import time as time_module
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Literal

import matplotlib

matplotlib.use("Agg")  # headless: write figures without a display

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astroquery.mast import Mast
from astroquery.simbad import Simbad
from rich.progress import track

from prose import FITSImage, Fluxes, Image, Sequence, blocks, broken_frames, datacube
from prose import __version__ as _PROSE_VERSION
from prose.core.block import Block
from prose.core.image import banzai_wcs_solved
from prose.core.source import PointSource, Sources
from prose.core.sequence import SequenceParallel
from prose.scripts import calibrate_muscat, calibrate_muscat2
from prose.fluxes import drift_stable_aperture
from prose.precision import CRITERIA as PRECISION_CRITERIA
from prose.precision import DEFAULT_CLIP_WINDOW, DEFAULT_MIN_FLUX_FRACTION
from prose.precision import ENSEMBLES as PRECISION_ENSEMBLES
from prose.precision import (
    PrecisionOptions,
    check_aperture_index,
    clip_star_outliers,
    ensemble_diff,
    noise_budget,
    precision_diff,
)
from prose.scintillation import (
    DEFAULT_SCINTILLATION_COEFF,
    add_scintillation,
    scintillation_sigma,
)
from prose.scripts.plot_labels import LabelPoint, place_labels
from prose.scripts.psf_extent import (
    MIN_CUTOUT_SIZE,
    PsfExtent,
    enclosed_energy_radii,
    required_cutout_size,
)
from prose.reference_wcs import WcsVerdict, has_celestial_wcs, verify_reference_wcs
from prose.scripts.solve_wcs_astrometry import logger as _wcs_logger
from prose.scripts.solve_wcs_astrometry import inject_wcs_into_file, load_wcs_fits
from prose.target_epoch import (
    gaia_epochs,
    TARGET_GAIA_MATCH_ARCSEC,
    gaia_target_row,
    normalize_gaia_columns,
    propagate_linear,
    select_gaia_target,
)
from prose.scripts.calibration_fallback import count_outdated_calibrated_frames
from prose.utils import (
    LCO_SITES,
    PIXSCALES,
    _FILTER_ALIASES,
    easy_median,
    frames_from_obslog,
    gaia_query,
    get_frame_saturation,
    get_simbad_data,
    simbad_coords as simbad_sky_coords,
    header_jd,
    pixel_unit,
    read_filename_per_band,
    z_scale,
)
from prose import cross_band
from prose.gaia_cache import cached_gaia_cone, cached_legacy_gaia_cone, gaia_cone

# --------------------------- constants / defaults ---------------------------
# ignore if using BANZAI-reduced fits files
CAL_OBJECT_MAP = {"bias": "BIAS", "dark": "DARK", "flat": "FLAT"}

# Fallback observatory site (astropy EarthLocation site registry name) for
# instruments whose headers lack an LCO ``SITE`` keyword. Used for BJD-TDB
# barycentric correction when no site can be read from the header.
INSTRUMENT_SITES: dict[str, str] = {
    "muscat": "OAO",  # Okayama Astrophysical Observatory, Japan
    "muscat2": "teide",  # Teide Observatory (TCS 1.52m), Tenerife
}

INSTRUMENT_MAP: dict[tuple[str, str], str] = {
    ("ep06", "coj2m002"): "muscat4",
    ("ep07", "coj2m002"): "muscat4",
    ("ep08", "coj2m002"): "muscat4",
    ("ep09", "coj2m002"): "muscat4",
    ("ep04", "coj2m002"): "muscat3",  # g
    ("ep02", "coj2m002"): "muscat3",  # r
    ("ep03", "coj2m002"): "muscat3",  # i
    ("ep05", "coj2m002"): "muscat3",  # z
}

# Instrument-specific filter alias maps (INSTRUME header keyword -> canonical band name)
INSTRUMENT_FILTER_ALIASES: dict[str, dict[str, str]] = {
    "muscat": {"g": "gp", "r": "rp", "z_s": "zs"},  # only 3 bands, no i
    "muscat2": {
        "g": "gp",
        "r": "rp",
        "i": "ip",
        "z_s": "zs",
    },  # standardized to p names
}

DEFAULT_BROAD_BANDS = ["gp", "rp", "ip", "zs"]
DEFAULT_NARROW_BANDS = ["g_narrow", "Na_D", "i_narrow", "z_narrow"]
DEFAULT_BANDS = DEFAULT_BROAD_BANDS
# Canonical wavelength order for any multi-axis figure that loops over bands, so
# every plot lays bands out consistently regardless of processing order
# (band_results is keyed by reduction order: reference band first) or user
# --bands order. Unknown bands sort stably after the known ones.
BAND_PLOT_ORDER = DEFAULT_BROAD_BANDS + DEFAULT_NARROW_BANDS
DEFAULT_GIF_STRIDE = 10
TEST_RUN_FRAMES = 10  # frames per band used by --test_run
FPS = 5
GIF_MAX_PX = 512  # max GIF frame dimension [pix]; larger frames are downsampled
CURVE_LABEL_PERCENTILE = 99  # stacked-curve label anchor: robust top of each curve
CURVE_LABEL_OFFSET_PT = 2  # gap between curve top and its label [pt]
CURVE_LABEL_HEADROOM_FRAC = 0.06  # y-range fraction reserved above top label

# reference-image / detection defaults (mirror the template notebook)
MAX_NUM_STARS = 20  # nth brightest stars to keep
# Exit code when some, but not all, bands were reduced. 1 means nothing was
# reduced (or bad input) and 2 is argparse's usage error.
EXIT_PARTIAL_FAILURE = 3
# Short per-band failure reasons for the final status line, which muscat-db
# shows as the job's error (clipped at 200 characters).
TARGET_NOT_LOCATED_REASON = "target not located, set --tID"
DETECT_NUM_STARS_FACTOR = 1.5  # detect more stars initially to capture faint targets
# starting cutout size of detected stars [pix]; grown with the reference FWHM
# unless --cutout_size is given (see adapt_cutout_size)
CUTOUT_SIZE = MIN_CUTOUT_SIZE
MAX_CUTOUT_ITERATIONS = 4  # re-cut/re-fit rounds while the stamp grows
# A width that fits the starting cutout is checked once in a cutout this large
# before it is accepted: a defocused ring wider than the starting cutout can fit
# as a narrow core that asks for the starting size again (KELT-9 z, #148).
CUTOUT_PROBE_SIZE = 3 * CUTOUT_SIZE

# Number of a non-reference band's own frames to align onto the shared
# reference grid and median-combine into its display reference (the
# _ref/_apertures/_cutouts/_stacks plots). More frames give a higher-SNR stack
# at the cost of one extra source detection + warp per frame; 1 uses a single
# representative frame. Env override for host tuning without a CLI change.
DISPLAY_STACK_NFRAMES = int(os.environ.get("MUSCAT_DISPLAY_STACK_NFRAMES", "15"))

# reference-frame quality pre-check (--ref_select quality)
# BANZAI-pipeline instruments whose headers already carry a per-frame FWHM
# estimate and other quality keywords. muscat/muscat2 are raw and never
# touched by BANZAI -- verified absent on real /data/MuSCAT and
# /data/MuSCAT2 headers -- so they skip the header-triage tier and go
# straight to pixel-based validation.
# Verified against real archive FITS headers: muscat3, muscat4, sinistro,
# sbig, qhy600 (the last confirmed via a real coj0m416-sq36-20260804-0098-e91
# archive frame -- L1FWHM present, RLEVEL 91).
BANZAI_QUALITY_INSTRUMENTS = frozenset(
    {"muscat3", "muscat4", "sinistro", "sbig", "qhy600"}
)

# LCO instruments deployed across multiple sites/telescope units, needing
# --site/--telescope disambiguation (unlike the single-site muscat/muscat2/
# muscat3/muscat4). sinistro: lsc/cpt/coj/tfn/elp (no unit at ogg). sbig/
# qhy600 (0.4m network): all 6 LCO sites, confirmed via LCO's public site
# list (https://lco.global/observatory/sites/) and, for qhy600, its live
# configdb (https://observe.lco.global/api/instruments/0M4-SCICAM-QHY600/).
MULTISITE_INSTRUMENTS = frozenset({"sinistro", "sbig", "qhy600"})
MULTISITE_SITES: dict[str, tuple[str, ...]] = {
    "sinistro": ("lsc", "cpt", "coj", "tfn", "elp"),
    "sbig": ("lsc", "cpt", "coj", "tfn", "elp", "ogg"),
    "qhy600": ("lsc", "cpt", "coj", "tfn", "elp", "ogg"),
}

# Instruments with multiple readout/config modes needing --mode
# disambiguation. sbig is deliberately absent: real archive headers show a
# single CONFMODE="default" value, no known multi-mode need. qhy600's
# "central30x30" is confirmed verbatim on a real archived header
# (coj0m416-sq36-20260804-0098-e91, CONFMODE=central30x30, 2400x2400 px @
# 0.74"/px); "full_frame" is not yet confirmed against a real frame in
# that mode, but is the LCO configdb's own code for it.
MULTISITE_MODES: dict[str, tuple[str, ...]] = {
    "sinistro": ("central_2k_2x2", "full_frame"),
    "qhy600": ("central30x30", "full_frame"),
}

# header key -> canonical name used throughout header_triage(). Hardcoded
# here rather than sourced from the .telescope config's keyword_fwhm/
# keyword_seeing fields: that config is never read anywhere else in this
# file and its defaults ("FWHM"/"SEEING") don't match the real BANZAI names.
REF_QUALITY_HEADER_KEYS: dict[str, str] = {
    "fwhm": "L1FWHM",  # arcsec, BANZAI's own per-frame FWHM estimate
    "airmass": "AIRMASS",
    "focus": "FOCPOSN",  # focuser position; scored as deviation from the run's median
    "humidity": "WMSHUMID",  # weather-station humidity %, cloud/transparency proxy
    "background": "L1MEAN",  # BANZAI sky-level estimate [native pixel units]
    "saturate": "SATURATE",  # this frame's limit [native pixel units]
}
REF_SELECT_DEFAULT_TOP_K = 5
REF_PERSISTENCE_FRACTION = 0.6
REF_PERSISTENCE_MATCH_TOLERANCE_PIX = 5.0

# Hard-reject thresholds: generous absolute sanity bounds for physically
# broken frames only. Ranking (not filtering) handles the rest via per-run
# z-scores, so a legitimately hard night (e.g. high airmass throughout) never
# empties the candidate pool -- see header_triage()'s fallback.
REF_HARD_REJECT_MAX_AIRMASS = 3.5
REF_HARD_REJECT_MAX_HUMIDITY = 95.0
REF_HARD_REJECT_BKG_SATURATE_FRAC = 0.9

# Composite header score weights (header_triage()); FWHM dominates.
_HEADER_SCORE_WEIGHTS = {
    "fwhm": 0.6,
    "airmass": 0.15,
    "focus": 0.1,
    "humidity": 0.1,
    "background": 0.05,
}
CCD_TRIM_SIZE_YX = (0, 0)  # trim image edges [pix]
MIN_STAR_AREA = 20  # min detected-source area [pix]
MIN_AXIS_RATIO = 0.0  # min minor/major axis ratio of detections (0 = off)
MIN_AREA_SIGMA = 0.0  # sigma below the area-peak relation to reject (0 = off)
AXIS_RATIO_LOG_MAX = 5  # brightest axis-ratio rejections listed in the log
MIN_STAR_SEPARATION = 10  # min separation between sources [pix]
ALIGN_DISCARD_TOLERANCE = 0.4  # cross-filter alignments can share <50% top sources
FRAME_LOSS_WARN_FRACTION = 0.1  # warn when more frames than this are discarded
# Close-companion exclusion for the comparison-star pool. The auto threshold is
# conservative: keep detection deblending at 10 px, then reject candidate comps
# that still have a nearby detected/Gaia neighbour inside max(2 x FWHM, 3").
AVOID_NEARBY_STAR_AUTO = "auto"
AVOID_NEARBY_STAR_AUTO_FWHM = 2.0
AVOID_NEARBY_STAR_AUTO_MIN_ARCSEC = 3.0
AVOID_NEARBY_STAR_MATCH_ARCSEC = 1.5
# Exclude detected stars whose centroid is within this many pixels of any CCD
# edge from the comparison-star pool (the target is never excluded). ``None``
# means auto: half the cutout size, so the PSF cutout box stays fully on-chip.
# 0 disables edge exclusion.
EDGE_MARGIN_PIX = None
CENTROID_METHOD = "auto"

# Color scheme for plots. These constants reflect the default ``Greys`` cmap
# rendering, so downstream callers/tests can compare against the public values.
COLOR_TARGET = "crimson"  # distinct, visible on all grey levels
COLOR_APERTURE = "gold"  # complementary to target, high contrast
COLOR_SKY_ANNULUS = "yellow"  # visible on both dark and light sky
COLOR_SIMBAD_DEFAULT = "teal"  # works on dark image backgrounds
COLOR_SIMBAD_ECLBIN = "orange"  # warmer, more visible than default markers
COLOR_SOURCES = "lime"  # pops against dark source regions
COLOR_GAIA = "cyan"  # Gaia "+" markers, and the nearest-neighbour line in _stacks
COLOR_ENCLOSED_FLUX = "sienna"  # _stacks growth curve; no band or overlay uses it

# SIMBAD OTYPE substrings to highlight; all flagged types use the eclbin color.
_SIMBAD_FLAG_TYPES = {
    "eclbin": "simbad_eclbin",
    "eclipsing binary": "simbad_eclbin",
    "sb*": "simbad_eclbin",
}

_DARK_COLORS = {  # for light background
    "target": COLOR_TARGET,
    "aperture": COLOR_APERTURE,
    "sky_annulus": COLOR_SKY_ANNULUS,
    "simbad_default": COLOR_SIMBAD_DEFAULT,
    "simbad_eclbin": COLOR_SIMBAD_ECLBIN,
    "sources": COLOR_SOURCES,
}
_BRIGHT_COLORS = {  # for dark background
    "target": COLOR_TARGET,
    "aperture": "darkgreen",
    "sky_annulus": "darkmagenta",
    "simbad_default": COLOR_SIMBAD_DEFAULT,
    "simbad_eclbin": COLOR_SIMBAD_ECLBIN,
    "sources": "yellow",
}


def get_plot_colors(cmap: str = "Greys") -> dict:
    return dict(_BRIGHT_COLORS if not cmap.endswith("_r") else _DARK_COLORS)


# Gaia aperture-radii / sky-annulus heuristic
APER_STEP_PIX = 2  # spacing of aperture radii [pix]
# Automatic apertures run from r90 to APER_MAX_R99 x r99, the radii enclosing
# 90% / 99% of the reference ePSF light (psf_extent.enclosed_energy_radii).
APER_MAX_R99 = 2.0
# separation between the largest automatic aperture and the inner sky annulus:
# ANNULUS_GAP_R99 x r99, never below ANNULUS_GAP_PIX [pix]
ANNULUS_GAP_PIX = 10.0
ANNULUS_GAP_R99 = 0.5
SKY_AREA_RATIO = 5.0  # automatic sky-annulus area / largest-aperture area
MIN_ANNULUS_WIDTH_PIX = 10.0  # narrowest automatic sky annulus [pix]
CONTAM_DMAG = 2.5  # neighbour contaminates if Gmag - target < this (>=10% target flux)
CONTAM_MARGIN_PIX = 2  # keep annulus/aperture this far inside a contaminant [pix]
GAIA_CUTOUT = (200, 200)  # cutout around target for the Gaia query [pix]

# differential-photometry cleaning — None means the axis is not clipped
SIGMA_BKG = None
SIGMA_FWHM = None
SIGMA_DX = None
SIGMA_DY = None
# flux-cleaning — None disables; otherwise a polynomial is fitted to the raw
# target flux time series and residuals are sigma clipped (see Fluxes.sigma_clip_flux_poly)
SIGMA_FLUX = None
# A comparison candidate missing in more than this fraction of frames is
# excluded instead of imputed (#55 A3).
MAX_COMPARISON_MISSING_FRACTION = 0.10
# A comparison reaching the saturation limit in more than this fraction of
# frames (and in more than one frame) is excluded from the ensemble (#55 A10).
MAX_SATURATED_FRAME_FRACTION = 0.02
POLY_DEG = 2
BIN_SIZE_DAYS = 10 / 60 / 24  # 10-minute bins for plots

# Maximum pixel distance for cross-matching sources between bands.  When
# --ref_band is set, all bands are aligned to the same reference frame so the
# same physical star appears at nearly the same pixel position in every band.
# A tolerance of 5 px comfortably covers residual alignment offsets while
# avoiding spurious matches in crowded fields.
_CROSSMATCH_TOLERANCE_PX = 5.0
_TARGET_PIXEL_INFERENCE_TOLERANCE_PX = 25.0

# GJD->BJD sanity bound (light travel time should be well under this)
MAX_TIME_OFFSET_MIN = 2 * 8.4

# JD = MJD + this offset. Some instruments (e.g. MuSCAT2/TCS, keyword MJD-STRT)
# report their time axis in MJD; prose flags this via Telescope.jd_scale == "mjd".
MJD_TO_JD = 2_400_000.5

# Header keywords that can carry the observation time, in order of preference.
# The convention varies by instrument and epoch (e.g. MuSCAT2/TCS reports
# ``MJD-STRT`` with only a date-only ``DATE-OBS``), so a date derived from these
# numeric keys is more robust than trusting ``DATE-OBS`` alone. This is the
# single source of truth reused by ``check_header_time`` and ``date_from_header``.
TIME_KEYS: tuple[str, ...] = ("MJD-STRT", "MJD-OBS", "JD", "JD-STRT", "BJD")

# Band color map. Keyed by the full band token so Sloan broadband,
# narrow-band, and Johnson (B/V/R) filters each get a distinct color instead of
# collapsing onto the leading-letter color (which left B/V/R all black and every
# *_narrow sharing its broadband sibling's color).
BAND_COLORS = {
    # Sloan broadband
    "gp": "blue",
    "rp": "green",
    "ip": "orange",
    "zs": "red",
    # narrow-band (distinct from their broadband siblings)
    "g_narrow": "teal",
    "r_narrow": "olive",
    "i_narrow": "gold",
    "z_narrow": "maroon",
    "g_wide": "navy",
    "Na_D": "magenta",
    # Johnson
    "B": "cyan",
    "V": "purple",
    "R": "brown",
}

# Fallback for unmapped tokens: color by the leading Sloan letter, else black.
_BROADBAND_FALLBACK = {"g": "blue", "r": "green", "i": "orange", "z": "red"}


def band_color(band: str) -> str:
    if band in BAND_COLORS:
        return BAND_COLORS[band]
    return _BROADBAND_FALLBACK.get((band[:1] or "").lower(), "k")


def sort_bands_canonical(bands) -> list[str]:
    """Order bands by canonical wavelength (see ``BAND_PLOT_ORDER``).

    Used by every multi-axis figure that loops over bands so axes are laid out
    consistently (gp, rp, ip, zs, then g_narrow, Na_D, i_narrow, z_narrow)
    regardless of reduction or ``--bands`` order. Bands not in the canonical
    list keep their input relative order after the known ones (stable sort).
    """
    rank = {band: i for i, band in enumerate(BAND_PLOT_ORDER)}
    return sorted(bands, key=lambda band: rank.get(band, len(rank)))


logger = logging.getLogger("prose_run_photometry")


def log_exception(exc_type, exc_value, exc_traceback):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
    sys.__excepthook__(exc_type, exc_value, exc_traceback)


sys.excepthook = log_exception


# ------------------------------- helpers -------------------------------


def setup_logger(outdir: Path, verbose: bool = False) -> Path:
    """Configure logging. The file always records INFO; the console shows
    INFO only when ``verbose`` is set, otherwise WARNING and above.
    """
    logger.setLevel(logging.INFO)
    log_path = outdir / f"{datetime.now().isoformat()}.log"
    fmt = logging.Formatter(
        "%(asctime)s - %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.INFO)
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO if verbose else logging.WARNING)

    for handler in (file_handler, stream_handler):
        handler.setFormatter(fmt)
        logger.addHandler(handler)

    # --- startup banner (always first entry in the log) ---
    separator = "=" * 60
    now_utc = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    logger.info(separator)
    logger.info(f"prose v{_PROSE_VERSION}  |  {now_utc}")
    logger.info("command: photometry (run_photometry)")
    logger.info(separator)
    # --- end banner ---

    logger.info(f"log file: {log_path}")
    return log_path


# Instruments whose headers carry no saturation keyword but whose .telescope
# file states a real per-instrument limit (ADU): MuSCAT 55000, MuSCAT2 62000.
TELESCOPE_FILE_SATURATION_INSTRUMENTS = ("muscat", "muscat2")


def resolve_saturation(header, instrument: str, telescope) -> tuple[float | None, str]:
    """Saturation limit for a frame, and where it came from.

    LCO headers are read via :func:`get_frame_saturation`. MuSCAT and
    MuSCAT2 headers have no gain/saturation keywords, so they fall back to the
    matched ``.telescope`` file's ``saturation``. The fallback is limited to
    those instruments and to a telescope actually matched for them: an
    unmatched camera gets ``Telescope``'s generic 55000 default, which is not a
    measured limit. Returns ``(None, "unknown")`` when neither applies.
    """
    try:
        return get_frame_saturation(header), "header"
    except Exception:  # noqa: BLE001 - non-LCO headers lack TELID/SATURATE
        pass
    name = str(getattr(telescope, "name", "") or "").lower()
    if (
        instrument in TELESCOPE_FILE_SATURATION_INSTRUMENTS
        and not getattr(telescope, "_default", True)
        and name.split("_")[0] == instrument
        and getattr(telescope, "saturation", None) is not None
    ):
        return float(telescope.saturation), f"{telescope.name} telescope file"
    return None, "unknown"


PIXSCALE_GUESS_ARCSEC = 0.267  # MuSCAT3/4 value; used only when nothing is known


def resolve_pixel_scale(header, pix_key: str) -> tuple[float, str]:
    """Pixel scale [arcsec/px] and where it came from.

    Header ``PIXSCALE``, then the instrument table, then
    ``PIXSCALE_GUESS_ARCSEC`` (reported as a guess so the caller can warn).
    """
    try:
        value = float(header.get("PIXSCALE"))
        if np.isfinite(value) and value > 0:
            return value, "header PIXSCALE"
    except (TypeError, ValueError):
        pass
    if pix_key in PIXSCALES:
        return float(PIXSCALES[pix_key]), f"instrument table ({pix_key})"
    return PIXSCALE_GUESS_ARCSEC, "guess (MuSCAT3/4 value)"


def _noise_param_source(header, keyword: str | None, value, telescope) -> str:
    """Where a gain/read-noise value used for ``Err`` came from."""
    if keyword:
        try:
            if float(header.get(keyword)) == float(value):
                return f"header {keyword}"
        except (TypeError, ValueError):
            pass
    if not getattr(telescope, "_default", True):
        return f"{getattr(telescope, 'name', '?')} telescope file"
    return "generic default, not measured"


def _log_noise_model(image, label: str) -> None:
    """Log the gain and read noise behind the ``Err`` column (#55 A11).

    Warns when either is a generic default rather than a header or telescope
    file value, since ``Err`` then scales with an unmeasured number.
    """
    telescope = image.telescope
    gain_source = _noise_param_source(
        image.header, getattr(telescope, "keyword_gain", None), image.gain, telescope
    )
    read_noise_source = _noise_param_source(
        image.header,
        getattr(telescope, "keyword_read_noise", None),
        image.read_noise,
        telescope,
    )
    message = (
        f"{label}: Err noise model gain={float(image.gain):g} "
        f"e-/{pixel_unit(image.header)} ({gain_source}), "
        f"read_noise={float(image.read_noise):g} e- ({read_noise_source})"
    )
    if "not measured" in gain_source + read_noise_source:
        logger.warning(message)
    else:
        logger.info(message)


def get_instrument(header) -> str:
    """Derive a short instrument label from a FITS header."""
    instrume = str(header.get("INSTRUME", "")).lower()
    if instrume in ("muscat", "muscat2"):
        return instrume
    telid = str(header.get("TELID", "")).lower()
    site = str(header.get("SITEID", "")).lower()
    if telid == "2m0a":
        return "muscat4" if site == "coj" else "muscat3"
    if telid == "1m0a":
        return "sinistro"
    if telid.startswith("0m4"):
        # LCO 0.4m network. Camera generation is disambiguated by the
        # INSTRUME unit code, not TELID (both SBIG-STL6303 and the QHY600 +
        # DeltaRho 350 upgrade share the "0m4x" telescope class). Verified
        # against real archive headers: every SBIG unit reports an INSTRUME
        # code prefixed "kb" (e.g. kb23, kb27, kb82, kb95, kb99); every
        # QHY600 unit reports one prefixed "sq" (e.g. sq30-33, sq36, sq38,
        # sq40, sq41, sq46 -- confirmed across coj/elp/ogg/tfn archive
        # frames from 2026-08).
        if instrume.startswith("kb"):
            return "sbig"
        if instrume.startswith("sq"):
            return "qhy600"
    return "unknown"


def _resolve_band(raw_filter: str, instrument: str, bands: list[str]) -> str | None:
    """Map raw filter value to canonical band name.

    Resolution chain: instrument-specific aliases -> global :data:`_FILTER_ALIASES`
    -> raw value.  Returns the band name if it is present in *bands*, else None.
    """
    aliases = INSTRUMENT_FILTER_ALIASES.get(instrument)
    if aliases:
        band = aliases.get(raw_filter)
        if band is not None and band in bands:
            return band
    band = _FILTER_ALIASES.get(raw_filter)
    if band is not None and band in bands:
        return band
    if raw_filter in bands:
        return raw_filter
    return None


def _date_from_time_keys(header) -> str:
    """Derive YYMMDD from the canonical numeric time keywords (:data:`TIME_KEYS`).

    Fallback for when the calendar-date keywords (``DAY-OBS``/``DATE-OBS``) are
    absent -- they can be missing on some epochs or stripped by upstream
    processing (e.g. WCS injection), whereas ``MJD-STRT`` survives. ``MJD-``
    keywords are shifted to JD before conversion. Returns ``""`` if no usable
    time keyword is found.
    """
    for key in TIME_KEYS:
        if key not in header:
            continue
        try:
            value = float(header[key])
        except (TypeError, ValueError):
            continue
        jd = value + MJD_TO_JD if key.upper().startswith("MJD") else value
        try:
            return Time(jd, format="jd").datetime.strftime("%y%m%d")
        except (ValueError, OverflowError):
            continue
    return ""


def date_from_header(header) -> str:
    """Return YYMMDD for output-file naming, robust to header convention drift.

    Prefers the calendar-date keywords (``DAY-OBS`` then ``DATE-OBS``), handling
    both compact LCO-style values (``20250416``) and dashed values that may be
    non-zero-padded and carry a time component (e.g. MuSCAT2 ``2020-3-5`` ->
    ``200305``). When neither is usable, falls back to the canonical numeric
    time keywords (:data:`TIME_KEYS`, e.g. MuSCAT2's ``MJD-STRT``) -- see
    ``check_header_time`` for why ``DATE-OBS`` alone is unreliable.
    """
    raw = str(header.get("DAY-OBS", header.get("DATE-OBS", ""))).strip()
    # keep only the date portion if a time is appended (T or whitespace separated)
    date_part = raw.replace("T", " ").split()[0] if raw else ""
    if date_part:
        if "-" in date_part:
            try:
                year, month, day = (int(p) for p in date_part.split("-")[:3])
                return f"{year % 100:02d}{month:02d}{day:02d}"
            except ValueError:
                return date_part.replace("-", "")[2:]
        return date_part[2:]
    return _date_from_time_keys(header)


def _telescope_stem_token(telescope: str) -> str:
    """Compact filename token for a TELESCOP header value, e.g. '1m0-05' -> 'tel05'."""
    raw = str(telescope).strip().lower()
    if not raw:
        return ""
    tail = raw.rsplit("-", 1)[-1]
    tail = re.sub(r"[^0-9a-z]", "", tail)
    return f"tel{tail}" if tail else ""


def build_stem(
    target: str,
    inst: str,
    date: str,
    band: str | None = None,
    site: str | None = None,
    confmode: str | None = None,
    telescope: str | None = None,
) -> str:
    target = target.replace(" ", "")
    inst_lower = inst.lower()
    suffix = ""
    if inst_lower in MULTISITE_INSTRUMENTS and confmode:
        confmode_str = str(confmode).lower()
        if "full" in confmode_str:
            suffix = "_full"

    tokens = [target, inst]
    if inst_lower in MULTISITE_INSTRUMENTS:
        if site:
            site_str = site.lower()
            if site_str in MULTISITE_SITES.get(inst_lower, ()):
                tokens.append(site_str)
        if telescope:
            tel_token = _telescope_stem_token(telescope)
            if tel_token:
                tokens.append(tel_token)
    if band is not None:
        tokens.append(band)
    tokens.append(date)
    return "_".join(tokens) + suffix


def build_summary_stem(
    target: str,
    inst: str,
    date: str,
    bands: Iterable[str],
    site: str | None = None,
    confmode: str | None = None,
    telescope: str | None = None,
) -> str:
    """Build a summary-product stem scoped to the exact reduced band set."""
    band_token = "_".join(str(b).strip() for b in bands if str(b).strip())
    if not band_token:
        return build_stem(
            target, inst, date, site=site, confmode=confmode, telescope=telescope
        )
    return build_stem(
        target,
        inst,
        date,
        band_token,
        site=site,
        confmode=confmode,
        telescope=telescope,
    )


def _savefig(fig, path: Path) -> None:
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"wrote {path}")


def parse_aper_grid(s: str) -> np.ndarray:
    """Parse ``"MIN,MAX,DR"`` into an aperture-radii grid (inclusive of MAX).

    Example: ``"10,20,2" -> [10, 12, 14, 16, 18, 20]``.
    """
    try:
        lo, hi, dr = (float(x) for x in s.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--aper_radii expects 'MIN,MAX,DR', got {s!r}"
        ) from exc
    if dr <= 0:
        raise argparse.ArgumentTypeError(f"--aper_radii step DR must be > 0, got {dr}")
    if hi < lo:
        raise argparse.ArgumentTypeError(
            f"--aper_radii MAX ({hi}) must be >= MIN ({lo})"
        )
    n = int(round((hi - lo) / dr))  # inclusive endpoint
    return lo + dr * np.arange(n + 1)


def parse_unit_interval(s: str) -> float:
    """Parse a float in ``[0, 1]`` (``--min_axis_ratio``)."""
    try:
        value = float(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {s!r}") from exc
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {s!r}")
    return value


def parse_nonnegative(s: str) -> float:
    """Parse a finite float >= 0 (``--min_area_sigma``)."""
    try:
        value = float(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {s!r}") from exc
    if not (np.isfinite(value) and value >= 0):
        raise argparse.ArgumentTypeError(f"must be finite and >= 0, got {s!r}")
    return value


def parse_pair(s: str) -> tuple[float, float]:
    """Parse ``"RIN,ROUT"`` into a validated ``(rin, rout)`` tuple."""
    try:
        rin, rout = (float(x) for x in s.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--annulus expects 'RIN,ROUT', got {s!r}"
        ) from exc
    if rout <= rin:
        raise argparse.ArgumentTypeError(
            f"--annulus ROUT ({rout}) must be > RIN ({rin})"
        )
    return rin, rout


def parse_gap(s: str) -> float:
    """Parse a finite, non-negative aperture-to-annulus separation in pixels."""
    try:
        gap = float(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--annulus_gap expects a number, got {s!r}"
        ) from exc
    if not np.isfinite(gap) or gap < 0:
        raise argparse.ArgumentTypeError(
            f"--annulus_gap must be finite and >= 0, got {s!r}"
        )
    return gap


def parse_trim(s: str) -> tuple[int, int]:
    """Parse ``"Y,X"`` into a validated ``(y, x)`` trim tuple."""
    try:
        y, x = (int(v) for v in s.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--ccd_trim expects 'Y,X', got {s!r}"
        ) from exc
    if y < 0 or x < 0:
        raise argparse.ArgumentTypeError(f"--ccd_trim values must be >= 0, got {s!r}")
    return y, x


def parse_avoid_nearby_star(s: str) -> float | str:
    """Parse ``--avoid_nearby_star`` into an arcsec value or ``"auto"``."""
    s = str(s).strip().lower()
    if s in ("", AVOID_NEARBY_STAR_AUTO):
        return AVOID_NEARBY_STAR_AUTO
    try:
        value = float(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--avoid_nearby_star expects a positive arcsec value or 'auto', got {s!r}"
        ) from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(
            f"--avoid_nearby_star must be > 0 arcsec, got {value}"
        )
    return value


def parse_source_index(s: str) -> int:
    """Parse a zero-based source index (``--tID``, ``--cID``, ``--avoid_cids``).

    Rejects negative values: Python would index them from the end of the
    source list and silently pick another star (#55 A11).
    """
    try:
        value = int(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"source index must be an integer, got {s!r}"
        ) from exc
    if value < 0:
        raise argparse.ArgumentTypeError(
            f"source index must be >= 0 (zero-based), got {value}"
        )
    return value


def _zscale(data: np.ndarray) -> np.ndarray:
    """Return z-scaled image data clipped to the display interval [0, 1]."""
    scaled = np.asarray(z_scale(data), dtype=float)
    return np.clip(np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def aper_radii_pix(r: dict):
    """Aperture radii / annulus in pixels for plotting.

    When the reduction used ``--aper_unit fwhm`` (``r["scale"]`` is True) the
    stored radii are FWHM multiples; multiply by the reference FWHM to draw
    them in pixel coordinates.
    """
    radii = np.asarray(r["aper_radii"], dtype=float)
    rin, rout = float(r["rin"]), float(r["rout"])
    if r.get("scale"):
        fwhm = float(r["ref"].fwhm)
        return radii * fwhm, rin * fwhm, rout * fwhm
    return radii, rin, rout


def _format_pix_value(value: float) -> str:
    value = float(value)
    if np.isclose(value, round(value), rtol=0.0, atol=1e-6):
        return str(int(round(value)))
    return f"{value:.0f}"


def aperture_geometry_title(radii_pix, rin_pix: float, rout_pix: float) -> str:
    radii = np.asarray(radii_pix, dtype=float)
    rmin = radii[0] if len(radii) else np.nan
    rmax = radii[-1] if len(radii) else np.nan
    dr = np.median(np.diff(radii)) if len(radii) > 1 else 0.0
    return (
        "apertures: "
        f"r=({_format_pix_value(rmin)}, {_format_pix_value(rmax)}) "
        f"dr={_format_pix_value(dr)}; "
        f"annuli=({_format_pix_value(rin_pix)}, {_format_pix_value(rout_pix)}) pix"
    )


def _float_or_nan(value) -> float:
    try:
        return float(value) if value is not None else float("nan")
    except (ValueError, TypeError):
        return float("nan")


def _header_float(header, key: str) -> float:
    return _float_or_nan(header.get(key))


def _header_airmass(header, keyword: str) -> float:
    """Airmass from a header keyword, guarding against telemetry dropouts.

    Some frames record a blank/zero pointing (e.g. SECZ=0, RA/DEC empty) when the
    telescope control system briefly loses tracking. Airmass is physically >= 1,
    so any non-finite or sub-unity value is treated as missing (NaN) rather than
    entering the design matrix as a spurious airmass=0 outlier.
    """
    value = _header_float(header, keyword)
    return value if np.isfinite(value) and value >= 1.0 else float("nan")


def ref_header_desc(ref, label: str, details: list[str] | None = None) -> str:
    airmass_keyword = (
        getattr(getattr(ref, "telescope", None), "keyword_airmass", "AIRMASS")
        or "AIRMASS"
    )
    focus = _header_float(ref.header, "FOCPOSN")
    z = _header_airmass(ref.header, airmass_keyword)
    exptime = _header_float(ref.header, "EXPTIME")

    focus_str = f"{focus:.1f}" if not np.isnan(focus) else "nan"
    z_str = f"{z:.1f}" if not np.isnan(z) else "nan"
    exptime_str = f"{exptime:.0f}" if not np.isnan(exptime) else "nan"

    parts = list(details or [])
    parts.extend([f"focus={focus_str}", f"airmass={z_str}", f"exptime={exptime_str}s"])
    return f"{label} ({' '.join(parts)})"


class MeasurePeaks(blocks.Peaks):
    """Pipeline peak block: :class:`prose.blocks.Peaks` with a required radius.

    The pipeline passes its largest photometric aperture radius (FWHM units
    when ``scale`` is True), so the bright ring of a defocused star is always
    included while neighbours outside the aperture are not (issue #53).
    """

    def __init__(self, radius: float, scale: bool = False, name=None):
        super().__init__(radius=radius, scale=scale, name=name)


class FilterPointSources(Block):
    """Filter image sources to keep only PointSource instances."""

    def __init__(self, name=None):
        super().__init__(name=name)

    def run(self, image):
        sources = image.sources.sources
        mask = np.array([isinstance(s, PointSource) for s in sources])
        filtered = [s for s, keep in zip(sources, mask) if keep]
        for i, s in enumerate(filtered):
            s.i = i
        image.sources = Sources(filtered, type="PointSource")


class MaskBadPixels(Block):
    """Mask bad pixels in image data using a bad pixel map.

    Bad pixels are marked as NaN and explicitly masked by aperture photometry.
    Partial sums are retained for diagnostics, but apertures touching invalid
    pixels are flagged and rejected by GetFluxes; missing stellar flux cannot
    be recovered by simply ignoring a pixel.
    """

    def __init__(self, bad_pixel_map: np.ndarray | None = None, name=None):
        super().__init__(name=name)
        self.bad_pixel_map = bad_pixel_map

    def run(self, image):
        if self.bad_pixel_map is None:
            return

        # Ensure bad pixel map matches image dimensions
        if self.bad_pixel_map.shape != image.data.shape:
            logger.warning(
                f"bad pixel map shape {self.bad_pixel_map.shape} does not match "
                f"image shape {image.data.shape}; skipping bad pixel masking"
            )
            return

        # Mark bad pixels as NaN
        bad_mask = self.bad_pixel_map.astype(bool)
        n_masked = int(np.sum(bad_mask))
        if n_masked > 0:
            image.data[bad_mask] = np.nan
            logger.debug(f"masked {n_masked} bad pixels in {Path(image.path).name}")


class SparseReferenceError(ValueError):
    """A reference catalog cannot support frame registration."""


class RequireAlignmentSources(Block):
    def run(self, image):
        if len(image.sources) < 3:
            raise SparseReferenceError(
                f"Alignment requires at least 3 stars; reference has {len(image.sources)} sources"
            )


class SelectSourceIndices(Block):
    """Keep a stable subset of detected reference sources.

    ``ref_select=quality`` derives these indices by registering the top-K
    candidate catalogs and retaining detections that recur in a majority of
    candidates.  Filtering immediately after detection ensures the ePSF,
    centroiding, aperture geometry, and downstream alignment all use the same
    cosmic-ray-resistant catalog.
    """

    def __init__(self, indices: list[int] | None = None, name=None):
        super().__init__(name=name)
        self.indices = None if indices is None else [int(i) for i in indices]

    def run(self, image):
        if self.indices is None:
            return
        valid = [i for i in self.indices if 0 <= i < len(image.sources)]
        if not valid:
            logger.warning(
                "persistent reference catalog has no valid source indices; "
                "keeping the unfiltered detections"
            )
            return
        image.set("override_ids", valid)
        selected = [image.sources[i] for i in valid]
        for i, source in enumerate(selected):
            source.i = i
        image.sources = Sources(selected, type="PointSource")


# --------------------------- reference building ---------------------------


def _log_axis_ratio_rejections(image, min_axis_ratio: float, label: str) -> None:
    """Log the elongated detections ``--min_axis_ratio`` removed from ``image``.

    Reads the records ``PointSourceDetection`` stores in
    ``image.computed["axis_ratio_rejected"]``; logs nothing when there are none.
    """
    rejected = image.computed.get("axis_ratio_rejected") or []
    if not rejected:
        return
    brightest = sorted(rejected, key=lambda d: d["peak"], reverse=True)
    details = ", ".join(
        f"({d['x']:.0f}, {d['y']:.0f}) b/a={d['axis_ratio']:.2f} "
        f"peak={d['peak']:.0f} area={d['area']:.0f}"
        for d in brightest[:AXIS_RATIO_LOG_MAX]
    )
    if len(brightest) > AXIS_RATIO_LOG_MAX:
        details += f", and {len(brightest) - AXIS_RATIO_LOG_MAX} more"
    logger.info(
        f"[{label}] min_axis_ratio={min_axis_ratio:g} removed {len(rejected)} "
        f"elongated detection(s) (streaks?): {details}"
    )


def _log_compact_rejections(image, min_area_sigma: float, label: str) -> None:
    """Log the detections ``--min_area_sigma`` removed from ``image`` as too
    compact for their peak (cosmic rays?), from
    ``image.computed["compact_rejected"]``; nothing when there are none."""
    rejected = image.computed.get("compact_rejected") or []
    if not rejected:
        return
    details = ", ".join(
        f"({d['x']:.0f}, {d['y']:.0f}) peak={d['peak']:.0f} area={d['area']:.0f}"
        for d in sorted(rejected, key=lambda d: d["peak"], reverse=True)
    )
    logger.info(
        f"[{label}] min_area_sigma={min_area_sigma:g} removed {len(rejected)} "
        f"detection(s) too compact for their peak (cosmic rays?): {details}"
    )


def _photometry_centroid_block(
    method: str, ref, sample_files=(), alignment_blocks=None
):
    """Centroid block for the per-frame photometry sequence.

    Fix each source's method before workers start, using the reference and
    aligned samples spanning the band (#106).
    """
    if method != "auto":
        return _centroid_block(method)
    classifier = blocks.AdaptiveCentroid()
    chosen = classifier.choose_methods(ref, for_vote=True)
    if chosen is None:
        logger.warning(
            "centroid methods could not be chosen on the reference frame; "
            "deciding per frame"
        )
        return blocks.AdaptiveCentroid()
    use_com = chosen == "com"
    broad = chosen == "broad"
    if len(sample_files):
        align = Sequence(alignment_blocks())
        com_votes = np.zeros(len(chosen), dtype=int)
        seen = np.zeros_like(com_votes)
        for sample in _select_stack_frames(sample_files, 5):
            try:
                align.run(sample, show_progress=False)
                image = align.last_image
                if image.discard or len(image.sources) != len(chosen):
                    continue
                methods = classifier.choose_methods(image, for_vote=True)
                if methods is None:
                    continue
                broad |= methods == "broad"
                seen += (methods == "com") | (methods == "quadratic")
                com_votes += methods == "com"
            except Exception as exc:  # noqa: BLE001 - a rejected sample cannot vote
                logger.warning(f"centroid sample {sample} skipped ({exc})")
        # Preserve a ring seen on the reference. Else require corroboration
        # from two sampled frames when at least two observations are usable.
        use_com |= (seen > 0) & (com_votes >= np.minimum(2, seen))
        broad &= (chosen != "quadratic") & (seen == 0)
    chosen = np.where(use_com | broad, "com", "quadratic")
    n_com = int(np.sum(chosen == "com"))
    logger.info(
        f"centroid method fixed per source from the reference and sampled frames: "
        f"{n_com} COM, {len(chosen) - n_com} quadratic"
    )
    return blocks.AdaptiveCentroid(source_methods=chosen)


def _centroid_block(method: str):
    """Return the configured production centroid block."""
    blocks_by_method = {
        "auto": blocks.AdaptiveCentroid,
        "quad": blocks.CentroidQuadratic,
        "com": blocks.CentroidCOM,
    }
    try:
        return blocks_by_method[method]()
    except KeyError as exc:
        raise ValueError(
            f"unknown centroid method {method!r}; choose auto, quad, or com"
        ) from exc


def reference_sequence(
    ccd_trim_size_yx: tuple[int, int] = CCD_TRIM_SIZE_YX,
    max_num_stars: int = MAX_NUM_STARS,
    min_star_separation: float = MIN_STAR_SEPARATION,
    cutout_size: int = CUTOUT_SIZE,
    min_area: int = MIN_STAR_AREA,
    bad_pixel_map: np.ndarray | None = None,
    centroid_method: str = CENTROID_METHOD,
    source_indices: list[int] | None = None,
    require_alignment: bool = False,
    min_axis_ratio: float = MIN_AXIS_RATIO,
    min_area_sigma: float = MIN_AREA_SIGMA,
) -> Sequence:
    """Calibration sequence run on the per-band reference frame.

    Parameters
    ----------
    bad_pixel_map : np.ndarray, optional
        Boolean array marking bad pixels (True = bad). Applied to reference
        image to mask detector defects before source detection.
    """
    n_detect = max(int(max_num_stars * DETECT_NUM_STARS_FACTOR), max_num_stars + 5)
    return Sequence(
        [
            blocks.Trim(ccd_trim_size_yx),
            MaskBadPixels(bad_pixel_map),
            # blocks.AutoSourceDetection(
            blocks.PointSourceDetection(
                n=n_detect,
                min_area=min_area,
                min_axis_ratio=min_axis_ratio,
                min_area_sigma=min_area_sigma,
                min_separation=min_star_separation,
            ),
            SelectSourceIndices(source_indices),
            *([RequireAlignmentSources()] if require_alignment else []),
            # FilterPointSources(),
            blocks.Cutouts(shape=cutout_size, wcs=True),
            blocks.MedianEPSF(),
            blocks.psf.Gaussian2D(),
            _centroid_block(centroid_method),
            blocks.AperturePhotometry(),
            blocks.AnnulusBackground(),
        ]
    )


# ------------------- reference-frame quality pre-check ---------------------
# Two-tier selection used by --ref_select quality: Tier 1 ranks candidates by
# free header keywords (BANZAI instruments only); Tier 2 pixel-validates only
# the shortlisted top-K by re-running the *same* reference_sequence() defined
# above on each candidate, in parallel. See CLAUDE.md/plan: this must never
# duplicate photometry logic, only reuse it on a handful of candidate frames
# instead of the one frame chosen positionally today.


@dataclass
class FrameHeaderQuality:
    """Tier-1 header-only quality record for one candidate reference frame."""

    path: Path
    values: dict[str, float | None]
    hard_reject: str | None = None
    score: float | None = None


@dataclass
class FramePixelQuality:
    """Tier-2 pixel-based quality record for one candidate reference frame."""

    path: Path
    fwhm: float | None = None
    n_sources: int = 0
    target_matched: bool = False
    target_saturated: bool = False
    target_index: int | None = None
    source_coords: np.ndarray | None = None
    error: str | None = None


def _read_quality_header(path) -> fits.Header:
    """Header read tolerant of ``.fits.fz`` compression.

    Mirrors ``check_header_time._read_header`` exactly; duplicated locally
    (a few lines) rather than imported, since that module already imports
    from this one and importing back would create a circular dependency.
    """
    h = fits.getheader(path, 0)
    if h.get("NAXIS", 0) == 0:
        try:
            h = fits.getheader(path, 1)
        except IndexError:
            pass
    return h


def _apply_jd_exclusion(
    sciences: dict[str, list],
    bands: list[str],
    *,
    after: list[float] | None,
    before: list[float] | None,
) -> tuple[dict[str, list], list[str]]:
    """Drop frames whose header JD falls in a ``--exclude_after_jd``/
    ``--exclude_before_jd`` window (see ``parse_args`` for the pairing rule,
    already validated there). Header-only (``_read_quality_header``, no
    pixel decode), same cost tier as the ``--site``/``--mode``/``--telescope``
    filters this mirrors.

    Returns the narrowed ``sciences`` and the recomputed ``active_bands``
    (empty if every frame across every band was excluded).
    """
    windows: list[tuple[float, float]] = []
    after_only: list[float] = []
    before_only: list[float] = []
    if after is not None and before is not None:
        windows = list(zip(after, before))
    elif after is not None:
        after_only = list(after)
    elif before is not None:
        before_only = list(before)

    def _is_excluded(path) -> bool:
        try:
            jd, _source = header_jd(_read_quality_header(path))
        except Exception as e:
            logger.warning(
                f"--exclude_after_jd/--exclude_before_jd: could not read "
                f"header JD for {Path(path).name}: {e}"
            )
            return False
        if jd is None:
            return False
        if any(lo <= jd <= hi for lo, hi in windows):
            return True
        if after_only and jd > min(after_only):
            return True
        if before_only and jd < max(before_only):
            return True
        return False

    filtered_sciences: dict[str, list] = {}
    n_before = n_after = 0
    for b, fs in sciences.items():
        kept = [f for f in fs if not _is_excluded(f)]
        n_before += len(fs)
        n_after += len(kept)
        if kept:
            filtered_sciences[b] = kept

    n_excluded = n_before - n_after
    logger.info(
        f"--exclude_after_jd/--exclude_before_jd: excluded {n_excluded} "
        f"of {n_before} frame(s)"
    )
    if n_excluded == 0:
        logger.warning(
            "--exclude_after_jd/--exclude_before_jd: excluded 0 frames -- the "
            "given JD window(s) do not overlap any frame's header JD. Double-"
            "check the values against the data (this filter compares against "
            "the raw header JD, not the barycentric-corrected BJD_TDB the "
            "light curve is plotted against)."
        )
    active_bands = [b for b in bands if filtered_sciences.get(b)]
    return filtered_sciences, active_bands


def _frame_header_values(header) -> dict[str, float | None]:
    values: dict[str, float | None] = {}
    for name, key in REF_QUALITY_HEADER_KEYS.items():
        raw = header.get(key)
        try:
            values[name] = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            values[name] = None
    return values


def _hard_reject_reason(values: dict[str, float | None]) -> str | None:
    """Reject only physically-broken frames; ranking handles the rest."""
    airmass = values.get("airmass")
    if airmass is not None and airmass > REF_HARD_REJECT_MAX_AIRMASS:
        return f"airmass {airmass:.2f} > {REF_HARD_REJECT_MAX_AIRMASS}"
    humidity = values.get("humidity")
    if humidity is not None and humidity > REF_HARD_REJECT_MAX_HUMIDITY:
        return f"humidity {humidity:.1f} > {REF_HARD_REJECT_MAX_HUMIDITY}"
    bkg, sat = values.get("background"), values.get("saturate")
    if bkg is not None and sat is not None and sat > 0:
        if bkg >= REF_HARD_REJECT_BKG_SATURATE_FRAC * sat:
            return (
                f"background {bkg:.0f} >= "
                f"{REF_HARD_REJECT_BKG_SATURATE_FRAC:.0%} of saturation ({sat:.0f})"
            )
    return None


def _zscore(values: list[float | None]) -> list[float | None]:
    """Per-run z-score; ``None`` stays ``None`` (a missing field is excluded
    from that frame's score, not a disqualifier -- see plan correctness
    note 1c)."""
    finite = [v for v in values if v is not None and np.isfinite(v)]
    if len(finite) < 2:
        return [0.0 if v is not None else None for v in values]
    mean, std = float(np.mean(finite)), float(np.std(finite))
    if std == 0:
        return [0.0 if v is not None else None for v in values]
    return [((v - mean) / std) if v is not None else None for v in values]


def header_triage(
    band_files: list, top_k: int = REF_SELECT_DEFAULT_TOP_K
) -> tuple[list[int], list[FrameHeaderQuality]]:
    """Tier 1: rank candidate reference frames via header-only quality
    keywords (BANZAI instruments only -- see :data:`BANZAI_QUALITY_INSTRUMENTS`).

    One ``fits.getheader()`` per frame -- sub-second even for hundreds of
    frames, no pixel decode.

    Returns
    -------
    (candidate_indices, records) : the indices (into ``band_files``) of the
        top-``top_k`` survivors in rank order, and per-frame diagnostics for
        every frame (for the audit sidecar).
    """
    records: list[FrameHeaderQuality] = []
    for f in band_files:
        try:
            values = _frame_header_values(_read_quality_header(f))
        except Exception as e:
            logger.warning(f"header triage: could not read {Path(f).name}: {e}")
            values = {name: None for name in REF_QUALITY_HEADER_KEYS}
        records.append(FrameHeaderQuality(path=Path(f), values=values))

    focus_values = [r.values.get("focus") for r in records]
    finite_focus = [v for v in focus_values if v is not None]
    focus_median = float(np.median(finite_focus)) if finite_focus else None

    for r in records:
        r.hard_reject = _hard_reject_reason(r.values)

    z_fwhm = _zscore([r.values.get("fwhm") for r in records])
    z_airmass = _zscore([r.values.get("airmass") for r in records])
    z_focus_dev = _zscore(
        [
            (
                abs(v - focus_median)
                if v is not None and focus_median is not None
                else None
            )
            for v in focus_values
        ]
    )
    z_humidity = _zscore([r.values.get("humidity") for r in records])
    bkg_frac = [
        (
            r.values["background"] / r.values["saturate"]
            if r.values.get("background") is not None and r.values.get("saturate")
            else None
        )
        for r in records
    ]
    z_bkg = _zscore(bkg_frac)

    for i, r in enumerate(records):
        terms = []
        for z, w in (
            (z_fwhm[i], _HEADER_SCORE_WEIGHTS["fwhm"]),
            (z_airmass[i], _HEADER_SCORE_WEIGHTS["airmass"]),
            (z_focus_dev[i], _HEADER_SCORE_WEIGHTS["focus"]),
            (z_humidity[i], _HEADER_SCORE_WEIGHTS["humidity"]),
            (z_bkg[i], _HEADER_SCORE_WEIGHTS["background"]),
        ):
            if z is not None:
                terms.append(z * w)
        # the dominant term (FWHM) must be present to rank this frame at all
        r.score = float(sum(terms)) if z_fwhm[i] is not None else None

    survivor_idx = [
        i
        for i, r in enumerate(records)
        if r.hard_reject is None and r.score is not None
    ]
    if not survivor_idx:
        logger.warning(
            "header triage: all frames hard-rejected or unrankable (dominant "
            f"L1FWHM missing?); falling back to ranking the full unfiltered "
            f"set of {len(records)} frame(s)"
        )
        survivor_idx = [
            i for i, r in enumerate(records) if r.score is not None
        ] or list(range(len(records)))

    survivor_idx.sort(
        key=lambda i: records[i].score if records[i].score is not None else float("inf")
    )
    k = max(1, min(top_k, len(survivor_idx)))
    return survivor_idx[:k], records


def _quality_select_eligible(instrument: str) -> bool:
    return instrument in BANZAI_QUALITY_INSTRUMENTS or instrument in (
        "muscat",
        "muscat2",
    )


def _candidate_frames_for_tier2(
    band_files: list, instrument: str, top_k: int
) -> tuple[list[int], list[FrameHeaderQuality] | None]:
    """Select candidate-frame indices to pixel-validate in Tier 2.

    BANZAI instruments use header triage to choose the best-quality anchor,
    then take its nearest viable neighbours.  Keeping the candidates local
    bounds telescope drift while preserving the header-based quality choice.
    muscat/muscat2 lack the BANZAI quality keywords, so they use a local
    window centred on the sequence midpoint.
    """
    n = max(1, min(top_k, len(band_files)))
    if instrument in BANZAI_QUALITY_INSTRUMENTS:
        ranked, records = header_triage(band_files, top_k=len(band_files))
        anchor = ranked[0]
        local = sorted(ranked, key=lambda i: (abs(i - anchor), i))[:n]
        return sorted(local), records
    anchor = len(band_files) // 2
    idxs = sorted(range(len(band_files)), key=lambda i: (abs(i - anchor), i))[:n]
    return sorted(idxs), None


def _target_wcs_match_found(ref, target_coord) -> bool:
    """Same WCS cross-match (5 arcsec threshold) as build_reference()'s
    ``match_found`` logic, returning a plain bool rather than also handling
    the "default to brightest" fallback -- Tier 2 wants to know whether a
    candidate's match is genuinely confident, not what to do if it isn't."""
    if target_coord is None or getattr(ref, "wcs", None) is None:
        return False
    try:
        coords = np.array([s.coords for s in ref.sources])
        if len(coords) == 0:
            return False
        stars_radec = ref.wcs.pixel_to_world(*coords.T)
        if not _skycoord_has_finite_data(stars_radec):
            return False
        _, d2d, _ = target_coord.match_to_catalog_sky(stars_radec)
        return float(np.atleast_1d(d2d.arcsec)[0]) < 5.0
    except Exception:
        return False


def _target_index_or_none(ref, target_coord) -> int | None:
    if not _target_wcs_match_found(ref, target_coord):
        return None
    coords = np.array([s.coords for s in ref.sources])
    stars_radec = ref.wcs.pixel_to_world(*coords.T)
    idx, _, _ = target_coord.match_to_catalog_sky(stars_radec)
    return int(np.atleast_1d(idx)[0])


def _target_is_saturated(
    ref, target_index: int | None, saturation: float | None
) -> bool:
    if target_index is None or saturation is None or saturation <= 0:
        return False
    if not (0 <= target_index < len(ref.sources)):
        return False
    return float(ref.sources[target_index].peak) >= saturation


def pixel_validate_candidates(
    band_files: list,
    candidate_indices: list[int],
    target_coord,
    ref_seq_kwargs: dict,
) -> list[FramePixelQuality]:
    """Tier 2: run the unchanged :func:`reference_sequence` block chain on
    just the shortlisted candidates, in parallel via the same
    ``SequenceParallel``/``multiprocess`` machinery used for the main
    per-band reduction (``run_band``'s sequence, ~line 1445), harvesting
    per-frame FWHM/star-count/target-match via a ``blocks.Get`` data
    collector -- the same pattern already used there for FWHM/airmass/dx/dy.

    Returns one :class:`FramePixelQuality` per entry of ``candidate_indices``,
    in the same order (``results[p]`` corresponds to
    ``band_files[candidate_indices[p]]``).
    """
    candidate_paths = [band_files[i] for i in candidate_indices]

    def _target_index_getter(im):
        return _target_index_or_none(im, target_coord)

    def _target_saturated_getter(im):
        saturation, _ = resolve_saturation(
            im.header, get_instrument(im.header), im.telescope
        )
        return _target_is_saturated(
            im, _target_index_or_none(im, target_coord), saturation
        )

    get_block = blocks.Get(
        path=lambda im: str(im.metadata["path"]),
        fwhm=lambda im: float(im.fwhm),
        n_sources=lambda im: len(im.sources),
        target_matched=lambda im: _target_wcs_match_found(im, target_coord),
        target_saturated=_target_saturated_getter,
        target_index=_target_index_getter,
        source_coords=lambda im: np.asarray(im.sources.coords, dtype=float).copy(),
        arrays=False,
    )
    seq = SequenceParallel(
        blocks=reference_sequence(**ref_seq_kwargs).blocks,
        data_blocks=[get_block],
        name="ref-quality-tier2",
    )
    seq.run(list(candidate_paths), show_progress=False)

    # SequenceParallel runs data blocks through a one-image Sequence, which
    # resets ``image.i`` to zero.  Keying by path retains every candidate;
    # the former index-keyed collector silently collapsed top-K to one row.
    by_path = {
        str(Path(path)): (fwhm, n_sources, matched, saturated, target_idx, coords)
        for path, fwhm, n_sources, matched, saturated, target_idx, coords in zip(
            get_block.values["path"],
            get_block.values["fwhm"],
            get_block.values["n_sources"],
            get_block.values["target_matched"],
            get_block.values["target_saturated"],
            get_block.values["target_index"],
            get_block.values["source_coords"],
        )
    }
    results = []
    for path in candidate_paths:
        key = str(Path(path))
        if key in by_path:
            fwhm, n_sources, matched, saturated, target_idx, coords = by_path[key]
            results.append(
                FramePixelQuality(
                    path=Path(path),
                    fwhm=fwhm,
                    n_sources=n_sources,
                    target_matched=matched,
                    target_saturated=saturated,
                    target_index=target_idx,
                    source_coords=np.asarray(coords, dtype=float),
                )
            )
        else:
            results.append(
                FramePixelQuality(
                    path=Path(path), error="discarded during Tier 2 processing"
                )
            )
    return results


def _translation_align_catalog(
    reference_coords: np.ndarray,
    candidate_coords: np.ndarray,
    tolerance: float,
) -> np.ndarray | None:
    """Fallback catalog registration for sparse fields.

    Twirl needs at least five detections.  For a local candidate window the
    remaining motion is normally translation-dominated, so test pairwise
    shifts and retain the one producing the most reference matches.
    """
    from scipy.spatial import cKDTree

    best_coords = None
    best_matches = -1
    for ref_coord in reference_coords[:10]:
        for candidate_coord in candidate_coords[:10]:
            aligned = candidate_coords + (ref_coord - candidate_coord)
            distances, _ = cKDTree(aligned).query(reference_coords)
            matches = int(np.sum(distances <= tolerance))
            if matches > best_matches:
                best_matches = matches
                best_coords = aligned
    required = min(3, len(reference_coords), len(candidate_coords))
    return best_coords if best_matches >= required else None


def _align_candidate_catalog(
    reference_coords: np.ndarray,
    candidate_coords: np.ndarray,
    tolerance: float = REF_PERSISTENCE_MATCH_TOLERANCE_PIX,
) -> np.ndarray | None:
    """Map candidate detections into reference-frame pixel coordinates."""
    if len(reference_coords) == 0 or len(candidate_coords) == 0:
        return None

    if len(reference_coords) >= 5 and len(candidate_coords) >= 5:
        reference = Image(data=np.empty((1, 1)), _sources=Sources(reference_coords))
        candidate = Image(data=np.empty((1, 1)), _sources=Sources(candidate_coords))
        blocks.ComputeTransformTwirl(reference, n=10).run(candidate)
        if not candidate.discard and hasattr(candidate, "transform"):
            aligned = candidate.transform(candidate_coords)
            from scipy.spatial import cKDTree

            distances, _ = cKDTree(aligned).query(reference_coords)
            required = min(3, len(reference_coords), len(candidate_coords))
            if int(np.sum(distances <= tolerance)) >= required:
                return aligned

    return _translation_align_catalog(reference_coords, candidate_coords, tolerance)


def persistent_reference_sources(
    tier2: list[FramePixelQuality],
    anchor_position: int,
    *,
    protected_source_index: int | None = None,
    fraction: float = REF_PERSISTENCE_FRACTION,
    tolerance: float = REF_PERSISTENCE_MATCH_TOLERANCE_PIX,
) -> tuple[list[int] | None, dict]:
    """Return anchor indices detected in a majority of registered candidates."""
    from scipy.spatial import cKDTree

    anchor = tier2[anchor_position]
    reference_coords = anchor.source_coords
    if reference_coords is None or len(reference_coords) == 0:
        return None, {"enabled": False, "reason": "anchor catalog unavailable"}

    counts = np.ones(len(reference_coords), dtype=int)
    accepted = [str(anchor.path)]
    rejected = []
    for position, candidate in enumerate(tier2):
        if position == anchor_position:
            continue
        if candidate.error is not None or candidate.source_coords is None:
            rejected.append(str(candidate.path))
            continue
        aligned = _align_candidate_catalog(
            reference_coords, candidate.source_coords, tolerance=tolerance
        )
        if aligned is None:
            rejected.append(str(candidate.path))
            continue
        accepted.append(str(candidate.path))
        distances, _ = cKDTree(aligned).query(reference_coords)
        counts += distances <= tolerance

    if len(accepted) < 2:
        return None, {
            "enabled": False,
            "reason": "fewer than two candidate catalogs registered",
            "accepted": accepted,
            "rejected": rejected,
        }

    threshold = max(2, int(np.ceil(fraction * len(accepted))))
    keep = list(np.flatnonzero(counts >= threshold).astype(int))
    protected = [anchor.target_index, protected_source_index]
    for index in protected:
        if (
            index is not None
            and 0 <= index < len(reference_coords)
            and index not in keep
        ):
            keep.append(int(index))
    keep.sort()
    if not keep:
        return None, {
            "enabled": False,
            "reason": "persistence filtering removed every anchor detection",
            "accepted": accepted,
            "rejected": rejected,
        }

    return keep, {
        "enabled": True,
        "accepted": accepted,
        "rejected": rejected,
        "threshold": threshold,
        "fraction": fraction,
        "match_tolerance_pix": tolerance,
        "counts": counts.tolist(),
        "kept": len(keep),
        "detected": len(reference_coords),
    }


def map_tid_to_kept(
    tid: int,
    kept_indices: list[int],
    n_detected: int,
    has_target_coord: bool,
) -> int | Literal["append"]:
    """Translate a ``--tID`` read from the numbered chart into a kept index.

    The chart labels each kept source with its anchor index, so labels can
    skip the detections that persistence filtering dropped. Labels map to
    their position in *kept_indices*. The label one past the last anchor
    detection (*n_detected*) asks to add the target at ``--target_coord``
    and returns ``"append"`` so a retry can resolve the slot on its own catalog.
    """
    if tid in kept_indices:
        return kept_indices.index(tid)
    add_hint = (
        f", or --tID {n_detected} to add the target at --target_coord"
        if has_target_coord
        else ""
    )
    if tid == n_detected:
        if has_target_coord:
            return "append"
        raise ValueError(f"--tID {tid} adds the target, which needs --target_coord")
    if 0 <= tid < n_detected:
        raise ValueError(
            f"--tID {tid} was dropped by reference persistence filtering and "
            f"is not on the numbered chart; pick a labelled source{add_hint}"
        )
    raise ValueError(
        f"--tID {tid} out of range: the numbered chart labels sources "
        f"0..{n_detected - 1}{add_hint}"
    )


def _tier2_sort_key(fpq: FramePixelQuality, median_n_sources: float) -> tuple:
    if fpq.error is not None:
        return (2, 0, 0, float("inf"))
    is_outlier = median_n_sources > 0 and fpq.n_sources < 0.5 * median_n_sources
    return (
        0 if fpq.target_matched else 1,  # matched candidates first
        1 if is_outlier else 0,  # non-outliers first
        1 if fpq.target_saturated else 0,  # unsaturated first
        fpq.fwhm if fpq.fwhm is not None else float("inf"),  # lower FWHM better
    )


def select_reference_frame(
    band_files: list,
    *,
    instrument: str,
    target_coord,
    top_k: int = REF_SELECT_DEFAULT_TOP_K,
    ref_seq_kwargs: dict | None = None,
    protected_source_index: int | None = None,
) -> tuple[int, dict]:
    """Two-tier quality-based reference-frame selection (``--ref_select
    quality``).

    Returns ``(refid, diagnostics)`` where ``refid`` is an index into
    ``band_files`` (a drop-in replacement for today's positional
    ``default_refid``) and ``diagnostics`` is a dict consumed by the log
    lines and the ``*_ref_selection.txt`` audit sidecar.
    """
    ref_seq_kwargs = ref_seq_kwargs or {}
    candidate_indices, tier1_records = _candidate_frames_for_tier2(
        band_files, instrument, top_k
    )
    tier2 = pixel_validate_candidates(
        band_files, candidate_indices, target_coord, ref_seq_kwargs
    )

    valid_positions = [
        i for i, candidate in enumerate(tier2) if candidate.error is None
    ]
    if not valid_positions:
        raise RuntimeError("all top-K candidates failed pixel validation")
    valid_n = [tier2[i].n_sources for i in valid_positions]
    median_n = float(np.median(valid_n)) if valid_n else 0.0
    ranked_positions = sorted(
        valid_positions, key=lambda p: _tier2_sort_key(tier2[p], median_n)
    )
    best_pos = ranked_positions[0]
    refid = candidate_indices[best_pos]
    source_indices, persistence = persistent_reference_sources(
        tier2,
        best_pos,
        protected_source_index=protected_source_index,
    )

    diagnostics = {
        "method": "quality",
        "instrument": instrument,
        "top_k": top_k,
        "tier1": tier1_records,
        "tier2": tier2,
        "chosen_index": refid,
        "chosen_path": Path(band_files[refid]),
        "persistent_source_indices": source_indices,
        "persistence": persistence,
    }
    return refid, diagnostics


def _alternate_reference_files(files, selected, diagnostics):
    """Try nearby frames in the same catalog, respecting quality exclusions."""
    rejected = {
        r.path for r in diagnostics.get("tier1") or [] if r.hard_reject is not None
    }
    anchor = files.index(selected)
    for i in sorted(range(len(files)), key=lambda i: (abs(i - anchor), i)):
        if files[i] != selected and Path(files[i]) not in rejected:
            yield files[i]


def format_ref_selection_report(band: str, diagnostics: dict) -> str:
    """Render the ``*_ref_selection.txt`` audit sidecar content for one band."""
    lines = [
        "reference selection report",
        "===========================",
        f"band: {band}",
    ]
    method = diagnostics.get("method", "position")
    lines.append(f"method: {method}")
    chosen_path = diagnostics.get("chosen_path")
    if method != "quality":
        lines.append(f"chosen frame: {Path(chosen_path).name if chosen_path else '?'}")
        if diagnostics.get("offset_s") is not None:
            lines.append(f"offset from reference time: {diagnostics['offset_s']:.1f} s")
        return "\n".join(lines) + "\n"

    top_k = diagnostics.get("top_k", REF_SELECT_DEFAULT_TOP_K)
    lines.append(f"top_k: {top_k}")
    lines.append(
        f"chosen frame: {Path(chosen_path).name}  (index {diagnostics.get('chosen_index')})"
    )
    lines.append("")

    tier1 = diagnostics.get("tier1")
    tier2 = diagnostics.get("tier2") or []
    if tier1 is not None:
        n_survivors = sum(
            1 for r in tier1 if r.hard_reject is None and r.score is not None
        )
        n_rejected = sum(1 for r in tier1 if r.hard_reject is not None)
        lines.append(f"Tier 1 (header triage, {len(tier1)} frames scanned):")
        lines.append(f"  survivors kept: {n_survivors}")
        lines.append(f"  hard-rejected: {n_rejected}")
        lines.append(
            f"  {'frame':<26}{'L1FWHM':>8}{'AIRMASS':>9}{'FOCPOSN':>9}"
            f"{'WMSHUMID':>10}{'L1MEAN':>9}{'score':>9}"
        )
        ranked = sorted(
            (r for r in tier1 if r.score is not None), key=lambda r: r.score
        )

        def _fmt(x):
            return f"{x:.2f}" if x is not None else "n/a"

        for r in ranked[:top_k]:
            v = r.values
            lines.append(
                f"  {Path(r.path).name:<26}{_fmt(v.get('fwhm')):>8}{_fmt(v.get('airmass')):>9}"
                f"{_fmt(v.get('focus')):>9}{_fmt(v.get('humidity')):>10}"
                f"{_fmt(v.get('background')):>9}{r.score:>9.2f}"
            )
        lines.append("")
    else:
        lines.append(
            f"Tier 1: skipped (no header quality proxy for instrument "
            f"'{diagnostics.get('instrument')}'); {len(tier2)} evenly spaced "
            "candidate(s) sampled across the sequence"
        )
        lines.append("")

    lines.append(f"Tier 2 (pixel validation of {len(tier2)} candidate(s)):")
    lines.append(
        f"  {'frame':<26}{'measured_fwhm_px':>18}{'n_sources':>11}"
        f"{'target_matched':>16}{'target_saturated':>18}"
    )
    for t in tier2:
        fwhm_s = f"{t.fwhm:.2f}" if t.fwhm is not None else "n/a"
        lines.append(
            f"  {Path(t.path).name:<26}{fwhm_s:>18}{t.n_sources:>11}"
            f"{str(t.target_matched):>16}{str(t.target_saturated):>18}"
        )
    lines.append("")
    persistence = diagnostics.get("persistence") or {}
    if persistence.get("enabled"):
        lines.append("Persistence filtering:")
        lines.append(
            f"  registered candidates: {len(persistence.get('accepted', []))}/{len(tier2)}"
        )
        lines.append(
            f"  requirement: {persistence.get('threshold')} detections "
            f"({persistence.get('fraction', REF_PERSISTENCE_FRACTION):.0%}), "
            f"match tolerance: {persistence.get('match_tolerance_pix'):.1f} px"
        )
        lines.append(
            f"  persistent sources: {persistence.get('kept')}/"
            f"{persistence.get('detected')} anchor detections"
        )
    else:
        lines.append(
            "Persistence filtering: disabled "
            f"({persistence.get('reason', 'no diagnostics')})"
        )
    lines.append("")
    lines.append(
        f"decision: {Path(chosen_path).name} chosen by Tier-2 target-match, "
        "source-count, saturation, and FWHM ranking"
    )
    return "\n".join(lines) + "\n"


class TargetNotFoundError(ValueError):
    """The target could not be located among the reference frame's sources.

    Raised instead of guessing (e.g. reducing the brightest source), so the
    band fails visibly and the user supplies ``--tID``.
    """


def save_unmatched_reference(ref, ref_file, path, cmap):
    """Draw the catalog in the numbering accepted by a subsequent --tID."""
    fig, ax = plt.subplots(figsize=(10, 10))
    try:
        ax.imshow(z_scale(ref.data), origin="lower", cmap=cmap)
        ids = ref.computed.get("override_ids", range(len(ref.sources)))
        for source, override_id in zip(ref.sources, ids, strict=True):
            x, y = source.coords
            ax.plot(x, y, "o", mfc="none", mec="cyan")
            ax.annotate(
                str(override_id),
                (x, y),
                xytext=(5, 5),
                textcoords="offset points",
                color="cyan",
                bbox=dict(facecolor="black", alpha=0.6, pad=1),
            )
        frame = _fits_file_number(str(ref_file))
        title = f"{Path(ref_file).name} | target unmatched | labels = --tID"
        if frame is not None:
            title += f" | --refid {frame}"
        ax.set_title(title)
        fig.savefig(path, bbox_inches="tight")
    finally:
        plt.close(fig)


def find_target_index(ref: FITSImage, target_coord: SkyCoord) -> int:
    """Return the index of the detected source within 5 arcsec of the target.

    Raises :class:`TargetNotFoundError` when no source matches, naming the
    nearest detected source and its separation so the user can choose ``--tID``.
    """
    reason = "the reference frame has no usable WCS"
    try:
        wcs = ref.wcs
        if wcs is not None and hasattr(wcs, "pixel_to_world"):
            coords = np.array([s.coords for s in ref.sources])
            if len(coords) == 0:
                reason = "no sources were detected on the reference frame"
            else:
                stars_radec = wcs.pixel_to_world(*coords.T)
                if not _skycoord_has_finite_data(stars_radec):
                    reason = "the WCS projection of the detected sources is not finite"
                else:
                    idx, d2d, _ = target_coord.match_to_catalog_sky(stars_radec)
                    sep = float(np.atleast_1d(d2d.arcsec)[0])
                    if sep < 5.0:
                        return int(idx)
                    reason = (
                        f"the nearest detected source (idx {int(idx)}) is "
                        f"{sep:.1f} arcsec from the target coordinate, beyond the "
                        "5 arcsec match radius"
                    )
    except Exception as e:
        reason = f"the WCS-based target cross-match failed ({e})"
    error = TargetNotFoundError(
        f"target not located on the reference frame: {reason}. "
        "Set the target's source index with --tID (Target ID in muscat-db)."
    )
    error.ref = ref
    raise error


def _contaminant_seps(
    seps: np.ndarray, mags: np.ndarray, target_mag: float
) -> np.ndarray:
    """Separations [pix] of neighbours that contaminate the target.

    A neighbour contaminates when it contributes at least ~10% of the target
    flux, i.e. ``mag - target_mag < CONTAM_DMAG``. ``NaN`` magnitudes are
    treated as non-contaminating (too faint / unmeasured). The result is sorted
    ascending so callers can take the nearest contaminant first.
    """
    seps = np.asarray(seps, dtype=float)
    mags = np.asarray(mags, dtype=float)
    is_contaminant = (mags - target_mag) < CONTAM_DMAG  # NaN -> False
    contam = np.sort(seps[is_contaminant & np.isfinite(seps)])
    return contam


def _sky_annulus_pix(
    fwhm: float,
    contam_seps: np.ndarray,
    annulus_pix: tuple[float, float],
    gap: float = 0.0,
) -> tuple[float, float]:
    """Inner/outer radii [pix] of a nominal sky annulus, moved off contaminants.

    The annulus is nominally ``annulus_pix``. If a contaminant falls within the
    nominal ring, the ring is shifted inward to sit just inside the nearest such
    source. ``gap`` is the room kept between the minimum aperture (``fwhm``) and
    the inner radius; it is reduced, down to ``APER_STEP_PIX``, when a
    contaminant leaves too little space.
    """
    rin_nom, rout_nom = map(float, annulus_pix)
    width = rout_nom - rin_nom
    rout = rout_nom
    intruding = contam_seps[contam_seps < rout + CONTAM_MARGIN_PIX]
    if len(intruding):
        rout = float(intruding.min()) - CONTAM_MARGIN_PIX
    rin = rout - width
    # keep the ring physical: positive inner radius above the minimum aperture
    clearance = max(gap, APER_STEP_PIX)
    if len(intruding):
        room = float(intruding.min()) - CONTAM_MARGIN_PIX - 2 * fwhm
        clearance = max(min(clearance, room), APER_STEP_PIX)
    rin = max(rin, fwhm + clearance)
    rout = max(rout, rin + fwhm)
    if len(intruding) and rout > float(intruding.min()) - CONTAM_MARGIN_PIX:
        raise ValueError(
            f"cannot place an uncontaminated sky annulus outside FWHM={fwhm:g} px "
            f"before the neighbour at {float(intruding.min()):g} px; "
            "supply an inspected --aper_radii/--annulus grid or use neighbour modeling"
        )
    return rin, rout


def _aperture_radii_pix(fwhm: float, rin: float, gap: float = 0.0) -> np.ndarray:
    """Aperture-radii grid [pix] from the target FWHM up to ``rin - gap``.

    Spaced by ``APER_STEP_PIX`` and always non-empty (a single ``[fwhm]`` radius
    when ``rin`` leaves no room).
    """
    radii = np.arange(fwhm, rin - gap, APER_STEP_PIX)
    if len(radii) == 0:
        radii = np.array([fwhm])
    return radii


def _auto_gap_pix(r99: float, gap: float | None = None) -> float:
    """Aperture-to-annulus separation [pix]: ``gap`` if given, else
    ``ANNULUS_GAP_R99`` x r99 with an ``ANNULUS_GAP_PIX`` floor."""
    if gap is not None:
        return float(gap)
    return max(ANNULUS_GAP_PIX, ANNULUS_GAP_R99 * float(r99))


def _auto_ring_pix(
    rap_max: float, gap: float, *, full_area: bool
) -> tuple[float, float]:
    """Sky annulus starting ``gap`` outside the largest aperture ``rap_max``.

    With ``full_area`` the ring covers at least ``SKY_AREA_RATIO`` times the
    aperture area; otherwise it is only ``MIN_ANNULUS_WIDTH_PIX`` wide.
    """
    rin = rap_max + gap
    rout = rin + MIN_ANNULUS_WIDTH_PIX
    if full_area:
        rout = max(rout, float(np.sqrt(rin**2 + SKY_AREA_RATIO * rap_max**2)))
    return rin, rout


def _auto_geometry_pix(
    extent: PsfExtent, contam_seps: np.ndarray, gap: float | None = None
) -> tuple[np.ndarray, float, float]:
    """Automatic aperture radii and sky annulus [pix] sized from the PSF light.

    Apertures run from ``extent.r90`` to ``APER_MAX_R99`` x ``extent.r99`` in
    ``APER_STEP_PIX`` steps; the annulus starts ``_auto_gap_pix`` outside the
    largest one and is sized by ``_auto_ring_pix``. The whole ring must stay
    ``CONTAM_MARGIN_PIX`` inside the nearest contaminant. When it does not fit,
    the largest apertures are dropped first, then the sky-area requirement is
    relaxed to the minimum width, and finally a single r90 aperture is used
    with the gap reduced. Raises when even that ring cannot fit.

    Returns ``(aper_radii, rin, rout)``.
    """
    r_min = float(extent.r90)
    gap = _auto_gap_pix(extent.r99, gap)
    r_max = max(APER_MAX_R99 * float(extent.r99), r_min)
    grid = np.arange(r_min, r_max + 1e-9, APER_STEP_PIX)
    seps = np.asarray(contam_seps, dtype=float)
    limit = float(seps.min()) - CONTAM_MARGIN_PIX if seps.size else np.inf
    for full_area in (True, False):
        for rap_max in grid[::-1]:
            rin, rout = _auto_ring_pix(rap_max, gap, full_area=full_area)
            if rout <= limit:
                return grid[grid <= rap_max], rin, rout
    rin = limit - MIN_ANNULUS_WIDTH_PIX
    if rin < r_min + min(gap, APER_STEP_PIX):
        raise ValueError(
            f"cannot place an uncontaminated sky annulus outside r90={r_min:g} px "
            f"before the neighbour at {seps.min():g} px; "
            "supply an inspected --aper_radii/--annulus grid or use neighbour modeling"
        )
    return np.array([r_min]), rin, limit


def _broken_frames_of(band: str, diff) -> np.ndarray:
    """Mask of ``diff``'s frames broken by a telescope move or trail (#156):
    their FWHM is a spike above the frames on both sides and their
    differential flux a strong local outlier. Logged with the frame names."""
    fwhm = getattr(diff, "data", {}).get("fwhm")
    if fwhm is None or diff.time is None or len(diff.time) == 0:
        return np.zeros(0 if diff.time is None else len(diff.time), dtype=bool)
    order = np.argsort(diff.time, kind="stable")
    broken = np.zeros(len(order), dtype=bool)
    broken[order] = broken_frames.broken_frames(
        np.asarray(fwhm)[order], np.asarray(diff.flux)[order]
    )
    if not broken.any():
        return broken
    names = _frame_names(diff, broken)
    logger.warning(
        f"[{band}] dropping {int(broken.sum())} frame(s) whose stars are over "
        f"{broken_frames.FWHM_SPIKE_FACTOR:g}x wider than in the frames on both "
        f"sides and whose flux is a >{broken_frames.FLUX_OUTLIER_SIGMA:g} sigma "
        f"local outlier (telescope moved or trailed during the exposure): "
        f"{', '.join(names)}"
    )
    return broken


def _frame_names(diff, mask: np.ndarray) -> list[str]:
    frames = getattr(diff, "data", {}).get("frame")
    if frames is None:
        return [f"{t:.6f}" for t in np.asarray(diff.time, dtype=float)[mask]]
    return [str(f) for f in np.asarray(frames)[mask]]


def _frames_kept(fluxes, diff, broken: np.ndarray) -> np.ndarray:
    """Mask of ``fluxes``' frames other than ``diff``'s ``broken`` ones.

    Match by row number (see :func:`_number_frames`), so duplicate basenames
    and midpoints are safe.
    """
    return ~np.isin(fluxes.data["frame_index"], diff.data["frame_index"][broken])


def _number_frames(fluxes: Fluxes) -> Fluxes:
    """Copy of ``fluxes`` whose ``frame_index`` data is each frame's row.

    Numbered after the photometry: a data block cannot do it, because every
    image it sees is the only one of its run and has index 0. Fluxes without
    times are returned as they are.
    """
    if fluxes.time is None:
        return fluxes
    out = fluxes.copy()
    out.data = {**out.data, "frame_index": np.arange(len(out.time))}
    return out


def _record_frame_losses(band: str, phot, n_files: int, outcome: dict | None) -> None:
    """Record how many frames the photometry discarded; warn when it is many."""
    discards = getattr(phot, "discards", None) or {}
    n_lost = sum(len(frames) for frames in discards.values())
    if outcome is not None:
        outcome.update(frames_total=n_files, frames_discarded=n_lost)
    if n_lost > FRAME_LOSS_WARN_FRACTION * n_files:
        summary = ", ".join(f"{block}={len(idx)}" for block, idx in discards.items())
        logger.warning(
            f"[{band}] {n_lost} of {n_files} frames ({n_lost / n_files:.0%}) "
            f"discarded during photometry: {summary}"
        )


def _warn_if_edge_aperture(band: str, diff) -> bool:
    """Warn when the selected aperture is the largest of a multi-aperture grid.

    The light-curve optimum then probably lies outside the grid, so the sky
    annulus or aperture limit should be inspected. Returns whether it warned.
    """
    apertures = getattr(diff, "apertures", None)
    if apertures is None or np.ndim(apertures) == 0:
        return False
    n_apertures = np.shape(apertures)[-1]
    if n_apertures < 2 or int(diff.aperture) != n_apertures - 1:
        return False
    logger.warning(
        f"[{band}] selected the largest aperture ({_chosen_radius_pix(diff):.1f} "
        "px); the optimum may lie outside the grid. Inspect the sky annulus or "
        "pass a wider --aper_radii/--annulus grid."
    )
    return True


#: Gaia field query radius for reference-WCS checks, in frame diagonals
#: around the target; covers the frame when the target is within a quarter
#: diagonal of its centre.
REFERENCE_WCS_QUERY_RADIUS_DIAGONALS = 0.75
REFERENCE_WCS_GAIA_LIMIT = 3000
#: Gaia cone requested for a frame, in frame diagonals around the target:
#: covers the whole frame wherever the target lies on it. Both the WCS check
#: and the frame catalog request this cone, so they share one cached file.
GAIA_CONE_RADIUS_DIAGONALS = 1.0
#: a frame catalog without a Gaia source this close to the target is suspect
GAIA_TARGET_PRESENT_ARCSEC = 15.0


def _frame_diagonal_arcmin(ref, pixel_scale: float) -> float:
    height, width = ref.data.shape
    return math.hypot(height, width) * float(pixel_scale) / 60.0


def _frame_gaia_rows(ref, center: SkyCoord, pixel_scale: float):
    """Raw (catalogue-epoch) Gaia rows of the cached cone covering the frame (#105)."""
    radius = GAIA_CONE_RADIUS_DIAGONALS * _frame_diagonal_arcmin(ref, pixel_scale)
    return gaia_cone(center, radius, gaia_query)


def _rows_within(df: pd.DataFrame, center: SkyCoord, radius_arcmin: float):
    coords = SkyCoord(df.ra.to_numpy(), df.dec.to_numpy(), unit="deg")
    return df[coords.separation(center).arcmin <= radius_arcmin]


def _gaia_field_coords(ref, target_coord: SkyCoord, pixel_scale: float):
    """Gaia stars covering the frame around the target, brightest first, at
    the observation epoch, from the shared cone cache; ``None`` when neither
    Gaia nor a cached cone is available."""
    rows = _frame_gaia_rows(ref, target_coord, pixel_scale)
    if rows is None:
        logger.warning("no Gaia field for the reference WCS check")
        return None
    radius = REFERENCE_WCS_QUERY_RADIUS_DIAGONALS * _frame_diagonal_arcmin(
        ref, pixel_scale
    )
    rows = _rows_within(rows, target_coord, radius).head(REFERENCE_WCS_GAIA_LIMIT)
    df = _gaia_df_at_epoch(rows, _observation_time(ref))
    return SkyCoord(df.ra.to_numpy(), df.dec.to_numpy(), unit="deg")


def check_reference_wcs(ref, target_coord: SkyCoord, pixel_scale: float, label: str):
    """Check the reference WCS against Gaia, refitting it when Gaia disagrees.

    A refit replaces ``ref.wcs`` so target identification, Gaia aperture
    sizing and plots all use it (#95). Never raises: any failure leaves the
    header WCS in place, marked as not trusted.
    """
    header_wcs = ref.wcs if has_celestial_wcs(ref.wcs) else None
    try:
        coords = np.array([s.coords for s in ref.sources], dtype=float).reshape(-1, 2)
        verdict = verify_reference_wcs(
            header_wcs,
            coords,
            _gaia_field_coords(ref, target_coord, pixel_scale),
            target_coord,
            float(pixel_scale) / 3600.0,
            tuple(int(v) for v in ref.data.shape),
        )
    except Exception as exc:  # noqa: BLE001 - the check must not fail the band
        verdict = WcsVerdict(
            header_wcs, "unverified", False, notes=(f"check failed: {exc}",)
        )
    (logger.info if verdict.trusted else logger.warning)(
        f"{label}: {verdict.summary()}"
    )
    if verdict.source == "gaia_refit":
        ref.wcs = verdict.wcs
    return verdict


def _frame_center(ref) -> SkyCoord:
    height, width = ref.data.shape
    return ref.wcs.pixel_to_world((width - 1) / 2, (height - 1) / 2)


def _trim_to_frame(df: pd.DataFrame, ref) -> pd.DataFrame:
    """Rows on the frame, with their pixel ``x``/``y`` from ``ref.wcs``.

    Without a usable WCS the rows are returned untrimmed and without pixels.
    """
    try:
        coords = SkyCoord(df.ra.to_numpy(), df.dec.to_numpy(), unit="deg")
        x, y = (np.asarray(v, float) for v in ref.wcs.world_to_pixel(coords))
    except Exception as exc:  # noqa: BLE001 - consumers re-project with the WCS
        logger.warning(f"Gaia catalog not trimmed to the frame ({exc})")
        return df.reset_index(drop=True)
    height, width = ref.data.shape
    inside = np.isfinite(x) & np.isfinite(y)
    inside &= (x > 0) & (x < width) & (y > 0) & (y < height)
    return df.assign(x=x, y=y)[inside].reset_index(drop=True)


def _warn_if_target_missing(df: pd.DataFrame, target_coord: SkyCoord | None):
    if target_coord is None or not len(df):
        return
    coords = SkyCoord(df.ra.to_numpy(), df.dec.to_numpy(), unit="deg")
    nearest = float(np.min(target_coord.separation(coords).arcsec))
    if nearest > GAIA_TARGET_PRESENT_ARCSEC:
        logger.warning(
            f"no Gaia source within {GAIA_TARGET_PRESENT_ARCSEC:g} arcsec of the "
            f"target (nearest {nearest:.1f} arcsec); check the target coordinate"
        )


def _gaia_catalog_df(ref, target_index, target_coord, pixscale):
    """Gaia catalog of the frame at its observation date (#105).

    Rows come from the shared raw cone cache (:mod:`prose.gaia_cache`), which
    queries Gaia only when no cached cone covers the frame and falls back to
    the widest cached cone when Gaia is unreachable. They are propagated to
    the observation date with :func:`_gaia_df_at_epoch`, then trimmed to the
    frame with ``x``/``y`` pixel positions. Returns ``None`` when neither Gaia
    nor a cached cone is available.
    """
    center = target_coord if target_coord is not None else _frame_center(ref)
    rows = _frame_gaia_rows(ref, center, pixscale)
    if rows is None:
        return None
    df = _gaia_df_at_epoch(rows, _observation_time(ref))
    if "DESIGNATION" in df:
        df = df.rename(columns={"DESIGNATION": "id"})
    df = _trim_to_frame(df, ref)
    _warn_if_target_missing(df, target_coord)
    return df


def _warn_reduced_geometry(
    extent: PsfExtent,
    aper_radii: np.ndarray,
    rin: float,
    rout: float,
    gap: float | None,
) -> None:
    """Warn when a neighbour forced a smaller gap or sky area than requested."""
    rap_max = float(aper_radii.max())
    requested_gap = _auto_gap_pix(extent.r99, gap)
    separation = rin - rap_max
    if separation < requested_gap - 1e-9:
        logger.warning(
            f"aperture-to-annulus separation reduced to {separation:.1f} px "
            f"(requested {requested_gap:g} px): not enough room outside "
            f"r90={extent.r90:.1f} px"
        )
    area_ratio = (rout**2 - rin**2) / rap_max**2
    if area_ratio < SKY_AREA_RATIO - 1e-9:
        logger.warning(
            f"sky annulus area is {area_ratio:.1f}x the largest aperture "
            f"(target {SKY_AREA_RATIO:g}x): a neighbour limits the ring, so sky "
            "noise is higher; consider masking it or a custom --annulus grid"
        )


def _reference_psf_extent(ref) -> PsfExtent:
    """Enclosed-energy radii of the reference ePSF, logged with their source."""
    fwhm = float(ref.fwhm)
    epsf = getattr(ref, "epsf", None)
    extent = enclosed_energy_radii(getattr(epsf, "data", None), fwhm)
    note = "" if extent.source == "epsf" else " (Gaussian estimate from FWHM)"
    logger.info(
        f"PSF light: r90={extent.r90:.1f} px, r99={extent.r99:.1f} px, "
        f"FWHM={fwhm:.1f} px{note}"
    )
    return extent


def _warn_if_science_psf_reaches_annulus(band, fwhm, ref_fwhm, r99, rin):
    """Warn if the upper decile of measured FWHMs puts scaled r99 in the sky ring."""
    widths = np.asarray(fwhm, dtype=float)
    widths = widths[np.isfinite(widths) & (widths > 0)]
    geometry = np.asarray([ref_fwhm, r99, rin], dtype=float)
    if not widths.size or not np.all(np.isfinite(geometry) & (geometry > 0)):
        return
    limit = rin / r99
    p90_ratio = np.percentile(widths, 90) / ref_fwhm
    if p90_ratio > limit:
        affected = np.count_nonzero(widths / ref_fwhm > limit)
        logger.warning(
            f"[{band}] science PSF may reach the sky annulus: 90th-percentile FWHM "
            f"is {p90_ratio:.2f}x the reference, above rin/r99 = {limit:.2f}. "
            f"{affected}/{widths.size} ({affected / widths.size:.1%}) of frames "
            "with valid FWHM exceed this margin. Inspect the light curve and "
            "consider an explicit --aper_radii/--annulus grid or a different --refid."
        )


def gaia_aperture_radii(
    ref: FITSImage,
    target_index: int,
    target_coord: SkyCoord,
    annulus_pix: tuple[float, float] | None = None,
    annulus_gap: float | None = None,
    *,
    extent: PsfExtent | None = None,
):
    """Size the sky annulus and aperture radii from Gaia contamination.

    With automatic annulus radii the geometry follows where the reference
    ePSF's light lies (``_reference_psf_extent``, ``_auto_geometry_pix``):
    apertures from r90 to ``APER_MAX_R99`` x r99, an inner sky radius
    ``annulus_gap`` pixels outside them (``None``: ``ANNULUS_GAP_R99`` x r99,
    at least ``ANNULUS_GAP_PIX``) so that stellar wings do not bias the sky
    estimate, and a ring with ``SKY_AREA_RATIO`` times the aperture area. With
    ``annulus_pix`` that ring is used instead (no gap) and the apertures reach
    its inner edge. Either ring excludes any Gaia source
    contributing >=10% of the target flux (``CONTAM_DMAG``). The Gaia catalog is
    fetched via ``_gaia_catalog_df`` (live query, cached to disk, with an offline
    cache fallback); when no catalog is available the helpers run with no
    contaminants, giving an FWHM-only annulus.

    Returns ``(aper_radii, rin, rout)`` in pixels.
    """
    fwhm = float(ref.fwhm)
    pixscale = float(ref.header.get("PIXSCALE", ref.telescope.pixel_scale))
    df = _gaia_catalog_df(ref, target_index, target_coord, pixscale)

    contam = np.array([])
    if df is None:
        # muscatdb #505 recognizes this single-line aperture fallback warning.
        logger.warning("Gaia query unavailable and no cache; using FWHM-only geometry")
    elif len(df):
        try:
            gaia_coords = SkyCoord(df.ra.values, df.dec.values, unit="deg")
            target_row = gaia_target_row(target_coord, gaia_coords)
            if target_row is None:
                # Without the target's own magnitude, which neighbours
                # contaminate is unknown; never borrow a neighbour's (#55 A1).
                raise ValueError(
                    f"no Gaia source within {TARGET_GAIA_MATCH_ARCSEC:g} arcsec "
                    "of the target"
                )
            sep_pix = target_coord.separation(gaia_coords).arcsec / pixscale
            mags = np.asarray(df.phot_g_mean_mag.values, dtype=float)
            target_mag = float(mags[target_row])
            others = np.arange(len(df)) != target_row
            contam = _contaminant_seps(sep_pix[others], mags[others], target_mag)
        except Exception as exc:  # noqa: BLE001 - bad catalog must not be fatal
            logger.warning(
                f"contamination computation failed ({exc}); using FWHM-only geometry"
            )
            contam = np.array([])

    if annulus_pix is not None:
        rin, rout = _sky_annulus_pix(fwhm, contam, annulus_pix=annulus_pix)
        aper_radii = _aperture_radii_pix(fwhm, rin)
    else:
        if extent is None:
            extent = _reference_psf_extent(ref)
        aper_radii, rin, rout = _auto_geometry_pix(extent, contam, gap=annulus_gap)
        _warn_reduced_geometry(extent, aper_radii, rin, rout, annulus_gap)
    logger.info(
        f"apertures: {len(aper_radii)} radii in "
        f"[{aper_radii.min():.0f}, {aper_radii.max():.0f}] px, "
        f"annulus ({rin:.0f}, {rout:.0f}) px, {len(contam)} contaminants (>=10% flux)"
    )
    return aper_radii, rin, rout


def _finite_world_to_pixel(wcs, coord: SkyCoord | None) -> tuple[float, float] | None:
    if wcs is None or coord is None or not hasattr(wcs, "world_to_pixel"):
        return None
    # image.wcs always returns a WCS() object (never None), even when the FITS
    # header has no celestial keywords. WCS(None) may still return finite pixel
    # coordinates for any input, so we must check has_celestial before trusting
    # the projection.
    if not getattr(wcs, "has_celestial", False):
        return None
    try:
        x, y = wcs.world_to_pixel(coord)
        x = float(np.asarray(x))
        y = float(np.asarray(y))
    except Exception:
        return None
    if not np.all(np.isfinite([x, y])):
        return None
    return x, y


def _wcs_can_project(wcs, coord: SkyCoord | None) -> bool:
    return _finite_world_to_pixel(wcs, coord) is not None


def _reference_file_has_usable_wcs(ref_file, target_coord: SkyCoord | None) -> bool:
    if target_coord is None:
        return False
    try:
        ref = FITSImage(ref_file)
        return _wcs_can_project(getattr(ref, "wcs", None), target_coord)
    except Exception as exc:  # noqa: BLE001 - WCS preflight must not fail the run
        logger.warning(f"{Path(ref_file).name}: WCS preflight failed ({exc})")
        return False


def _on_chip_target_pixel(wcs, target_coord, shape):
    pixel = _finite_world_to_pixel(wcs, target_coord)
    if pixel is not None:
        x, y = pixel
        height, width = shape
        if -0.5 <= x < width - 0.5 and -0.5 <= y < height - 0.5:
            return pixel
    return None


def _solved_positional_reference(files, default_index, target_coord):
    """Nearest eligible BANZAI solution to the normal first/middle frame."""
    for i in sorted(range(len(files)), key=lambda i: (abs(i - default_index), i)):
        try:
            header = _read_quality_header(files[i])
            if banzai_wcs_solved(header):
                shape = (header["NAXIS2"], header["NAXIS1"])
                if _on_chip_target_pixel(WCS(header), target_coord, shape) is not None:
                    return i
        except (OSError, ValueError, KeyError):
            continue
    return default_index


def _order_bands_for_target_id_inference(
    ordered_bands: list[str], ref_wcs_ok_by_band: dict[str, bool]
) -> list[str]:
    if not ref_wcs_ok_by_band:
        return ordered_bands
    if not any(ref_wcs_ok_by_band.values()) or all(ref_wcs_ok_by_band.values()):
        return ordered_bands
    return [band for band in ordered_bands if ref_wcs_ok_by_band.get(band, False)] + [
        band for band in ordered_bands if not ref_wcs_ok_by_band.get(band, False)
    ]


def _nearest_source_index(
    ref,
    pixel_position: np.ndarray | tuple[float, float] | list[float],
    max_distance: float = _TARGET_PIXEL_INFERENCE_TOLERANCE_PX,
) -> tuple[int, float]:
    positions = np.array([s.coords for s in ref.sources], dtype=float)
    if len(positions) == 0:
        raise ValueError("cannot infer target ID: reference has no detected sources")
    target_position = np.asarray(pixel_position, dtype=float)
    distances = np.linalg.norm(positions - target_position, axis=1)
    nearest = int(np.argmin(distances))
    distance = float(distances[nearest])
    if distance > max_distance:
        raise ValueError(
            f"inferred target position ({target_position[0]:.1f}, {target_position[1]:.1f}) "
            f"is {distance:.1f} px from the nearest detected source "
            f"(> {max_distance:.1f} px)"
        )
    return nearest, distance


def _donor_target_pixel(ref, target_donors, raw_pixel: np.ndarray) -> np.ndarray:
    """Target pixel carried over from other bands (#126).

    Each camera of a multi-camera instrument has its own detector, so another
    band's target pixel can be tens of pixels off here (67 px for MuSCAT4
    z_narrow). Register the other bands' detected fields onto this band's
    detections and follow their target; only when no field registers is
    their raw detector pixel (``raw_pixel``) used.
    """
    if target_donors:
        coords = np.array([s.coords for s in ref.sources], dtype=float)
        try:
            found = cross_band.target_pixel_from_donors(
                target_donors, coords, getattr(ref, "fwhm", np.nan)
            )
        except cross_band.ConflictingTargetsError as exc:
            error = TargetNotFoundError(f"{exc}; set --tID to choose the target")
            error.ref = ref
            raise error from exc
        if found is not None:
            pixel, bands = found
            logger.info(
                f"target pixel ({pixel[0]:.1f}, {pixel[1]:.1f}) registered from "
                f"the {','.join(bands)}-band field(s)"
            )
            return pixel
        logger.warning(
            "other bands' fields do not register onto this band; using their "
            "detector pixel, which differs between cameras"
        )
    return raw_pixel


def _add_target_donor(
    donors: list[cross_band.TargetDonor], band: str, ref, target_pos: np.ndarray
) -> bool:
    """Offer a band's WCS-located target to bands that cannot locate theirs.

    Registering the earlier donors onto this band must agree with its own
    WCS match; a band that disagrees is kept but not offered, so one wrong
    WCS match cannot steer other bands. Fields that do not register are
    offered on their own WCS match alone.
    """
    field = np.array([s.coords for s in ref.sources], dtype=float)
    fwhm = getattr(ref, "fwhm", np.nan)
    try:
        found = cross_band.target_pixel_from_donors(donors, field, fwhm)
    except cross_band.ConflictingTargetsError as exc:
        logger.warning(f"[{band}] {exc}; not offering its target")
        return False
    if found is not None:
        expected, bands = found
        distance = float(np.linalg.norm(target_pos - expected))
        if distance > _TARGET_PIXEL_INFERENCE_TOLERANCE_PX:
            logger.warning(
                f"[{band}] WCS-located target ({target_pos[0]:.1f}, "
                f"{target_pos[1]:.1f}) is {distance:.1f} px from the "
                f"{','.join(bands)}-band target registered onto this band; "
                "not offering it to other bands"
            )
            return False
        logger.info(
            f"[{band}] WCS-located target agrees with the {','.join(bands)}-band "
            f"target registered onto this band ({distance:.1f} px)"
        )
    donors.append(
        cross_band.TargetDonor(band, target_pos, field, getattr(ref, "wcs", None))
    )
    return True


def _add_wcs_donor(
    donors: list[cross_band.TargetDonor], band: str, ref, target_coord: SkyCoord | None
) -> bool:
    """Offer only the WCS of a band whose target was set with ``--tID``.

    Its target was not measured by a WCS match, so it must not locate the
    target elsewhere. Its WCS can still give another band's stars sky
    positions for the Gaia neighbour check, which validates them (#152).
    """
    wcs = getattr(ref, "wcs", None)
    if not _wcs_can_project(wcs, target_coord):
        return False
    field = np.array([s.coords for s in ref.sources], dtype=float)
    donors.append(cross_band.TargetDonor(band, None, field, wcs))
    return True


def _target_pixel_override_for_band(
    manual_target_index: int | None,
    self_reference: bool,
    inferred_target_positions: list[np.ndarray],
    ref_has_usable_wcs: bool,
) -> np.ndarray | None:
    if manual_target_index is not None:
        return None
    if self_reference and inferred_target_positions and not ref_has_usable_wcs:
        return np.median(np.asarray(inferred_target_positions, dtype=float), axis=0)
    return None


def _target_pixel_fallback_for_band(
    manual_target_index: int | None,
    self_reference: bool,
    inferred_target_positions: list[np.ndarray],
) -> np.ndarray | None:
    """Best-effort pixel position offered to *every* self-referenced band,
    regardless of its own WCS status (contrast with
    :func:`_target_pixel_override_for_band`, a hard override reserved for
    bands with no usable WCS at all).

    A band whose WCS is technically usable (invertible) but locally
    inaccurate for its particular reference frame can still miss the 5 arcsec
    astrometric-match tolerance and would otherwise fail the band with
    :class:`TargetNotFoundError`. ``build_reference`` only consults this fallback when that
    band's own match actually fails, so it never overrides a good match.
    """
    if manual_target_index is not None:
        return None
    if self_reference and inferred_target_positions:
        return np.median(np.asarray(inferred_target_positions, dtype=float), axis=0)
    return None


def _image_center_xy(ref: FITSImage) -> tuple[float, float]:
    return ref.data.shape[1] / 2, ref.data.shape[0] / 2


def _target_pixel_or_center(
    ref: FITSImage, target_coord: SkyCoord
) -> tuple[float, float]:
    pix = _finite_world_to_pixel(getattr(ref, "wcs", None), target_coord)
    if pix is not None:
        return pix
    if getattr(ref, "wcs", None) is None:
        logger.warning(
            "WCS-based target localization unavailable; forcing target at image center"
        )
    else:
        logger.warning(
            "WCS-based target localization returned non-finite coordinates; "
            "forcing target at image center"
        )
    return _image_center_xy(ref)


def _refit_reference_psf(ref, cutout_size: int, centroid_method: str | None):
    """Re-cut the reference stars at ``cutout_size`` and refit the median ePSF."""
    ref = blocks.Cutouts(shape=cutout_size, wcs=True)(ref)
    ref = blocks.MedianEPSF()(ref)
    ref = blocks.psf.Gaussian2D()(ref)
    if centroid_method is not None:
        ref = _centroid_block(centroid_method)(ref)
    return ref


def _settle_cutout(
    ref, size: int, centroid_method: str | None, min_size: int = CUTOUT_SIZE
):
    """Re-cut and refit until the cutout ``ref.fwhm`` asks for stops changing."""
    for _ in range(MAX_CUTOUT_ITERATIONS):
        needed = max(min_size, required_cutout_size(float(ref.fwhm)))
        if needed == size:
            break
        # may also shrink: a clipped ring makes the Gaussian fit too broad
        size = needed
        ref = _refit_reference_psf(ref, size, centroid_method)
    return ref, size


def adapt_cutout_size(
    ref, cutout_size: int | None, centroid_method: str | None = None
) -> tuple[object, int]:
    """Resize the star cutout to span ``CUTOUT_HALF_FWHM`` FWHM each way.

    A defocused star wider than the cutout is clipped before the ePSF fit, which
    mis-measures its FWHM. With ``cutout_size=None`` the reference stars are
    re-cut at ``required_cutout_size(ref.fwhm)`` and refit until the size stops
    changing (at most ``MAX_CUTOUT_ITERATIONS`` rounds, within
    ``[MIN_CUTOUT_SIZE, MAX_CUTOUT_SIZE]``). When the starting size is accepted
    at once, the width is measured again in a ``CUTOUT_PROBE_SIZE`` cutout; if
    that asks for more room, sizing continues with the probe size as the
    minimum. Otherwise the original fit is kept. An explicit size is kept,
    with a warning when it is too small. Returns ``(ref, cutout_size)``.
    """
    if cutout_size is not None:
        needed = required_cutout_size(float(ref.fwhm))
        if needed > cutout_size:
            logger.warning(
                f"--cutout_size {cutout_size} px may clip stars with FWHM "
                f"{float(ref.fwhm):.1f} px (automatic size would be {needed} px)"
            )
        return ref, int(cutout_size)
    ref, size = _settle_cutout(ref, CUTOUT_SIZE, centroid_method)
    if size == CUTOUT_SIZE:
        probe = _refit_reference_psf(ref, CUTOUT_PROBE_SIZE, centroid_method)
        if required_cutout_size(float(probe.fwhm)) > CUTOUT_SIZE:
            logger.info(
                f"FWHM {float(ref.fwhm):.1f} px in the {CUTOUT_SIZE} px cutout is "
                f"{float(probe.fwhm):.1f} px in a {CUTOUT_PROBE_SIZE} px one; "
                f"resizing from there"
            )
            ref, size = _settle_cutout(
                probe, CUTOUT_PROBE_SIZE, centroid_method, min_size=CUTOUT_PROBE_SIZE
            )
    if size != CUTOUT_SIZE:
        logger.info(
            f"star cutout resized to {size} px for FWHM {float(ref.fwhm):.1f} px"
        )
    return ref, size


def _append_target_source(
    ref: FITSImage,
    target_coord: SkyCoord,
    cutout_size: int,
    centroid_method: str | None,
) -> tuple[FITSImage, int]:
    """Append the coordinate-selected target and return its source index."""
    tx, ty = _target_pixel_or_center(ref, target_coord)
    target_index = len(ref.sources)
    logger.info(
        f"Forcing addition of target source at pixel coord ({tx:.2f}, {ty:.2f}) "
        f"as source {target_index}"
    )
    new_source = PointSource(coords=np.array([tx, ty]), i=target_index)
    ref._sources = Sources(list(ref.sources) + [new_source], type="PointSource")
    try:
        ref = blocks.Cutouts(shape=cutout_size)(ref)
        if centroid_method is not None:
            ref = _centroid_block(centroid_method)(ref)
    except Exception as e:
        logger.warning(f"Failed to refine centroid of force-added target source: {e}")
    return ref, target_index


def trusted_target_pixel(ref, target_coord, verdict):
    """Return the on-chip target pixel when BANZAI or Gaia established the WCS."""
    if verdict is None:
        return None
    if not verdict.trusted:
        if banzai_wcs_solved(ref.header) is not True:
            return None
        if verdict.header_check and verdict.header_check.is_verifiable:
            return None  # Gaia contradicted this header.
    return _on_chip_target_pixel(ref.wcs, target_coord, ref.data.shape)


def _skycoord_has_finite_data(coord) -> bool:
    if not isinstance(coord, SkyCoord):
        return False
    try:
        return bool(
            np.all(np.isfinite(coord.ra.deg)) and np.all(np.isfinite(coord.dec.deg))
        )
    except Exception:
        return False


def resolve_edge_margin(edge_margin: int | None, cutout_size: int) -> int:
    """Resolve the effective edge margin [pix].

    ``None`` means auto: half the cutout size, so a star sitting exactly at the
    margin still has its full PSF cutout box on-chip. An explicit value is used
    as-is; ``0`` (or negative) disables edge exclusion.
    """
    if edge_margin is None:
        return int(cutout_size) // 2
    return int(edge_margin)


def resolve_avoid_nearby_star_arcsec(
    avoid_nearby_star: float | str | None,
    fwhm_pix: float,
    pixscale: float,
) -> float | None:
    """Resolve ``--avoid_nearby_star`` to an effective arcsec threshold."""
    if avoid_nearby_star is None:
        return None
    if avoid_nearby_star == AVOID_NEARBY_STAR_AUTO:
        return max(
            AVOID_NEARBY_STAR_AUTO_FWHM * float(fwhm_pix) * float(pixscale),
            AVOID_NEARBY_STAR_AUTO_MIN_ARCSEC,
        )
    return float(avoid_nearby_star)


def _edge_source_indices(ref, margin: int, target_index: int) -> list[int]:
    """Indices of detected sources within ``margin`` px of any image border.

    Source centroids are ``(x, y)`` and ``ref.shape`` is ``(ny, nx)``. The
    ``target_index`` is always removed from the result so the target is never
    dropped from photometry, even when it sits near an edge. Returns a sorted
    list of comparison-star indices (empty when ``margin <= 0`` or no sources).
    """
    if margin <= 0:
        return []
    coords = np.array([s.coords for s in ref.sources], dtype=float)
    if coords.size == 0:
        return []
    ny, nx = ref.shape
    x, y = coords[:, 0], coords[:, 1]
    near = (x < margin) | (x > nx - 1 - margin) | (y < margin) | (y > ny - 1 - margin)
    if 0 <= target_index < near.size:
        near[target_index] = False
    return sorted(int(i) for i in np.nonzero(near)[0])


def _saturated_source_indices(
    ref, saturation_level: float | None, target_index: int
) -> list[int]:
    """Indices of detected sources whose peak pixel value exceeds saturation.

    Uses ``s.peak`` (set during source detection from ``region.intensity_max``).
    The ``target_index`` is always protected so the target is never dropped
    from photometry. Returns a sorted list of comparison-star indices (empty
    when ``saturation_level`` is ``None``, ``<= 0``, or no sources).
    """
    if saturation_level is None or saturation_level <= 0:
        return []
    n = len(ref.sources)
    if n == 0:
        return []
    peaks = np.array([s.peak for s in ref.sources])
    saturated = peaks >= saturation_level
    if 0 <= target_index < len(saturated):
        saturated[target_index] = False
    return sorted(int(i) for i in np.nonzero(saturated)[0])


def _nearby_detected_source_indices(
    ref,
    max_sep_pix: float,
    target_index: int,
) -> list[int]:
    """Detected-source indices whose nearest detected neighbour is too close."""
    if max_sep_pix <= 0:
        return []
    coords = np.array([s.coords for s in ref.sources], dtype=float)
    if coords.shape[0] < 2:
        return []
    from scipy.spatial import KDTree

    tree = KDTree(coords)
    dists, _ = tree.query(coords, k=2)
    nearest = np.asarray(dists[:, 1], dtype=float)
    near = np.isfinite(nearest) & (nearest <= float(max_sep_pix))
    if 0 <= target_index < near.size:
        near[target_index] = False
    return sorted(int(i) for i in np.nonzero(near)[0])


def _nearby_gaia_source_indices(
    ref,
    gaia_df,
    max_sep_arcsec: float,
    target_index: int,
    source_coords: SkyCoord | None = None,
) -> list[int] | None:
    """Detected-source indices with a close Gaia neighbour, or ``None`` when
    the screening failed (so it is not mistaken for "no neighbours").

    The detected sources are placed on the sky with ``ref.wcs``, or with
    ``source_coords`` when given (positions transferred from another band's
    WCS, #152).

    A matched source is rejected when another Gaia source lies within
    ``max_sep_arcsec`` and is bright enough to contribute at least ~10% of the
    matched source flux (same ``CONTAM_DMAG`` criterion used for the target
    aperture heuristic). When Gaia magnitudes are unavailable, any neighbour
    within the separation threshold is considered contaminating.
    """
    if (
        gaia_df is None
        or not len(gaia_df)
        or (source_coords is None and getattr(ref, "wcs", None) is None)
        or len(ref.sources) < 2
    ):
        return []
    try:
        if source_coords is None:
            coords = np.array([s.coords for s in ref.sources], dtype=float)
            source_coords = ref.wcs.pixel_to_world(*coords.T)
        if not _skycoord_has_finite_data(source_coords):
            return None
        gaia_coords = SkyCoord(gaia_df.ra.values, gaia_df.dec.values, unit="deg")
        match_idx, match_sep, _ = source_coords.match_to_catalog_sky(gaia_coords)
        match_sep_arcsec = np.asarray(np.atleast_1d(match_sep.arcsec), dtype=float)
        mags = None
        if "phot_g_mean_mag" in gaia_df:
            mags = np.asarray(gaia_df.phot_g_mean_mag.values, dtype=float)
        nearby: list[int] = []
        for src_idx, (gidx, sep_arcsec) in enumerate(zip(match_idx, match_sep_arcsec)):
            if src_idx == target_index or not np.isfinite(sep_arcsec):
                continue
            if sep_arcsec > AVOID_NEARBY_STAR_MATCH_ARCSEC:
                continue
            seps = np.asarray(
                gaia_coords[gidx].separation(gaia_coords).arcsec, dtype=float
            )
            mask = np.ones(len(seps), dtype=bool)
            mask[int(gidx)] = False
            if mags is not None and np.isfinite(mags[int(gidx)]):
                contam = _contaminant_seps(
                    seps[mask], mags[mask], float(mags[int(gidx)])
                )
                if len(contam) and float(contam.min()) <= float(max_sep_arcsec):
                    nearby.append(int(src_idx))
            else:
                neigh = np.sort(seps[mask & np.isfinite(seps)])
                if len(neigh) and float(neigh[0]) <= float(max_sep_arcsec):
                    nearby.append(int(src_idx))
        return sorted(set(nearby))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"nearby-star Gaia screening failed ({exc})")
        return None


#: brightest stars whose transferred sky positions are checked against Gaia
TRANSFERRED_WCS_CHECK_STARS = 30
#: fraction of those that must have a Gaia source within
#: AVOID_NEARBY_STAR_MATCH_ARCSEC for the transferred positions to be used
TRANSFERRED_WCS_MIN_MATCH_FRACTION = 0.5


def _transferred_gaia_neighbour_inputs(ref, target_donors, target_coord, pixel_scale):
    """Gaia rows and source sky positions for the neighbour check of a band
    without a usable WCS, taken from a band whose WCS is trusted (#152).

    This band's detections are registered onto a donor band's field and
    projected with its WCS, then checked against Gaia: enough of the
    brightest stars must have a Gaia source within the neighbour check's own
    match radius. Returns ``(gaia_df, source_coords, None)``, or
    ``(None, None, reason)`` when the positions cannot be transferred.
    """
    if not target_donors or not any(d.wcs is not None for d in target_donors):
        return None, None, "no band with a trusted WCS to transfer from"
    coords = np.array([s.coords for s in ref.sources], dtype=float)
    transfers = cross_band.sky_coords_from_donors(
        target_donors, coords, getattr(ref, "fwhm", np.nan)
    )
    bands = ",".join(d.band for d in target_donors if d.wcs is not None)
    skip_reason = f"the {bands}-band field(s) do not register onto this band"
    best_match = -1
    gaia_df = gaia_coords = None
    for source_coords, band, registered in transfers:
        if target_coord is None or gaia_coords is None:
            center = target_coord
            if center is None:
                center = SkyCoord(
                    float(np.median(source_coords.ra.deg)),
                    float(np.median(source_coords.dec.deg)),
                    unit="deg",
                )
            rows = _frame_gaia_rows(ref, center, pixel_scale)
            gaia_df = (
                _gaia_df_at_epoch(rows, _observation_time(ref))
                if rows is not None
                else None
            )
            if gaia_df is None or gaia_df.empty:
                if target_coord is not None:
                    return None, None, "no Gaia catalog"
                if best_match < 0:
                    skip_reason = "no Gaia catalog"
                continue
            gaia_coords = SkyCoord(
                gaia_df.ra.to_numpy(), gaia_df.dec.to_numpy(), unit="deg"
            )

        n_check = min(len(source_coords), TRANSFERRED_WCS_CHECK_STARS)
        _, sep, _ = source_coords[:n_check].match_to_catalog_sky(gaia_coords)
        matched = int(np.sum(sep.arcsec <= AVOID_NEARBY_STAR_MATCH_ARCSEC))
        needed = max(
            cross_band.MIN_REGISTERED_STARS,
            int(np.ceil(TRANSFERRED_WCS_MIN_MATCH_FRACTION * n_check)),
        )
        if matched >= needed:
            logger.info(
                f"Gaia neighbour check uses sky positions transferred from the "
                f"{band}-band WCS ({registered} registered stars; {matched}/{n_check} "
                f"of the brightest match Gaia within "
                f"{AVOID_NEARBY_STAR_MATCH_ARCSEC:g} arcsec)"
            )
            return gaia_df, source_coords, None
        if matched > best_match:
            best_match = matched
            skip_reason = (
                f"positions transferred from the {band}-band WCS match Gaia for "
                f"only {matched}/{n_check} of the brightest stars"
            )
    return None, None, skip_reason


def build_reference(
    ref_file,
    target_coord,
    aper_radii=None,
    rin=None,
    rout=None,
    scale=False,
    ccd_trim_size_yx: tuple[int, int] = CCD_TRIM_SIZE_YX,
    max_num_stars: int = MAX_NUM_STARS,
    min_star_separation: float = MIN_STAR_SEPARATION,
    cutout_size: int | None = None,
    target_index_override: int | Literal["append"] | None = None,
    target_pixel_override: np.ndarray | tuple[float, float] | None = None,
    target_pixel_fallback: np.ndarray | tuple[float, float] | None = None,
    min_area: int = MIN_STAR_AREA,
    plot_gaia_sources: bool = False,
    edge_margin: int | None = EDGE_MARGIN_PIX,
    avoid_nearby_star: float | str | None = None,
    annulus_pix: tuple[float, float] | None = None,
    annulus_gap: float | None = None,
    bad_pixel_map: np.ndarray | None = None,
    centroid_method: str = CENTROID_METHOD,
    source_indices: list[int] | None = None,
    require_alignment: bool = False,
    target_donors: list[cross_band.TargetDonor] | None = None,
    min_axis_ratio: float = MIN_AXIS_RATIO,
    min_area_sigma: float = MIN_AREA_SIGMA,
):
    """Build the reference image, target index and aperture geometry.

    PIXSCALE and saturation are read from the reference image header
    (not hardcoded or taken from a probe frame).

    If ``aper_radii`` is provided, the explicit grid (and ``rin``/``rout``) is
    used and the Gaia heuristic is skipped. ``scale`` selects pixel
    (``False``) vs FWHM (``True``) units for the photometry blocks.

    If ``target_index_override`` is given, it bypasses the Gaia cross-match.
    If ``target_pixel_override`` is given, the nearest detected source to that
    pixel coordinate is used as the target unconditionally (no astrometric
    match is attempted first).

    If ``target_pixel_fallback`` is given, it is only consulted when this
    band *has* a usable WCS but the astrometric cross-match against it still
    misses (separation > 5 arcsec for every detected source) -- e.g. a WCS
    solution that is present and invertible but locally inaccurate for this
    particular frame. Rather than failing the band, the nearest detected
    source to ``target_pixel_fallback`` (typically the median target pixel
    already located by other bands) is used instead.

    ``target_donors`` are the bands whose target was located. When given,
    the override and fallback pixels are replaced by the donors' target
    carried through a registration of their fields onto this band's
    detections (:func:`_donor_target_pixel`), since cameras do not share
    detector pixels.

    When neither the astrometric match nor a fallback locates the target,
    :class:`TargetNotFoundError` is raised; no source is guessed.

    When ``plot_gaia_sources`` is set and the reference WCS can project the
    target coordinate, the Gaia catalog around the target is fetched (or reused
    from cache) and returned under ``gaia_df`` so the aperture/stack zoom plots
    can overlay Gaia source positions, even when the Gaia contamination
    heuristic is bypassed by an explicit aperture grid.

    Parameters
    ----------
    bad_pixel_map : np.ndarray, optional
        Boolean array marking bad pixels (True = bad pixel). Applied to reference
        image before source detection to mask detector defects.
    """
    ref = FITSImage(ref_file)
    instrument = get_instrument(ref.header)
    if instrument == "sinistro":
        confmode = str(ref.header.get("CONFMODE", ""))
        pix_key = "sinistro_2x2" if "2x2" in confmode else "sinistro_full"
    else:
        pix_key = instrument
    pixel_scale, pixel_scale_source = resolve_pixel_scale(ref.header, pix_key)
    saturation, saturation_source = resolve_saturation(
        ref.header, instrument, ref.telescope
    )
    ref.telescope.saturation = saturation
    ref.telescope.pixel_scale = pixel_scale
    logger.info(
        f"{Path(ref_file).name}: PIXSCALE={pixel_scale} ({pixel_scale_source}) "
        f"saturation={saturation} ({saturation_source}) instrument={instrument}"
    )
    if pixel_scale_source.startswith("guess"):
        logger.warning(
            f"{Path(ref_file).name}: pixel scale unknown for instrument "
            f"{instrument!r}; assuming {pixel_scale} arcsec/px. Gaia matching "
            "radii and arcsec labels depend on it"
        )
    _log_noise_model(ref, Path(ref_file).name)
    reference_sequence(
        ccd_trim_size_yx=ccd_trim_size_yx,
        max_num_stars=max_num_stars,
        min_star_separation=min_star_separation,
        cutout_size=CUTOUT_SIZE if cutout_size is None else cutout_size,
        min_area=min_area,
        min_axis_ratio=min_axis_ratio,
        min_area_sigma=min_area_sigma,
        bad_pixel_map=bad_pixel_map,
        centroid_method=centroid_method,
        source_indices=source_indices,
        require_alignment=require_alignment,
    ).run(ref, show_progress=False)
    _log_axis_ratio_rejections(ref, min_axis_ratio, f"{Path(ref_file).name} reference")
    _log_compact_rejections(ref, min_area_sigma, f"{Path(ref_file).name} reference")
    ref, cutout_size = adapt_cutout_size(ref, cutout_size, centroid_method)

    rejected_wcs = None
    verdict = None
    if (
        target_index_override is None
        and target_pixel_override is None
        and target_coord is not None
    ):
        verdict = check_reference_wcs(
            ref, target_coord, pixel_scale, Path(ref_file).name
        )
        if (
            verdict.header_check
            and verdict.header_check.is_verifiable
            and not verdict.trusted
        ):
            rejected_wcs = TargetNotFoundError(
                f"target not located: {verdict.summary()}. Set the target index with --tID."
            )
            rejected_wcs.ref = ref

    method = "wcs_match"
    if target_index_override == "append":
        target_index_override = len(ref.sources)
    if target_index_override is not None:
        if target_index_override == len(ref.sources) and target_coord is not None:
            method = (
                "force_added_coordinate"
                if _finite_world_to_pixel(getattr(ref, "wcs", None), target_coord)
                is not None
                else "force_added_image_center"
            )
            ref, target_index = _append_target_source(
                ref, target_coord, cutout_size, centroid_method
            )
        else:
            method = "explicit_index"
            target_index = target_index_override
    elif target_pixel_override is not None:
        method = "other_band_pixel"
        target_pixel_override = _donor_target_pixel(
            ref, target_donors, target_pixel_override
        )
        target_index, target_pixel_distance = _nearest_source_index(
            ref, target_pixel_override
        )
        logger.info(
            f"inferred target idx {target_index} from pixel position "
            f"({float(target_pixel_override[0]):.1f}, {float(target_pixel_override[1]):.1f}); "
            f"nearest source distance {target_pixel_distance:.1f} px"
        )
    elif (
        pixel := trusted_target_pixel(ref, target_coord, verdict)
    ) is not None and not _target_wcs_match_found(ref, target_coord):
        method = "added_at_trusted_wcs"
        logger.info(
            f"undetected target added at trusted WCS pixel "
            f"({pixel[0]:.2f}, {pixel[1]:.2f})"
        )
        # No target was detected here to centroid. Keep the sky position.
        ref, target_index = _append_target_source(ref, target_coord, cutout_size, None)
    elif target_pixel_fallback is not None and (
        rejected_wcs or not _target_wcs_match_found(ref, target_coord)
    ):
        target_pixel_fallback = _donor_target_pixel(
            ref, target_donors, target_pixel_fallback
        )
        try:
            target_index, fallback_distance = _nearest_source_index(
                ref, target_pixel_fallback
            )
        except ValueError as exc:
            logger.warning(f"target pixel fallback also unusable ({exc})")
            if rejected_wcs:
                raise rejected_wcs from exc
            target_index = find_target_index(ref, target_coord)
        else:
            method = "other_band_pixel"
            logger.info(
                f"own WCS-based match missed the target; inferred target idx "
                f"{target_index} instead from other bands' pixel position "
                f"({float(target_pixel_fallback[0]):.1f}, "
                f"{float(target_pixel_fallback[1]):.1f}); nearest source "
                f"distance {fallback_distance:.1f} px"
            )
    elif rejected_wcs:
        raise rejected_wcs
    else:
        target_index = find_target_index(ref, target_coord)
    # Validate against the actual number of kept sources (which may be fewer
    # than max_num_stars in sparse fields). An out-of-range target index would
    # otherwise surface as a cryptic IndexError deep inside auto_diff_1d.
    n_sources = len(ref.sources)
    if not (0 <= target_index < n_sources):
        raise ValueError(
            f"--tID {target_index} out of range: only {n_sources} sources kept "
            f"(valid 0..{n_sources - 1}, or {n_sources} with --target_coord to "
            f"force-add the target); increase --max_num_stars or pick a lower --tID"
        )
    extent = None
    aper_radii_was_custom = aper_radii is not None
    if aper_radii_was_custom:
        unit = "fwhm" if scale else "pix"
        logger.info(
            f"using custom apertures: {len(aper_radii)} radii in "
            f"[{aper_radii.min():g}, {aper_radii.max():g}] {unit}, "
            f"annulus ({rin:g}, {rout:g}) {unit}"
        )
    else:
        if annulus_pix is None:
            extent = _reference_psf_extent(ref)
        aper_radii, rin, rout = gaia_aperture_radii(
            ref,
            target_index,
            target_coord,
            annulus_pix=annulus_pix,
            annulus_gap=annulus_gap,
            extent=extent,
        )
    # The default path above already queried (and cached) Gaia; for an explicit
    # aperture grid we only query when the overlay was requested. Reusing the
    # per-run cache means this never triggers a second network round-trip.
    gaia_df = None
    overlay_wcs_ok = _wcs_can_project(getattr(ref, "wcs", None), target_coord)
    if plot_gaia_sources and not overlay_wcs_ok:
        logger.warning("Gaia overlay skipped: reference image has no usable WCS")
    if (
        not aper_radii_was_custom or plot_gaia_sources or avoid_nearby_star is not None
    ) and overlay_wcs_ok:
        gaia_df = _gaia_catalog_df(ref, target_index, target_coord, pixel_scale)
    # Without its own WCS a band can still check comparison stars against Gaia
    # through a solved band's WCS (#152); these inputs serve only that check.
    neighbour_gaia_df, neighbour_coords, gaia_check_skipped = gaia_df, None, None
    if avoid_nearby_star is not None and not overlay_wcs_ok:
        neighbour_gaia_df, neighbour_coords, gaia_check_skipped = (
            _transferred_gaia_neighbour_inputs(
                ref, target_donors, target_coord, pixel_scale
            )
        )
    elif avoid_nearby_star is not None and gaia_df is None:
        gaia_check_skipped = "no Gaia catalog"
    elif avoid_nearby_star is not None and gaia_df.empty:
        gaia_check_skipped = "no Gaia source on the frame"
    logger.info(
        f"reference {Path(ref_file).name}: FWHM {float(ref.fwhm):.2f} px, "
        f"target idx {target_index}"
    )
    margin = resolve_edge_margin(edge_margin, cutout_size)
    edge_cids = _edge_source_indices(ref, margin, target_index)
    if margin > 0:
        # The target is protected from edge_cids, but warn when it lands inside
        # the margin: its aperture/cutout may spill off-chip and it can drift out
        # of the FOV during the night — a data-quality heads-up, not a drop.
        ny, nx = ref.shape
        tx, ty = ref.sources[target_index].coords
        if tx < margin or tx > nx - 1 - margin or ty < margin or ty > ny - 1 - margin:
            logger.warning(
                f"target (idx {target_index}) is within {margin} px of a CCD "
                f"edge at ({tx:.0f}, {ty:.0f}); keeping it but its aperture may "
                f"clip the border"
            )
        if edge_cids:
            logger.info(
                f"edge exclusion ({margin} px margin): {len(edge_cids)} "
                f"comparison star(s) flagged near border: {edge_cids}"
            )
    nearby_cids: list[int] = []
    nearby_sep_arcsec = resolve_avoid_nearby_star_arcsec(
        avoid_nearby_star, float(ref.fwhm), pixel_scale
    )
    nearby_sep_pix = (
        float(nearby_sep_arcsec) / pixel_scale
        if nearby_sep_arcsec is not None
        else None
    )
    if nearby_sep_arcsec is not None:
        detected_nearby = _nearby_detected_source_indices(
            ref, nearby_sep_pix, target_index
        )
        gaia_nearby = _nearby_gaia_source_indices(
            ref,
            neighbour_gaia_df,
            nearby_sep_arcsec,
            target_index,
            source_coords=neighbour_coords,
        )
        if gaia_nearby is None:
            gaia_nearby = []
            gaia_check_skipped = "the Gaia screening failed"
        if gaia_check_skipped is not None:
            reason = gaia_check_skipped
            if not overlay_wcs_ok:
                reason = f"reference has no usable WCS and {reason}"
            logger.warning(
                f"Gaia neighbour check for comparison stars skipped ({reason}); "
                "only detected neighbours are excluded"
            )
        nearby_cids = sorted(set(detected_nearby) | set(gaia_nearby))
        if nearby_cids:
            mode = "detected" if gaia_check_skipped is not None else "Gaia+detected"
            logger.info(
                f"nearby-star exclusion ({nearby_sep_arcsec:.2f} arcsec = "
                f"{nearby_sep_pix:.1f} px, {mode}): {len(nearby_cids)} "
                f"comparison star(s) flagged: {nearby_cids}"
            )
    saturated_cids = _saturated_source_indices(ref, saturation, target_index)
    if saturated_cids:
        logger.info(
            f"saturation exclusion ({saturation} {pixel_unit(ref.header)}): "
            f"{len(saturated_cids)} "
            f"comparison star(s) flagged as saturated: {saturated_cids}"
        )
    return dict(
        ref=ref,
        target_index=target_index,
        identification_method=method,
        psf_extent=extent,
        aper_radii=aper_radii,
        rin=rin,
        rout=rout,
        scale=scale,
        gaia_df=gaia_df,
        edge_cids=edge_cids,
        saturated_cids=saturated_cids,
        nearby_cids=nearby_cids,
        nearby_sep_arcsec=nearby_sep_arcsec,
        nearby_sep_pix=nearby_sep_pix,
        cutout_size=cutout_size,
    )


# --------------------------- per-band reduction ---------------------------


def photometry_sequence(
    ref,
    aper_radii,
    rin,
    rout,
    scale=False,
    ccd_trim_size_yx: tuple[int, int] = CCD_TRIM_SIZE_YX,
    max_num_stars: int = MAX_NUM_STARS,
    min_star_separation: float = MIN_STAR_SEPARATION,
    cutout_size: int = CUTOUT_SIZE,
    n_stars_align: int | None = None,
    target_index: int = 0,
    min_area: int = MIN_STAR_AREA,
    bad_pixel_map: np.ndarray | None = None,
    centroid_method: str = CENTROID_METHOD,
    workers: int | None = None,
    chunksize: int = 1,
    centroid_sample_files=(),
    min_axis_ratio: float = MIN_AXIS_RATIO,
    min_area_sigma: float = MIN_AREA_SIGMA,
) -> SequenceParallel:
    """Parallel per-image photometry sequence (mirrors the notebook).

    Parameters
    ----------
    bad_pixel_map : np.ndarray, optional
        Boolean array marking bad pixels (True = bad). Applied to all frames
        to mask detector defects before photometry.
    """
    requested = len(ref.sources) if n_stars_align is None else n_stars_align
    n_stars_align = min(requested, len(ref.sources), max_num_stars)
    if n_stars_align < 3:
        raise ValueError(
            f"Alignment requires at least 3 stars; reference has {len(ref.sources)} "
            f"sources, requested {requested}, max_num_stars={max_num_stars}"
        )
    if n_stars_align < requested:
        logger.info(f"capping alignment stars from {requested} to {n_stars_align}")

    def alignment_blocks():
        return [
            blocks.Trim(ccd_trim_size_yx),
            MaskBadPixels(bad_pixel_map),
            blocks.PointSourceDetection(
                n=max_num_stars,
                min_area=min_area,
                min_axis_ratio=min_axis_ratio,
                min_area_sigma=min_area_sigma,
                min_separation=min_star_separation,
                min_sources=2,
            ),
            blocks.Cutouts(shape=cutout_size),
            blocks.MedianEPSF(),
            blocks.Gaussian2D(ref),
            blocks.ComputeTransformTwirl(ref, n=n_stars_align),
            blocks.AlignReferenceSources(
                ref, discard_tolerance=ALIGN_DISCARD_TOLERANCE
            ),
        ]

    centroid = _photometry_centroid_block(
        centroid_method, ref, centroid_sample_files, alignment_blocks
    )
    blocks_list = alignment_blocks()
    blocks_list += [
        centroid,
        blocks.AperturePhotometry(aper_radii, scale=scale),
        blocks.AnnulusBackground(rin=rin, rout=rout, scale=scale),
        MeasurePeaks(radius=float(np.max(aper_radii)), scale=scale),
        blocks.Del("data", "cutouts"),
    ]

    # Resolve the airmass header keyword from the telescope config so the header
    # keyword takes precedence over a hardcoded name (e.g. MuSCAT writes SECZ, not
    # AIRMASS). Falls back to "AIRMASS" when no telescope keyword is available.
    airmass_keyword = (
        getattr(getattr(ref, "telescope", None), "keyword_airmass", "AIRMASS")
        or "AIRMASS"
    )
    exposure_keyword = (
        getattr(getattr(ref, "telescope", None), "keyword_exposure_time", "EXPTIME")
        or "EXPTIME"
    )

    return SequenceParallel(
        processes=workers,
        chunksize=chunksize,
        blocks=blocks_list,
        data_blocks=[
            blocks.GetFluxes(
                "fwhm",
                time="midpoint_jd",
                frame=lambda im: Path(im.metadata["path"]).name,
                airmass=lambda im: _header_airmass(im.header, airmass_keyword),
                dx=lambda im: (
                    im.transform.translation[0]
                    if hasattr(im, "transform") and im.transform is not None
                    else float("nan")
                ),
                dy=lambda im: (
                    im.transform.translation[1]
                    if hasattr(im, "transform") and im.transform is not None
                    else float("nan")
                ),
                peak=lambda im: (
                    im.computed["peaks"][target_index]
                    if "peaks" in im.computed
                    and len(im.computed["peaks"]) > target_index
                    else float("nan")
                ),
                # every source's peak, for per-frame saturation screening
                # (#55 A10); "_" keeps it out of the CSV columns.
                _peaks=_frame_peaks,
                # exposure time per frame, for the optional scintillation
                # term in the per-star errors (#116)
                _exptime=lambda im: _header_float(im.header, exposure_keyword),
            ),
        ],
    )


def _frame_peaks(im) -> np.ndarray:
    """Peak of every source in ``im`` (NaN when not measured)."""
    n_sources = len(im.sources)
    peaks = im.computed.get("peaks")
    if peaks is None or len(peaks) != n_sources:
        return np.full(n_sources, np.nan)
    return np.asarray(peaks, dtype=float)


def _saturated_over_time(
    peaks: np.ndarray, limit: float, target_index: int
) -> tuple[list[int], float]:
    """Comparisons saturated too often, and the target's saturated fraction.

    ``peaks`` is ``(n_frames, n_sources)``. A source's fraction counts only
    frames with a finite peak. A comparison is excluded when it reaches
    ``limit`` in more than ``MAX_SATURATED_FRAME_FRACTION`` of frames and in
    more than one frame, so a single cosmic-ray hit does not reject a star.
    """
    peaks = np.atleast_2d(np.asarray(peaks, dtype=float))
    finite = np.isfinite(peaks)
    n_valid = finite.sum(axis=0)
    n_saturated = (finite & (peaks >= limit)).sum(axis=0)
    fraction = np.divide(
        n_saturated,
        n_valid,
        out=np.zeros(n_valid.shape, dtype=float),
        where=n_valid > 0,
    )
    excluded = (n_saturated > 1) & (fraction > MAX_SATURATED_FRAME_FRACTION)
    target_fraction = 0.0
    if 0 <= target_index < excluded.size:
        excluded[target_index] = False
        target_fraction = float(fraction[target_index])
    return sorted(int(i) for i in np.flatnonzero(excluded)), target_fraction


def _apply_saturation_exclusion(
    band: str,
    saturated: list[int],
    avoid: list[int] | None,
    cids: list[int] | None,
    target_index: int,
    n_sources: int,
) -> tuple[list[int] | None, list[int] | None]:
    """Add saturated IDs to the avoid pool and strip them from explicit cIDs.

    Raises ``ValueError`` when no comparison star would remain: saturated
    stars are never re-admitted to keep a band alive (#55 A11).
    """
    if not saturated:
        return avoid, cids
    current = set(avoid or [])
    candidates = [i for i in range(n_sources) if i != target_index and i not in current]
    if candidates and all(i in set(saturated) for i in candidates):
        raise ValueError(
            f"[{band}] saturation screening leaves no usable comparison stars "
            f"(saturated IDs {sorted(saturated)})"
        )
    avoid = sorted(current | set(saturated))
    if cids is not None:
        removed = [c for c in cids if c in set(saturated)]
        if removed:
            logger.warning(f"[{band}] dropping saturated explicit cID(s) {removed}")
        cids = [c for c in cids if c not in set(saturated)]
        if not cids:
            logger.warning(
                f"[{band}] all explicit cIDs are saturated; falling back to auto-selection"
            )
            cids = None
    return avoid, cids


def _screen_saturation_over_time(
    band: str,
    files,
    phot,
    avoid: list[int] | None,
    cids: list[int] | None,
    target_index: int,
    n_sources: int,
) -> tuple[list[int] | None, list[int] | None, list[int], float]:
    """Exclude comparisons that saturate in too many frames (#55 A10).

    The reference-frame screen sees one frame; a star can saturate later as
    seeing or focus changes. Uses every frame's measured peaks against this
    band's own saturation limit. Returns ``(avoid, cids, saturated_ids,
    target_fraction)``; ``target_fraction`` is NaN when not screened.
    """
    first = FITSImage(files[0])
    header = first.header
    limit, origin = resolve_saturation(header, get_instrument(header), first.telescope)
    values = getattr(phot.data[0], "values", None) or {}
    peaks = np.asarray(values.get("_peaks", []), dtype=float)
    if limit is None or peaks.ndim != 2 or peaks.shape[1] != n_sources:
        logger.warning(
            f"[{band}] per-frame saturation not screened "
            f"({'limit unknown' if limit is None else 'peaks unavailable'})"
        )
        return avoid, cids, [], float("nan")
    saturated, target_fraction = _saturated_over_time(peaks, limit, target_index)
    unit = pixel_unit(header)
    logger.info(
        f"[{band}] per-frame saturation ({limit} {unit}, {origin}) over "
        f"{len(peaks)} frames: comparison IDs saturated in "
        f">{MAX_SATURATED_FRAME_FRACTION:.0%} of frames: {saturated or 'none'}"
    )
    if target_fraction > 0:
        logger.warning(
            f"[{band}] target {target_index} reaches the saturation limit "
            f"({limit} {unit}) in {target_fraction:.1%} of frames"
        )
    avoid, cids = _apply_saturation_exclusion(
        band, saturated, avoid, cids, target_index, n_sources
    )
    return avoid, cids, saturated, target_fraction


def _select_stack_frames(files, n: int) -> list:
    """Pick ``n`` evenly-spaced frames to build a display stack (or a single
    representative middle frame when ``n <= 1``)."""
    if n <= 1 or len(files) <= 1:
        return [files[len(files) // 2]]
    if len(files) <= n:
        return list(files)
    idx = np.linspace(0, len(files) - 1, n).round().astype(int)
    return [files[i] for i in sorted(dict.fromkeys(idx.tolist()))]


def _warp_onto_reference(image, shared_ref):
    """Warp ``image.data`` onto ``shared_ref``'s pixel grid via the twirl
    transform (``image.sources`` must already be detected).

    ``image.transform`` maps this frame's coordinates to the reference frame, so
    its inverse maps reference-grid pixels back to this frame -- exactly the
    ``inverse_map`` ``skimage.warp`` needs to resample the frame onto the
    reference grid (mirrors ``plot_alignment``). Returns the warped 2-D array or
    ``None`` if the transform cannot be solved.
    """
    from skimage.transform import warp

    blocks.ComputeTransformTwirl(shared_ref).run(image)
    transform = getattr(image, "transform", None)
    if transform is None:
        return None
    data = np.asarray(image.data, dtype=float)
    return warp(
        data,
        transform.inverse,
        output_shape=shared_ref.data.shape,
        cval=float(np.nanmedian(data)),
        order=1,
        preserve_range=True,
    )


def _frame_alignment_sequence(
    *,
    ccd_trim_size_yx,
    max_num_stars,
    min_star_separation,
    min_area,
    bad_pixel_map,
    min_axis_ratio=MIN_AXIS_RATIO,
    min_area_sigma=MIN_AREA_SIGMA,
) -> Sequence:
    """Lightweight detection sequence for solving a frame's alignment transform
    (mirrors ``plot_alignment``): trim, mask bad pixels, detect sources. Only
    source positions are needed to solve the twirl transform, so the PSF /
    centroid / photometry blocks of ``reference_sequence`` are intentionally
    omitted -- important when median-stacking many frames per band."""
    return Sequence(
        [
            blocks.Trim(ccd_trim_size_yx),
            MaskBadPixels(bad_pixel_map),
            blocks.PointSourceDetection(
                n=max_num_stars,
                min_area=min_area,
                min_separation=min_star_separation,
                min_axis_ratio=min_axis_ratio,
                min_area_sigma=min_area_sigma,
            ),
        ]
    )


def _build_display_reference(
    files,
    shared_ref,
    *,
    ccd_trim_size_yx,
    max_num_stars,
    min_star_separation,
    cutout_size,
    min_area,
    bad_pixel_map,
    min_axis_ratio=MIN_AXIS_RATIO,
    min_area_sigma=MIN_AREA_SIGMA,
    n_stack: int = 1,
):
    """Per-band display reference *on the shared reference grid*, built from THIS
    band's own science frames.

    Under ``--ref_band`` every band is reduced against a frame drawn from the
    reference band, so ``band_results[band]["ref"]`` is identical across bands
    and the reference-frame plots (``_ref``/``_apertures``/``_cutouts``/
    ``_stacks``) collapse to the same image. Each selected own frame is aligned
    (warped) onto ``shared_ref``'s grid via the twirl transform, and ``n_stack``
    frames are median-combined (``n_stack == 1`` uses a single representative
    frame). Because the result lives on the reference grid, the shared source
    catalog, WCS and target index stay valid, so every existing overlay and
    cross-band ID mapping carries over unchanged.

    Returns a new ``Image`` (own data on the reference grid, shared-ref
    sources/WCS, this band's header, own per-source cutouts) or ``None`` on
    failure, in which case the caller falls back to ``shared_ref``.
    """
    if not files:
        return None
    warped = []
    own_frame = None
    detect = _frame_alignment_sequence(
        ccd_trim_size_yx=ccd_trim_size_yx,
        max_num_stars=max_num_stars,
        min_star_separation=min_star_separation,
        min_area=min_area,
        min_axis_ratio=min_axis_ratio,
        min_area_sigma=min_area_sigma,
        bad_pixel_map=bad_pixel_map,
    )
    for f in _select_stack_frames(files, n_stack):
        try:
            img = FITSImage(f)
            detect.run(img, show_progress=False)
            w = _warp_onto_reference(img, shared_ref)
        except Exception as exc:  # noqa: BLE001 - display-only; never break reduction
            logger.warning(f"[{Path(f).name}] display-frame alignment failed ({exc})")
            continue
        if w is not None:
            warped.append(w)
            if own_frame is None:
                own_frame = img
    if not warped:
        return None

    data = warped[0] if len(warped) == 1 else easy_median(warped)
    display = shared_ref.copy()
    display.data = np.asarray(data, dtype=float)
    # Actual stack depth (frames can fail alignment), for the _stacks caption.
    display.computed["n_stacked"] = len(warped)
    if own_frame is not None:
        display.header = own_frame.header
        # Show this band's own saturation level on the radial-profile plots.
        display.telescope.saturation, _ = resolve_saturation(
            own_frame.header, get_instrument(own_frame.header), own_frame.telescope
        )
    # Per-source cutout thumbnails must reflect the band's own data, not the
    # shared reference frame carried over by ``copy()``.
    display.computed.pop("cutouts", None)
    try:
        blocks.Cutouts(shape=cutout_size, wcs=True).run(display)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"display-reference cutout recompute failed ({exc})")
    return display


def _band_saturation_indices(
    files,
    ref,
    target_index,
    aperture_radius,
    *,
    ccd_trim_size_yx,
    max_num_stars,
    min_star_separation,
    min_area,
    bad_pixel_map,
    min_axis_ratio=MIN_AXIS_RATIO,
    min_area_sigma=MIN_AREA_SIGMA,
):
    """Screen shared IDs on one native band frame, without resampling pixels.

    Use the middle frame, independently of display stacking. The largest
    requested aperture is checked so no candidate aperture includes a saturated
    pixel. Unmeasurable comparison apertures are excluded as unverified.
    """
    path = _select_stack_frames(files, 1)[0]
    image = FITSImage(path)
    limit, origin = resolve_saturation(
        image.header, get_instrument(image.header), image.telescope
    )
    if limit is None:
        logger.warning(
            f"[{Path(path).name}] per-band saturation unknown; "
            "not borrowing the shared reference band's limit or exclusions"
        )
        return []
    if not np.isfinite(aperture_radius) or aperture_radius <= 0:
        raise ValueError("per-band saturation requires a positive aperture radius")
    _frame_alignment_sequence(
        ccd_trim_size_yx=ccd_trim_size_yx,
        max_num_stars=max_num_stars,
        min_star_separation=min_star_separation,
        min_area=min_area,
        min_axis_ratio=min_axis_ratio,
        min_area_sigma=min_area_sigma,
        bad_pixel_map=bad_pixel_map,
    ).run(image, show_progress=False)
    blocks.ComputeTransformTwirl(ref, n=max_num_stars).run(image)
    transform = getattr(image, "transform", None)
    if image.discard or transform is None:
        raise ValueError(f"per-band saturation alignment failed for {path}")
    coords = transform.inverse(ref.sources.coords)
    saturated, unknown = [], []
    ny, nx = image.data.shape
    for idx, (x, y) in enumerate(coords):
        if not np.isfinite([x, y]).all():
            unknown.append(idx)
            continue
        x0, x1 = (
            max(0, int(np.floor(x - aperture_radius))),
            min(nx, int(np.ceil(x + aperture_radius)) + 1),
        )
        y0, y1 = (
            max(0, int(np.floor(y - aperture_radius))),
            min(ny, int(np.ceil(y + aperture_radius)) + 1),
        )
        if x0 >= x1 or y0 >= y1:
            unknown.append(idx)
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        pixels = image.data[y0:y1, x0:x1][
            (xx - x) ** 2 + (yy - y) ** 2 <= aperture_radius**2
        ]
        if np.any(pixels >= limit):
            saturated.append(idx)
        elif (
            pixels.size == 0
            or not np.isfinite(pixels).all()
            or (
                x - aperture_radius < 0
                or x + aperture_radius > nx - 1
                or y - aperture_radius < 0
                or y + aperture_radius > ny - 1
            )
        ):
            unknown.append(idx)
    if target_index in saturated:
        logger.warning(
            f"[{Path(path).name}] target {target_index} is saturated; retaining target"
        )
    if unknown:
        logger.warning(f"[{Path(path).name}] unverified per-band apertures: {unknown}")
    excluded = sorted((set(saturated) | set(unknown)) - {target_index})
    logger.info(
        f"[{Path(path).name}] per-band saturation screening: "
        f"limit={limit} {pixel_unit(image.header)} ({origin}), "
        f"saturated IDs={saturated}, excluded comparison IDs={excluded}"
    )
    return excluded


def run_band(
    band,
    files,
    ref_file,
    target_coord,
    aper_radii=None,
    rin=None,
    rout=None,
    scale=False,
    ccd_trim_size_yx: tuple[int, int] = CCD_TRIM_SIZE_YX,
    max_num_stars: int = MAX_NUM_STARS,
    min_star_separation: float = MIN_STAR_SEPARATION,
    cutout_size: int | None = None,
    n_stars_align: int | None = None,
    target_index_override: int | Literal["append"] | None = None,
    target_pixel_override: np.ndarray | tuple[float, float] | None = None,
    target_pixel_fallback: np.ndarray | tuple[float, float] | None = None,
    cids: list[int] | None = None,
    avoid_cids: list[int] | None = None,
    ref_source_positions: np.ndarray | None = None,
    min_area: int = MIN_STAR_AREA,
    plot_gaia_sources: bool = False,
    edge_margin: int | None = EDGE_MARGIN_PIX,
    avoid_nearby_star: float | str | None = None,
    annulus_pix: tuple[float, float] | None = None,
    annulus_gap: float | None = None,
    nan_imputation_method: str = "linear",
    bad_pixel_map: np.ndarray | None = None,
    centroid_method: str = CENTROID_METHOD,
    reference_source_indices: list[int] | None = None,
    display_stack_nframes: int = 1,
    workers: int | None = None,
    chunksize: int = 1,
    shared_reference: bool = False,
    keep_datacube: bool = False,
    precision: PrecisionOptions | None = None,
    outcome: dict | None = None,
    target_donors: list[cross_band.TargetDonor] | None = None,
    min_axis_ratio: float = MIN_AXIS_RATIO,
    min_area_sigma: float = MIN_AREA_SIGMA,
):
    """Full reduction for a single band. Returns a result dict or ``None``.
    PIXSCALE and saturation are read from the reference image header
    inside ``build_reference``. With ``shared_reference``, saturation exclusions
    are replaced by screening a native science frame from this band.

    When ``avoid_cids`` is given and ``ref_source_positions`` is set, the
    index list is cross-matched from the reference band's source catalog
    (pixel positions) to this band's sources via nearest-neighbor search.
    When ``ref_source_positions`` is ``None`` (the reference band itself),
    indices apply directly.

    Parameters
    ----------
    bad_pixel_map : np.ndarray, optional
        Boolean array marking bad pixels (True = bad pixel). Applied during
        photometry to mask detector defects (hot pixels, dead pixels).
    """
    logger.info(f"[{band}] {len(files)} frames; building reference")
    reference = build_reference(
        ref_file,
        target_coord,
        aper_radii=aper_radii,
        rin=rin,
        rout=rout,
        scale=scale,
        ccd_trim_size_yx=ccd_trim_size_yx,
        max_num_stars=max_num_stars,
        min_star_separation=min_star_separation,
        cutout_size=cutout_size,
        target_index_override=target_index_override,
        target_pixel_override=target_pixel_override,
        target_pixel_fallback=target_pixel_fallback,
        target_donors=target_donors,
        min_area=min_area,
        min_axis_ratio=min_axis_ratio,
        min_area_sigma=min_area_sigma,
        plot_gaia_sources=plot_gaia_sources,
        edge_margin=edge_margin,
        avoid_nearby_star=avoid_nearby_star,
        annulus_pix=annulus_pix,
        annulus_gap=annulus_gap,
        bad_pixel_map=bad_pixel_map,
        centroid_method=centroid_method,
        source_indices=reference_source_indices,
        require_alignment=True,
    )
    ref = reference["ref"]
    target_index = reference["target_index"]
    cutout_size = reference.get("cutout_size") or cutout_size or CUTOUT_SIZE

    ref_band_star_ids: list[int] | None = None
    if ref_source_positions is not None:
        this_positions = np.array([s.coords for s in ref.sources])
        if len(this_positions) > 0:
            from scipy.spatial import KDTree

            tree_ref = KDTree(ref_source_positions)
            ref_band_star_ids = []
            for i, pos in enumerate(this_positions):
                dist, nearest = tree_ref.query(pos)
                if dist < _CROSSMATCH_TOLERANCE_PX:
                    ref_band_star_ids.append(int(nearest))
                else:
                    ref_band_star_ids.append(-1)

        if len(this_positions) and 0 <= target_index < len(ref_source_positions):
            from scipy.spatial import KDTree

            tree = KDTree(this_positions)
            target_dist, mapped_target = tree.query(ref_source_positions[target_index])
            if target_dist < _CROSSMATCH_TOLERANCE_PX:
                target_index = int(mapped_target)
            else:
                logger.warning(
                    f"[{band}] target index {reference['target_index']} from reference band "
                    f"maps {target_dist:.1f} px away in this band (> {_CROSSMATCH_TOLERANCE_PX} px); "
                    "using reference-band index"
                )

    if outcome is not None:
        method = reference.get("identification_method")
        if ref_source_positions is not None and method:
            method = f"shared_reference_{method}"
        outcome.update(
            target_index=int(target_index),
            identification_method=method,
        )

    # Cross-match avoid_cids from ref-band index space -> this band's indices
    # via nearest-neighbor KDTree (ref_source_positions is pre-populated from
    # the reference band, so all bands share the same alignment frame).
    mapped_avoid: list[int] | None = None
    if avoid_cids:
        if ref_source_positions is not None:
            this_positions = np.array([s.coords for s in ref.sources])
            from scipy.spatial import KDTree

            tree = KDTree(this_positions)
            mapped_avoid = []
            for idx in avoid_cids:
                if not 0 <= idx < len(ref_source_positions):
                    logger.warning(
                        f"[{band}] avoid_cid {idx}: out of range "
                        f"(ref band has {len(ref_source_positions)} sources)"
                    )
                    continue
                dist, nearest = tree.query(ref_source_positions[idx])
                if dist < _CROSSMATCH_TOLERANCE_PX:
                    mapped_avoid.append(int(nearest))
                else:
                    logger.warning(
                        f"[{band}] avoid_cid {idx}: nearest source is "
                        f"{dist:.1f} px away (> {_CROSSMATCH_TOLERANCE_PX} px); skipping"
                    )
        else:
            mapped_avoid = list(avoid_cids)

    # Cross-match cids from ref-band index space -> this band's indices
    # via nearest-neighbor KDTree (ref_source_positions is pre-populated from
    # the reference band, so all bands share the same alignment frame).
    if cids is not None:
        if ref_source_positions is not None:
            this_positions = np.array([s.coords for s in ref.sources])
            from scipy.spatial import KDTree

            tree = KDTree(this_positions)
            mapped_cids = []
            for idx in cids:
                if not 0 <= idx < len(ref_source_positions):
                    logger.warning(
                        f"[{band}] cID {idx}: out of range "
                        f"(ref band has {len(ref_source_positions)} sources)"
                    )
                    continue
                dist, nearest = tree.query(ref_source_positions[idx])
                if dist < _CROSSMATCH_TOLERANCE_PX:
                    mapped_cids.append(int(nearest))
                else:
                    logger.warning(
                        f"[{band}] cID {idx}: nearest source is "
                        f"{dist:.1f} px away (> {_CROSSMATCH_TOLERANCE_PX} px); skipping"
                    )
            cids = mapped_cids
        else:
            cids = list(cids)

        # Filter avoided indices from explicit comparison list
        if mapped_avoid:
            cids = [c for c in cids if c not in mapped_avoid]
            if not cids:
                logger.warning(
                    f"[{band}] all explicit cIDs are in avoid list; "
                    f"falling back to auto-selection"
                )
                cids = None

    # Merge edge-star indices (computed on this band's reference frame, so already
    # in this band's index space) into the avoid pool. Done after the ref-band
    # cross-match so edge stars are not double-mapped. The target is already
    # protected inside build_reference, so it can never appear here.
    edge_cids = reference.get("edge_cids") or []
    if edge_cids:
        current_avoid = set(mapped_avoid or [])
        target_idx = target_index
        n_sources = len(ref.sources)
        candidates = [
            i for i in range(n_sources) if i != target_idx and i not in current_avoid
        ]
        after_edge = [i for i in candidates if i not in set(edge_cids)]
        if candidates and not after_edge:
            logger.warning(
                f"[{band}] edge exclusion ({edge_margin} px margin) would remove all comparison stars; "
                f"relaxing edge exclusion to preserve comparison pool"
            )
        else:
            mapped_avoid = sorted(current_avoid | set(edge_cids))
            # Explicit-cid mode diffs against ``cids`` directly (bypassing the avoid
            # mask), so edge stars must also be stripped from an explicit list.
            if cids is not None:
                cids = [c for c in cids if c not in set(edge_cids)]
                if not cids:
                    logger.warning(
                        f"[{band}] all explicit cIDs are near a CCD edge; "
                        f"falling back to auto-selection"
                    )
                    cids = None

    nearby_cids = reference.get("nearby_cids") or []
    if nearby_cids:
        current_avoid = set(mapped_avoid or [])
        target_idx = target_index
        n_sources = len(ref.sources)
        candidates = [
            i for i in range(n_sources) if i != target_idx and i not in current_avoid
        ]
        after_nearby = [i for i in candidates if i not in set(nearby_cids)]
        nearby_desc = reference.get("nearby_sep_arcsec")
        if candidates and not after_nearby:
            logger.warning(
                f"[{band}] nearby-star exclusion ({nearby_desc:.2f} arcsec) would remove all "
                f"comparison stars; relaxing nearby-star exclusion to preserve comparison pool"
            )
        else:
            mapped_avoid = sorted(current_avoid | set(nearby_cids))
            if cids is not None:
                cids = [c for c in cids if c not in set(nearby_cids)]
                if not cids:
                    logger.warning(
                        f"[{band}] all explicit cIDs fail nearby-star exclusion; "
                        f"falling back to auto-selection"
                    )
                    cids = None

    phot = photometry_sequence(
        ref,
        reference["aper_radii"],
        reference["rin"],
        reference["rout"],
        workers=workers,
        chunksize=chunksize,
        centroid_sample_files=files,
        scale=reference["scale"],
        ccd_trim_size_yx=ccd_trim_size_yx,
        max_num_stars=max_num_stars,
        min_star_separation=min_star_separation,
        cutout_size=cutout_size,
        n_stars_align=n_stars_align,
        target_index=target_index,
        min_area=min_area,
        min_axis_ratio=min_axis_ratio,
        min_area_sigma=min_area_sigma,
        bad_pixel_map=bad_pixel_map,
        centroid_method=centroid_method,
    )

    if shared_reference:
        radius = float(np.max(reference["aper_radii"]))
        if reference["scale"]:
            radius *= float(ref.fwhm)
        saturated_cids = _band_saturation_indices(
            files,
            ref,
            target_index,
            radius,
            ccd_trim_size_yx=ccd_trim_size_yx,
            max_num_stars=max_num_stars,
            min_star_separation=min_star_separation,
            min_area=min_area,
            min_axis_ratio=min_axis_ratio,
            min_area_sigma=min_area_sigma,
            bad_pixel_map=bad_pixel_map,
        )
    else:
        saturated_cids = reference.get("saturated_cids") or []
    mapped_avoid, cids = _apply_saturation_exclusion(
        band, saturated_cids, mapped_avoid, cids, target_index, len(ref.sources)
    )

    # ``target_index`` may be inferred from WCS, so parser-time validation of
    # an explicit --tID cannot protect this case.  Never mask the target as an
    # avoided comparison source: preserving its index with a sentinel value
    # would otherwise yield a plausible-looking but invalid normalized curve.
    if target_index in (mapped_avoid or []):
        raise ValueError(
            f"target_index={target_index} must not be in avoid_cids={mapped_avoid}; "
            "avoid_cids may contain comparison stars only"
        )

    phot.run(files)
    _record_frame_losses(band, phot, len(files), outcome)

    fluxes: Fluxes = phot.data[0].fluxes
    if fluxes is None:
        logger.warning(
            f"[{band}] no valid frames (all discarded); skipping "
            f"(alignment/source matching likely failed)"
        )
        if outcome is not None:
            outcome["failure_reason"] = "all frames discarded"
        return None
    fluxes.target = target_index
    extent = reference.get("psf_extent")
    if extent is not None and not reference["scale"]:
        _warn_if_science_psf_reaches_annulus(
            band, fluxes.data.get("fwhm"), ref.fwhm, extent.r99, reference["rin"]
        )

    mapped_avoid, cids, saturated_over_time, target_saturated_fraction = (
        _screen_saturation_over_time(
            band, files, phot, mapped_avoid, cids, target_index, len(ref.sources)
        )
    )
    saturated_cids = sorted(set(saturated_cids) | set(saturated_over_time))

    if precision is not None and precision.scintillation is not None:
        fluxes = _apply_scintillation(
            band, fluxes, phot, ref.telescope, precision.scintillation
        )

    def reduce(fluxes):
        return differential_photometry(
            fluxes,
            target_index,
            cids=cids,
            avoid_cids=mapped_avoid,
            nan_imputation_method=nan_imputation_method,
            keep_datacube=keep_datacube,
            precision=precision,
        )

    fluxes = _number_frames(fluxes)
    diff = reduce(fluxes)
    if diff is not None:
        broken = _broken_frames_of(band, diff)
        if broken.any():
            if outcome is not None:
                outcome["frames_rejected"] = [
                    {"frame": name, "reason": broken_frames.REASON}
                    for name in _frame_names(diff, broken)
                ]
            # Reduce again without them: comparison weights, the aperture
            # choice and any datacube must not see the broken frames (#156).
            diff = reduce(fluxes.mask(_frames_kept(fluxes, diff, broken)))
    if diff is None:
        logger.warning(f"[{band}] no valid frames after cleaning; skipping")
        if outcome is not None:
            outcome["failure_reason"] = "no valid frames after cleaning"
        return None
    # Which measured frames the light curve holds. Kept apart from ``data``,
    # whose entries become CSV columns.
    rows, diff_rows = (
        getattr(series, "data", {}).pop("frame_index", None)
        for series in (fluxes, diff)
    )
    diff_frames = (
        None if rows is None or diff_rows is None else np.isin(rows, diff_rows)
    )
    _warn_if_edge_aperture(band, diff)
    if outcome is not None:
        comparisons = diff.comparisons
        radius = _chosen_radius_pix(diff)
        outcome.update(
            comparison_stars=None
            if comparisons is None
            else [int(c) for c in comparisons],
            aperture_index=int(diff.aperture),
            aperture_radius_px=radius if np.isfinite(radius) else None,
            peak_search_radius=float(np.max(reference["aper_radii"])),
            peak_search_radius_unit="fwhm" if reference["scale"] else "pix",
        )
        valid = np.isfinite(diff.flux) & np.isfinite(diff.error) & (diff.error > 0)
        if not np.any(valid):
            outcome["failure_reason"] = (
                "no finite differential flux with positive uncertainty"
            )
            return None
    budget = _band_noise_budget(band, diff, ref, reference)

    # Map the selected comparison star IDs back to the chosen band's index space for consistent logging
    comps = getattr(diff, "comparisons", None)
    if comps is not None and ref_band_star_ids is not None:
        mapped_comps = []
        for c in comps:
            if c < len(ref_band_star_ids):
                mapped_id = ref_band_star_ids[c]
                if mapped_id != -1:
                    mapped_comps.append(mapped_id)
                else:
                    mapped_comps.append(f"{c}(unmapped)")
            else:
                mapped_comps.append(c)
        logger.info(
            f"[{band}] comparison stars mapped to chosen band's IDs: {mapped_comps}"
        )

    # normalize the time axis to JD (e.g. MuSCAT2/TCS reports MJD) so that BJD
    # correction, CSV export, and plots all operate on a true Julian Date.
    diff.time = normalize_time_to_jd(diff.time, ref.telescope.jd_scale)

    logger.info(f"[{band}] reduction complete: {len(diff.time)} points")

    # Under --ref_band this band was reduced against another band's frame, so
    # ``ref`` is not this band's own data and the reference-frame plots
    # (_ref/_apertures/_cutouts/_stacks) would be identical across bands. Build a
    # per-band display reference from this band's own frames, aligned onto the
    # shared reference grid, so those plots show the actual science image.
    # ``ref_source_positions is None`` for the reference band itself and in
    # self-reference mode, where ``ref`` already is the band's own frame.
    display_ref = None
    if ref_source_positions is not None:
        display_ref = _build_display_reference(
            files,
            ref,
            ccd_trim_size_yx=ccd_trim_size_yx,
            max_num_stars=max_num_stars,
            min_star_separation=min_star_separation,
            cutout_size=cutout_size,
            min_area=min_area,
            min_axis_ratio=min_axis_ratio,
            min_area_sigma=min_area_sigma,
            bad_pixel_map=bad_pixel_map,
            n_stack=display_stack_nframes,
        )

    return dict(
        band=band,
        ref=ref,
        files=files,
        fluxes=fluxes,
        diff=diff,
        diff_frames=diff_frames,
        avoid_cids=mapped_avoid,
        target_index=target_index,
        ref_band_star_ids=ref_band_star_ids,
        aper_radii=np.asarray(reference["aper_radii"]),
        rin=reference["rin"],
        rout=reference["rout"],
        scale=reference["scale"],
        gaia_df=reference.get("gaia_df"),
        display_ref=display_ref,
        saturated_cids=saturated_cids,
        target_saturated_fraction=target_saturated_fraction,
        noise_budget=budget,
    )


def _chosen_radius_pix(diff: Fluxes) -> float:
    """Radius [pix] of the selected aperture (median over frames)."""
    radii = np.asarray(diff.apertures, dtype=float)
    if radii.ndim == 2:  # (time, aperture)
        radii = np.nanmedian(radii, axis=0)
    return float(radii[diff.aperture])


def _band_noise_budget(band: str, diff: Fluxes, ref, reference: dict) -> dict | None:
    """Log expected noise by term next to the achieved scatter (muscatdb#445).

    Returns the budget in ppt for the retained exposures
    or ``None`` when an input is missing; the light curve is never affected.
    """
    try:
        rin, rout = float(reference["rin"]), float(reference["rout"])
        if reference["scale"]:
            rin, rout = rin * float(ref.fwhm), rout * float(ref.fwhm)
        radius = _chosen_radius_pix(diff)
        sky = float(np.nanmedian(diff.data["bkg"])) if "bkg" in diff.data else 0.0
        budget = noise_budget(
            raw_flux=float(diff.metadata["target_raw_flux"][diff.aperture]),
            sky=sky,
            area=np.pi * radius**2,
            sky_area=np.pi * (rout**2 - rin**2),
            gain=float(ref.gain),
            read_noise=float(ref.read_noise),
            diff_flux=diff.flux,
            diff_error=diff.error,
            scintillation=diff.metadata.get("scintillation_sigma", 0.0),
        )
    except (AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
        logger.warning(f"[{band}] noise budget unavailable ({exc})")
        return None
    logger.info(
        f"[{band}] noise per point (ppt): photon {budget['photon_ppt']:.2f}, "
        f"sky {budget['sky_ppt']:.2f}, read {budget['read_ppt']:.2f}, "
        f"scintillation {budget['scintillation_ppt']:.2f}, comparisons {budget['comparison_ppt']:.2f} -> expected "
        f"{budget['expected_ppt']:.2f}; achieved {budget['achieved_ptp_ppt']:.2f} "
        f"point-to-point, {budget['achieved_std_ppt']:.2f} std "
        f"(ratio {budget['ratio']:.2f})"
    )
    return budget


def _apply_scintillation(
    band: str, fluxes: Fluxes, phot, telescope, coeff: float
) -> Fluxes:
    """Add the scintillation term to every star's errors (#116).

    Uses each frame's airmass and exposure time and the telescope's diameter
    and site altitude. A frame without a valid airmass or exposure time takes
    the night's median. Store the per-exposure scatter alongside the corrected
    errors so both follow the same frame cuts.
    """
    n_time = np.shape(fluxes.fluxes)[-1]
    values = getattr(phot.data[0], "values", None) or {}
    airmass = _filled_with_median(fluxes.data.get("airmass"), n_time, lambda a: a >= 1)
    exposure = _filled_with_median(values.get("_exptime"), n_time, lambda t: t > 0)
    diameter_cm = _float_or_nan(getattr(telescope, "diameter", None))
    altitude = _float_or_nan(getattr(telescope, "altitude", None))
    missing = [
        name
        for name, ok in (
            ("airmass", airmass is not None),
            ("exposure time", exposure is not None),
            ("telescope diameter", np.isfinite(diameter_cm) and diameter_cm > 0),
            ("site altitude", np.isfinite(altitude)),
        )
        if not ok
    ]
    if missing:
        logger.warning(
            f"[{band}] scintillation term not applied: no valid {', '.join(missing)}"
        )
        return fluxes
    sigma = scintillation_sigma(diameter_cm / 100, exposure, airmass, altitude, coeff)
    median = float(np.median(sigma))
    message = (
        f"[{band}] scintillation added to per-star errors: median "
        f"{1e3 * median:.2f} ppt per frame (C_Y={coeff:g}, D={diameter_cm:g} cm, "
        f"altitude={altitude:g} m, median airmass {np.median(airmass):.2f}, "
        f"exposure {np.median(exposure):g} s)"
    )
    if getattr(telescope, "_default", False):
        logger.warning(f"{message}; diameter and altitude are generic defaults")
    else:
        logger.info(message)
    out = add_scintillation(fluxes, sigma)
    out.data["_scintillation_sigma"] = sigma
    return out


def _filled_with_median(values, n_time: int, is_valid) -> np.ndarray | None:
    """``values`` as a length-``n_time`` array with entries failing
    ``is_valid`` (or non-finite) set to the median of the rest; ``None`` when
    the length is wrong or no entry is valid."""
    if values is None:
        return None
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size != n_time:
        return None
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(array) & is_valid(array)
    if not valid.any():
        return None
    return np.where(valid, array, np.median(array[valid]))


def _too_sparse_comparisons(fluxes: Fluxes, target_index: int) -> np.ndarray:
    """Stars (never the target) missing in more than
    :data:`MAX_COMPARISON_MISSING_FRACTION` of frames, in any aperture."""
    missing = ~np.isfinite(fluxes.fluxes)
    fraction = missing.any(axis=0).mean(axis=-1)
    too_sparse = fraction > MAX_COMPARISON_MISSING_FRACTION
    too_sparse[target_index] = False
    if too_sparse.any():
        detail = ", ".join(
            f"{i} ({fraction[i]:.0%})" for i in np.flatnonzero(too_sparse)
        )
        logger.warning(
            f"excluding comparison candidate(s) missing in more than "
            f"{MAX_COMPARISON_MISSING_FRACTION:.0%} of frames: {detail}"
        )
    return too_sparse


def _exclude_nonpositive_comparisons(
    fluxes: Fluxes, target_index: int, excluded: np.ndarray
) -> np.ndarray:
    """Also exclude comparisons with too many nonpositive frames (#146)."""
    from prose.fluxes import MAX_NONPOSITIVE_FRACTION

    with np.errstate(invalid="ignore"):
        nonpositive = (fluxes.fluxes <= 0).any(axis=0).mean(axis=-1)
    dead = (nonpositive > MAX_NONPOSITIVE_FRACTION) & ~excluded
    dead[target_index] = False
    if dead.any():
        detail = ", ".join(f"{i} ({nonpositive[i]:.0%})" for i in np.flatnonzero(dead))
        logger.warning(
            f"excluding comparison candidate(s) at or below zero flux in more "
            f"than {MAX_NONPOSITIVE_FRACTION:.0%} of frames: {detail}"
        )
    return excluded | dead


def _impute_comparisons(fluxes: Fluxes, method: str, too_sparse: np.ndarray) -> Fluxes:
    """Impute comparison-star gaps in fluxes and errors along the time axis,
    logging how many frames were imputed per star.

    Stars in ``too_sparse`` are left as they are; they are excluded later.
    """
    if method == "none":
        return fluxes
    from prose.fluxes import impute_nans

    gaps = (~np.isfinite(fluxes.fluxes)).any(axis=0).sum(axis=-1)
    counts = {int(i): int(gaps[i]) for i in np.flatnonzero((gaps > 0) & ~too_sparse)}
    logger.info(
        f"imputing NaNs using method='{method}' before comparison star "
        f"selection; frames imputed per star: "
        f"{', '.join(f'{i}: {n}' for i, n in counts.items()) or 'none'}"
    )
    out = fluxes.copy()
    out.fluxes = impute_nans(fluxes.fluxes, method=method, x=fluxes.time)
    if fluxes.errors is not None:
        out.errors = impute_nans(fluxes.errors, method=method, x=fluxes.time)
    return out


def _validate_explicit_cids(
    fluxes: Fluxes, cids: list[int], too_sparse: np.ndarray
) -> list[int]:
    """Apply the automatic pool's missing and nonpositive flux checks to cIDs.

    An empty result makes the caller fall back to automatic selection.
    """
    finite = np.all(np.isfinite(fluxes.fluxes), axis=(0, 2))
    rejected = [c for c in cids if too_sparse[c] or not finite[c]]
    if rejected:
        kept = [c for c in cids if c not in rejected]
        logger.warning(
            f"rejecting explicit comparison ID(s) {rejected}: missing or at or "
            f"below zero flux in more than 10% of frames, or not finite after "
            f"imputation; using {kept or 'auto-selection'}"
        )
        return kept
    return cids


def differential_photometry(
    fluxes: Fluxes,
    target_index: int,
    cids: list[int] | None = None,
    avoid_cids: list[int] | None = None,
    nan_imputation_method: str = "linear",
    keep_datacube: bool = False,
    precision: PrecisionOptions | None = None,
):
    """Clean NaN comparison stars, sigma-clip, and run differential photometry.

    When ``cids`` is given only those stars are used as comparisons and the
    automatic selection (Broeg et al. 2005) is skipped.

    When ``avoid_cids`` is given, those stars are excluded from the comparison
    pool in both explicit and auto modes.  The caller is responsible for
    cross-mapping indices from the reference band to the current band.

    Parameters
    ----------
    nan_imputation_method : str, optional
        Method to impute NaN values in flux matrix. Default: "linear".
    keep_datacube : bool, optional
        Attach the flux cube differencing ran on, with every star kept, as
        ``diff.metadata["flux_datacube"]`` (see :mod:`prose.datacube`).
        Samples flagged by per-star clipping keep their measured values and
        are marked in its ``clipped`` mask.
    precision : PrecisionOptions, optional
        Comparison ensemble, aperture criterion and per-star clipping (see
        :mod:`prose.precision`). ``None`` keeps prose's own behaviour.
    """
    precision = precision or PrecisionOptions()
    if target_index in (avoid_cids or []):
        raise ValueError(
            f"target_index={target_index} must not be in avoid_cids={avoid_cids}; "
            "avoid_cids may contain comparison stars only"
        )

    fluxes = fluxes.copy()
    fluxes.target = target_index
    # A missing target sample is not an observation. Drop its frame across
    # every aperture and covariate before any comparison interpolation.
    valid_target = np.all(np.isfinite(fluxes.fluxes[:, target_index, :]), axis=0)
    if not np.any(valid_target):
        logger.warning("no frames have finite target measurements; skipping band")
        return None
    if not np.all(valid_target):
        logger.warning(
            "discarding %d frames with missing target measurements",
            int((~valid_target).sum()),
        )
        fluxes = fluxes.mask(valid_target)

    too_sparse = _too_sparse_comparisons(fluxes, target_index)
    too_sparse = _exclude_nonpositive_comparisons(fluxes, target_index, too_sparse)
    fluxes = _impute_comparisons(fluxes, nan_imputation_method, too_sparse)
    too_sparse = _exclude_nonpositive_comparisons(fluxes, target_index, too_sparse)

    n_sources = fluxes.fluxes.shape[1]
    # the auto-selection pool, whichever mode runs: what a datacube may offer
    pool = np.all(np.isfinite(fluxes.fluxes), axis=(0, 2)) & ~too_sparse
    pool[[a for a in (avoid_cids or []) if 0 <= a < n_sources]] = False
    pool[target_index] = False
    measured = fluxes
    clip_mask = np.zeros(fluxes.fluxes.shape[1:], dtype=bool)
    if precision.clip_sigma is not None:
        # The filled-in fluxes only steer ensemble and aperture selection;
        # the light curve itself is differenced from the measured fluxes.
        fluxes, clip_mask = _clip_comparison_outliers(fluxes, pool, precision)
    if cids is not None:
        valid_cids = [c for c in cids if 0 <= c < n_sources]
        dropped = [c for c in cids if c not in valid_cids]
        if dropped:
            logger.warning(
                f"ignoring comparison ID(s) {dropped} out of range "
                f"(only {n_sources} sources detected); using {valid_cids or 'auto-selection'}"
            )
        cids = _validate_explicit_cids(fluxes, valid_cids, too_sparse)
    if cids:
        mask = np.zeros(n_sources, dtype=bool)
        mask[target_index] = True
        mask[list(cids)] = True
        if avoid_cids:
            # negative IDs would index from the end (#55 A11)
            mask[[a for a in avoid_cids if 0 <= a < n_sources]] = False
        fluxes = fluxes.mask_stars(mask)
        kept = int(np.sum(mask)) - 1 if mask[target_index] else int(np.sum(mask))
        logger.info(
            f"comparison pool (explicit cIDs): {kept} candidates "
            f"after masking target + explicit comparisons"
        )
    else:
        keep = np.all(np.isfinite(fluxes.fluxes), axis=(0, 2)) & ~too_sparse
        logger.info(
            f"comparison pool (auto): {int(np.sum(keep)) - 1 if keep[target_index] else int(np.sum(keep))} "
            f"candidates after NaN filtering"
        )
        if avoid_cids:
            keep = np.array(keep, dtype=bool)
            valid_avoid = [a for a in avoid_cids if 0 <= a < n_sources]
            if valid_avoid:
                keep[valid_avoid] = False
                logger.info(
                    f"comparison pool (auto): {int(np.sum(keep)) - 1 if keep[target_index] else int(np.sum(keep))} "
                    f"candidates after avoid_cids filtering (removed {valid_avoid})"
                )
        fluxes = fluxes.mask_stars(keep)
    n_before = len(fluxes.time) if fluxes.time is not None else 0
    sigma_kwargs = {
        k: v
        for k, v in dict(
            bkg=SIGMA_BKG, fwhm=SIGMA_FWHM, dx=SIGMA_DX, dy=SIGMA_DY
        ).items()
        if v is not None
    }
    fluxes = fluxes.sigma_clipping_data(**sigma_kwargs)
    n_after = len(fluxes.time) if fluxes.time is not None else 0
    clipped = n_before - n_after

    def _fmt(v):
        return str(v) if v is not None else "off"

    logger.info(
        f"!!! SIGMA CLIPPING: {clipped} / {n_before} frames clipped "
        f"(bkg={_fmt(SIGMA_BKG)}, fwhm={_fmt(SIGMA_FWHM)}, "
        f"dx={_fmt(SIGMA_DX)}, dy={_fmt(SIGMA_DY)}) !!!"
    )
    if SIGMA_FLUX is not None and fluxes.time is not None and len(fluxes.time) > 0:
        n_before_flux = len(fluxes.time)
        # decision is taken on the target's flux at the aperture the pipeline
        # will itself select (stddiff); the mask applies to all stars/frames.
        try:
            fluxes.estimate_best_aperture()
            fluxes = fluxes.sigma_clip_flux_poly(sigma=SIGMA_FLUX, degree=POLY_DEG)
        except (ValueError, np.linalg.LinAlgError):
            logger.warning(
                f"!!! FLUX POLY SIGMA CLIPPING: could not fit degree-{POLY_DEG} "
                f"polynomial to raw target flux; leaving flux unmasked !!!"
            )
        n_after_flux = len(fluxes.time) if fluxes.time is not None else 0
        logger.info(
            f"!!! FLUX POLY SIGMA CLIPPING: {n_before_flux - n_after_flux} "
            f"/ {n_before_flux} frames clipped "
            f"(flux={_fmt(SIGMA_FLUX)}, deg={POLY_DEG}) !!!"
        )
    if fluxes.time is None or len(fluxes.time) == 0:
        return None
    if cids:
        diff = fluxes.diff(comps=np.array(cids))
        if precision.criterion == "check":
            diff.aperture = check_aperture_index(
                fluxes.fluxes, fluxes.errors, diff.weights, target_index
            )
    elif precision.is_default:
        # Imputation is already done above, so skip it in autodiff
        diff = fluxes.autodiff(nan_imputation_method="none")
        _log_auto_comparisons(diff, keep, target_index)
    else:
        diff = _precision_autodiff(fluxes, target_index, precision)
        _log_auto_comparisons(diff, keep, target_index)
    values, excluded = fluxes.fluxes, None
    if clip_mask.any():
        values, excluded = _restore_clipped(diff, fluxes, measured, clip_mask)
        diff = _difference_without_clipped(
            diff,
            values,
            fluxes.errors,
            excluded,
            refit_aperture=precision.criterion != "check",
        )
    if precision.criterion != "check":
        _avoid_drifting_aperture(diff, values, fluxes.errors, excluded)
    if "_scintillation_sigma" in getattr(diff, "data", {}):
        diff.metadata["scintillation_sigma"] = float(
            np.median(diff.data.pop("_scintillation_sigma"))
        )
    diff.metadata["target_raw_flux"] = np.nanmedian(
        fluxes.fluxes[:, target_index], axis=-1
    )
    if keep_datacube:
        diff.metadata["flux_datacube"] = datacube.capture(
            measured, fluxes, pool, clipped=clip_mask
        )
    return diff


def _avoid_drifting_aperture(
    diff: Fluxes,
    fluxes: np.ndarray,
    errors: np.ndarray | None,
    excluded: np.ndarray | None = None,
) -> None:
    """Replace an aperture whose flux drifts as the focus changes (#153).

    ``fluxes``, ``errors`` and ``excluded`` are what ``diff`` was made from.
    Each aperture can have its own comparison ensemble, and a change of
    ensemble looks like a drift. Every aperture is therefore compared with the
    ensemble of the chosen one, and a replacement keeps that ensemble.
    """
    radii = getattr(diff, "apertures", None)
    if getattr(diff, "weights", None) is None or radii is None:
        return
    radii = np.nanmedian(np.atleast_2d(radii), axis=0)
    chosen = int(diff.aperture)
    weights = np.repeat(diff.weights[[chosen]], len(diff.weights), axis=0)
    common, common_errors = ensemble_diff(fluxes, weights, errors, excluded)
    stable = drift_stable_aperture(common[:, diff.target], diff.time, chosen, radii)
    if stable == chosen:
        return
    diff.fluxes[stable] = common[stable]
    diff.weights[stable] = weights[stable]
    if common_errors is not None:
        diff.errors[stable] = common_errors[stable]
    diff.aperture = stable
    label = (
        f"aperture index {stable} instead of {chosen} "
        f"(radius {radii[stable]:.1f} instead of {radii[chosen]:.1f})"
    )
    logger.warning(
        "the lowest-scatter aperture's flux drifts relative to larger apertures, "
        f"as when a focus change moves light outside it; using {label}"
    )


def _restore_clipped(
    diff: Fluxes, selected: Fluxes, measured: Fluxes, clipped: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fluxes with measured values back in clipped samples, and their mask.

    ``selected`` holds the fluxes the ensemble and aperture were chosen on
    (clipped samples filled in, frames cut, unused stars masked);
    ``measured`` is the same night before clipping and frame cuts. Only
    weighted comparisons are restored.
    """
    frames = np.isin(measured.time, selected.time)
    weighted = np.any(np.asarray(diff.weights) > 0, axis=0)
    excluded = clipped[:, frames] & weighted[:, None]
    values = np.where(excluded[None], measured.fluxes[..., frames], selected.fluxes)
    return values, excluded


def _difference_without_clipped(
    diff: Fluxes,
    values: np.ndarray,
    errors: np.ndarray | None,
    excluded: np.ndarray,
    refit_aperture: bool,
) -> Fluxes:
    """Re-difference with each clipped comparison sample left out of its frame.

    ``values`` and ``excluded`` come from :func:`_restore_clipped`. Clipped
    samples get zero weight in their own frame (#107). Under the ``target``
    criterion the aperture is re-chosen on the final light curves.
    """
    out = diff.copy()
    out.fluxes, out.errors = ensemble_diff(values, diff.weights, errors, excluded)
    if refit_aperture:
        out.aperture = out.best_aperture_index()
    return out


def _clip_comparison_outliers(
    fluxes: Fluxes, stars: np.ndarray, precision: PrecisionOptions
) -> tuple[Fluxes, np.ndarray]:
    """Flag single-star spikes in comparison check light curves (muscatdb#445).

    Returns fluxes with flagged samples filled in, used only to choose the
    ensemble and aperture, and the ``(star, time)`` mask of flagged samples.
    """
    clipped, flagged = clip_star_outliers(
        fluxes.fluxes,
        stars,
        precision.clip_sigma,
        precision.clip_window,
        errors=fluxes.errors,
    )
    per_star = flagged.sum(axis=-1)
    detail = ", ".join(f"{j}: {int(per_star[j])}" for j in np.flatnonzero(per_star))
    logger.info(
        f"per-star clipping (sigma={precision.clip_sigma:g}, "
        f"window={precision.clip_window}): {int(flagged.sum())} comparison "
        f"sample(s) left out of their frame's ensemble; per star: "
        f"{detail or 'none'}"
    )
    out = fluxes.copy()
    out.fluxes = clipped
    return out, flagged


def _precision_autodiff(
    fluxes: Fluxes, target_index: int, precision: PrecisionOptions
) -> Fluxes:
    """Differential photometry with the opt-in ensemble and aperture criterion."""
    diff_fluxes, weights, diff_errors = precision_diff(
        fluxes.fluxes, target_index, fluxes.errors, precision
    )
    out = fluxes.copy()
    out.fluxes = diff_fluxes
    out.errors = diff_errors
    out.weights = weights
    if precision.criterion == "check":
        out.aperture = check_aperture_index(
            fluxes.fluxes, fluxes.errors, weights, target_index
        )
    else:
        out.aperture = out.best_aperture_index()
    logger.info(
        f"comparison ensemble '{precision.ensemble}', aperture criterion "
        f"'{precision.criterion}': aperture index {out.aperture}"
    )
    return out


def _log_auto_comparisons(diff: Fluxes, keep: np.ndarray, target_index: int) -> None:
    comps = getattr(diff, "comparisons", None)
    if comps is not None:
        original_comps = list(comps)
        n_considered = int(np.sum(keep))
        if 0 <= target_index < len(keep) and keep[target_index]:
            n_considered -= 1
        logger.info(
            f"autodiff chosen comparison stars (based on Broeg et al. 2005): "
            f"{original_comps} out of {n_considered} stars considered"
        )
        logger.info(
            f"comparison pool (auto): final selected {len(original_comps)} comparison star(s)"
        )


# --------------------------- time conversion ---------------------------


def normalize_time_to_jd(time: np.ndarray, jd_scale: str | None) -> np.ndarray:
    """Return the time axis in JD, converting from MJD when needed.

    prose stores each frame's time verbatim from ``Telescope.keyword_jd`` and
    records the scale in ``Telescope.jd_scale``. MuSCAT2/TCS reports MJD
    (keyword ``MJD-STRT``), so its axis must be shifted by :data:`MJD_TO_JD`
    before any JD-based time handling (BJD correction, CSV export, plots).
    """
    t = np.asarray(time, dtype=float)
    if jd_scale is None or jd_scale.lower() != "mjd":
        return t
    # Decided per value: a series can mix MJD-keyword frames with frames whose
    # time came from DATE-OBS (already JD). Deciding from the median converted
    # the JD frames as well and shifted them by 2400000.5 days.
    return np.where(t < MJD_TO_JD, t + MJD_TO_JD, t)


def compute_bjd_tdb(
    diff: Fluxes,
    header,
    target_coord: SkyCoord,
    use_barycorrpy: bool,
    instrument: str | None = None,
):
    """Convert the GJD-UTC time axis to BJD-TDB.

    The observatory location is resolved from the header ``SITE`` keyword
    (LCO-style) when present, otherwise from :data:`INSTRUMENT_SITES` keyed on
    *instrument* (e.g. MuSCAT/MuSCAT2 headers carry no ``SITE`` keyword).
    With neither, the astropy correction is made at the geocentre, which is
    off by at most one Earth radius of light travel (~21 ms); barycorrpy,
    which needs the site's latitude and longitude, raises instead.
    """
    from astropy.coordinates import EarthLocation

    site = header.get("SITE")
    if site is not None:
        # ``SITE`` may be an LCO node string (BANZAI headers, e.g. "LCOGT node
        # at Tenerife") that maps to an astropy site code via ``LCO_SITES``, or
        # already an astropy site code written by our calibration scripts
        # (muscat/muscat2, e.g. "teide"/"OAO"). Accept both.
        loc = EarthLocation.of_site(LCO_SITES.get(site, site))
    elif instrument in INSTRUMENT_SITES:
        loc = EarthLocation.of_site(INSTRUMENT_SITES[instrument])
        logger.info(
            f"no SITE keyword; using {instrument} site "
            f"'{INSTRUMENT_SITES[instrument]}' for BJD correction"
        )
    else:
        loc = None

    if use_barycorrpy:
        if loc is None:
            raise ValueError(
                "barycorrpy BJD correction requires an observatory location; "
                "no SITE keyword and no known site for instrument "
                f"{instrument!r}"
            )
        from barycorrpy import utc_tdb

        t = Time(diff.time, format="jd", scale="utc", location=loc)
        result = utc_tdb.JDUTC_to_BJDTDB(
            t.value,
            ra=target_coord.ra.deg,
            dec=target_coord.dec.deg,
            lat=loc.lat.deg,
            longi=loc.lon.deg,
            alt=loc.height.value,
        )
        bjd = np.asarray(result[0])
        offset = bjd - t.value
    else:
        if loc is None:
            logger.warning(
                "no SITE keyword and no known site for instrument "
                f"{instrument!r}; BJD correction at the geocentre "
                "(up to ~21 ms from the observatory's)"
            )
            loc = EarthLocation.from_geocentric(0, 0, 0, unit="m")
        t = Time(diff.time, format="jd", scale="utc", location=loc)
        lttd = t.light_travel_time(target_coord, kind="barycentric")
        bjd = (t.tdb + lttd).value
        offset = bjd - t.jd

    offset_min = float(np.median(offset)) * 24 * 60
    # The barycentric correction is negative for half the year, so check
    # its magnitude (#55 A11).
    if abs(offset_min) > MAX_TIME_OFFSET_MIN:
        logger.warning(
            f"GJD->BJD offset {offset_min:.2f} min exceeds "
            f"+/-{MAX_TIME_OFFSET_MIN:.1f} min"
        )
    else:
        logger.info(f"GJD_UTC --> BJD_TDB offset {offset_min:.2f} min")
    return bjd


# --------------------------- CSV export ---------------------------

CSV_RENAME = {
    "frame": "Frame",
    "time": "GJD_UTC",
    "flux": "Flux",
    "airmass": "Airmass",
    "dx": "Dx(pix)",
    "dy": "Dy(pix)",
    "fwhm": "FWHM(pix)",
}


def photometry_df(
    diff: Fluxes, bjd: np.ndarray, unit: str = "ADU", *, include_gjd_utc: bool = False
) -> pd.DataFrame:
    """Export dimensionless differential flux and native-unit pixel diagnostics."""
    df = diff.df.drop(columns="peak_radius", errors="ignore")
    if not include_gjd_utc:
        df = df.drop(columns="time")
    df["BJD_TDB"] = bjd
    df["Err"] = diff.error
    df = df.rename(
        {**CSV_RENAME, "bkg": f"Bkg({unit})", "peak": f"Peak({unit})"}, axis=1
    )
    cols = df.columns.tolist()
    left = ["BJD_TDB", "Flux", "Err"]
    rest = [c for c in cols if c not in left]
    return df[left + rest]


# --------------------------- plots ---------------------------


def _simbad_color(otype, colors: dict, flag_types: bool) -> str:
    """Highlight colour for flagged SIMBAD types (e.g. EclBin) when enabled."""
    if flag_types:
        otype_lower = str(otype).lower()
        for keyword, color_key in _SIMBAD_FLAG_TYPES.items():
            if keyword in otype_lower:
                return colors[color_key]
    return colors["simbad_default"]


def _draw_simbad_objects(ax, xy_otypes, colors: dict, flag_types: bool) -> None:
    """SIMBAD markers with non-overlapping labels.

    Co-located entries share one marker labelled ``"EB*/X/IR"``; a merged
    marker takes the flagged colour if any of its entries is flagged.
    """
    points = [
        LabelPoint(
            float(x), float(y), str(otype), _simbad_color(otype, colors, flag_types)
        )
        for x, y, otype in xy_otypes
    ]
    default = colors["simbad_default"]
    place_labels(
        ax,
        points,
        color_for=lambda cs: next((c for c in cs if c != default), default),
    )


def _project_gaia_to_cutout(cutout, gaia_df, target_coord=None):
    """Gaia positions in the cutout's pixel frame, clipped to its bounds.

    Returns ``None`` when there is nothing to project (no catalog, no celestial
    WCS, projection failure, or no source inside the cutout). Otherwise returns
    a namespace with ``x``, ``y``, ``target_mask`` (the source nearest
    *target_coord*; all False without it), ``mags`` (G magnitudes or ``None``)
    and ``target_mag`` (``nan`` when unknown).
    """
    cutout_wcs = getattr(cutout, "wcs", None)
    if (
        gaia_df is None
        or not len(gaia_df)
        or cutout_wcs is None
        or not getattr(cutout_wcs, "has_celestial", False)
    ):
        return None
    try:
        coords = SkyCoord(gaia_df.ra.values, gaia_df.dec.values, unit="deg")
        x, y = cutout.wcs.world_to_pixel(coords)
    except Exception as exc:  # noqa: BLE001 - overlay must not break the plot
        logger.warning(f"Gaia overlay skipped ({exc})")
        return None
    ny, nx = cutout.data.shape

    # Correct for WCS error: the cutout is centered on the target's refined
    # centroid (sources[i].coords), so the target should be at (nx/2, ny/2).
    # If the original FITS-header WCS has any error (it was never updated
    # after centroid refinement), the WCS-predicted position of target_coord
    # will be offset from the actual centroid.  Apply a uniform pixel shift
    # to align WCS-projected Gaia positions with the refined centroids.
    if target_coord is not None:
        try:
            tx, ty = cutout.wcs.world_to_pixel(target_coord)
            dx = nx / 2 - tx
            dy = ny / 2 - ty
            x += dx
            y += dy
        except Exception:  # noqa: BLE001
            pass
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
    x, y = x[inside], y[inside]
    if not len(x):
        return None

    mags = None
    if "phot_g_mean_mag" in gaia_df:
        mags = np.asarray(gaia_df.phot_g_mean_mag.values, dtype=float)[inside]

    # Identify the target among the visible Gaia sources: the one within
    # TARGET_GAIA_MATCH_ARCSEC of target_coord, never merely the nearest.
    target_mask = np.zeros(len(x), dtype=bool)
    target_mag = np.nan
    if target_coord is not None:
        try:
            row = gaia_target_row(target_coord, coords[inside])
            if row is not None:
                target_mask[row] = True
                if mags is not None:
                    target_mag = mags[row]
        except Exception:  # noqa: BLE001
            pass

    return SimpleNamespace(
        x=x, y=y, target_mask=target_mask, mags=mags, target_mag=target_mag
    )


def _nearest_gaia_neighbour(cutout, gaia_df, target_coord=None):
    """Closest Gaia source to the target (the cutout centre), excluding it.

    Without *target_coord* the source nearest the centre is taken as the
    target. Returns a namespace with ``x``, ``y``, ``dist`` (pixels from the
    centre) and ``dmag`` (G - target G, ``nan`` when unknown), or ``None``
    when no neighbour lies inside the cutout.
    """
    proj = _project_gaia_to_cutout(cutout, gaia_df, target_coord)
    if proj is None:
        return None
    ny, nx = cutout.data.shape
    dist = np.hypot(proj.x - nx / 2, proj.y - ny / 2)
    target_mask = proj.target_mask.copy()
    target_mag = proj.target_mag
    if not target_mask.any():
        centre = int(np.argmin(dist))
        target_mask[centre] = True
        if proj.mags is not None:
            target_mag = proj.mags[centre]
    if target_mask.all():
        return None
    candidates = np.where(~target_mask)[0]
    i = int(candidates[np.argmin(dist[candidates])])
    mag = proj.mags[i] if proj.mags is not None else np.nan
    return SimpleNamespace(
        x=float(proj.x[i]),
        y=float(proj.y[i]),
        dist=float(dist[i]),
        dmag=float(mag - target_mag),
    )


def _overlay_gaia_sources(
    ax,
    cutout,
    gaia_df,
    target_coord=None,
    color=COLOR_GAIA,
    label_mag=True,
    marker_size=45,
    fontsize=4,
    legend_label="Gaia sources",
) -> int:
    """Overlay queried Gaia source positions on a target cutout.

    Gaia ``ra``/``dec`` are projected into the cutout's own pixel frame via its
    WCS and clipped to the cutout bounds, so the markers line up with whatever
    ``origin="lower"`` image the axis already shows.  When *target_coord* is
    given, the target itself is plotted with a distinct marker (no text label)
    and neighbouring sources are annotated with their **delta** G magnitude
    (``Gmag - target_Gmag``) instead of the absolute value.

    Failures (missing catalog, missing/invalid WCS) degrade to a no-op rather
    than breaking the figure.

    Returns the number of Gaia sources drawn.
    """
    proj = _project_gaia_to_cutout(cutout, gaia_df, target_coord)
    if proj is None:
        return 0
    x, y, target_mask, target_mag = proj.x, proj.y, proj.target_mask, proj.target_mag
    neighbour = ~target_mask

    # Plot the target marker (no label).
    if target_mask.any():
        ax.scatter(
            x[target_mask],
            y[target_mask],
            marker="+",
            s=marker_size,
            c=color,
            lw=0.9,
            zorder=10,
        )
    # Plot neighbour markers with legend.
    if neighbour.any():
        ax.scatter(
            x[neighbour],
            y[neighbour],
            marker="+",
            s=marker_size,
            c=color,
            lw=0.9,
            zorder=9,
            label=legend_label,
        )

    if label_mag and proj.mags is not None:
        for i, (xi, yi, mag) in enumerate(zip(x, y, proj.mags)):
            if target_mask[i] or not np.isfinite(mag):
                continue  # skip the target (no text label)
            if np.isfinite(target_mag):
                label_text = f"{mag - target_mag:.1f}"
            else:
                label_text = f"{mag:.1f}"
            ax.annotate(
                label_text,
                (xi, yi),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=fontsize,
                color=color,
                zorder=9,
            )
    return int(len(x))


def plot_ref_image(
    r,
    target_coord,
    instrument,
    path: Path,
    target_name: str = "",
    date: str = "",
    avoid_cids: list[int] | None = None,
    plot_gaia_sources: bool = False,
    simbad_df=None,
    cmap: str = "Greys",
) -> None:
    # Show this band's own data when a display reference was built (non-reference
    # bands under --ref_band); its sources/WCS live on the shared reference grid.
    ref = r["display_ref"] if r.get("display_ref") is not None else r["ref"]
    if not target_name:
        target_name = ref.header.get("OBJECT", "")
    if not instrument:
        instrument = get_instrument(ref.header)
    if not date:
        date = date_from_header(ref.header)
    band = r["band"]
    target_id = r["target_index"]
    ref_band_star_ids = r.get("ref_band_star_ids")
    if ref_band_star_ids is not None and target_id < len(ref_band_star_ids):
        mapped_id = ref_band_star_ids[target_id]
        if mapped_id != -1:
            target_id = mapped_id

    # Only trust the reference WCS for celestial decorations (RA/Dec projection
    # and SIMBAD markers) when it can actually project the target. A rejected or
    # degenerate solve leaves ref.wcs as a non-None but unusable WCS, which would
    # otherwise draw a meaningless RA/Dec grid and mis-projected markers; fall
    # back to a plain pixel frame in that case (mirrors the Gaia overlay guard).
    wcs_ok = _wcs_can_project(getattr(ref, "wcs", None), target_coord)
    fig = plt.figure(figsize=(7, 7), constrained_layout=True)
    ax = fig.add_subplot(111, projection=ref.wcs) if wcs_ok else fig.add_subplot(111)

    colors = get_plot_colors(cmap)
    ref.show(ax=ax, frame=True, sources=False, cmap=cmap)
    target_idx = r["target_index"]
    tpix = None
    if 0 <= target_idx < len(ref.sources):
        tpix = ref.sources[target_idx].coords
    elif wcs_ok:
        tpix = ref.wcs.wcs_world2pix([[target_coord.ra.deg, target_coord.dec.deg]], 0)[
            0
        ]
    if tpix is not None:
        ax.scatter(tpix[0], tpix[1], s=120, ec=colors["target"], fc="none", zorder=10)
        ax.annotate(
            "Target",
            (tpix[0], tpix[1]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8,
            color=colors["target"],
            zorder=10,
        )
    avoided = set(avoid_cids or [])
    plotted_source_ids = [i for i in range(len(ref.sources)) if i not in avoided]

    sources_to_plot = ref.sources[plotted_source_ids]
    if ref_band_star_ids is not None:
        sources_to_plot = sources_to_plot.copy()
        for s in sources_to_plot.sources:
            if s.i is not None and s.i < len(ref_band_star_ids):
                mapped_id = ref_band_star_ids[s.i]
                if mapped_id != -1:
                    s.i = mapped_id
    sources_to_plot.plot(ax=ax, c=colors["sources"])
    desc = ref_header_desc(ref, "reference frame")
    if not wcs_ok:
        desc += " (pixel frame; WCS unusable)"
    # Surfaces the FITS frame number backing this reference image so a user who
    # likes what a test run picked can pin it for the full run with --refid,
    # instead of the two runs landing on different frames (and therefore
    # different star indices) via the positional len(files)//2 default.
    ref_frame_number = _fits_file_number(ref.metadata.get("path") or "")
    refid_part = f" | refID={ref_frame_number}" if ref_frame_number is not None else ""
    title = (
        f"{target_name} | {instrument} | {date} | {band} | "
        f"tID={target_id}{refid_part}\n{desc}"
    )
    ax.set_title(title, y=1.08)

    # SIMBAD markers are WCS-projected, so only draw them when the WCS is usable.
    if wcs_ok:
        # Compute WCS offset from the target's refined centroid, same as
        # _overlay_gaia_sources does, so SIMBAD markers align with detected stars.
        wcs_offset = np.array([0.0, 0.0])
        try:
            wpix = ref.wcs.world_to_pixel(target_coord)
            if 0 <= target_idx < len(ref.sources):
                wcs_offset = ref.sources[target_idx].coords - wpix
        except Exception:  # noqa: BLE001
            pass

        simbad = (
            simbad_df
            if simbad_df is not None
            else get_simbad_data(target_coord, instrument)
        )
        if simbad is not None and not simbad.empty:
            simbad = simbad[simbad.OTYPE != "Star"]
            if not simbad.empty:
                simbad_coords = simbad_sky_coords(simbad)
                x_pix, y_pix = ref.wcs.wcs_world2pix(
                    np.column_stack([simbad_coords.ra.deg, simbad_coords.dec.deg]), 0
                ).T
                x_pix += wcs_offset[0]
                y_pix += wcs_offset[1]
                _draw_simbad_objects(
                    ax,
                    zip(x_pix, y_pix, simbad.OTYPE),
                    colors,
                    flag_types=plot_gaia_sources,
                )

    _savefig(fig, path)


def plot_apertures(
    r,
    path: Path,
    target_name: str = "",
    instrument: str = "",
    date: str = "",
    plot_gaia_sources: bool = False,
    target_coord=None,
    cmap: str = "Greys",
) -> None:
    # Use this band's own display reference when available (non-reference bands
    # under --ref_band); it lives on the shared reference grid, so the source
    # catalog and target index carry over unchanged.
    ref = r["display_ref"] if r.get("display_ref") is not None else r["ref"]
    if not target_name:
        target_name = ref.header.get("OBJECT", "")
    if not instrument:
        instrument = get_instrument(ref.header)
    if not date:
        date = date_from_header(ref.header)
    band = r["band"]
    target_id = r["target_index"]
    ref_band_star_ids = r.get("ref_band_star_ids")
    if ref_band_star_ids is not None and target_id < len(ref_band_star_ids):
        mapped_id = ref_band_star_ids[target_id]
        if mapped_id != -1:
            target_id = mapped_id

    coords = ref.sources[r["target_index"]].coords
    c = ref.cutout(coords, GAIA_CUTOUT, reset_index=False)
    radii_pix, rin_pix, rout_pix = aper_radii_pix(r)
    fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)

    colors = get_plot_colors(cmap)
    c.show(ax=ax, zscale=True, sources=False, cmap=cmap)

    target_source = next(
        (s for s in c.sources if s.i == r["target_index"]), c.sources[0]
    )
    for radius in radii_pix:
        target_source.plot(radius, label=False, c=colors["aperture"])
    target_source.plot(rin_pix, label=False, c=colors["sky_annulus"])
    target_source.plot(rout_pix, label=False, c=colors["sky_annulus"])
    if plot_gaia_sources:
        n = _overlay_gaia_sources(
            ax,
            c,
            r.get("gaia_df"),
            target_coord=target_coord,
            marker_size=100,
            fontsize=7,
            legend_label=r"Gaia ($\Delta$ mag)",
        )
        if n:
            ax.legend(loc="upper right", fontsize=7, framealpha=0.6)
    desc = ref_header_desc(ref, "Target cutout")
    desc2 = aperture_geometry_title(radii_pix, rin_pix, rout_pix)
    title = f"{target_name} | {instrument} | {date} | {band} | tID={target_id}\n{desc}\n{desc2}"
    ax.set_title(title)
    _savefig(fig, path)


def plot_alignment(
    r,
    other_file,
    path: Path,
    target_name: str = "",
    instrument: str = "",
    date: str = "",
    target_index: int | None = None,
    ccd_trim_size_yx: tuple[int, int] = CCD_TRIM_SIZE_YX,
    max_num_stars: int = MAX_NUM_STARS,
    min_star_separation: float = MIN_STAR_SEPARATION,
    n_stars_align: int | None = None,
    min_area: int = MIN_STAR_AREA,
    cmap: str = "Greys",
    min_axis_ratio: float = MIN_AXIS_RATIO,
    min_area_sigma: float = MIN_AREA_SIGMA,
) -> None:
    """Overlay the reference image with an aligned later frame (best effort)."""
    if n_stars_align is None:
        n_stars_align = max_num_stars
    from skimage.transform import warp

    ref = r["ref"]
    if not target_name:
        target_name = ref.header.get("OBJECT", "")
    if not instrument:
        instrument = get_instrument(ref.header)
    if not date:
        date = date_from_header(ref.header)
    if target_index is None:
        target_index = r["target_index"]
    band = r["band"]

    try:
        seq = Sequence(
            [
                blocks.Trim(ccd_trim_size_yx),
                # blocks.AutoSourceDetection(
                blocks.PointSourceDetection(
                    n=max_num_stars,
                    min_area=min_area,
                    min_axis_ratio=min_axis_ratio,
                    min_area_sigma=min_area_sigma,
                    min_separation=min_star_separation,
                ),
                # FilterPointSources(),
                blocks.ComputeTransformTwirl(ref, n=n_stars_align),
            ]
        )
        other = FITSImage(other_file, telescope=ref.telescope)
        seq.run(other, show_progress=False)
        raw = other.data.astype(float)
        aligned = warp(raw, other.transform.inverse, cval=np.median(raw))
    except Exception as exc:  # noqa: BLE001 - diagnostic plot only
        logger.warning(f"[{r['band']}] alignment plot failed: {exc}")
        return

    fig, axes = plt.subplots(
        1, 2, figsize=(6, 3), sharex=True, sharey=True, constrained_layout=True
    )
    for ax, img, title in zip(axes, (raw, aligned), ("raw", "aligned")):
        ax.imshow(z_scale(ref.data), cmap=cmap, origin="lower")
        ax.imshow(z_scale(img), cmap=cmap, origin="lower", alpha=0.5)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.5, color="white")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(
            axis="both",
            which="both",
            bottom=False,
            top=False,
            left=False,
            right=False,
            labelbottom=False,
            labelleft=False,
        )
    desc = ref_header_desc(ref, "alignment")
    title = (
        f"{target_name} | {instrument} | {date} | {band} | tID={target_index}\n{desc}"
    )
    fig.suptitle(title)
    _savefig(fig, path)


def _binned(time, flux, bin_size_days: float = BIN_SIZE_DAYS):
    from prose.utils import index_binning

    idxs = index_binning(time, bin_size_days)
    bt = np.array([time[i].mean() for i in idxs])
    bf = np.array([flux[i].mean() for i in idxs])
    be = np.array([flux[i].std() / np.sqrt(len(i)) for i in idxs])
    return bt, bf, be


def target_id_label(band_results: dict) -> int | str:
    """Target index for multi-band plot titles.

    In self-reference mode each band has its own source catalog, so the
    target index can differ per band (#55 A11): returns the shared index when
    all bands agree, else ``"g:5 r:7"``.
    """
    ids = {band: r["target_index"] for band, r in band_results.items()}
    unique = set(ids.values())
    if len(unique) == 1:
        return unique.pop()
    return " ".join(f"{band}:{tid}" for band, tid in ids.items())


def plot_lightcurves(
    band_results,
    path: Path,
    target_name: str,
    instrument: str,
    date: str,
    target_index: int | str,
    bin_size_days: float = BIN_SIZE_DAYS,
) -> None:
    bands = sort_bands_canonical(band_results.keys())
    fig, axes = plt.subplots(
        len(bands),
        1,
        figsize=(8, 2.4 * len(bands)),
        sharex=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    t0 = int(np.asarray(band_results[bands[0]]["diff"].time)[0])
    for ax, band in zip(axes, bands):
        c = band_color(band)
        diff = band_results[band]["diff"]
        t, f = np.asarray(diff.time) - t0, np.asarray(diff.flux)
        ax.plot(t, f, ".", c="k", alpha=0.2)
        bt, bf, be = _binned(t, f, bin_size_days=bin_size_days)
        ax.errorbar(bt, bf, yerr=be, fmt="o", c=c)
        ax.set_ylabel(f"{band}\nDiff. flux")
    axes[-1].set_xlabel(f"time (JD) - {t0}")

    secax = axes[0].secondary_xaxis(
        location="top",
        functions=(
            lambda rel: rel + t0,
            lambda jd: jd - t0,
        ),
    )
    secax.xaxis.set_major_formatter(
        plt.FuncFormatter(
            lambda jd, _: Time(jd, format="jd").datetime.strftime("%m-%d\n%H:%M")
        )
    )
    secax.set_xlabel("UTC")
    fig.suptitle(f"{target_name} | {instrument} | {date} | tID={target_index}")
    _savefig(fig, path)


def _label_curve(ax, t, y, text) -> float:
    """Label a stacked curve just above its robust upper envelope.

    The anchor ignores isolated outliers, and the fixed offset in points keeps
    the label's distance from the curve independent of how many curves share
    the panel. Returns the anchor y for ``_reserve_label_headroom``.
    """
    label_y = float(np.nanpercentile(y, CURVE_LABEL_PERCENTILE))
    ax.annotate(
        text,
        xy=(t.max(), label_y),
        xytext=(0, CURVE_LABEL_OFFSET_PT),
        textcoords="offset points",
        ha="right",
        va="bottom",
    )
    return label_y


def _reserve_label_headroom(ax, label_tops) -> None:
    """Raise the y-limit so the top label fits (text is not autoscaled)."""
    ymin, ymax = ax.get_ylim()
    headroom = CURVE_LABEL_HEADROOM_FRAC * (ymax - ymin)
    ax.set_ylim(ymin, max(ymax, max(label_tops) + headroom))


def plot_raw_flux(
    band_results,
    path: Path,
    target_name: str,
    instrument: str,
    date: str,
    target_index: int | str,
) -> None:
    """Plot comparison stars raw flux for each band."""
    bands = sort_bands_canonical(band_results.keys())
    fig, axes = plt.subplots(
        1,
        len(bands),
        figsize=(4 * len(bands), 7),
        sharex=True,
        sharey=False,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    t0 = int(np.asarray(band_results[bands[0]]["diff"].time)[0])
    for ax, band in zip(axes, bands):
        diff = band_results[band]["diff"]
        fluxes = band_results[band]["fluxes"]
        t = np.asarray(diff.time) - t0

        mask = band_results[band].get("diff_frames")
        if mask is None:
            jd_scale = band_results[band]["ref"].telescope.jd_scale
            fluxes_time = normalize_time_to_jd(fluxes.time, jd_scale)
            mask = np.isin(fluxes_time, diff.time)

        comps = diff.comparisons
        stars = [diff.target]
        if comps is not None and len(comps) > 0:
            stars.extend([c for c in comps if c != diff.target])

        ref_band_star_ids = band_results[band].get("ref_band_star_ids")

        label_tops = []
        for j, i in enumerate(stars):
            y = fluxes.fluxes[diff.aperture, i][mask].copy()
            std_val = np.std(y)
            denom = std_val or 1e-12
            y = (y - np.mean(y)) / denom + 8 * j

            label_id = i
            if ref_band_star_ids is not None and i < len(ref_band_star_ids):
                mapped_id = ref_band_star_ids[i]
                if mapped_id != -1:
                    label_id = mapped_id

            label_tops.append(
                _label_curve(ax, t, y, label_id if i != diff.target else "target")
            )
            ax.plot(t, y, ".", c="0.8" if i != diff.target else band_color(band))

        _reserve_label_headroom(ax, label_tops)

        ax.set_title(band)
        ax.set_xlabel(f"time (JD) - {t0}")
        ax.set_ylabel("raw flux (arbitrary units)")
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=6))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        secax = ax.secondary_xaxis(
            location="top",
            functions=(lambda rel: rel + t0, lambda jd: jd - t0),
        )
        secax.xaxis.set_major_formatter(
            plt.FuncFormatter(
                lambda jd, _: Time(jd, format="jd").datetime.strftime("%m-%d\n%H:%M")
            )
        )
        secax.set_xlabel("UTC")

    fig.suptitle(f"{target_name} | {instrument} | {date} | tID={target_index}")
    _savefig(fig, path)


def plot_covariates(
    band_results,
    path: Path,
    target_name: str,
    instrument: str,
    date: str,
    target_index: int | str,
) -> None:
    bands = sort_bands_canonical(band_results.keys())
    fig, axes = plt.subplots(
        1, len(bands), figsize=(5 * len(bands), 8), sharey=True, constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    signals = ["flux", "fwhm", "peak", "airmass", "bkg", "dx", "dy"]
    for ax, band in zip(axes, bands):
        bc = band_color(band)
        diff = band_results[band]["diff"]
        t = np.asarray(diff.time)
        t0 = int(t[0])
        t = t - t0
        label_tops = []
        for i, name in enumerate(signals):
            raw = np.asarray(diff.df[name], dtype=float).copy()
            std_val = np.std(raw)
            denom = std_val or 1e-12
            y = (raw - np.mean(raw)) / denom + 8 * i
            label_tops.append(_label_curve(ax, t, y, f"{name} (std: {std_val:.2f})"))
            ax.plot(t, y, ".", c=bc if name == "flux" else "0.8")
        # sharey=True: the limit only ever grows, so the last panel's call
        # leaves room for every panel's top label.
        _reserve_label_headroom(ax, label_tops)
        ax.set_xlabel(f"time (JD) - {t0}")
        ax.set_title(band)
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=6))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        # t0 differs per band (each computed inside this loop); bind it as a
        # default arg so the closures don't all resolve to the last band's t0.
        secax = ax.secondary_xaxis(
            location="top",
            functions=(
                lambda rel, t0=t0: rel + t0,
                lambda jd, t0=t0: jd - t0,
            ),
        )
        secax.xaxis.set_major_formatter(
            plt.FuncFormatter(
                lambda jd, _: Time(jd, format="jd").datetime.strftime("%m-%d\n%H:%M")
            )
        )
        secax.set_xlabel("UTC")
    axes[0].set_ylabel("normalized signal + arbitrary offset")
    desc = ref_header_desc(band_results[bands[0]]["ref"], "stacks")
    fig.suptitle(f"{target_name} | {instrument} | {date} | tID={target_index}\n{desc}")
    _savefig(fig, path)


# Covariate panels of the per-band figure, top to bottom below the flux panel:
# (diff.df column, y label). ``{unit}`` is the native pixel unit of the CSV.
BAND_COVARIATE_PANELS = (
    ("airmass", "Airmass"),
    ("dx", "dx (pix)"),
    ("dy", "dy (pix)"),
    ("fwhm", "FWHM (pix)"),
    ("peak", "Peak ({unit})"),
    ("bkg", "Bkg ({unit})"),
)
BAND_COVARIATE_PANEL_HEIGHT_IN = 1.3


def plot_band_covariates(
    result: dict,
    path: Path,
    target_name: str,
    instrument: str,
    band: str,
    date: str,
    target_index: int | str,
    bin_size_days: float = BIN_SIZE_DAYS,
    unit: str = "ADU",
) -> None:
    """One band's light curve and covariates, each on its own shared-time axis.

    Unlike ``plot_covariates`` (every band, normalized and stacked), each
    covariate keeps its physical scale so a systematic can be read directly
    against the flux. Covariates missing from ``diff.df`` are skipped.
    """
    diff = result["diff"]
    df = diff.df
    panels = [(col, label) for col, label in BAND_COVARIATE_PANELS if col in df]
    fig, axes = plt.subplots(
        1 + len(panels),
        1,
        figsize=(8, BAND_COVARIATE_PANEL_HEIGHT_IN * (2 + len(panels))),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2] + [1] * len(panels)},
    )
    axes = np.atleast_1d(axes)
    time = np.asarray(diff.time, dtype=float)
    t0 = int(time[0])
    t = time - t0

    ax = axes[0]
    flux = np.asarray(df["flux"], dtype=float)
    ax.plot(t, flux, ".", c="k", alpha=0.2)
    bt, bf, be = _binned(t, flux, bin_size_days=bin_size_days)
    bin_minutes = bin_size_days * 24 * 60
    ax.errorbar(
        bt, bf, yerr=be, fmt="o", c=band_color(band), label=f"{bin_minutes:g}-min bin"
    )
    ax.legend(loc="best", fontsize="small")
    ax.set_ylabel("Flux")
    scatter_ppt = np.nanstd(bf) * 1e3
    ax.set_title(f"std = {scatter_ppt:.2f} ppt / {bin_minutes:g}-min bin")

    for ax, (col, label) in zip(axes[1:], panels):
        ax.plot(t, np.asarray(df[col], dtype=float), "k-", lw=1)
        ax.set_ylabel(label.format(unit=unit))

    for ax in axes:
        ax.minorticks_on()
    axes[-1].set_xlabel(f"time (JD) - {t0}")
    secax = axes[0].secondary_xaxis(
        location="top",
        functions=(lambda rel: rel + t0, lambda jd: jd - t0),
    )
    secax.xaxis.set_major_formatter(
        plt.FuncFormatter(
            lambda jd, _: Time(jd, format="jd").datetime.strftime("%m-%d\n%H:%M")
        )
    )
    fig.suptitle(f"{target_name} | {instrument} | {band} | {date} | tID={target_index}")
    _savefig(fig, path)


def _radial_profile(data, center):
    y, x = np.indices(data.shape)
    rr = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2).astype(int)
    tbin = np.bincount(rr.ravel(), data.ravel())
    nr = np.bincount(rr.ravel())
    return tbin / np.maximum(nr, 1)


def _radial_peak_profile(data, center):
    y, x = np.indices(data.shape)
    rr = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2).astype(int)
    num_bins = rr.max() + 1
    peaks = np.full(num_bins, -np.inf)
    np.maximum.at(peaks, rr.ravel(), data.ravel())
    peaks[peaks == -np.inf] = 0
    return peaks


def _enclosed_flux_profile(data, center, rin, rout):
    """Sky-subtracted flux enclosed within radius ``k + 1`` for ring ``k``.

    The sky level is the median pixel in the ``[rin, rout)`` annulus. The curve
    is normalized to its value at ``rin`` so a well-chosen aperture reads as
    the radius where it levels off near 1. Returns ``None`` when the
    normalization is not positive (no star above sky).
    """
    y, x = np.indices(data.shape)
    r = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    in_annulus = (r >= rin) & (r < rout)
    sky = float(np.nanmedian(data[in_annulus])) if in_annulus.any() else 0.0
    ring_sums = np.bincount(r.astype(int).ravel(), (data - sky).ravel())
    enclosed = np.cumsum(ring_sums)
    norm = enclosed[min(max(int(rin) - 1, 0), len(enclosed) - 1)]
    if not np.isfinite(norm) or norm <= 0:
        return None
    return enclosed / norm


def _pixel_scale_arcsec(ref) -> float | None:
    try:
        scale = float(getattr(ref.telescope, "pixel_scale", None))
    except (TypeError, ValueError):
        return None
    return scale if np.isfinite(scale) and scale > 0 else None


def _radius_label(radius_pix: float, scale) -> str:
    text = f"{radius_pix:.0f} px"
    return f"{text} ({radius_pix * scale:.1f}″)" if scale else text


def _stacks_profile_title(r: dict) -> str:
    """Radial-profile panel title; names the stack depth for display refs."""
    display = r.get("display_ref")
    if display is None:
        return "radial profile"
    n = getattr(display, "computed", {}).get("n_stacked", 1)
    source = "1 aligned frame" if n == 1 else f"median of {n} aligned frames"
    return f"radial profile ({source})"


def plot_stacks(
    band_results,
    path: Path,
    target_name: str,
    instrument: str,
    date: str,
    target_index: int | str,
    plot_gaia_sources: bool = False,
    target_coord=None,
    cmap: str = "Greys",
) -> None:
    """Per-band target cutout plus radial profile.

    The cutout is taken from the band's own display reference when available
    (``run_band`` fills ``display_ref`` for bands reduced against another band
    under ``--ref_band``), so each row shows that band's actual data instead of
    the shared reference frame. Otherwise it falls back to the reference image
    (reference band and self-reference mode).
    """
    bands = sort_bands_canonical(band_results.keys())
    fig = plt.figure(figsize=(8, 4.6 * len(bands)), layout="constrained")
    subfigs = np.atleast_1d(fig.subfigures(len(bands), 1))
    for subfig, band in zip(subfigs, bands):
        _plot_stacks_row(
            subfig,
            band_results[band],
            band,
            plot_gaia_sources=plot_gaia_sources,
            target_coord=target_coord,
            cmap=cmap,
        )
    desc = ref_header_desc(band_results[bands[0]]["ref"], "stacks")
    fig.suptitle(
        f"{target_name} | {instrument} | {date} | tID={target_index}\n{desc}",
        fontsize=10,
    )
    _savefig(fig, path)


def _plot_stacks_row(subfig, r, band, plot_gaia_sources, target_coord, cmap):
    """One ``_stacks`` row: target cutout, radial profile, shared legend."""
    bc = band_color(band)
    colors = get_plot_colors(cmap)
    ref = r["display_ref"] if r.get("display_ref") is not None else r["ref"]
    c = ref.cutout(
        ref.sources[r["target_index"]].coords, GAIA_CUTOUT, reset_index=False
    )
    center = np.array(c.data.shape)[::-1] / 2
    unit = pixel_unit(ref.header)
    scale = _pixel_scale_arcsec(ref)
    radii_pix, rin_pix, rout_pix = aper_radii_pix(r)
    best = float(radii_pix[min(int(r["diff"].aperture), len(radii_pix) - 1)])
    ax_img, ax = subfig.subplots(1, 2)

    ax_img.imshow(z_scale(c.data), cmap=cmap, origin="lower")
    ax_img.set_title(f"target zoom ({band})")
    ax_img.axis("off")
    if plot_gaia_sources:
        _overlay_gaia_sources(
            ax_img, c, r.get("gaia_df"), target_coord=target_coord, label_mag=False
        )
    ax_img.add_artist(
        plt.Circle(tuple(center), best, color=colors["aperture"], fill=False)
    )
    for radius in (rin_pix, rout_pix):
        ax_img.add_artist(
            plt.Circle(
                tuple(center), radius, color=colors["sky_annulus"], ls="--", fill=False
            )
        )

    peaks = _plot_ring_profiles(ax, c.data, center, bc)
    ax_twin = _plot_enclosed_flux(ax, c.data, center, rin_pix, rout_pix)
    ax.axvline(
        best,
        color=colors["aperture"],
        alpha=0.6,
        label=f"aperture r = {_radius_label(best, scale)}",
    )
    for i, radius in enumerate((rin_pix, rout_pix)):
        ax.axvline(
            radius,
            color=colors["sky_annulus"],
            ls="--",
            alpha=0.6,
            label=f"sky annulus {rin_pix:.0f}–{rout_pix:.0f} px" if i == 0 else None,
        )
    _plot_nearest_neighbour(
        ax, ax_img, c, r.get("gaia_df"), target_coord, scale, plot_gaia_sources
    )
    # Target peak only: the cutout can hold a brighter neighbour.
    peak = float(np.nanmax(peaks[: max(int(np.ceil(best)), 1)]))
    _plot_saturation(ax, getattr(ref.telescope, "saturation", None), peak, unit)
    ax.set_yscale("log")
    ax.set_xlabel("radius (pixels)")
    ax.set_ylabel(f"pixel value ({unit})")
    ax.set_title(_stacks_profile_title(r), fontsize=9)

    # One legend per row, below both panels, so neither panel is crowded.
    handles, labels = [], []
    for a in (ax_img, ax, ax_twin):
        for h, lab in zip(*a.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    subfig.legend(
        handles, labels, loc="outside lower center", ncol=3, fontsize=7, frameon=False
    )


def _plot_ring_profiles(ax, data, center, color):
    """Max and mean pixel per 1-px ring, plotted at ring centres [k, k+1)."""
    peaks = _radial_peak_profile(data, center)
    prof = _radial_profile(data, center)
    ax.plot(
        np.arange(len(peaks)) + 0.5,
        peaks,
        ".--",
        c="0.5",
        ms=4,
        alpha=0.5,
        label="max pixel in ring",
    )
    ax.plot(
        np.arange(len(prof)) + 0.5,
        prof,
        ".-",
        c=color,
        ms=6,
        alpha=0.5,
        label="mean pixel in ring",
    )
    return peaks


def _plot_enclosed_flux(ax, data, center, rin_pix, rout_pix):
    """Growth curve on a twin axis; returns the twin axis."""
    ax_twin = ax.twinx()
    enclosed = _enclosed_flux_profile(data, center, rin_pix, rout_pix)
    if enclosed is not None:
        ax_twin.plot(
            np.arange(1, len(enclosed) + 1),
            enclosed,
            c=COLOR_ENCLOSED_FLUX,
            ls=":",
            lw=1.5,
            label="enclosed flux (sky-sub.)",
        )
        ax_twin.set_ylim(0, 1.2)
    ax_twin.set_ylabel("enclosed flux / flux(<r_in)", color=COLOR_ENCLOSED_FLUX)
    ax_twin.tick_params(axis="y", colors=COLOR_ENCLOSED_FLUX)
    return ax_twin


def _plot_nearest_neighbour(
    ax, ax_img, cutout, gaia_df, target_coord, scale, gaia_overlay_drawn
):
    """Mark the nearest Gaia neighbour's distance in the Gaia "+" colour.

    When the full Gaia overlay is off, the neighbour still gets a "+" on the
    cutout so the radial-profile line has a visible counterpart.
    """
    nn = _nearest_gaia_neighbour(cutout, gaia_df, target_coord)
    if nn is None:
        return
    dmag = f", ΔG = {nn.dmag:+.1f}" if np.isfinite(nn.dmag) else ""
    ax.axvline(
        nn.dist,
        color=COLOR_GAIA,
        ls="-.",
        lw=1.2,
        label=f"nearest Gaia star {_radius_label(nn.dist, scale)}{dmag}",
    )
    if not gaia_overlay_drawn:
        ax_img.scatter(nn.x, nn.y, marker="+", s=45, c=COLOR_GAIA, lw=0.9, zorder=10)


def _plot_saturation(ax, saturation, peak, unit):
    """Saturation line (when known) and a target-peak note."""
    if saturation is not None:
        ax.axhline(
            saturation,
            color="k",
            ls="--",
            alpha=0.7,
            label=f"saturation {saturation:,.0f} {unit} (single frame)",
        )
        text = f"peak {peak:,.0f} {unit} ({100 * peak / saturation:.0f}% sat.)"
    else:
        text = f"peak {peak:,.0f} {unit}"
    ax.text(
        0.97,
        0.68,
        text,
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8),
    )


def plot_cutouts(
    r: dict,
    path: Path,
    target_name: str = "",
    instrument: str = "",
    band: str = "",
    date: str = "",
    max_num_stars: int = MAX_NUM_STARS,
    plot_gaia_sources: bool = False,
    target_coord=None,
    simbad_df=None,
    cmap: str = "Greys",
) -> None:
    # Per-source cutouts come from this band's own display reference when built
    # (non-reference bands under --ref_band); it shares the reference grid.
    ref = r["display_ref"] if r.get("display_ref") is not None else r["ref"]
    if not target_name:
        target_name = ref.header.get("OBJECT", "")
    if not instrument:
        instrument = get_instrument(ref.header)
    if not date:
        date = date_from_header(ref.header)
    if not band:
        band = r["band"]
    target_id = r.get("target_index")
    ref_band_star_ids = r.get("ref_band_star_ids")
    if (
        ref_band_star_ids is not None
        and target_id is not None
        and target_id < len(ref_band_star_ids)
    ):
        mapped_id = ref_band_star_ids[target_id]
        if mapped_id != -1:
            target_id = mapped_id

    cutouts = ref.computed.get("cutouts")
    if not cutouts:
        return

    target_idx = r.get("target_index")
    avoid_cids = r.get("avoid_cids")
    avoided = set(avoid_cids or [])

    # Filter out avoided stars, and make sure indices are valid
    candidates = [
        i for i in range(len(cutouts)) if i not in avoided and 0 <= i < len(cutouts)
    ]

    if (
        target_idx is not None
        and target_idx not in avoided
        and 0 <= target_idx < len(cutouts)
    ):
        top_candidates = candidates[:max_num_stars]
        if target_idx not in top_candidates:
            if len(top_candidates) == max_num_stars:
                top_candidates[-1] = target_idx
            else:
                top_candidates.append(target_idx)
        indices_to_plot = sorted(top_candidates)
    else:
        indices_to_plot = candidates[:max_num_stars]

    ncutouts = len(indices_to_plot)
    if ncutouts == 0:
        return

    # Check if WCS is OK for target_coord to query/project SIMBAD
    wcs_ok = target_coord is not None and _wcs_can_project(
        getattr(ref, "wcs", None), target_coord
    )
    simbad_coords_list = []
    if wcs_ok:
        wcs_offset = np.array([0.0, 0.0])
        try:
            wpix = ref.wcs.world_to_pixel(target_coord)
            if 0 <= target_idx < len(ref.sources):
                wcs_offset = ref.sources[target_idx].coords - wpix
        except Exception:  # noqa: BLE001
            pass

        simbad = (
            simbad_df
            if simbad_df is not None
            else get_simbad_data(target_coord, instrument)
        )
        if simbad is not None and not simbad.empty:
            simbad = simbad[simbad.OTYPE != "Star"]
            if not simbad.empty:
                try:
                    simbad_coords = simbad_sky_coords(simbad)
                    x_pix_all, y_pix_all = ref.wcs.wcs_world2pix(
                        np.column_stack([simbad_coords.ra.deg, simbad_coords.dec.deg]),
                        0,
                    ).T
                    x_pix_all += wcs_offset[0]
                    y_pix_all += wcs_offset[1]
                    simbad_coords_list = list(zip(x_pix_all, y_pix_all, simbad.OTYPE))
                except Exception:  # noqa: BLE001
                    pass

    ncols = min(5, ncutouts)
    nrows = ncutouts // ncols if ncutouts % ncols == 0 else ncutouts // ncols + 1

    fig, axs = plt.subplots(
        nrows, ncols, figsize=(2 * ncols, 2.5 * nrows), constrained_layout=True
    )
    ax = np.atleast_1d(axs).flatten()

    radii_pix, _, _ = aper_radii_pix(r)
    best = float(radii_pix[min(int(r["diff"].aperture), len(radii_pix) - 1)])

    colors = get_plot_colors(cmap)

    for i, idx in enumerate(indices_to_plot):
        img = cutouts[idx]
        img.show(ax=ax[i], cmap=cmap)
        ax[i].axis("off")

        if plot_gaia_sources and r.get("gaia_df") is not None:
            star_coord = None
            if ref.wcs is not None and hasattr(ref.wcs, "pixel_to_world"):
                star_coord = ref.wcs.pixel_to_world(*(ref.sources[idx].coords))
            _overlay_gaia_sources(
                ax[i],
                img,
                r.get("gaia_df"),
                target_coord=star_coord,
                label_mag=True,
            )

        # Plot SIMBAD objects if they fall inside this cutout
        if simbad_coords_list and hasattr(img, "origin") and img.origin is not None:
            x0, y0 = img.origin
            ny, nx = img.data.shape
            in_cutout = [
                (xi - x0, yi - y0, label)
                for xi, yi, label in simbad_coords_list
                if 0 <= xi - x0 < nx and 0 <= yi - y0 < ny
            ]
            _draw_simbad_objects(ax[i], in_cutout, colors, flag_types=plot_gaia_sources)

        center = np.array(img.data.shape)[::-1] / 2
        ax[i].add_artist(
            plt.Circle(
                tuple(center),
                best,
                color=colors["aperture"],
                fill=False,
                lw=1.5,
                alpha=0.8,
            )
        )
        peak = ref.sources[idx].peak
        is_target = " (Target)" if idx == target_idx else ""
        tcolor = "r" if idx == target_idx else "k"
        star_id_label = idx
        if ref_band_star_ids is not None and idx < len(ref_band_star_ids):
            mapped_id = ref_band_star_ids[idx]
            if mapped_id != -1:
                star_id_label = mapped_id
        ax[i].set_title(
            f"Star {star_id_label}{is_target}\npeak={peak:,.0f}", color=tcolor
        )

    for j in range(ncutouts, len(ax)):
        ax[j].axis("off")

    desc = ref_header_desc(ref, "cutouts")
    title = f"{target_name} | {instrument} | {date} | {band} | tID={target_id} | r={_format_pix_value(best)} pix\n{desc}"
    fig.suptitle(title)
    _savefig(fig, path)


# --------------------------- GIF ---------------------------


def _gif_label_from_header(header) -> str:
    """Build a 'date time' label for a GIF frame, robust to date-only DATE-OBS.

    Some instruments (e.g. MuSCAT2/3) report a date-only ``DATE-OBS`` with the
    real timestamp only in the numeric time keywords (see :data:`TIME_KEYS`
    and ``date_from_header``); using ``DATE-OBS`` alone there would stamp
    every frame in a night with the same label. The time-of-day is derived
    from those numeric keywords whenever ``DATE-OBS`` lacks one.
    """
    raw = str(header.get("DATE-OBS", "")).strip()
    date_part, _, time_part = raw.replace("T", " ").partition(" ")
    time_part = time_part.split(".")[0]  # drop sub-second precision
    if date_part and time_part:
        return f"{date_part} {time_part}"
    for key in TIME_KEYS:
        if key not in header:
            continue
        try:
            value = float(header[key])
        except (TypeError, ValueError):
            continue
        jd = value + MJD_TO_JD if key.upper().startswith("MJD") else value
        try:
            dt = Time(jd, format="jd").datetime
        except (ValueError, OverflowError):
            continue
        return f"{date_part or dt.strftime('%Y-%m-%d')} {dt.strftime('%H:%M:%S')}"
    return raw


def _gif_frame(
    data: np.ndarray, label: str = "", max_px: int = GIF_MAX_PX, cmap: str = "Greys"
) -> np.ndarray:
    """Build one 8-bit RGB GIF frame from image data, matplotlib-free.

    The array is z-scaled, colormapped, flipped vertically to match matplotlib's
    ``origin="lower"`` display convention, downsampled so its longest side is
    ``max_px``, and stamped with ``label`` (e.g. from
    :func:`_gif_label_from_header`) via PIL. This avoids the per-frame
    Figure/savefig round-trip that dominated runtime (see
    ``cprofile_results.txt``).
    """
    from PIL import Image, ImageDraw

    zscaled = _zscale(data)
    try:
        colormap = plt.get_cmap("gray" if cmap == "Greys" else cmap)
    except Exception:
        colormap = plt.get_cmap("gray")
    rgba = colormap(zscaled)
    arr = (rgba[:, :, :3] * 255).astype(np.uint8)
    arr = np.flipud(arr)  # mimic matplotlib origin="lower"
    frame = Image.fromarray(arr, mode="RGB")
    longest = max(frame.size)
    if longest > max_px:
        scale = max_px / longest
        frame = frame.resize(
            (max(1, round(frame.width * scale)), max(1, round(frame.height * scale))),
            Image.BILINEAR,
        )
    draw = ImageDraw.Draw(frame)
    width, height = frame.size
    grid_spacing = 50
    dot_spacing = 5
    pts = []
    # Horizontal grid lines
    for y in range(grid_spacing, height, grid_spacing):
        pts.extend((x, y) for x in range(0, width, dot_spacing))
    # Vertical grid lines
    for x in range(grid_spacing, width, grid_spacing):
        pts.extend((x, y) for y in range(0, height, dot_spacing))

    if pts:
        draw.point(pts, fill=(255, 255, 255))

    if label:
        draw.text((5, 5), label, fill=(255, 255, 255))
    return np.asarray(frame)


def make_gif(files, path: Path, stride: int, cmap: str = "Greys") -> None:
    """Render a quick-look GIF per band without matplotlib."""
    import imageio.v2 as imageio

    sampled = files[:: max(1, stride)]
    if not sampled:
        return
    frames = []
    for fp in track(sampled, description=f"gif:{path.name}"):
        img = FITSImage(fp)
        frames.append(
            _gif_frame(img.data, _gif_label_from_header(img.header), cmap=cmap)
        )
    imageio.mimsave(path, frames, fps=FPS, loop=0)
    logger.info(f"wrote {path}")


# --------------------------- NPZ ---------------------------


def _npz_safe(v):
    arr = np.asarray(v)
    return arr if arr.dtype != object else np.array(v, dtype=object)


def save_all_bands_npz(
    band_results, bjds, path: Path, meta: dict | None = None
) -> None:
    out = {}
    for band, r in band_results.items():
        diff = r["diff"]
        out[f"{band}__time"] = _npz_safe(diff.time)
        out[f"{band}__bjd_tdb"] = _npz_safe(bjds[band])
        out[f"{band}__flux"] = _npz_safe(diff.flux)
        out[f"{band}__error"] = _npz_safe(diff.error)
        out[f"{band}__aper_radii"] = _npz_safe(r["aper_radii"])
        out[f"{band}__rin"] = np.array(r["rin"])
        out[f"{band}__rout"] = np.array(r["rout"])
        out[f"{band}__aper_unit"] = np.array("fwhm" if r.get("scale") else "pix")

        # Map target_index back to reference band if a reference band mapping is available
        target_idx = r["target_index"]
        ref_band_star_ids = r.get("ref_band_star_ids")
        if ref_band_star_ids is not None and target_idx < len(ref_band_star_ids):
            mapped_id = ref_band_star_ids[target_idx]
            if mapped_id != -1:
                target_idx = mapped_id
        out[f"{band}__target_index"] = np.array(target_idx)

        # Map comparisons back to reference band if a reference band mapping is available
        comps = getattr(diff, "comparisons", None)
        if comps is not None:
            if ref_band_star_ids is not None:
                mapped_comps = []
                for c in comps:
                    if c < len(ref_band_star_ids):
                        mapped_id = ref_band_star_ids[c]
                        if mapped_id != -1:
                            mapped_comps.append(mapped_id)
                out[f"{band}__comparisons"] = np.array(mapped_comps)
            else:
                out[f"{band}__comparisons"] = _npz_safe(comps)

        out[f"{band}__aperture"] = np.array(diff.aperture)
        out[f"{band}__wcs_header"] = np.array(r["ref"].wcs.to_header_string(relax=True))
        for key in ("fwhm", "airmass", "bkg", "dx", "dy", "peak"):
            if key in diff.data:
                out[f"{band}__data__{key}"] = _npz_safe(diff.data[key])
        for key, value in (r.get("noise_budget") or {}).items():
            out[f"{band}__noise__{key}"] = np.array(float(value))
    if meta:
        out["__meta__"] = np.string_(str(meta))
        out["__prose_version__"] = np.string_(_PROSE_VERSION)
        out["__created__"] = np.string_(datetime.utcnow().isoformat())
    np.savez(path, **out)
    logger.info(f"wrote {path}")


def save_flux_datacube(
    band_results, bjds, path: Path, meta: dict | None = None
) -> None:
    """Write the per-star, per-aperture flux cube of each band (``--save_flux_datacube``)."""
    cubes = [
        datacube.band_cube_from_reduction(
            band=band,
            diff=r["diff"],
            bjd_tdb=bjds[band],
            aper_radii=r["aper_radii"],
            aper_unit="fwhm" if r.get("scale") else "pix",
            target_index=r["target_index"],
            ref_band_star_ids=r.get("ref_band_star_ids"),
        )
        for band, r in band_results.items()
        if "flux_datacube" in r["diff"].metadata
    ]
    if not cubes:
        logger.warning("no band kept a flux datacube; nothing written")
        return
    datacube.save_datacube(path, cubes, meta=meta)
    logger.info(f"wrote {path}")


# --------------------------- main ---------------------------


_NARROW_FILTER_NAMES = {"g_narrow", "Na_D", "i_narrow", "z_narrow"}


def _detect_narrow_bands(data_dir: Path, target_name: str) -> list[str]:
    """Peek at obslog or FITS headers to detect narrow-band filters.

    Returns ``DEFAULT_NARROW_BANDS`` if narrow filters are found, otherwise
    ``DEFAULT_BROAD_BANDS``.  Logs the decision so operators can override with
    an explicit ``--bands``.
    """
    # Shared obslog base, kept in sync with muscat-db's OBSLOG_BASE via the same
    # MUSCAT_OBSLOG_DIR env var (inherited from the launching muscat-db process,
    # or sourced from .env for manual runs). Default matches muscat-db (/ut3).
    obslog_base = os.environ.get("MUSCAT_OBSLOG_DIR", "/ut3/muscat/obslog")
    obslog_dir = Path(f"{obslog_base}/{data_dir.parent.name.lower()}/{data_dir.name}")
    if obslog_dir.is_dir():
        for ccd_csv in sorted(obslog_dir.glob("obslog-*-ccd?.csv")):
            with open(ccd_csv) as f:
                for row in csv.DictReader(f):
                    if row["OBJECT"] != target_name:
                        continue
                    raw = row["FILTER"].strip()
                    if raw in _NARROW_FILTER_NAMES:
                        logger.info(
                            f"obslog shows narrow-band filter {raw!r}; "
                            f"auto-using {DEFAULT_NARROW_BANDS}"
                        )
                        return DEFAULT_NARROW_BANDS
        return DEFAULT_BROAD_BANDS

    # fallback: scan first few FITS headers
    candidates = sorted(data_dir.glob("*.fits")) or sorted(data_dir.rglob("*.fits"))
    for fp in candidates[:50]:
        try:
            hdr = fits.getheader(fp)
            if str(hdr.get("OBJECT", "")).strip() != target_name:
                continue
            raw = str(hdr.get("FILTER", "")).strip()
            if raw in _NARROW_FILTER_NAMES:
                logger.info(
                    f"FITS header shows narrow-band filter {raw!r}; "
                    f"auto-using {DEFAULT_NARROW_BANDS}"
                )
                return DEFAULT_NARROW_BANDS
        except Exception:
            continue
    return DEFAULT_BROAD_BANDS


def _header_has_usable_wcs(header) -> bool:
    """Return True when a FITS header carries celestial WCS axes."""
    try:
        return banzai_wcs_solved(header) is not False and has_celestial_wcs(WCS(header))
    except Exception:
        return False


def _inject_wcs_from_sidecars(
    *,
    calib_label: str,
    calib_dir: Path,
    calibrated_files: list[Path],
    active_bands: list[str],
    requested_bands: list[str],
    target_name: str,
    wcs_method: str,
) -> bool:
    """Inject cached per-band WCS sidecars into calibrated MuSCAT FITS files.

    Returns True only when every active band has a readable celestial WCS
    sidecar and every matching calibrated file was updated successfully.
    """
    sidecar_dir = calib_dir / ".wcs"
    sidecars = {b: sidecar_dir / f"{b}_{wcs_method}.wcs.fits" for b in active_bands}
    missing = [b for b, path in sidecars.items() if not path.exists()]
    if missing:
        logger.info(
            f"{calib_label}: cached {wcs_method} WCS sidecars missing for "
            f"{', '.join(missing)}"
        )
        return False

    band_files = read_filename_per_band(
        calibrated_files,
        requested_bands,
        target_name,
        filter_aliases=INSTRUMENT_FILTER_ALIASES.get(calib_label),
    )
    for band in active_bands:
        files = band_files.get(band, [])
        if not files:
            logger.warning(
                f"  {calib_label} [{band}]: no calibrated files matched target "
                f"{target_name}; cannot inject cached WCS"
            )
            return False

        wcs = load_wcs_fits(sidecars[band])
        if wcs is None:
            logger.warning(
                f"  {calib_label}: sidecar {sidecars[band]} unreadable; re-calibrating"
            )
            return False

        for fp in files:
            if not inject_wcs_into_file(fp, wcs, method=wcs_method):
                logger.warning(
                    f"  {calib_label}: failed to inject WCS into {fp}; "
                    f"marking recalibration required"
                )
                return False

        logger.info(
            f"  {calib_label} [{band}]: injected cached {wcs_method} WCS into "
            f"{len(files)} files"
        )

    return True


def _calibrated_wcs_problems_by_band(
    *,
    calib_label: str,
    calibrated_files: list[Path],
    active_bands: list[str],
    requested_bands: list[str],
    target_name: str,
    wcs_method: str,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Inspect representative calibrated files for per-band WCS problems.

    Returns ``(missing, unreadable, no_wcs, wrong_method)`` band-name lists.
    """
    band_files = read_filename_per_band(
        calibrated_files,
        requested_bands,
        target_name,
        filter_aliases=INSTRUMENT_FILTER_ALIASES.get(calib_label),
    )
    missing: list[str] = []
    unreadable: list[str] = []
    no_wcs: list[str] = []
    wrong_method: list[str] = []

    for band in active_bands:
        files = band_files.get(band) or []
        if not files:
            missing.append(band)
            continue
        try:
            header = fits.getheader(files[0])
        except OSError:
            unreadable.append(band)
            continue
        if not _header_has_usable_wcs(header):
            no_wcs.append(band)
        elif header.get("WCSMTHD", "") != wcs_method:
            wrong_method.append(band)

    return missing, unreadable, no_wcs, wrong_method


def _fits_file_number(path: Path) -> int | None:
    """Extract the FITS frame number from a (calibrated) file path.

    Raw FITS:   MCT20_1911191480.fits                -> 1480
    Calibrated: MCT20_1911191480_calibrated.fits      -> 1480

    LCO-archive names (MuSCAT3/4, Sinistro, QHY600) carry the frame number
    as the 4-digit field after the date:
    coj0m416-sq36-20260804-0098-e91.fits.fz          -> 98
    """
    name = str(path)
    m = re.search(r"_(\d{6})(\d{4})(?:_calibrated)?\.fits$", name)
    if m:
        return int(m.group(2))
    m = re.search(r"-\d{8}-(\d{4})-[a-z]\d+(?:[_-]calibrated)?\.fits(?:\.fz)?$", name)
    if m:
        return int(m.group(1))
    return None


def _read_exptime(path: Path) -> float:
    """EXPTIME of a FITS file (NaN if absent); falls back to the first image
    extension for tile-compressed LCO ``.fits.fz`` files."""
    for ext in (0, 1):
        try:
            value = _header_float(fits.getheader(path, ext), "EXPTIME")
        except (OSError, IndexError):
            continue
        if not np.isnan(value):
            return value
    return float("nan")


def _check_refid_exptime_consistency(
    ref_files: dict[str, Path], tol: float = 1.0
) -> dict[str, float]:
    """Require one exposure time across per-band reference frames.

    An explicit ``--refid`` under per-band self-reference is a *number*, not a
    time: bands with different exposure times (different cadences) do not share
    frame numbers, so the number is either missing in some bands (silently
    replaced by the nearest frame) or lands minutes apart, where pointing drift
    can shift the FOV between bands. Exposure times within ``tol`` seconds
    (default 1 s) count as equal. Returns the per-band exposure times;
    bands with no readable EXPTIME are skipped with a warning. Raises ``ValueError`` on mismatch.
    """
    exptimes = {band: _read_exptime(Path(f)) for band, f in ref_files.items()}
    known = {b: t for b, t in exptimes.items() if not np.isnan(t)}
    unreadable = [b for b in exptimes if b not in known]
    if unreadable:
        logger.warning(
            f"no readable EXPTIME in the reference frame of band(s) "
            f"{', '.join(unreadable)}; exposure-time consistency for --refid "
            "cannot be verified for them"
        )
    if known and max(known.values()) - min(known.values()) > tol:
        detail = ", ".join(f"{b}={t:g}s" for b, t in known.items())
        raise ValueError(
            "--refid with per-band self-reference requires the same exposure "
            f"time in every band ({detail}); bands with different exposure "
            "times do not share frame numbers, and far-apart reference frames "
            "can differ in FOV (pointing drift). Use --ref_band, or drop --refid."
        )
    return known


def _find_frame_by_number(files: list[Path], number: int) -> int:
    """Return the index of the file whose FITS frame number is closest to *number*."""
    best_i, best_delta = 0, float("inf")
    for i, fp in enumerate(files):
        n = _fits_file_number(fp)
        if n is not None:
            d = abs(n - number)
            if d < best_delta:
                best_i, best_delta = i, d
    return best_i


# --ref_select time: warn when a band's nearest frame is further than this
# (seconds) from the requested time -- far-apart frames can differ in FOV.
TIME_MATCH_WARN_S = 60.0


@functools.lru_cache(maxsize=None)
def _frame_jd_cached(path: str) -> float | None:
    try:
        jd, _source = header_jd(_read_quality_header(path))
    except Exception:  # noqa: BLE001 - any unreadable header means "no time"
        return None
    return jd


def _frame_jd(path) -> float | None:
    """Header JD of a frame (header-only read, cached per path), or None if
    unreadable."""
    return _frame_jd_cached(str(path))


def _closest_frame_by_jd(files: list[Path], jd: float) -> tuple[int, float]:
    """Index of the frame whose header time is closest to *jd*, and the
    absolute offset in seconds. Frames without a readable time are skipped."""
    best_i, best_dt = None, float("inf")
    for i, fp in enumerate(files):
        frame_jd = _frame_jd(fp)
        if frame_jd is None:
            continue
        dt = abs(frame_jd - jd)
        if dt < best_dt:
            best_i, best_dt = i, dt
    if best_i is None:
        raise ValueError("no frame has a readable header time")
    return best_i, best_dt * 86400.0


_REF_TIME_CLOCK_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?$")
_REF_TIME_ISO_RE = re.compile(
    r"^(\d{4})-(\d{1,2})-(\d{1,2})[T ](\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?$"
)
_MIN_JD = 2_000_000.0  # anything smaller is not a plausible Julian date


def _parse_ref_time_spec(text: str) -> tuple[str, float]:
    """Parse a ``--ref_time`` value without needing any data.

    Returns ``("clock", seconds_of_day_ut)`` for ``HH:MM[:SS]``, or
    ``("jd", jd)`` for an ISO datetime (UTC) or a Julian date. Raises
    ``ValueError`` for anything else.
    """
    text = str(text).strip()
    m = _REF_TIME_CLOCK_RE.match(text)
    if m:
        h, mi, sec = int(m[1]), int(m[2]), float(m[3] or 0)
        if h > 23 or mi > 59 or sec >= 60:
            raise ValueError(f"invalid clock time {text!r}")
        return "clock", h * 3600 + mi * 60 + sec
    m = _REF_TIME_ISO_RE.match(text)
    if m:
        y, mo, d, h, mi = (int(m[i]) for i in range(1, 6))
        sec = float(m[6] or 0)
        iso = f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{sec:09.6f}"
        try:
            return "jd", float(Time(iso, format="isot", scale="utc").jd)
        except ValueError as e:
            raise ValueError(f"invalid date/time {text!r}: {e}") from e
    try:
        jd = float(text)
    except ValueError:
        jd = None
    if jd is not None and jd >= _MIN_JD:
        return "jd", jd
    raise ValueError(
        f"invalid --ref_time {text!r}: use HH:MM[:SS] (UT), "
        "YYYY-MM-DDTHH:MM:SS (UTC) or a Julian date"
    )


def _resolve_ref_time(spec: tuple[str, float], lo: float, hi: float) -> float:
    """Absolute JD for a parsed ``--ref_time``. A bare UT clock time is placed
    on the UTC day (of the data span ``[lo, hi]``) that puts it closest to the
    span, which also handles observations crossing UT midnight."""
    kind, value = spec
    if kind == "jd":
        return value
    day0 = math.floor(lo - 0.5) + 0.5  # UTC midnight on/before the first frame
    candidates = [day0 + k + value / 86400.0 for k in (0, 1, 2)]
    return min(candidates, key=lambda c: max(lo - c, 0.0, c - hi))


def _ref_jd_from_spec(text: str, sciences: dict[str, list[Path]]) -> float:
    """Resolve ``--ref_time`` to a JD using the frames' overall time span."""
    spec = _parse_ref_time_spec(text)
    if spec[0] == "jd":
        return spec[1]
    jds = [
        jd for fs in sciences.values() for f in fs if (jd := _frame_jd(f)) is not None
    ]
    if not jds:
        raise ValueError("no frame has a readable header time")
    return _resolve_ref_time(spec, min(jds), max(jds))


def _test_run_window(
    sciences: dict[str, list[Path]],
    refid: int | None,
    nrf: int,
    ref_jd: float | None = None,
) -> dict[str, list[Path]]:
    """Per-band ``--test_run`` subset of *nrf* frames: the first *nrf*, or a
    window centred on the ``--refid`` frame (by number) or on the frame
    closest to *ref_jd* (``--ref_select time``)."""
    if refid is None and ref_jd is None:
        return {b: fs[:nrf] for b, fs in sciences.items()}
    windows = {}
    for b, fs in sciences.items():
        if ref_jd is not None:
            center = _closest_frame_by_jd(fs, ref_jd)[0]
        else:
            center = _find_frame_by_number(fs, refid)
        start = max(0, center - nrf // 2)
        windows[b] = fs[start : start + nrf]
    return windows


def _normalize_toi_name(name: str) -> str:
    """Convert TOI names to MAST-compatible format.

    The obslog and FITS headers store zero-padded TOI names like
    ``TOI07475.01`` or ``TOI-05486.01``, but MAST/SIMBAD expects the
    standard ``TOI-7475`` format (no zero-padding, mandatory hyphen,
    no ``.01`` suffix).
    """
    m = re.match(r"^TOI-?0*(\d+)(?:\.\d+)?$", name, re.IGNORECASE)
    if m:
        return f"TOI-{m.group(1)}"
    return name


def _resolve_simbad_target(name: str) -> SkyCoord:
    simbad = Simbad()
    simbad.TIMEOUT = 30
    result = simbad.query_object(name)
    if result is None or len(result) == 0:
        raise ValueError(f"Simbad returned no result for '{name}'")
    if "ra" in result.colnames:
        return SkyCoord(result["ra"][0], result["dec"][0], unit=u.deg, frame="icrs")
    return SkyCoord(
        result["RA"][0], result["DEC"][0], unit=(u.hourangle, u.deg), frame="icrs"
    )


# Gaia search radius around the input coordinate when identifying the target.
# Covers proper motions up to ~2 arcsec/yr between J2000 and the 2020s.
TARGET_GAIA_SEARCH_ARCSEC = 60.0
TARGET_GAIA_QUERY_LIMIT = 2000


def _observation_time(source) -> Time | None:
    """Observation date of an ``Image`` or FITS path as a ``Time``, or ``None``."""
    try:
        image = source if isinstance(source, Image) else FITSImage(source)
        date = image.date
        return Time(date) if date is not None else None
    except Exception as exc:  # noqa: BLE001 - caller degrades to no propagation
        logger.warning(f"observation date unreadable for {source!r:.80} ({exc})")
        return None


def _gaia_df_at_epoch(df: pd.DataFrame, obs_time: Time | None) -> pd.DataFrame:
    """Copy of a raw ``gaia_query`` frame with ``ra``/``dec`` moved to ``obs_time``."""
    if obs_time is None:
        logger.warning(
            "observation date unknown; Gaia positions left at the catalogue epoch"
        )
        return df
    canon = normalize_gaia_columns(df)
    coords = SkyCoord(canon.ra.to_numpy(), canon.dec.to_numpy(), unit="deg")
    moved = propagate_linear(
        coords, canon.pmra, canon.pmdec, gaia_epochs(canon), obs_time
    )
    # the rows are now at obs_time: a later propagation from ``ref_epoch``
    # must not move them again
    return df.assign(ra=moved.ra.deg, dec=moved.dec.deg, ref_epoch=obs_time.jyear)


def resolve_target_at_epoch(target_coord: SkyCoord, obs_time: Time | None) -> SkyCoord:
    """Target position on the observing night (#55 A1).

    Identifies the target as the Gaia source whose proper-motion track
    passes within ``TARGET_GAIA_MATCH_ARCSEC`` of ``target_coord`` and returns
    its position at ``obs_time``. Every later match (detected sources, Gaia
    aperture sizing, nearby-star screening) compares against frames and Gaia
    rows at the observation epoch, so they need this position, not the J2000
    one a name resolver returns.

    Falls back to ``target_coord`` unchanged, with a warning, when the date is
    unknown, Gaia is unreachable, or no Gaia source matches; a fast-moving
    target then fails to match on the frame and the band fails visibly
    (``TargetNotFoundError``) rather than reducing another star.
    """
    if target_coord is None:
        return None
    if obs_time is None:
        logger.warning(
            "observation date unknown; target coordinate not propagated for "
            "proper motion"
        )
        return target_coord
    try:
        radius = TARGET_GAIA_SEARCH_ARCSEC / 60.0
        rows = cached_gaia_cone(target_coord, radius)
        live_query = rows is None
        if live_query:
            try:
                rows = gaia_query(
                    target_coord,
                    2 * TARGET_GAIA_SEARCH_ARCSEC / 3600.0,
                    "*",
                    limit=TARGET_GAIA_QUERY_LIMIT,
                ).to_pandas()
            except Exception as exc:
                rows = cached_legacy_gaia_cone(target_coord, radius)
                if rows is None:
                    raise
                live_query = False
                logger.warning(
                    f"Gaia query unavailable ({exc}); using a cached Gaia DR2 cone"
                )
        if not live_query:
            rows = _rows_within(rows, target_coord, radius)
        gaia = normalize_gaia_columns(rows)
    except Exception as exc:  # noqa: BLE001 - network/catalog errors degrade
        logger.warning(
            f"Gaia query for target identification failed ({exc}); using the "
            "input coordinate without proper-motion propagation"
        )
        return target_coord
    if live_query and len(gaia) >= TARGET_GAIA_QUERY_LIMIT:
        logger.warning(
            f"Gaia target search hit its {TARGET_GAIA_QUERY_LIMIT}-row limit "
            "(brightest first); a faint target may be missing from it"
        )
    match = select_gaia_target(target_coord, gaia, obs_time)
    if match is None:
        logger.warning(
            f"no Gaia source passes within {TARGET_GAIA_MATCH_ARCSEC:g} arcsec "
            f"of the target coordinate ({len(gaia)} searched within "
            f"{TARGET_GAIA_SEARCH_ARCSEC:g} arcsec); using it without "
            "proper-motion propagation"
        )
        return target_coord
    coord = match.at(obs_time)
    shift = float(target_coord.separation(coord).arcsec)
    logger.info(
        f"target = Gaia {match.release} {match.source_id} (G={match.g_mag:.2f}, "
        f"pm={match.pm_total_masyr:.1f} mas/yr); position on "
        f"{obs_time.datetime.date()} is {shift:.2f} arcsec from the input coordinate"
    )
    if match.n_candidates > 1:
        logger.warning(
            f"{match.n_candidates} Gaia sources pass within "
            f"{TARGET_GAIA_MATCH_ARCSEC:g} arcsec of the target coordinate; chose "
            f"{match.source_id} (closest at J2000, the Gaia epoch or the observing "
            "date). "
            "Check the target on the _ref plot or set --tID"
        )
    return coord


def parse_target_coord(values) -> SkyCoord:
    """``--target_coord RA Dec``: sexagesimal (RA in hours) or decimal degrees."""
    ra_str, dec_str = values
    unit = (u.hourangle, u.deg) if ":" in str(ra_str) else u.deg
    return SkyCoord(ra_str, dec_str, frame="icrs", unit=unit)


def _calibration_args(
    args: argparse.Namespace, calib_dir: Path, bands: list[str] | None
) -> list[str]:
    calib_args = [
        "--data_dir",
        str(args.data_dir),
        "--target",
        args.target_name,
        "--output_dir",
        str(calib_dir),
    ]
    if bands:
        calib_args.extend(["--bands", *bands])
    calib_args.extend(["--solve_wcs", args.wcs_method])
    if getattr(args, "target_coord", None) is not None:
        # The plate solve uses it as its position hint: the header pointing
        # can be a fixed placeholder far from the field (#99).
        coord = parse_target_coord(args.target_coord)
        calib_args.extend(
            ["--target_coord", f"{coord.ra.deg:.8f}", f"{coord.dec.deg:.8f}"]
        )
    if args.test_run:
        calib_args.extend(
            ["--test_run", "--test_run_frames", str(args.test_run_frames)]
        )
        if args.refid is not None:
            calib_args.extend(["--test_run_center", str(args.refid)])
    if args.verbose:
        calib_args.append("--verbose")
    return calib_args


def _calibrated_cache_has_frame(calibrated_files: list[Path], number: int) -> bool:
    """True when every camera in *calibrated_files* has the frame numbered
    exactly *number*.

    A ``--test_run`` calibrates only a window of frames, so a cache left by an
    earlier test run elsewhere in the night does not contain a newly requested
    ``--refid``; without this check the run would silently fall back to the
    nearest cached frame.
    """
    cameras: dict[str, set[int | None]] = {}
    for fp in calibrated_files:
        camera = re.sub(r"_\d+(?:_calibrated)?\.fits$", "", Path(fp).name)
        cameras.setdefault(camera, set()).add(_fits_file_number(fp))
    return bool(cameras) and all(number in nums for nums in cameras.values())


def _multisite_modes_from_headers(
    data_dir: Path,
    glob_pattern: str,
    target_name: str,
    bands: list[str] | None,
) -> set[str]:
    """Return CONFMODE values discoverable from FITS headers of any
    mode-capable multi-site instrument (see :data:`MULTISITE_MODES`).

    This is intentionally header-only and best-effort so parser validation never
    triggers network work or full image reads. An empty set means "unknown",
    not "invalid".
    """
    files = sorted(data_dir.glob(glob_pattern))
    if not files:
        files = sorted(data_dir.rglob(glob_pattern))

    modes: set[str] = set()
    for file in files:
        try:
            header = fits.getheader(file)
        except Exception:
            continue
        instrument = get_instrument(header)
        if instrument not in MULTISITE_MODES:
            continue
        if str(header.get("OBJECT", "")).strip() != target_name:
            continue
        raw_filter = str(header.get("FILTER", "")).strip()
        if bands and _resolve_band(raw_filter, instrument, bands) is None:
            continue
        confmode = str(header.get("CONFMODE", "")).strip().lower()
        if confmode:
            modes.add(confmode)
    return modes


def load_bad_pixel_map(
    source: str | None,
    ref_image: FITSImage | None = None,
) -> np.ndarray | None:
    """Load a bad pixel map from a FITS file or image header.

    Parameters
    ----------
    source : str, optional
        Path to bad pixel map FITS file or "header" to read from reference
        image header (requires ref_image to be provided).
    ref_image : FITSImage, optional
        Reference image to read bad pixel map from header (if source="header").

    Returns
    -------
    np.ndarray or None
        Boolean array marking bad pixels (True = bad), or None if not available.
    """
    if source is None:
        return None

    if source.lower() == "header":
        if ref_image is None:
            logger.warning(
                "bad pixel map source='header' but no reference image provided"
            )
            return None
        try:
            header = ref_image.header
            # Try common bad pixel map keywords
            for key in ("BADPIXEL", "BADPIX", "BPM", "BAD_PIXEL"):
                if key in header:
                    logger.info(f"found bad pixel map in header keyword '{key}'")
                    # Header typically stores as binary image data or checksum
                    # This is a placeholder - actual implementation depends on
                    # how your data stores bad pixels in the header
                    logger.warning(
                        f"bad pixel extraction from header keyword '{key}' "
                        "not yet implemented; skipping bad pixel masking"
                    )
                    return None
            logger.warning("no bad pixel map found in reference image header")
            return None
        except Exception as e:
            logger.warning(f"failed to read bad pixel map from header: {e}")
            return None

    # Load from FITS file
    try:
        filepath = Path(source)
        if not filepath.exists():
            logger.warning(f"bad pixel map file not found: {filepath}")
            return None

        with fits.open(filepath) as hdul:
            if len(hdul) == 0:
                logger.warning(f"bad pixel map file is empty: {filepath}")
                return None

            # Try to find data in primary HDU or first extension
            data = None
            for i, hdu in enumerate(hdul):
                if hdu.data is not None:
                    data = hdu.data
                    logger.info(f"loaded bad pixel map from {filepath} (HDU {i})")
                    break

            if data is None:
                logger.warning(f"no data found in bad pixel map file: {filepath}")
                return None

            # Ensure it's boolean or convertible to boolean
            bad_pixel_map = np.asarray(data, dtype=bool)
            logger.info(
                f"bad pixel map: shape={bad_pixel_map.shape}, "
                f"n_bad_pixels={int(np.sum(bad_pixel_map))}"
            )
            return bad_pixel_map

    except Exception as e:
        logger.error(f"failed to load bad pixel map from {source}: {e}")
        return None


def _add_precision_args(ap: argparse.ArgumentParser) -> None:
    """Opt-in comparison ensemble, aperture criterion and per-star clipping.

    Defaults keep prose's own behaviour (muscat-team/muscatdb#445).
    """
    ap.add_argument(
        "--comp_ensemble",
        "--comp-ensemble",
        dest="comp_ensemble",
        choices=PRECISION_ENSEMBLES,
        default="greedy",
        help="Automatic comparison ensemble. 'greedy' (default): add stars in "
        "Broeg-weight order while the selection criterion improves. 'bright': "
        "use every comparison at least --comp_min_flux_frac x the target's flux, "
        "drop stars whose check light curve disagrees with the rest, and weight "
        "by flux (equivalent to summing the stars). Ignored with --cID.",
    )
    ap.add_argument(
        "--comp_criterion",
        "--comp-criterion",
        dest="comp_criterion",
        choices=PRECISION_CRITERIA,
        default="target",
        help="How the greedy ensemble size and the aperture are chosen. "
        "'target' (default): lowest target scatter. 'check': lowest target "
        "scatter predicted from the target's error model and the comparison "
        "stars' check light curves, so the target series (and any transit in "
        "it) is never used to tune the reduction.",
    )
    ap.add_argument(
        "--comp_min_flux_frac",
        "--comp-min-flux-frac",
        dest="comp_min_flux_frac",
        type=float,
        default=DEFAULT_MIN_FLUX_FRACTION,
        help="Faintest comparison for --comp_ensemble bright, as a fraction of "
        "the target's mean flux (default: %(default)s).",
    )
    ap.add_argument(
        "--clip_star_sigma",
        "--clip-star-sigma",
        dest="clip_star_sigma",
        type=float,
        default=None,
        help="Leave comparison-star samples more than this many sigma from a "
        "running median of their check light curve (e.g. cosmic rays) out of "
        "that frame's comparison ensemble. Off by default; 5 is a sensible "
        "value. On a cloudy night with only a few comparison stars it can "
        "increase the light-curve scatter, because leaving one star out "
        "changes that frame's ensemble a lot; compare with a run without it.",
    )
    ap.add_argument(
        "--clip_star_window",
        "--clip-star-window",
        dest="clip_star_window",
        type=int,
        default=DEFAULT_CLIP_WINDOW,
        help="Running-median window, in frames, for --clip_star_sigma "
        "(default: %(default)s).",
    )
    ap.add_argument(
        "--scintillation",
        nargs="?",
        type=float,
        const=DEFAULT_SCINTILLATION_COEFF,
        default=None,
        metavar="C_Y",
        help="Add atmospheric scintillation (Osborn et al. 2015) to every "
        "star's flux errors, from each frame's airmass and exposure time and "
        "the telescope's diameter and altitude. The optional value is the "
        f"empirical coefficient C_Y (default {DEFAULT_SCINTILLATION_COEFF:g}, "
        "the median site; about 1.3-1.8). Off by default. Affects the error "
        "column, --clip_star_sigma and --comp_criterion check.",
    )


def precision_options_from_args(args: argparse.Namespace) -> PrecisionOptions:
    """Build (and validate) :class:`PrecisionOptions` from parsed CLI args."""
    return PrecisionOptions(
        ensemble=args.comp_ensemble,
        criterion=args.comp_criterion,
        min_flux_fraction=args.comp_min_flux_frac,
        clip_sigma=args.clip_star_sigma,
        clip_window=args.clip_star_window,
        scintillation=args.scintillation,
    )


def parse_args(argv=None) -> argparse.Namespace:
    mode_choices = ["central_2k_2x2", "full_frame"]

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target_name", "--target-name", required=True)
    ap.add_argument(
        "--target_coord",
        "--target-coord",
        nargs=2,
        default=None,
        metavar=("RA", "Dec"),
        help="Target sky coordinates RA Dec (e.g. '12:34:56.7' '38:47:04.5' "
        "or '187.5' '38.78'). When provided, bypasses MAST name resolution "
        "and uses these coordinates directly.",
    )
    ap.add_argument(
        "--tID",
        type=parse_source_index,
        default=None,
        help="Target source index (default: auto-detected from Gaia).",
    )
    ap.add_argument(
        "--cID",
        type=parse_source_index,
        nargs="+",
        default=None,
        help="Comparison star indices for differential photometry (default: auto-selected).",
    )
    ap.add_argument(
        "--avoid_cids",
        "--avoid-cids",
        type=parse_source_index,
        nargs="+",
        default=None,
        help="Star indices to exclude as comparisons and from ref.png. "
        "Requires --ref_band; indices refer to the reference band's source "
        "catalog (default: none).",
    )
    ap.add_argument(
        "--data_dir",
        "--data-dir",
        required=True,
        type=Path,
        help="Directory of calibrated FITS frames (globbed recursively).",
    )
    ap.add_argument(
        "--results_dir",
        "--results-dir",
        dest="results_dir",
        required=True,
        type=Path,
        help="Full output directory for all products (CSV/PNG/GIF/NPZ/log).",
    )
    ap.add_argument("--bands", nargs="+", default=DEFAULT_BANDS)
    ap.add_argument(
        "--ref_band",
        "--ref-band",
        default=None,
        help="If given, all bands align to this band's frame. If omitted "
        "(default), each band self-references its own first frame "
        "(recommended for multi-camera instruments like MuSCAT3/4).",
    )
    ap.add_argument(
        "--refid",
        type=int,
        default=None,
        help="Reference-frame FITS file number (the 4-digit number after the "
        "date in the filename, e.g. 1480 for MCT20_1911191480.fits). "
        "Searches each band's science frames for the closest match "
        "(default: 0 for self-reference, middle frame when --ref_band is set). "
        "With per-band self-reference, errors out if the bands' reference "
        "frames have different exposure times.",
    )
    ap.add_argument(
        "--ref_select",
        "--ref-select",
        choices=["position", "quality", "time"],
        default="position",
        help="Reference-frame selection strategy: 'position' (default, "
        "first choice is the first frame for self-reference, "
        "middle frame for --ref_band) or 'quality' (fast header + pixel "
        "quality pre-check picks the sharpest, cleanest available frame) "
        "or 'time' (requires --ref_time: each band uses its frame closest "
        "in time to it, so bands with different cadences stay simultaneous; "
        "per-band self-reference, no --refid/--ref_band). Otherwise ignored "
        "when --refid is set (explicit override always wins).",
    )
    ap.add_argument(
        "--ref_time",
        "--ref-time",
        default=None,
        metavar="TIME",
        help="Reference time for --ref_select time: HH:MM[:SS] UT (placed on "
        "the night of the data, UT midnight crossings handled), "
        "YYYY-MM-DDTHH:MM:SS UTC, or a Julian date. Each band uses its frame "
        "whose header time is closest to it.",
    )
    ap.add_argument(
        "--ref_select_top_k",
        "--ref-select-top-k",
        type=int,
        default=REF_SELECT_DEFAULT_TOP_K,
        help="Number of header-triage survivors (BANZAI instruments) or "
        "evenly spaced candidate frames (muscat/muscat2) to pixel-validate "
        "in Tier 2 when --ref_select quality is used. Default: %(default)s.",
    )
    ap.add_argument(
        "--aper_radii",
        "--aper-radii",
        dest="aper_radii",
        type=parse_aper_grid,
        default=None,
        help="Custom aperture grid 'MIN,MAX,DR' (inclusive of MAX), e.g. "
        "'10,20,2'. Bypasses the Gaia heuristic. Requires --annulus.",
    )
    ap.add_argument(
        "--annulus",
        type=parse_pair,
        default=None,
        help="Background annulus 'RIN,ROUT' in the same unit as --aper_radii. "
        "Required when --aper_radii is given.",
    )
    ap.add_argument(
        "--aper_unit",
        "--aper-unit",
        dest="aper_unit",
        choices=["pix", "fwhm"],
        default="pix",
        help="Unit for --aper_radii/--annulus: 'pix' (default) or 'fwhm' "
        "(radii scaled by each image's FWHM).",
    )
    ap.add_argument(
        "--annulus_pix",
        "--annulus-pix",
        dest="annulus_pix",
        type=parse_pair,
        default=None,
        help="Custom fixed sky annulus 'RIN,ROUT' in pixels (default: "
        "sized from the PSF light, starting --annulus_gap outside apertures up "
        f"to {APER_MAX_R99:g} x r99, with >= {SKY_AREA_RATIO:g}x their area). "
        "Still shifts inward to exclude contaminants.",
    )
    ap.add_argument(
        "--annulus_gap",
        "--annulus-gap",
        dest="annulus_gap",
        type=parse_gap,
        default=None,
        help="Minimum separation in pixels between the largest automatic "
        "aperture radius and the inner sky annulus, reduced with a warning when "
        f"a neighbour leaves no room (default: {ANNULUS_GAP_R99:g} x r99, at "
        f"least {ANNULUS_GAP_PIX:g} px). Not allowed with --aper_radii or "
        "--annulus_pix.",
    )
    ap.add_argument("--glob", default="*.fits", help="FITS glob pattern.")
    ap.add_argument(
        "--site",
        default=None,
        help="Only reduce data from this site (only applicable for sinistro instrument).",
    )
    ap.add_argument(
        "--mode",
        default=None,
        choices=mode_choices,
        help="Only reduce data in this mode (only applicable for sinistro instrument).",
    )
    ap.add_argument(
        "--telescope",
        default=None,
        help="Only reduce data from this physical telescope, matched against the "
        "TELESCOP header (e.g. '1m0-05'). Only applicable for sinistro instrument.",
    )
    ap.add_argument(
        "--gif_stride",
        "--gif-stride",
        type=int,
        default=DEFAULT_GIF_STRIDE,
        help="Target number of frames to show in the quick-look GIF, equally-spaced in time (default: 10).",
    )
    ap.add_argument(
        "--gif",
        dest="make_gif",
        action="store_true",
        default=False,
        help="Render a quick-look GIF per band (off by default; GIF rendering "
        "is the slowest stage for batch reductions).",
    )
    ap.add_argument(
        "--include_gjd_utc",
        "--include-gjd-utc",
        action="store_true",
        help="Include the UTC exposure midpoint (GJD_UTC) in each light-curve CSV.",
    )
    ap.add_argument(
        "--use_barycorrpy",
        "--use-barycorrpy",
        action="store_true",
        help="Use barycorrpy for BJD-TDB (default: astropy light-travel).",
    )
    ap.add_argument(
        "--wcs_method",
        "--wcs-method",
        dest="wcs_method",
        choices=["twirl", "astrometry.net"],
        default="astrometry.net",
        help="WCS solving method for calibration: 'twirl' (twirl+Gaia, no API key "
        "needed) or 'astrometry.net' (nova.astrometry.net, requires ASTROMETRY_NET_API_KEY). "
        "Default: %(default)s.",
    )
    ap.add_argument(
        "--test_run",
        "--test-run",
        dest="test_run",
        action="store_true",
        help=f"Quick smoke test: use {TEST_RUN_FRAMES} frames per band "
        "centered on the --refid frame (or the first frames if unset). "
        "--refid is interpreted as a FITS file number.",
    )
    ap.add_argument(
        "--test_run_frames",
        "--test-run-frames",
        type=int,
        default=TEST_RUN_FRAMES,
        dest="test_run_frames",
        help=f"Number of frames per band in test-run mode (default: {TEST_RUN_FRAMES}). "
        "Together with --refid a window of this size is centered on the matched frame.",
    )
    ap.add_argument(
        "--min_star_separation",
        "--min-star-separation",
        type=float,
        default=MIN_STAR_SEPARATION,
        dest="min_star_separation",
        help="Minimum separation between detected sources in pixels "
        "(default: %(default)s).",
    )
    ap.add_argument(
        "--min_star_area",
        "--min-star-area",
        type=int,
        default=MIN_STAR_AREA,
        dest="min_star_area",
        help="Minimum area in pixels of detected sources (default: %(default)s).",
    )
    ap.add_argument(
        "--min_axis_ratio",
        "--min-axis-ratio",
        type=parse_unit_interval,
        default=MIN_AXIS_RATIO,
        dest="min_axis_ratio",
        help="Minimum minor/major axis ratio in [0, 1] of detected sources; "
        "rejects meteor, satellite and cosmic-ray streaks; removals from the "
        "reference catalog are logged. 0 disables the cut "
        "(default: %(default)s).",
    )
    ap.add_argument(
        "--min_area_sigma",
        "--min-area-sigma",
        type=parse_nonnegative,
        default=MIN_AREA_SIGMA,
        dest="min_area_sigma",
        help="Reject detected sources whose area is more than this many robust "
        "sigma below the frame's log(area)-log(peak) relation and smaller than "
        "the typical fainter source, such as compact cosmic-ray hits that "
        "--min_axis_ratio lets through; about 10 suits focused frames. Needs at least 10 detections; keep it off for "
        "defocused data. Removals from the reference catalog are logged. 0 "
        "disables the cut (default: %(default)s).",
    )
    ap.add_argument(
        "--max_num_stars",
        "--max-num-stars",
        type=int,
        default=MAX_NUM_STARS,
        dest="max_num_stars",
        help="Number of brightest stars to keep for PSF modeling "
        "(default: %(default)s).",
    )
    ap.add_argument(
        "--n_stars_align",
        "--n-stars-align",
        type=int,
        default=None,
        dest="n_stars_align",
        help="Number of stars used for image alignment (minimum 3; default: same as "
        "--max_num_stars).",
    )
    ap.add_argument(
        "--cutout_size",
        "--cutout-size",
        type=int,
        default=None,
        dest="cutout_size",
        help="Side length in pixels of star cutouts (default: automatic, "
        f"starting at {CUTOUT_SIZE} px and grown to span "
        "+/-2.5 FWHM of the reference stars).",
    )
    ap.add_argument(
        "--display_stack_nframes",
        "--display-stack-nframes",
        type=int,
        default=DISPLAY_STACK_NFRAMES,
        dest="display_stack_nframes",
        help="For non-reference bands under --ref_band, number of the band's own "
        "frames to align onto the shared reference grid and median-combine into "
        "the display reference used by the _ref/_apertures/_cutouts/_stacks plots. "
        "1 uses a single representative frame; larger values give a higher-SNR "
        "aligned median stack. Default: %(default)s.",
    )
    ap.add_argument(
        "--centroid_method",
        "--centroid-method",
        choices=["auto", "quad", "com"],
        default=CENTROID_METHOD,
        help="Centroid refinement: adaptive quadratic/COM selection ('auto'), "
        "quadratic only ('quad'), or center-of-mass only ('com'). "
        "Default: %(default)s.",
    )
    ap.add_argument(
        "--ccd_trim",
        "--ccd-trim",
        type=parse_trim,
        default=CCD_TRIM_SIZE_YX,
        dest="ccd_trim_size_yx",
        help="CCD edge trim 'Y,X' in pixels (default: %(default)s).",
    )
    ap.add_argument(
        "--edge_margin",
        "--edge-margin",
        type=int,
        default=None,
        dest="edge_margin",
        help="Exclude detected stars whose centroid is within this many pixels "
        "of any CCD edge from the comparison-star pool (the target is never "
        "excluded). Default: half of --cutout_size, so the PSF cutout box stays "
        "on-chip. Set 0 to disable.",
    )
    ap.add_argument(
        "--avoid_nearby_star",
        "--avoid-nearby-star",
        nargs="?",
        type=parse_avoid_nearby_star,
        const=AVOID_NEARBY_STAR_AUTO,
        default=None,
        dest="avoid_nearby_star",
        help="Reject detected stars from the comparison-star pool when a nearby "
        "companion is present. A numeric value is interpreted as the maximum "
        "companion separation in arcsec. Passing the flag with no value uses "
        "the conservative auto threshold max(2 x FWHM, 3 arcsec); without Gaia "
        "the same threshold is converted to pixels using PIXSCALE. Default: off.",
    )
    ap.add_argument(
        "--bin_size_minutes",
        "--bin-size-minutes",
        type=float,
        default=BIN_SIZE_DAYS * 24 * 60,
        dest="bin_size_minutes",
        help=f"Bin width in minutes for time-series plots "
        f"(default: %(default)g min = {BIN_SIZE_DAYS:.4f} days).",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Log INFO messages to the console (default: warnings and errors "
        "only; the log file always records INFO).",
    )
    ap.add_argument(
        "--plot_gaia_sources",
        "--plot-gaia-sources",
        action="store_true",
        default=False,
        help="Mark Gaia source positions in aperture and stack zoom plots.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing products in --results_dir (default: abort if "
        "the directory already contains outputs).",
    )
    ap.add_argument(
        "--calib_dir",
        "--calib-dir",
        type=Path,
        default=None,
        help="Output directory for calibrated FITS files produced during the "
        "MuSCAT/MuSCAT2 (and future instrument) calibration step "
        "(default: <data_dir>_calibrated).",
    )
    ap.add_argument(
        "--sig_bkg",
        "--sig-bkg",
        type=float,
        default=None,
        dest="sig_bkg",
        help="Sigma threshold for sky background outlier clipping (default: disabled).",
    )
    ap.add_argument(
        "--sig_fwhm",
        "--sig-fwhm",
        type=float,
        default=None,
        dest="sig_fwhm",
        help="Sigma threshold for FWHM outlier clipping (default: disabled).",
    )
    ap.add_argument(
        "--sig_dx",
        "--sig-dx",
        type=float,
        default=None,
        dest="sig_dx",
        help="Sigma threshold for drift X outlier clipping (default: disabled).",
    )
    ap.add_argument(
        "--sig_dy",
        "--sig-dy",
        type=float,
        default=None,
        dest="sig_dy",
        help="Sigma threshold for drift Y outlier clipping (default: disabled).",
    )
    ap.add_argument(
        "--sig_flux",
        "--sig-flux",
        type=float,
        default=None,
        dest="sig_flux",
        help="Sigma threshold for outlier clipping of the target raw flux "
        "time series (default: disabled). A polynomial (see --flux_poly_deg) "
        "is fitted to flux versus time and frames whose residual deviates by "
        "more than this many standard deviations are rejected (e.g. satellite "
        "streaks, cosmic-ray hits on the target aperture).",
    )
    ap.add_argument(
        "--flux_poly_deg",
        "--flux-poly-deg",
        type=int,
        default=2,
        dest="flux_poly_deg",
        help="Degree of the polynomial fitted to the raw target flux time "
        "series before residual sigma clipping (default: %(default)s). "
        "Only used when --sig_flux is set.",
    )
    ap.add_argument(
        "--cmap",
        default="gray",
        help="Colormap for image display plots (default: 'gray'; use 'gray_r' to reverse).",
    )
    ap.add_argument(
        "--nan_imputation_method",
        "--nan-imputation-method",
        dest="nan_imputation_method",
        choices=["none", "mean", "median", "linear", "spline", "forward_fill"],
        default="linear",
        help="Method to impute NaN values in differential photometry: "
        "'none' (fail if NaNs present), 'mean' (star-wise mean), "
        "'median' (star-wise median), 'linear' (linear interpolation), "
        "'spline' (cubic spline), 'forward_fill' (last-observation-carried-forward). "
        "Default: %(default)s. The Broeg et al. 2005 algorithm requires no NaNs "
        "in the flux matrix.",
    )
    ap.add_argument(
        "--bad_pixel_map",
        "--bad-pixel-map",
        dest="bad_pixel_map",
        type=str,
        default=None,
        help="Path to bad pixel map FITS file, or 'header' to read from reference image "
        "header keyword. Boolean array where True marks bad pixels (hot, dead, etc.) "
        "that should be masked during photometry. Default: None (no masking).",
    )
    ap.add_argument(
        "--exclude_after_jd",
        "--exclude-after-jd",
        dest="exclude_after_jd",
        type=float,
        nargs="+",
        default=None,
        help="Drop frames with header JD greater than any of these values "
        "(useful for e.g. clouds/guiding loss through the end of a run). "
        "When --exclude_before_jd is also given, the i-th value here pairs "
        "positionally with the i-th --exclude_before_jd value to form one "
        "closed excluded window (after[i], before[i]); the two lists must "
        "then be the same length and each pair must satisfy after < before. "
        "Given alone, each value is an independent open-ended cut. Compares "
        "against the raw header JD, not the barycentric-corrected BJD_TDB "
        f"the light curve is plotted against -- the two can differ by up to "
        f"~{MAX_TIME_OFFSET_MIN / 2:.1f} min near a window boundary (light "
        f"travel time across 1 AU; {MAX_TIME_OFFSET_MIN:.1f} min is this "
        f"module's own, deliberately generous GJD->BJD sanity-check margin, "
        f"not the expected drift).",
    )
    ap.add_argument(
        "--exclude_before_jd",
        "--exclude-before-jd",
        dest="exclude_before_jd",
        type=float,
        nargs="+",
        default=None,
        help="Drop frames with header JD less than any of these values "
        "(useful for e.g. a slow start before focus/guiding stabilized). "
        "See --exclude_after_jd for the pairing rule when both are given.",
    )
    ap.add_argument(
        "--plots",
        choices=("all", "reference", "summary", "none"),
        default="all",
        help="Diagnostic PNG groups to render; CSV/NPZ output and --gif are independent",
    )
    ap.add_argument(
        "--save_flux_datacube",
        "--save-flux-datacube",
        action="store_true",
        help="Also write {stem}_flux_datacube.npz: every star's flux at every "
        "aperture after frame clipping and NaN imputation, so light curves can be "
        "re-differenced with other comparison stars or another aperture "
        "(prose.scripts.rediff_lightcurves) without re-running photometry. "
        "Off by default; skipped under --test_run.",
    )
    _add_precision_args(ap)
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of photometry worker processes (default: CPU count)",
    )
    ap.add_argument(
        "--chunksize",
        type=int,
        default=1,
        help="Frames per multiprocessing task batch (default: 1)",
    )
    args = ap.parse_args(argv)
    if args.n_stars_align is not None and args.n_stars_align < 3:
        ap.error("--n_stars_align must be at least 3")
    if args.max_num_stars < 3:
        ap.error("--max_num_stars must be at least 3 for alignment")
    if args.workers is not None and args.workers < 1:
        ap.error("--workers must be positive")
    if args.chunksize < 1:
        ap.error("--chunksize must be positive")
    try:
        precision_options_from_args(args)
    except ValueError as e:
        ap.error(str(e))

    if args.aper_radii is not None and args.annulus is None:
        ap.error("--annulus RIN,ROUT is required when --aper_radii is given")
    if args.aper_radii is None and (
        args.annulus is not None or args.aper_unit != "pix"
    ):
        ap.error("--annulus and --aper_unit only apply together with --aper_radii")
    if args.aper_radii is not None and args.aper_radii.max() > args.annulus[0]:
        ap.error(
            f"max aperture radius ({args.aper_radii.max():g}) must be <= "
            f"inner sky annulus radius ({args.annulus[0]:g})"
        )
    if args.aper_radii is not None or args.annulus_pix is not None:
        if args.annulus_gap is not None:
            ap.error("--annulus_gap requires automatic aperture and sky annulus radii")
        args.annulus_gap = 0.0
    if args.ref_time is not None and args.ref_select != "time":
        ap.error("--ref_time requires --ref_select time")
    if args.ref_select == "time":
        if args.ref_time is None:
            ap.error("--ref_select time requires --ref_time")
        try:
            _parse_ref_time_spec(args.ref_time)
        except ValueError as e:
            ap.error(str(e))
        if args.refid is not None:
            ap.error(
                "--ref_select time is driven by --ref_time; do not combine "
                "it with --refid"
            )
        if args.ref_band is not None:
            ap.error(
                "--ref_select time applies to per-band self-reference; "
                "do not combine it with --ref_band"
            )
    if args.exclude_after_jd is not None and args.exclude_before_jd is not None:
        if len(args.exclude_after_jd) != len(args.exclude_before_jd):
            ap.error(
                "--exclude_after_jd and --exclude_before_jd must have the "
                "same number of values when both are given "
                f"({len(args.exclude_after_jd)} vs {len(args.exclude_before_jd)})"
            )
        for after, before in zip(args.exclude_after_jd, args.exclude_before_jd):
            if not after < before:
                ap.error(
                    "each --exclude_after_jd value must be < its paired "
                    f"--exclude_before_jd value; got after={after} before={before}"
                )
    if args.mode is not None and args.data_dir.exists():
        modes = _multisite_modes_from_headers(
            args.data_dir, args.glob, args.target_name, args.bands
        )
        mode_to_match = args.mode.lower()
        if modes and not any(
            mode_to_match == mode or mode_to_match in mode for mode in modes
        ):
            ap.error(
                f"--mode {args.mode!r} was not found in the data for "
                f"target={args.target_name!r}; available modes: {sorted(modes)}"
            )
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    global SIGMA_BKG, SIGMA_FWHM, SIGMA_DX, SIGMA_DY
    global SIGMA_FLUX, POLY_DEG
    SIGMA_BKG = args.sig_bkg
    SIGMA_FWHM = args.sig_fwhm
    SIGMA_DX = args.sig_dx
    SIGMA_DY = args.sig_dy
    SIGMA_FLUX = args.sig_flux
    POLY_DEG = args.flux_poly_deg

    assert args.tID not in (args.cID or []), (
        f"tID={args.tID} must not be in cID={args.cID}"
    )
    assert args.tID not in (args.avoid_cids or []), (
        f"tID={args.tID} must not be in avoid_cids={args.avoid_cids}"
    )

    # guard against clobbering an existing reduction (check before the log
    # file is created so the directory's own log does not count as a product)
    product_globs = ("*.csv", "*.npz", "*.png", "*.gif")
    existing = [
        p
        for g in product_globs
        for p in args.results_dir.glob(g)
        if not p.name.endswith("_unmatched_ref.png")
    ]
    if existing and not args.overwrite:
        print(
            f"error: {args.results_dir} already contains {len(existing)} product "
            "file(s); pass --overwrite to replace them.",
            file=sys.stderr,
        )
        return 1

    args.results_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(args.results_dir, verbose=args.verbose)
    t0 = time_module.time()

    logger.info(f"args: {vars(args)}")

    explicit_bands = args.bands is not None
    if args.bands is None:
        args.bands = _detect_narrow_bands(args.data_dir, args.target_name)
        logger.info(f"bands: {args.bands}")
    else:
        logger.info(f"bands: {args.bands} (explicit)")

    records = {
        band: dict(
            outcome="failed",
            target_index=None,
            identification_method=None,
            comparison_stars=None,
            aperture_index=None,
            aperture_radius_px=None,
            peak_search_radius=None,
            peak_search_radius_unit=None,
            frames_total=None,
            frames_discarded=None,
            frames_rejected=[],
            failure_reason=None,
        )
        for band in args.bands
    }
    failure_reason = "reduction interrupted"
    path = args.results_dir / "band_outcomes.json"
    path.unlink(missing_ok=True)
    try:
        return _reduce(args, records, t0, explicit_bands)
    except Exception as exc:
        failure_reason = str(exc) or type(exc).__name__
        raise
    finally:
        for record in records.values():
            if record["outcome"] == "failed" and not record["failure_reason"]:
                record["failure_reason"] = failure_reason
        report = dict(
            version=1, target=args.target_name, test_run=args.test_run, bands=records
        )
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _reduce(args, records, t0, explicit_bands):
    def abort(reason):
        logger.error(reason)
        for record in records.values():
            record["failure_reason"] = reason
        return 1

    sciences = {}
    filepath_to_obslog = {}
    inst_obslog = args.data_dir.parent.name.lower()
    obslog_records = frames_from_obslog(args.data_dir, inst_obslog)
    if obslog_records is not None:
        logger.info(f"reading obslog: {len(obslog_records)} frames")
        for rec in obslog_records:
            if rec["object"] != args.target_name:
                continue
            band = _resolve_band(rec["filter"], inst_obslog, args.bands)
            if band is None:
                continue
            path = rec["path"]
            sciences.setdefault(band, []).append(path)
            filepath_to_obslog[path] = rec
        if sciences:
            logger.info(
                f"obslog: frames per band: "
                f"{ {b: len(sciences.get(b, [])) for b in args.bands} }"
            )
            missing = [b for b in args.bands if b not in sciences]
            if missing:
                logger.warning(f"obslog has no frames for bands: {missing}")
        else:
            logger.warning(
                "obslog found but no matching frames; falling back to header scan"
            )
            sciences = {}

    if not sciences:
        files = sorted(args.data_dir.glob(args.glob))
        if not files:
            files = sorted(args.data_dir.rglob(args.glob))
        logger.info(f"found {len(files)} FITS files in {args.data_dir}")
        if not files:
            return abort("no FITS files found; aborting")
        instrume = inst_obslog if inst_obslog in INSTRUMENT_FILTER_ALIASES else ""
        inst_aliases = INSTRUMENT_FILTER_ALIASES.get(instrume)
        sciences = read_filename_per_band(
            files, args.bands, args.target_name, filter_aliases=inst_aliases
        )

    active_bands = [b for b in args.bands if sciences.get(b)]
    if not active_bands:
        return abort(f"no frames for target={args.target_name}; aborting")

    if not explicit_bands:
        # Auto-detection supplies a search list (e.g. for a single-filter camera).
        for band in list(records):
            if band not in active_bands:
                del records[band]

    # header metadata for naming, time conversion
    probe = FITSImage(sciences[active_bands[0]][0]).header
    instrument = get_instrument(probe)

    if args.site is not None and instrument not in MULTISITE_INSTRUMENTS:
        return abort(
            f"--site can only be specified when instrument is one of "
            f"{sorted(MULTISITE_INSTRUMENTS)} (found '{instrument}')"
        )

    if args.mode is not None and instrument not in MULTISITE_MODES:
        return abort(
            f"--mode can only be specified when instrument is one of "
            f"{sorted(MULTISITE_MODES)} (found '{instrument}')"
        )

    if args.telescope is not None and instrument not in MULTISITE_INSTRUMENTS:
        return abort(
            f"--telescope can only be specified when instrument is one of "
            f"{sorted(MULTISITE_INSTRUMENTS)} (found '{instrument}')"
        )

    if instrument in MULTISITE_INSTRUMENTS and args.site:
        site_to_match = args.site.lower()
        allowed_sites = MULTISITE_SITES.get(instrument, ())
        if site_to_match not in allowed_sites:
            return abort(
                f"Invalid site '{args.site}' for {instrument}. Must be one of {allowed_sites}"
            )

        filtered_sciences = {}
        for b, fs in sciences.items():
            matching = []
            for f in fs:
                try:
                    hdr = fits.getheader(f)
                    file_site = str(hdr.get("SITEID") or hdr.get("SITE") or "").lower()
                    if file_site == site_to_match:
                        matching.append(f)
                except Exception as e:
                    logger.warning(f"Could not read header of {f}: {e}")
            if matching:
                filtered_sciences[b] = matching
        sciences = filtered_sciences

    if instrument in MULTISITE_INSTRUMENTS and args.site is None:
        unique_sites = set()
        for b, fs in sciences.items():
            for f in fs:
                try:
                    hdr = fits.getheader(f)
                    file_site = (
                        str(hdr.get("SITEID") or hdr.get("SITE") or "").strip().lower()
                    )
                except Exception as e:
                    logger.warning(f"Could not read header of {f}: {e}")
                    file_site = ""
                if file_site:
                    unique_sites.add(file_site)
        if len(unique_sites) > 1:
            raise ValueError(
                f"Multiple sites found in the dataset for {instrument}: {sorted(unique_sites)}. "
                "Please specify --site to select one."
            )

    if instrument in MULTISITE_INSTRUMENTS and args.telescope:
        telescope_to_match = args.telescope.strip().lower()

        filtered_sciences = {}
        for b, fs in sciences.items():
            matching = []
            for f in fs:
                try:
                    hdr = fits.getheader(f)
                    file_telescope = str(hdr.get("TELESCOP") or "").strip().lower()
                    if file_telescope == telescope_to_match:
                        matching.append(f)
                except Exception as e:
                    logger.warning(f"Could not read header of {f}: {e}")
            if matching:
                filtered_sciences[b] = matching
        sciences = filtered_sciences

    if instrument in MULTISITE_INSTRUMENTS and args.telescope is None:
        unique_telescopes = set()
        for b, fs in sciences.items():
            for f in fs:
                try:
                    hdr = fits.getheader(f)
                    file_telescope = str(hdr.get("TELESCOP") or "").strip().lower()
                except Exception as e:
                    logger.warning(f"Could not read header of {f}: {e}")
                    file_telescope = ""
                if file_telescope:
                    unique_telescopes.add(file_telescope)
        if len(unique_telescopes) > 1:
            raise ValueError(
                f"Multiple telescopes found in the dataset for {instrument}: "
                f"{sorted(unique_telescopes)}. Please specify --telescope to select one."
            )

    if instrument in MULTISITE_MODES and args.mode:
        mode_to_match = args.mode.lower()
        allowed_modes = MULTISITE_MODES[instrument]
        if mode_to_match not in allowed_modes:
            return abort(
                f"Invalid mode '{args.mode}' for {instrument}. Must be one of {allowed_modes}"
            )

        filtered_sciences = {}
        for b, fs in sciences.items():
            matching = []
            for f in fs:
                rec = filepath_to_obslog.get(f)
                confmode = None
                if rec is not None:
                    confmode = (
                        rec.get("confmode") or rec.get("mode") or rec.get("CONFMODE")
                    )
                if not confmode:
                    try:
                        hdr = fits.getheader(f)
                        confmode = hdr.get("CONFMODE")
                    except Exception as e:
                        logger.warning(f"Could not read header of {f}: {e}")
                if confmode:
                    confmode_str = str(confmode).lower()
                    if mode_to_match == confmode_str or mode_to_match in confmode_str:
                        matching.append(f)
            if matching:
                filtered_sciences[b] = matching
        sciences = filtered_sciences

    if instrument in MULTISITE_MODES and args.mode is None:
        unique_modes = set()
        for b, fs in sciences.items():
            for f in fs:
                rec = filepath_to_obslog.get(f)
                confmode = None
                if rec is not None:
                    confmode = (
                        rec.get("confmode") or rec.get("mode") or rec.get("CONFMODE")
                    )
                if not confmode:
                    try:
                        hdr = fits.getheader(f)
                        confmode = hdr.get("CONFMODE")
                    except Exception as e:
                        logger.warning(f"Could not read header of {f}: {e}")
                if confmode:
                    unique_modes.add(str(confmode).strip().lower())
        if len(unique_modes) > 1:
            raise ValueError(
                f"Multiple configuration modes found in the dataset for {instrument}: {list(unique_modes)}. "
                "Please specify --mode to select one."
            )

    if instrument != "muscat2" and instrument != "muscat":
        if args.exclude_after_jd is not None or args.exclude_before_jd is not None:
            # Apply before --test_run truncation below -- see the matching
            # comment in the muscat/muscat2 branch for why the order matters.
            sciences, active_bands = _apply_jd_exclusion(
                sciences,
                args.bands,
                after=args.exclude_after_jd,
                before=args.exclude_before_jd,
            )
            if not active_bands:
                return abort(
                    f"no frames remain for target={args.target_name} after "
                    "--exclude_after_jd/--exclude_before_jd; aborting"
                )

    # --ref_select time: resolved once from the full frame span (before any
    # --test_run windowing narrows it) so a clock time lands on the same day.
    time_ref_jd: float | None = None
    if instrument != "muscat2" and instrument != "muscat" and args.test_run:
        nrf = args.test_run_frames
        try:
            if args.ref_select == "time":
                time_ref_jd = _ref_jd_from_spec(args.ref_time, sciences)
            sciences = _test_run_window(sciences, args.refid, nrf, ref_jd=time_ref_jd)
        except ValueError as e:
            return abort(str(e))
        logger.info(f"test-run: limiting to {nrf} frames per band (refid={args.refid})")

    active_bands = [b for b in args.bands if sciences.get(b)]
    if not active_bands:
        if instrument in MULTISITE_INSTRUMENTS:
            details = []
            if args.site:
                details.append(f"site={args.site}")
            if args.telescope:
                details.append(f"telescope={args.telescope}")
            if args.mode:
                details.append(f"mode={args.mode}")
            details_str = " and ".join(details)
            abort(f"no frames for target={args.target_name} at {details_str}; aborting")
            if args.mode:
                raise SystemExit(1)
        else:
            return abort(f"no frames for target={args.target_name}; aborting")
        return 1

    probe = FITSImage(sciences[active_bands[0]][0]).header
    counts = {b: len(sciences.get(b, [])) for b in args.bands}
    logger.info(f"frames per band: {counts}")

    if instrument == "muscat2" or instrument == "muscat":
        is_muscat = instrument == "muscat"
        calib_label = "muscat" if is_muscat else "muscat2"
        calib_mod = calibrate_muscat if is_muscat else calibrate_muscat2
        default_bands = ["gp", "rp", "zs"] if is_muscat else ["gp", "rp", "ip", "zs"]

        if args.bands is None:
            args.bands = default_bands
            logger.info(f"{calib_label} bands: {args.bands}")
        calib_dir = args.calib_dir or args.data_dir.with_name(
            args.data_dir.name + "_calibrated"
        )
        calib_dir.mkdir(parents=True, exist_ok=True)
        calibrated_files = sorted(calib_dir.glob("*_calibrated.fits"))
        # An interrupted or disk-full calibration can leave zero-byte /
        # truncated FITS behind. Treat those as missing so we recalibrate
        # instead of crashing on a later fits.getheader(calibrated_files[0]).
        good_files = [f for f in calibrated_files if f.stat().st_size > 0]
        if len(good_files) != len(calibrated_files):
            logger.warning(
                f"{calib_label}: ignoring "
                f"{len(calibrated_files) - len(good_files)} empty/corrupt "
                f"calibrated frame(s); will recalibrate"
            )
        calibrated_files = good_files
        need_calib = not calibrated_files

        if args.test_run and args.refid is not None and not need_calib:
            if not _calibrated_cache_has_frame(calibrated_files, args.refid):
                logger.info(
                    f"{calib_label}: calibrated frames do not include "
                    f"--refid {args.refid}; re-calibrating"
                )
                need_calib = True

        if not args.test_run and not need_calib:
            raw_count = sum(len(fs) for fs in sciences.values())
            if len(calibrated_files) < raw_count:
                logger.info(
                    f"{calib_label}: found {len(calibrated_files)} calibrated frames "
                    f"but {raw_count} raw frames; re-calibrating"
                )
                need_calib = True

        if not need_calib:
            outdated = count_outdated_calibrated_frames(
                calib_dir, [f for b in active_bands for f in sciences[b]]
            )
            if outdated:
                logger.warning(
                    f"{calib_label}: {outdated} calibrated frames were made by an "
                    "older calibration version; re-calibrating"
                )
                need_calib = True

        if calibrated_files and not need_calib:
            missing, unreadable, no_wcs, wrong_method = (
                _calibrated_wcs_problems_by_band(
                    calib_label=calib_label,
                    calibrated_files=calibrated_files,
                    active_bands=active_bands,
                    requested_bands=args.bands,
                    target_name=args.target_name,
                    wcs_method=args.wcs_method,
                )
            )
            if missing or unreadable:
                need_calib = True
                details = []
                if missing:
                    details.append(f"missing bands: {', '.join(missing)}")
                if unreadable:
                    details.append(f"unreadable headers: {', '.join(unreadable)}")
                logger.info(
                    f"{calib_label}: calibrated frames incomplete/unreadable "
                    f"({'; '.join(details)}); re-calibrating"
                )
            elif no_wcs or wrong_method:
                if _inject_wcs_from_sidecars(
                    calib_label=calib_label,
                    calib_dir=calib_dir,
                    calibrated_files=calibrated_files,
                    active_bands=active_bands,
                    requested_bands=args.bands,
                    target_name=args.target_name,
                    wcs_method=args.wcs_method,
                ):
                    details = []
                    if no_wcs:
                        details.append(f"lacked usable WCS: {', '.join(no_wcs)}")
                    if wrong_method:
                        details.append(
                            f"method changed to {args.wcs_method}: "
                            f"{', '.join(wrong_method)}"
                        )
                    logger.info(
                        f"{calib_label}: reused cached sidecar WCS "
                        f"({'; '.join(details)})"
                    )
                else:
                    need_calib = True
                    sidecar_dir = calib_dir / ".wcs"
                    logger.info(
                        f"{calib_label}: calibrated WCS needs repair "
                        f"(no usable WCS: {', '.join(no_wcs) or 'none'}; "
                        f"wrong method: {', '.join(wrong_method) or 'none'}); "
                        f"re-calibrating (sidecar files: "
                        f"{sum(1 for b in active_bands if (sidecar_dir / f'{b}_{args.wcs_method}.wcs.fits').exists())}"
                        f"/{len(active_bands)} bands)"
                    )
        if need_calib:
            # WCS solving only happens here (muscat/muscat2 calibration);
            # BANZAI-reduced muscat3/muscat4/sinistro never reach this branch.
            # 'astrometry.net' needs an Astrometry.net key; fail fast and point at twirl
            # rather than dying deep inside calibration after wasted work.
            if (
                args.wcs_method == "astrometry.net"
                and not os.environ.get("ASTROMETRY_NET_API_KEY", "").strip()
            ):
                return abort(
                    f"{calib_label}: --wcs_method astrometry.net requires the "
                    "ASTROMETRY_NET_API_KEY environment variable, which is not "
                    "set. Either export ASTROMETRY_NET_API_KEY, or re-run with "
                    "--wcs_method twirl (twirl+Gaia, no API key needed)."
                )
            logger.info(f"{calib_label}: running calibration")
            calibration_bands = (
                list(args.bands) if set(args.bands).issubset(default_bands) else None
            )
            calib_args = _calibration_args(args, calib_dir, calibration_bands)
            # Forward main logger's FileHandlers to the calibration and WCS loggers so details get written to the target's .log file
            calib_mod.logger.setLevel(logging.INFO)
            _wcs_logger.setLevel(logging.INFO)
            for h in logger.handlers:
                if isinstance(h, logging.FileHandler):
                    calib_mod.logger.addHandler(h)
                    _wcs_logger.addHandler(h)
            try:
                ret = calib_mod.main(calib_args)
            except ValueError as e:  # e.g. --refid absent from the raw frames
                return abort(f"{calib_label} calibration failed: {e}")
            if ret != 0:
                return abort(f"{calib_label} calibration failed")
            calibrated_files = sorted(calib_dir.glob("*_calibrated.fits"))
        if not calibrated_files:
            return abort(f"{calib_label}: no calibrated frames found")
        logger.info(f"{calib_label}: {len(calibrated_files)} calibrated frames")
        sciences = read_filename_per_band(
            calibrated_files,
            args.bands,
            args.target_name,
            filter_aliases=INSTRUMENT_FILTER_ALIASES.get(calib_label),
        )
        if args.exclude_after_jd is not None or args.exclude_before_jd is not None:
            # Apply before --test_run truncation below: test_run's arbitrary
            # first-N-frames (or --refid-centered window) selection has no
            # awareness of the exclusion window, so filtering after it could
            # trivially wipe out a whole test sample that doesn't happen to
            # overlap the window, even when the real (non-test-run) reduction
            # would have plenty of surviving frames.
            sciences, active_bands = _apply_jd_exclusion(
                sciences,
                args.bands,
                after=args.exclude_after_jd,
                before=args.exclude_before_jd,
            )
            if not active_bands:
                return abort(
                    f"{calib_label}: no frames remain for target="
                    f"{args.target_name} after --exclude_after_jd/"
                    "--exclude_before_jd; aborting"
                )
        if args.test_run:
            nrf = args.test_run_frames
            try:
                if args.ref_select == "time":
                    time_ref_jd = _ref_jd_from_spec(args.ref_time, sciences)
                sciences = _test_run_window(
                    sciences, args.refid, nrf, ref_jd=time_ref_jd
                )
            except ValueError as e:
                return abort(str(e))
        counts = {b: len(sciences.get(b, [])) for b in args.bands}
        logger.info(f"frames per band: {counts}")
        active_bands = [b for b in args.bands if sciences.get(b)]
        if not active_bands:
            return abort(
                f"{calib_label}: no calibrated frames for target={args.target_name}; aborting"
            )
        probe = FITSImage(sciences[active_bands[0]][0]).header
        instrument = get_instrument(probe)
    date = date_from_header(probe)
    logger.info(
        f"target={args.target_name} inst={instrument} date={date} "
        f"site={probe.get('SITE')}"
    )

    if args.target_coord is not None:
        target_coord = parse_target_coord(args.target_coord)
        logger.info(f"target_coord from --target_coord: {target_coord}")
    else:
        mast_name = _normalize_toi_name(args.target_name)
        try:
            target_coord = Mast().resolve_object(mast_name)
        except Exception as e:
            logger.warning(
                f"MAST resolution failed for {mast_name}: {e}. Retrying with space-separated name."
            )
            try:
                target_coord = Mast().resolve_object(mast_name.replace("-", " "))
            except Exception:
                # Final fallback: try Simbad (resolves EPIC/K2 and other names
                # that MAST does not know).
                logger.warning(
                    f"MAST resolution failed for both '{mast_name}' and "
                    f"'{mast_name.replace('-', ' ')}'. Trying Simbad."
                )
                try:
                    target_coord = _resolve_simbad_target(args.target_name)
                    logger.info(f"target_coord resolved via Simbad: {target_coord}")
                except Exception as simbad_exc:
                    logger.error(
                        f"Simbad resolution also failed for '{args.target_name}': {simbad_exc}. "
                        "Use --target_coord to supply coordinates manually."
                    )
                    raise e
        logger.info(f"target radec: {target_coord}")
    target_coord = resolve_target_at_epoch(
        target_coord, _observation_time(sciences[active_bands[0]][0])
    )

    # reference seeding: without --ref_band each band self-references its first
    # frame (within-camera alignment, correct for multi-camera instruments);
    # with --ref_band all bands align to that band's middle frame.
    self_reference = args.ref_band is None
    ref_band = None
    if self_reference:
        logger.info("reference: per-band self-reference (first frame of each band)")
    else:
        if args.ref_band not in active_bands:
            logger.warning(
                f"--ref_band {args.ref_band} has no frames; using {active_bands[0]}"
            )
        ref_band = args.ref_band if args.ref_band in active_bands else active_bands[0]
        logger.info(f"reference: all bands aligned to {ref_band}-band frame")

    # aperture spec shared by all bands; None radii -> per-band Gaia heuristic
    scale = args.aper_unit == "fwhm"
    arin, arout = args.annulus if args.annulus is not None else (None, None)

    if args.avoid_cids and self_reference:
        logger.warning(
            "--avoid_cids requires --ref_band to unify star indices across "
            "bands; ignoring --avoid_cids"
        )
        args.avoid_cids = None

    # When --avoid_cids is set and --ref_band is used, process the reference
    # band first and collect its source positions so they can be cross-matched
    # to the other bands' source catalogs (all bands are aligned to the same
    # reference frame, so pixel positions correspond).
    ordered_bands = list(active_bands)
    if not self_reference:
        ref_band = args.ref_band if args.ref_band in active_bands else active_bands[0]
        if ref_band in ordered_bands:
            ordered_bands.remove(ref_band)
            ordered_bands.insert(0, ref_band)

    band_results = {}
    failures = {
        band: "no matching frames" for band in records if band not in active_bands
    }
    ref_source_positions: np.ndarray | None = None
    inferred_target_positions: list[np.ndarray] = []
    inferred_target_bands: list[str] = []
    # bands whose own WCS located the target, with their detected fields, so
    # other cameras can register onto them (#126)
    target_donors: list[cross_band.TargetDonor] = []

    # Load bad pixel map if provided
    bad_pixel_map = None
    if args.bad_pixel_map:
        # Load the reference image to get shape/metadata if needed
        ref_image = None
        if args.bad_pixel_map.lower() == "header" and sciences:
            try:
                first_band = ordered_bands[0]
                first_file = sciences[first_band][0]
                ref_image = FITSImage(first_file)
            except Exception as e:
                logger.warning(
                    f"could not load reference image for header extraction: {e}"
                )
        bad_pixel_map = load_bad_pixel_map(args.bad_pixel_map, ref_image=ref_image)

    positional_indices = {}
    selected_ref_files = {}
    ref_selection_diagnostics: dict[str, dict] = {}
    # Memoized by file-list identity (not per output band): with --ref_band,
    # every band shares the same ref_files, and quality selection runs a real
    # SequenceParallel reduction on top-K candidates -- re-running it once per
    # band (e.g. 4x for a 4-band MuSCAT3 run) would multiply that cost for no
    # benefit. Positional selection is cheap arithmetic and doesn't care, but
    # this cache keeps the two code paths uniform.
    _quality_selection_cache: dict[tuple, tuple[int, dict]] = {}
    if args.ref_select == "time":
        try:
            if time_ref_jd is None:
                time_ref_jd = _ref_jd_from_spec(
                    args.ref_time, {b: sciences[b] for b in ordered_bands}
                )
        except ValueError as e:
            return abort(str(e))
        logger.info(
            f"ref_select=time: reference time {Time(time_ref_jd, format='jd').isot} "
            f"UT (JD {time_ref_jd:.6f})"
        )
    for band in ordered_bands:
        band_files = sciences[band]
        if self_reference:
            ref_files, default_refid = band_files, 0
        else:
            ref_files, default_refid = sciences[ref_band], len(sciences[ref_band]) // 2

        if args.ref_select == "time":
            try:
                refid, offset_s = _closest_frame_by_jd(ref_files, time_ref_jd)
            except ValueError as e:
                return abort(f"[{band}] ref_select=time: {e}")
            chosen = Path(ref_files[refid])
            logger.info(
                f"[{band}] ref_select=time: chose {chosen.name} "
                f"(offset {offset_s:.1f}s from the reference time)"
            )
            if offset_s > TIME_MATCH_WARN_S:
                logger.warning(
                    f"[{band}] ref_select=time: nearest frame is {offset_s:.0f}s "
                    f"from the reference time (> {TIME_MATCH_WARN_S:.0f}s); the FOV may "
                    "differ from the other bands"
                )
            diag = {"method": "time", "chosen_path": chosen, "offset_s": offset_s}
        elif args.refid is not None:
            refid = _find_frame_by_number(ref_files, args.refid)
            diag = {"method": "explicit --refid"}
        elif args.ref_select == "quality" and _quality_select_eligible(instrument):
            cache_key = tuple(str(f) for f in ref_files)
            if cache_key not in _quality_selection_cache:
                try:
                    _quality_selection_cache[cache_key] = select_reference_frame(
                        ref_files,
                        instrument=instrument,
                        target_coord=target_coord,
                        top_k=args.ref_select_top_k,
                        protected_source_index=args.tID,
                        ref_seq_kwargs=dict(
                            ccd_trim_size_yx=args.ccd_trim_size_yx,
                            max_num_stars=args.max_num_stars,
                            min_star_separation=args.min_star_separation,
                            cutout_size=args.cutout_size or CUTOUT_SIZE,
                            min_area=args.min_star_area,
                            min_axis_ratio=args.min_axis_ratio,
                            min_area_sigma=args.min_area_sigma,
                            bad_pixel_map=bad_pixel_map,
                            centroid_method=args.centroid_method,
                        ),
                    )
                    chosen_refid, chosen_diag = _quality_selection_cache[cache_key]
                    logger.info(
                        f"[{band}] ref_select=quality: chose "
                        f"{Path(ref_files[chosen_refid]).name} "
                        f"(index {chosen_refid}, top_k={args.ref_select_top_k})"
                    )
                    persistence = chosen_diag.get("persistence") or {}
                    if persistence.get("enabled"):
                        logger.info(
                            f"[{band}] reference persistence: registered "
                            f"{len(persistence.get('accepted', []))}/"
                            f"{len(chosen_diag.get('tier2', []))} candidates; kept "
                            f"{persistence.get('kept')}/{persistence.get('detected')} "
                            "anchor detections"
                        )
                    else:
                        logger.warning(
                            f"[{band}] reference persistence disabled: "
                            f"{persistence.get('reason', 'no diagnostics')}"
                        )
                except Exception as e:
                    logger.warning(
                        f"[{band}] quality reference selection failed ({e}); "
                        "falling back to positional default"
                    )
                    _quality_selection_cache[cache_key] = (
                        default_refid,
                        {"method": "position (quality selection failed)"},
                    )
            refid, diag = _quality_selection_cache[cache_key]
        else:
            refid = default_refid
            diag = {"method": "position"}

        if (
            diag.get("method", "").startswith("position")
            and instrument in BANZAI_QUALITY_INSTRUMENTS
            and target_coord is not None
        ):
            owner = band if self_reference else ref_band
            if owner not in positional_indices:
                positional_indices[owner] = _solved_positional_reference(
                    ref_files, refid, target_coord
                )
            refid = positional_indices[owner]
            if refid != default_refid:
                logger.info(
                    f"[{band}] using solved BANZAI reference {Path(ref_files[refid]).name}"
                )
        refid = min(refid, len(ref_files) - 1)
        selected_ref_files[band] = ref_files[refid]
        ref_selection_diagnostics[band] = {**diag, "chosen_path": ref_files[refid]}

    if self_reference and args.refid is not None and args.ref_select != "time":
        try:
            _check_refid_exptime_consistency(selected_ref_files)
        except ValueError as e:
            return abort(str(e))

    ref_wcs_ok_by_band: dict[str, bool] = {}
    # --tID needs no target inference, but the Gaia neighbour check of a band
    # without a WCS still borrows one from a band reduced before it (#152).
    wants_solved_bands_first = args.tID is None or args.avoid_nearby_star is not None
    if self_reference and wants_solved_bands_first and target_coord is not None:
        ref_wcs_ok_by_band = {
            band: _reference_file_has_usable_wcs(selected_ref_files[band], target_coord)
            for band in ordered_bands
        }
        inferred_order = _order_bands_for_target_id_inference(
            ordered_bands, ref_wcs_ok_by_band
        )
        if inferred_order != ordered_bands:
            ordered_bands = inferred_order
            logger.info(
                "processing WCS-solved bands first "
                f"({', '.join(b for b in ordered_bands if ref_wcs_ok_by_band.get(b, False))})"
            )

    site = None
    resolved_telescope = None
    resolved_confmode = None
    if instrument in MULTISITE_INSTRUMENTS and probe is not None:
        site = probe.get("SITEID") or probe.get("SITE")
        if site:
            site = str(site).lower()
        resolved_telescope = args.telescope or probe.get("TELESCOP")
        if args.mode is not None:
            resolved_confmode = args.mode
        else:
            first_file = sciences[active_bands[0]][0]
            rec = filepath_to_obslog.get(first_file)
            if rec is not None:
                resolved_confmode = (
                    rec.get("confmode") or rec.get("mode") or rec.get("CONFMODE")
                )
            if not resolved_confmode:
                resolved_confmode = probe.get("CONFMODE")

    band_stems = {
        band: build_stem(
            args.target_name,
            instrument,
            date,
            band,
            site=site,
            confmode=resolved_confmode,
            telescope=resolved_telescope,
        )
        for band in ordered_bands
    }
    unmatched_paths = {
        band: args.results_dir / f"{stem}_unmatched_ref.png"
        for band, stem in band_stems.items()
    }
    for path in unmatched_paths.values():
        path.unlink(missing_ok=True)

    # A self-referenced band whose target is not located is retried once,
    # after the other bands, with the target pixel those bands found.
    pending = list(ordered_bands)
    deferred: dict[str, TargetNotFoundError] = {}
    alternate_references = {}
    while pending:
        band = pending.pop(0)
        if band in deferred and not (inferred_target_positions or target_donors):
            logger.error(f"[{band}] reduction failed: {deferred[band]}")
            failures[band] = TARGET_NOT_LOCATED_REASON
            continue
        band_files = sciences[band]
        selection_diag = ref_selection_diagnostics.get(band, {})
        reference_source_indices = selection_diag.get("persistent_source_indices")
        target_index_override = selection_diag.get("target_index_override", args.tID)
        if args.tID is not None and reference_source_indices is not None:
            # --tID is read in the numbered chart's anchor labels (#93).
            try:
                target_index_override = map_tid_to_kept(
                    args.tID,
                    reference_source_indices,
                    selection_diag["persistence"]["detected"],
                    has_target_coord=target_coord is not None,
                )
            except ValueError as exc:
                logger.error(f"[{band}] {exc}")
                failures[band] = str(exc)
                continue
        target_pixel_override = _target_pixel_override_for_band(
            args.tID,
            self_reference,
            inferred_target_positions,
            ref_wcs_ok_by_band.get(band, True),
        )
        if target_pixel_override is not None:
            logger.info(
                f"[{band}] reference has no usable WCS; inferring target ID near "
                f"pixel ({target_pixel_override[0]:.1f}, {target_pixel_override[1]:.1f}) "
                f"from {','.join(inferred_target_bands)}-band target position(s)"
            )
        # Offered even when this band's own WCS is nominally "usable": a
        # locally inaccurate solve can still miss the 5 arcsec match and
        # would otherwise fail the band (see build_reference).
        target_pixel_fallback = _target_pixel_fallback_for_band(
            args.tID, self_reference, inferred_target_positions
        )
        try:
            res = run_band(
                band,
                band_files,
                selected_ref_files[band],
                target_coord,
                aper_radii=args.aper_radii,
                rin=arin,
                rout=arout,
                scale=scale,
                ccd_trim_size_yx=args.ccd_trim_size_yx,
                max_num_stars=args.max_num_stars,
                min_star_separation=args.min_star_separation,
                cutout_size=args.cutout_size,
                n_stars_align=args.n_stars_align,
                target_index_override=target_index_override,
                target_pixel_override=target_pixel_override,
                target_pixel_fallback=target_pixel_fallback,
                target_donors=target_donors,
                cids=args.cID,
                avoid_cids=args.avoid_cids,
                ref_source_positions=ref_source_positions,
                min_area=args.min_star_area,
                min_axis_ratio=args.min_axis_ratio,
                min_area_sigma=args.min_area_sigma,
                plot_gaia_sources=args.plot_gaia_sources,
                edge_margin=args.edge_margin,
                avoid_nearby_star=args.avoid_nearby_star,
                annulus_pix=args.annulus_pix,
                annulus_gap=args.annulus_gap,
                nan_imputation_method=args.nan_imputation_method,
                bad_pixel_map=bad_pixel_map,
                centroid_method=args.centroid_method,
                reference_source_indices=reference_source_indices,
                display_stack_nframes=args.display_stack_nframes,
                workers=args.workers,
                chunksize=args.chunksize,
                shared_reference=not self_reference,
                keep_datacube=args.save_flux_datacube and not args.test_run,
                precision=precision_options_from_args(args),
                outcome=records[band],
            )
        except SparseReferenceError as exc:
            owner = band if self_reference else ref_band
            current = selected_ref_files[band]
            if args.refid is None and owner not in alternate_references:
                alternate_references[owner] = _alternate_reference_files(
                    sciences[owner], current, selection_diag
                )
            candidates = alternate_references.get(owner)
            alternate = next(candidates, None) if candidates is not None else None
            if alternate is None:
                logger.error(f"[{band}] {Path(current).name}: {exc}")
                failures[band] = "insufficient reference sources"
                continue

            logger.warning(
                f"[{band}] {Path(current).name}: {exc}. Trying {Path(alternate).name}"
            )
            for affected in [band] if self_reference else ordered_bands:
                selected_ref_files[affected] = alternate
                ref_selection_diagnostics[affected] = {
                    "method": "alternate after sparse reference",
                    "chosen_path": alternate,
                    "target_index_override": (
                        "append" if target_index_override == "append" else args.tID
                    ),
                }
            if band in ref_wcs_ok_by_band:
                ref_wcs_ok_by_band[band] = _reference_file_has_usable_wcs(
                    alternate, target_coord
                )
            pending.insert(0, band)
            continue
        except TargetNotFoundError as exc:
            if getattr(exc, "ref", None) is not None:
                try:
                    save_unmatched_reference(
                        exc.ref,
                        selected_ref_files[band],
                        unmatched_paths[band],
                        args.cmap,
                    )
                    logger.info(
                        f"[{band}] numbered --tID chart: {unmatched_paths[band]}"
                    )
                except Exception as plot_error:
                    logger.warning(
                        f"[{band}] could not save unmatched chart: {plot_error}"
                    )
            if self_reference and args.tID is None and band not in deferred:
                deferred[band] = exc
                pending.append(band)
                logger.warning(
                    f"[{band}] {exc} Retrying after the other bands, using "
                    "their target pixel position."
                )
                continue
            logger.error(f"[{band}] reduction failed: {exc}")
            failures[band] = TARGET_NOT_LOCATED_REASON
            continue
        except Exception as exc:  # noqa: BLE001 - one bad band must not kill the run
            logger.exception(f"[{band}] reduction failed: {exc}")
            failures[band] = f"{type(exc).__name__}: {exc}"
            continue
        if res is None:
            logger.error(f"[{band}] reduction produced no output; marking band failed")
            failures[band] = records[band]["failure_reason"] or "no output"
            continue
        unmatched_paths[band].unlink(missing_ok=True)
        band_results[band] = res
        # A WCS match uses the final reference solution, including a Gaia
        # refit. A position borrowed from another band is not a new measurement.
        if self_reference and records[band]["identification_method"] in (
            "wcs_match",
            "added_at_trusted_wcs",
        ):
            target_pos = np.asarray(
                res["ref"].sources[int(res["target_index"])].coords, dtype=float
            )
            if not _add_target_donor(target_donors, band, res["ref"], target_pos):
                continue
            if not inferred_target_positions:
                inferred_target_positions.append(target_pos)
                inferred_target_bands.append(band)
                logger.info(
                    f"[{band}] target pixel ({target_pos[0]:.1f}, {target_pos[1]:.1f}) available "
                    "for bands without usable WCS"
                )
            else:
                inferred_pixel = np.median(
                    np.asarray(inferred_target_positions, dtype=float), axis=0
                )
                distance = float(np.linalg.norm(target_pos - inferred_pixel))
                if distance > _TARGET_PIXEL_INFERENCE_TOLERANCE_PX:
                    logger.warning(
                        f"[{band}] WCS-derived target pixel "
                        f"({target_pos[0]:.1f}, {target_pos[1]:.1f}) is "
                        f"{distance:.1f} px from previous inferred target position "
                        f"({inferred_pixel[0]:.1f}, {inferred_pixel[1]:.1f}); "
                        "keeping this band's WCS match and excluding its detector "
                        "coordinates from no-WCS inference"
                    )
                else:
                    inferred_target_positions.append(target_pos)
                    inferred_target_bands.append(band)
                    logger.info(
                        f"[{band}] target pixel ({target_pos[0]:.1f}, {target_pos[1]:.1f}) "
                        "added for no-WCS inference"
                    )
        elif self_reference and args.tID is not None:
            _add_wcs_donor(target_donors, band, res["ref"], target_coord)
        if not self_reference and band == ref_band:
            ref_source_positions = np.array([s.coords for s in res["ref"].sources])

    # Retried bands finish last; restore the requested band order for outputs.
    band_results = {b: band_results[b] for b in ordered_bands if b in band_results}
    for band, reason in failures.items():
        records[band]["failure_reason"] = reason
    elapsed = time_module.time() - t0
    if not band_results:
        logger.error(
            f"photometry FAILED: 0/{len(records)} bands reduced "
            f"({elapsed:.0f}s elapsed); {_format_failures(failures)}"
        )
        return 1

    simbad_df = None
    if target_coord is not None and args.plots in ("all", "reference"):
        try:
            simbad_df = get_simbad_data(target_coord, instrument)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"SIMBAD query failed: {exc}")

    stem_multi = build_summary_stem(
        args.target_name,
        instrument,
        date,
        active_bands,
        site=site,
        confmode=resolved_confmode,
        telescope=resolved_telescope,
    )
    bjds = {}
    # The reference-frame plots (_ref/_apertures/_cutouts) are emitted per band.
    # Under --ref_band the photometry ``ref`` is shared, but non-reference bands
    # carry a ``display_ref`` built from their own frames (aligned onto the
    # shared reference grid), so each band's plots show its actual science data
    # instead of an identical duplicate. If a ``display_ref`` could not be built
    # the plot degrades to the shared frame. _alignment stays per-band.
    for band, r in band_results.items():
        stem = band_stems[band]
        bjds[band] = compute_bjd_tdb(
            r["diff"], r["ref"].header, target_coord, args.use_barycorrpy, instrument
        )
        if args.test_run:
            logger.info(f"test-run: skipping {stem}.csv")
        else:
            csv_path = args.results_dir / f"{stem}.csv"
            unit = pixel_unit(_read_quality_header(r["files"][0]))
            photometry_df(
                r["diff"], bjds[band], unit=unit, include_gjd_utc=args.include_gjd_utc
            ).to_csv(csv_path, index=False)
            logger.info(f"wrote {csv_path}")
        records[band].update(
            outcome="usable", target_index=int(r["target_index"]), failure_reason=None
        )

        if args.plots in ("all", "reference"):
            plot_ref_image(
                r,
                target_coord,
                instrument,
                args.results_dir / f"{stem}_ref.png",
                target_name=args.target_name,
                date=date,
                avoid_cids=r.get("avoid_cids"),
                plot_gaia_sources=args.plot_gaia_sources,
                simbad_df=simbad_df,
                cmap=args.cmap,
            )
            plot_apertures(
                r,
                args.results_dir / f"{stem}_apertures.png",
                target_name=args.target_name,
                instrument=instrument,
                date=date,
                plot_gaia_sources=args.plot_gaia_sources,
                target_coord=target_coord,
                cmap=args.cmap,
            )
            plot_alignment(
                r,
                r["files"][-1],
                args.results_dir / f"{stem}_alignment.png",
                args.target_name,
                instrument,
                date,
                target_index=r["target_index"],
                ccd_trim_size_yx=args.ccd_trim_size_yx,
                max_num_stars=args.max_num_stars,
                min_star_separation=args.min_star_separation,
                n_stars_align=args.n_stars_align,
                min_area=args.min_star_area,
                min_axis_ratio=args.min_axis_ratio,
                min_area_sigma=args.min_area_sigma,
                cmap=args.cmap,
            )
            plot_cutouts(
                r,
                args.results_dir / f"{stem}_cutouts.png",
                args.target_name,
                instrument,
                band,
                date,
                max_num_stars=args.max_num_stars,
                plot_gaia_sources=args.plot_gaia_sources,
                target_coord=target_coord,
                simbad_df=simbad_df,
                cmap=args.cmap,
            )
        if args.make_gif:
            stride_step = (
                1 if args.test_run else max(1, len(r["files"]) // args.gif_stride)
            )
            make_gif(
                r["files"],
                args.results_dir / f"{stem}.gif",
                stride_step,
                cmap=args.cmap,
            )

    # Compile nearby stars within the outer annulus once for the entire run
    if args.test_run:
        logger.info(f"test-run: skipping {stem_multi}_nearby_stars.csv")
    else:
        r_ref = None
        for r in band_results.values():
            if (
                r.get("gaia_df") is not None
                and len(r["gaia_df"])
                and getattr(r.get("ref"), "wcs", None) is not None
                and len(r["ref"].sources) > 0
            ):
                r_ref = r
                break

        nearby_stars_data = []
        gaia_df = None
        ref = None
        rout = None
        pixscale = None

        if r_ref is not None:
            gaia_df = r_ref["gaia_df"]
            ref = r_ref["ref"]
            rout = r_ref["rout"]
            pixscale = float(ref.telescope.pixel_scale)
        else:
            # Fallback: if the full-image Gaia query failed, attempt a target-centered query
            # with a small radius (e.g. 3 arcminutes) and a tight limit (e.g. 1000)
            # to retrieve nearby stars for plotting/contamination analysis.
            logger.info(
                "Attempting small-region fallback Gaia query around target coordinates..."
            )
            for r in band_results.values():
                if getattr(r.get("ref"), "wcs", None) is not None:
                    ref = r["ref"]
                    rout = r["rout"]
                    pixscale = float(ref.telescope.pixel_scale)
                    break
            if ref is not None and target_coord is not None:
                try:
                    fallback_radius_deg = (
                        180.0 / 3600.0
                    )  # 180 arcseconds = 3 arcminutes
                    table = gaia_query(
                        target_coord, fallback_radius_deg * 2, "*", limit=1000
                    )
                    if table is not None and len(table) > 0:
                        table.rename_column("DESIGNATION", "id")
                        # gaia_query returns catalogue-epoch positions; the target
                        # coordinate is at the observation epoch (#55 A1).
                        gaia_df = _gaia_df_at_epoch(
                            table.to_pandas(), _observation_time(ref)
                        )
                        logger.info(
                            f"Fallback small-region Gaia query succeeded: {len(gaia_df)} rows"
                        )
                except Exception as exc:
                    logger.warning(f"Fallback Gaia query failed: {exc}")

        if gaia_df is not None and ref is not None:
            try:
                gaia_coords = SkyCoord(
                    gaia_df.ra.values, gaia_df.dec.values, unit="deg"
                )
                target_idx_in_gaia = gaia_target_row(target_coord, gaia_coords)
                if target_idx_in_gaia is None:
                    raise ValueError(
                        f"no Gaia source within {TARGET_GAIA_MATCH_ARCSEC:g} arcsec "
                        "of the target, so its magnitude is unknown"
                    )
                target_g_mag = float(gaia_df.phot_g_mean_mag.values[target_idx_in_gaia])

                # Project detected sources to RA/Dec
                detected_pix_coords = np.array(
                    [s.coords for s in ref.sources], dtype=float
                )
                detected_coords = ref.wcs.pixel_to_world(*detected_pix_coords.T)

                # Match Gaia catalog to detected catalog
                match_idx, match_sep, _ = gaia_coords.match_to_catalog_sky(
                    detected_coords
                )

                for i in range(len(gaia_df)):
                    if i == target_idx_in_gaia:
                        continue

                    sep_arc = float(target_coord.separation(gaia_coords[i]).arcsec)
                    sep_p = sep_arc / pixscale

                    if sep_p <= rout:
                        g_mag = gaia_df.phot_g_mean_mag.values[i]
                        if np.isnan(g_mag) or np.isnan(target_g_mag):
                            delta_mag = np.nan
                            contam_ratio = np.nan
                        else:
                            delta_mag = float(g_mag - target_g_mag)
                            contam_ratio = float(10 ** (-delta_mag / 2.5) * 100)

                        det_sep_arc = float(match_sep[i].arcsec)
                        detected_str = "Y" if det_sep_arc <= 1.5 else "N"

                        source_id = (
                            gaia_df.source_id.values[i]
                            if "source_id" in gaia_df
                            else (gaia_df.id.values[i] if "id" in gaia_df else "")
                        )

                        nearby_stars_data.append(
                            {
                                "Separation (arcsec)": round(sep_arc, 3),
                                "Separation (pix)": round(sep_p, 2),
                                "Gaia delta mag": round(delta_mag, 3)
                                if not np.isnan(delta_mag)
                                else None,
                                "Detected (Y/N)": detected_str,
                                "Contamination Ratio (%)": round(contam_ratio, 4)
                                if not np.isnan(contam_ratio)
                                else None,
                                "Gaia Source ID": str(source_id),
                                "RA (deg)": round(float(gaia_df.ra.values[i]), 6),
                                "Dec (deg)": round(float(gaia_df.dec.values[i]), 6),
                                "Gaia G mag": round(float(g_mag), 3)
                                if not np.isnan(g_mag)
                                else None,
                            }
                        )
            except Exception as exc:
                logger.warning(f"Failed to compile nearby stars: {exc}")

        nearby_stars_data.sort(key=lambda x: x["Separation (arcsec)"])
        nearby_csv_path = args.results_dir / f"{stem_multi}_nearby_stars.csv"
        pd.DataFrame(nearby_stars_data).to_csv(nearby_csv_path, index=False)
        logger.info(f"wrote {nearby_csv_path}")

    bin_size_days = args.bin_size_minutes / (24 * 60)
    target_index = target_id_label(band_results)
    if args.test_run or args.plots not in ("all", "summary"):
        reason = "test run" if args.test_run else f"--plots={args.plots}"
        logger.info(f"skipping combined lightcurve plot ({reason})")
    else:
        plot_lightcurves(
            band_results,
            args.results_dir / f"{stem_multi}_lightcurves.png",
            args.target_name,
            instrument,
            date,
            target_index=target_index,
            bin_size_days=bin_size_days,
        )
    if args.test_run or args.plots not in ("all", "summary"):
        reason = "test run" if args.test_run else f"--plots={args.plots}"
        logger.info(f"skipping raw flux and covariate plots ({reason})")
    else:
        plot_raw_flux(
            band_results,
            args.results_dir / f"{stem_multi}_raw_flux.png",
            args.target_name,
            instrument,
            date,
            target_index=target_index,
        )
        plot_covariates(
            band_results,
            args.results_dir / f"{stem_multi}_covariates.png",
            args.target_name,
            instrument,
            date,
            target_index=target_index,
        )
        for band, r in band_results.items():
            plot_band_covariates(
                r,
                args.results_dir / f"{band_stems[band]}_band_covariates.png",
                args.target_name,
                instrument,
                band,
                date,
                target_index=r["target_index"],
                bin_size_days=bin_size_days,
                unit=pixel_unit(_read_quality_header(r["files"][0])),
            )
    if args.plots in ("all", "reference"):
        plot_stacks(
            band_results,
            args.results_dir / f"{stem_multi}_stacks.png",
            args.target_name,
            instrument,
            date,
            target_index=target_index,
            plot_gaia_sources=args.plot_gaia_sources,
            target_coord=target_coord,
            cmap=args.cmap,
        )
    if args.test_run:
        logger.info("test-run: skipping multi-band .npz archive")
    else:
        save_all_bands_npz(
            band_results, bjds, args.results_dir / f"{stem_multi}.npz", meta=vars(args)
        )
        if args.save_flux_datacube:
            save_flux_datacube(
                band_results,
                bjds,
                args.results_dir / f"{stem_multi}_flux_datacube.npz",
                meta=vars(args),
            )

    # Dump the reference frame's full FITS header to a sidecar text file so it
    # can be inspected from the web GUI without downloading the data archive.
    # Reuses the already-computed selected_ref_files/ref_selection_diagnostics
    # (from the selection loop above) instead of recomputing refid from
    # scratch -- recomputing independently here previously risked silently
    # disagreeing with the frame actually used for photometry.
    try:
        target_ref_band = ref_band if ref_band is not None else active_bands[0]
        actual_ref_file = selected_ref_files[target_ref_band]

        ref_header = fits.getheader(actual_ref_file)
        header_path = args.results_dir / f"{stem_multi}_ref_header.txt"
        header_path.write_text(
            ref_header.tostring(sep="\n", padding=False, endcard=False)
        )
        logger.info(f"wrote {header_path} from {actual_ref_file}")
    except Exception as e:
        logger.warning(f"could not write reference header: {e}")

    # Reference-selection audit sidecar: records what --ref_select chose and
    # why (Tier 1 header ranking + Tier 2 pixel validation), so the automatic
    # choice can be inspected without re-running anything.
    try:
        target_ref_band = ref_band if ref_band is not None else active_bands[0]
        selection_path = args.results_dir / f"{stem_multi}_ref_selection.txt"
        report_bands = [target_ref_band]
        if self_reference:
            report_bands.extend(
                b
                for b in ordered_bands
                if b != target_ref_band and b in alternate_references
            )
        selection_path.write_text(
            "\n".join(
                format_ref_selection_report(b, ref_selection_diagnostics[b])
                for b in report_bands
            )
        )
        logger.info(f"wrote {selection_path}")
    except Exception as e:
        logger.warning(f"could not write reference selection report: {e}")

    return _final_status(band_results, failures, len(records), elapsed)


def _format_failures(failures: dict[str, str]) -> str:
    """``reason: band, band; reason: band`` for the final status line."""
    by_reason: dict[str, list[str]] = {}
    for band, reason in failures.items():
        by_reason.setdefault(reason, []).append(band)
    return "; ".join(
        f"{reason}: {', '.join(bands)}" for reason, bands in by_reason.items()
    )


def _final_status(
    band_results: dict, failures: dict[str, str], n_bands: int, elapsed: float
) -> int:
    """Log the run's final status line and return the process exit code.

    A run that lost any band exits with :data:`EXIT_PARTIAL_FAILURE` so that
    wrappers and schedulers do not mistake it for a full success.
    """
    if failures:
        logger.error(
            f"photometry PARTIAL FAILURE: {len(band_results)}/{n_bands} "
            f"bands reduced ({elapsed:.0f}s elapsed); {_format_failures(failures)}"
        )
        return EXIT_PARTIAL_FAILURE
    logger.info(
        f"photometry SUCCEEDED: {len(band_results)}/{n_bands} bands "
        f"({elapsed:.0f}s elapsed)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
