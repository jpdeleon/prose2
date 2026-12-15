"""Prepare paired artificial fields on measured detector backgrounds for issue 140."""

from pathlib import Path
import sqlite3
from typing import NamedTuple
from zlib import crc32
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from scipy.ndimage import gaussian_filter, maximum_filter, center_of_mass, shift
from scipy.signal import fftconvolve

SIZE = 84
NFRAMES = 32
DEPTH = 0.01
Y, X = np.indices((SIZE, SIZE))
DY, DX = np.mgrid[-26:27, -26:27]
R = np.hypot(DX, DY)
INST = {"QHY600CMOS": "qhy600", "SBIGSTL6303": "sbig"}


def event_fraction(jd, exposure, start, stop):
    left = (start - jd) * 86400
    right = (stop - jd) * 86400
    return np.maximum(0, np.minimum(right, exposure) - np.maximum(left, 0)) / exposure


def endpoints(flat, transit, phase):
    """Fit an intercept and integrated box to each matched differential curve."""
    matrix = np.column_stack((np.ones(len(phase)), -np.asarray(phase)))
    if np.linalg.matrix_rank(matrix) != 2:
        raise ValueError("event and baseline coverage required")
    levels, loss = np.linalg.lstsq(
        matrix, np.column_stack((flat, transit)), rcond=None
    )[0]
    f, t = loss / levels
    return f, t - f - DEPTH, t - DEPTH


def phase_order(visit_key, levels):
    """Assign each phase once per S/N, independently of patch rank."""
    rng = np.random.default_rng([140, crc32(visit_key.encode())])
    order = np.full(len(levels), -1, dtype=int)
    for sn in np.unique(levels[levels > 0]):
        cells = np.flatnonzero(levels == sn)
        order[cells] = rng.permutation(len(cells))
    return order


def series(visit, db, archive, cache):
    inst = INST.get(visit.instrument, visit.instrument.lower())
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as con:
        rows = pd.read_sql_query(
            "SELECT filename, jd_start, exptime FROM frames WHERE instrument=? AND obsdate=? AND object=? AND filter=? AND exptime>0 ORDER BY jd_start",
            con,
            params=(inst, str(visit.date), visit.target, visit.band),
        )
    if len(rows) < NFRAMES:
        raise ValueError(f"only {len(rows)} indexed exposures")
    raw = archive / visit.instrument / str(visit.date)
    north = inst in ("muscat", "muscat2")
    folder = cache / inst / (str(visit.date) + "_calibrated") if north else raw
    suffix = "_calibrated.fits" if north else ".fits"
    rows = rows[rows.exptime >= rows.exptime.median() / 2].copy()
    rows["path"] = [folder / (f + suffix) for f in rows.filename]
    rows = rows[rows.path.map(Path.is_file)]
    if len(rows) < NFRAMES:
        raise ValueError(f"only {len(rows)} usable calibrated files")
    return rows.iloc[
        np.rint(np.linspace(0, len(rows) - 1, NFRAMES)).astype(int)
    ].reset_index(drop=True)


def reference(data):
    # Screen non-overlapping patches across the detector, avoiding the central target.
    grid = np.array(
        [
            (y, x)
            for y in range(60, data.shape[0] - SIZE - 60, SIZE)
            for x in range(60, data.shape[1] - SIZE - 60, SIZE)
        ]
    )

    def score(yx):
        y, x = yx
        area = data[y : y + SIZE, x : x + SIZE]
        return (
            np.max(gaussian_filter(area, 2)) - np.median(area)
            if np.isfinite(area).all()
            else np.inf
        )

    quiet = np.array([score(p) for p in grid])
    ranked = grid[np.argsort(quiet)]
    ranked = ranked[np.isfinite(np.sort(quiet))]
    # Match isolated guide stars independently in each local stamp.
    small = gaussian_filter(np.nan_to_num(data[::4, ::4]), 2)
    peaks = np.column_stack(np.where(small == maximum_filter(small, size=23))) * 4
    mid = np.array(data.shape) / 2
    peaks = [
        p
        for p in peaks
        if np.all(p > 70)
        and np.all(p < 2 * mid - 70)
        and np.linalg.norm((p - mid) / mid) > 0.45
    ]
    peaks.sort(key=lambda p: small[tuple(p // 4)], reverse=True)
    return ranked, np.asarray(peaks[:20])


def stamp(data, y, x):
    return data[y - 26 : y + 27, x - 26 : x + 27]


def guide_stamp(data, p):
    """Return a centered guide-star stamp and its measured (y, x) position."""
    y, x = p
    rough = data[y - 24 : y + 25, x - 24 : x + 25]
    if rough.shape != (49, 49) or not np.isfinite(rough).all():
        return None
    sy, sx = np.unravel_index(np.argmax(gaussian_filter(rough, 3)), rough.shape)
    z = stamp(data, y + sy - 24, x + sx - 24)
    if z.shape != R.shape or not np.isfinite(z).all():
        return None
    z = z - np.median(z[R > 23])
    core = np.maximum(z, 0) * (R < 20)
    if core.sum() <= 0:
        return None
    cy, cx = center_of_mass(core)
    position = (y + sy - 24 + cy - 26, x + sx - 24 + cx - 26)
    return shift(z, (26 - cy, 26 - cx), order=1, prefilter=False), position


class Sky(NamedTuple):
    backgrounds: np.ndarray
    template: np.ndarray
    throughput: np.ndarray
    patches: np.ndarray  # lower (y, x) corner of every patch in every frame
    guides: np.ndarray
    guide_scatter: np.ndarray
    jd: np.ndarray
    displacement: np.ndarray  # integer (y, x) field motion since the first frame
    tracking_stars: np.ndarray  # stars agreeing on the motion, 0 where it was held


def read_frame(path, instrument):
    gain = {"MuSCAT": 1.0, "MuSCAT2": 1.04}.get(instrument, 1.0)
    with fits.open(path) as hdus:
        hdu = hdus["SCI"] if "SCI" in hdus else hdus[0]
        saturation = hdu.header.get("SATURATE", 60000) * gain
        return hdu.data.astype(np.float32) * gain, hdu.header["DATE-OBS"], saturation


def thumbnail(data):
    thumb = data[::4, ::4]
    med = np.nanmedian(thumb)
    return np.nan_to_num(thumb - med).clip(0, np.nanpercentile(thumb, 99.7) - med)


def coarse_shift(thumb, reference_thumb):
    """Find the field motion to 4 pixels from the full stellar scene."""
    corr = fftconvolve(thumb, reference_thumb[::-1, ::-1], mode="same")
    peak = np.asarray(np.unravel_index(corr.argmax(), corr.shape))
    return (peak - np.asarray(corr.shape) // 2) * 4


def field_motion(motion, tolerance=3):
    """Follow the largest group of stars that moved together in each frame.

    Mismatched stars scatter over the whole search box, so a plain median of a
    few guides can fail. Hold the last position when clouds leave under three.
    """
    displacement = np.zeros((len(motion), 2), int)
    agreeing = np.zeros(len(motion), int)
    for i, moved in enumerate(motion):
        apart = np.linalg.norm(moved[:, None] - moved[None], axis=2)
        near = apart < tolerance  # False for unmatched stars
        group = near[np.argmax(near.sum(axis=1))]
        if group.sum() >= 3:
            displacement[i] = np.rint(np.median(moved[group], axis=0))
            agreeing[i] = group.sum()
        elif i:
            displacement[i] = displacement[i - 1]
    return displacement, agreeing


def on_detector(corners, displacement, shape):
    """Keep patches that stay on the detector while following the field."""
    low = corners + displacement.min(axis=0)
    high = corners + displacement.max(axis=0) + SIZE
    return corners[np.all((low >= 0) & (high <= shape), axis=1)]


def psf_template(z):
    template = gaussian_filter(z, 0.8).clip(min=0) * np.clip((22 - R) / 4, 0, 1)
    template /= template.sum()
    cy, cx = center_of_mass(template)
    template = shift(template, (26 - cy, 26 - cx), order=1, prefilter=False)
    return template / template.sum()


def select_guides(guide_counts, exptime):
    """Choose steady guide stars and derive the relative throughput."""
    rates = np.array(guide_counts) / exptime[:, None]
    rates[rates <= 0] = np.nan
    good = np.mean(np.isfinite(rates), axis=0) >= 0.8
    norm = rates[:, good] / np.nanmedian(rates[:, good], axis=0)
    if norm.shape[1] < 3:
        raise ValueError("fewer than three matched guides")
    ensemble = np.nanmedian(norm, axis=1)
    scatter = np.nanmedian(abs(norm / ensemble[:, None] - 1), axis=0)
    guides = np.argsort(scatter)[: min(5, len(scatter))]
    throughput = np.nanmedian(norm[:, guides], axis=1)
    return np.flatnonzero(good)[guides], scatter[guides], throughput


def read_sky(visit, rows):
    """Measure the field motion, then cut sky patches that move with the field."""
    guide_counts, centers, dates = [], [], []
    for i, path in enumerate(rows.path):
        data, date, limit = read_frame(path, visit.instrument)
        dates.append(
            Time(date, format="isot", scale="utc").jd
            if "T" in date
            else float(rows.jd_start[i]) + 2450000
        )
        thumb = thumbnail(data)
        if i == 0:
            reference_thumb, shape, saturation = thumb, data.shape, limit
            ranked, stars = reference(data)
        coarse = coarse_shift(thumb, reference_thumb)
        found = [guide_stamp(data, p + coarse) for p in stars]
        counts = [
            s[0][R < 20].sum()
            if s is not None and s[0].max() < 0.75 * saturation
            else np.nan
            for s in found
        ]
        if i == 0:
            valid = np.flatnonzero(np.isfinite(counts))
            if len(valid) < 4:
                raise ValueError("insufficient guide stars")
            index = valid[0]
            template = psf_template(found[index][0])
        centers.append([s[1] if s is not None else (np.nan, np.nan) for s in found])
        counts[index] = np.nan
        guide_counts.append(counts)
    guides, guide_scatter, throughput = select_guides(
        guide_counts, rows.exptime.to_numpy()
    )
    centers = np.array(centers)
    displacement, tracking_stars = field_motion(centers - centers[0])
    corners = on_detector(ranked, displacement, shape)[:25]
    if len(corners) < 25:
        raise ValueError("fewer than 25 patches stay on the detector")
    patches = corners[None] + displacement[:, None]
    backgrounds = np.empty((len(rows), 25, SIZE, SIZE), np.float32)
    for i, path in enumerate(rows.path):
        data = read_frame(path, visit.instrument)[0]
        for c, (y, x) in enumerate(patches[i]):
            backgrounds[i, c] = data[y : y + SIZE, x : x + SIZE]
    if (
        not np.isfinite(backgrounds).all()
        or not np.isfinite(throughput).all()
        or np.any(throughput <= 0)
    ):
        raise ValueError("invalid background or throughput")
    return Sky(
        backgrounds,
        template,
        throughput,
        patches,
        stars[guides],
        guide_scatter,
        np.array(dates),
        displacement,
        tracking_stars,
    )


def write_scene(visit, rows, out):
    sky = read_sky(visit, rows)
    bg, template, tr, jd = sky.backgrounds, sky.template, sky.throughput, sky.jd
    exposure = rows.exptime.to_numpy()
    if np.any(np.diff(jd) <= 0):
        raise ValueError("science times must increase")
    q = exposure * tr
    # 5x5 tiles, six replicates per brightness, a central anchor and six guides.
    rng = np.random.default_rng(140)
    cells = np.arange(25)
    targets = np.delete(cells, 12)[:18]
    levels = np.zeros(25)
    levels[targets] = np.tile([20, 60, 150], 6)
    anchors = levels == 0
    center = SIZE // 2
    xy = (
        np.column_stack((cells % 5, cells // 5)) * SIZE
        + center
        + rng.uniform(-5, 5, (25, 2))
    )
    xy[12] = 5 * SIZE / 2
    # Preserve the PSF wings when computing the fixed aperture size.
    radius = float(
        np.clip(
            np.ceil(
                np.sort(R.ravel())[
                    np.searchsorted(
                        np.cumsum(template.ravel()[np.argsort(R.ravel())]), 0.95
                    )
                ]
            ),
            6,
            18,
        )
    )
    sky_sigma = 1.4826 * np.median(
        abs(bg - np.median(bg, axis=(-1, -2), keepdims=True)), axis=(0, 2, 3)
    )
    area = np.pi * radius**2
    frac = template[R <= radius].sum()
    sn = np.where(anchors, 200 + cells * 2, levels)
    counts = (sn**2 + np.sqrt(sn**4 + 4 * sn**2 * area * sky_sigma**2)) / (2 * frac)
    rates = counts / np.median(q)
    drift = rng.uniform(-0.65, 0.65, (len(rows), 2)) + np.linspace(0, 1, len(rows))[
        :, None
    ] * [2, 1]
    phase = np.zeros((len(rows), 25))
    key = f"{visit.instrument}-{visit.date}-{visit.band}"
    event_order = phase_order(key, levels)
    for cell in targets:
        rep = event_order[cell]
        start = jd[0] + (0.22 + 0.045 * rep) * (jd[-1] - jd[0])
        phase[:, cell] = event_fraction(
            jd, exposure, start, start + 0.28 * (jd[-1] - jd[0])
        )
    truth = xy[None, :, :] + drift[:, None, :]
    for arm in ("flat", "transit"):
        (out / arm).mkdir(parents=True, exist_ok=True)
    for i in range(len(rows)):
        images = {arm: bg[i].copy() for arm in ("flat", "transit")}
        for c in cells:
            x, y = truth[i, c] - np.array([c % 5, c // 5]) * SIZE
            ix, iy = int(round(x)), int(round(y))
            psf = shift(template, (y - iy, x - ix), order=1, prefilter=False).clip(
                min=0
            )
            photons = rng.poisson(rates[c] * q[i] * psf / psf.sum())
            lost = rng.binomial(photons, DEPTH * phase[i, c])
            for arm, signal in (("flat", photons), ("transit", photons - lost)):
                images[arm][c, iy - 26 : iy + 27, ix - 26 : ix + 27] += signal
        for arm, tiles in images.items():
            image = (
                tiles.reshape(5, 5, SIZE, SIZE)
                .transpose(0, 2, 1, 3)
                .reshape(5 * SIZE, 5 * SIZE)
            )
            header = fits.Header(
                {
                    "TELESCOP": "prose-sim",
                    "OBJECT": "SIM-TARGET",
                    "IMAGETYP": "light",
                    "FILTER": "gp",
                    "JD": jd[i],
                    "DATE-OBS": Time(jd[i], format="jd").isot,
                    "EXPTIME": exposure[i],
                    "TIMEPIXR": 0.0,
                    "AIRMASS": 1.2,
                    "SITE": "greenwich",
                    "RA": 150.0,
                    "DEC": 20.0,
                    "CTYPE1": "RA---TAN",
                    "CTYPE2": "DEC--TAN",
                    "CRVAL1": 150.0,
                    "CRVAL2": 20.0,
                    "CRPIX1": truth[i, 12, 0] + 1,
                    "CRPIX2": truth[i, 12, 1] + 1,
                    "CDELT1": -0.36 / 3600,
                    "CDELT2": 0.36 / 3600,
                }
            )
            fits.writeto(out / arm / f"gp-{i:03}.fits", image, header, overwrite=True)
    np.savez(
        out / "truth.npz",
        xy=truth,
        phase=phase,
        level=levels,
        radius=radius,
        jd=jd,
        exptime=exposure,
        throughput=tr,
        patches=sky.patches,
        guides=sky.guides,
        guide_scatter=sky.guide_scatter,
        displacement=sky.displacement,
        tracking_stars=sky.tracking_stars,
        template=template,
        frames=rows.filename.to_numpy(str),
    )
