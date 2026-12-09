"""Realistic simulated nights for end-to-end photometry tests.

Modelled on the prose photometry tutorial (``docs/ipynb/photometry.ipynb``),
which builds a night with :class:`prose.simulations.ObservationSimulation`.
This module controls every ingredient so a test knows the truth it should
recover:

* Moffat PSF, photon, sky and read noise (``ObservationSimulation.image``);
* a target at the frame centre with a box transit of known depth and timing;
* comparison stars of similar brightness plus faint field stars;
* smooth atmospheric transparency, an optional passing cloud, and an optional
  intrinsically variable comparison star;
* a linear field drift plus pointing jitter, shared by every star;
* per-frame headers: start JD with ``TIMEPIXR = 0``, ``EXPTIME``, a rising
  ``AIRMASS`` and a TAN WCS centred on the target;
* optional bias, dark and flat frames with a vignetted flat field.

Everything is seeded, so a scenario produces identical FITS files every run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time

from prose import Telescope
from prose.simulations import ObservationSimulation, fits_image

TELESCOPE_NAME = "prose-sim"
TARGET_RA_DEG = 150.0
TARGET_DEC_DEG = 20.0
PIXEL_SCALE_ARCSEC = 0.36
SKY_LEVEL = 300.0  # electrons per pixel
BIAS_LEVEL = 500.0
DARK_RATE = 0.5  # electrons per pixel per second
START_JD = 2460000.70


@dataclass(frozen=True)
class NightSpec:
    """What to simulate. Defaults give a clean transit night."""

    seed: int = 1
    n_frames: int = 40
    size: int = 256
    exptime: float = 60.0
    cadence_s: float = 240.0
    fwhm: float = 4.0
    psf_axis_ratio: float = 1.0  # minor / major FWHM
    neighbour_distance: float | None = None  # put comparison 0 this far from target
    beta: float = 4.0
    target_amplitude: float = 20000.0
    comparison_amplitudes: tuple[float, ...] = (24000, 18000, 15000, 22000, 12000)
    n_field_stars: int = 15
    depth: float = 0.0
    transit_duration_frac: float = 0.35  # of the night, centred
    drift_pix: tuple[float, float] = (6.0, 3.0)  # over the night, (x, y)
    jitter_pix: float = 0.7
    transparency_amp: float = 0.02
    cloud: tuple[int, int, float] | None = None  # (first frame, n frames, transmission)
    variable_comparison: float = 0.0  # sinusoid amplitude of comparison 0
    airmass: tuple[float, float] = (1.1, 1.6)
    calibration: bool = False


@dataclass(frozen=True)
class SimulatedNight:
    """The FITS files written for a :class:`NightSpec` and the truth behind them."""

    spec: NightSpec
    science: list[str]
    bias: list[str] = field(default_factory=list)
    darks: list[str] = field(default_factory=list)
    flats: list[str] = field(default_factory=list)
    start_jd: np.ndarray = None
    midpoint_jd: np.ndarray = None
    airmass: np.ndarray = None
    offsets: np.ndarray = None  # (n_frames, 2) field shift in (x, y) pixels
    target_xy: tuple[float, float] = None
    comparison_xy: np.ndarray = None
    in_transit: np.ndarray = None

    @property
    def target_coord(self) -> SkyCoord:
        return SkyCoord(TARGET_RA_DEG, TARGET_DEC_DEG, unit="deg")


def _wcs_keywords(size: int, offset: np.ndarray) -> dict:
    scale = PIXEL_SCALE_ARCSEC / 3600
    centre = size / 2 + 1  # FITS pixels are 1-based
    return dict(
        CTYPE1="RA---TAN",
        CTYPE2="DEC--TAN",
        CRVAL1=TARGET_RA_DEG,
        CRVAL2=TARGET_DEC_DEG,
        CRPIX1=centre + offset[0],
        CRPIX2=centre + offset[1],
        CD1_1=-scale,
        CD1_2=0.0,
        CD2_1=0.0,
        CD2_2=scale,
        CUNIT1="deg",
        CUNIT2="deg",
        PIXSCALE=PIXEL_SCALE_ARCSEC,
    )


def _star_layout(spec: NightSpec, rng: np.random.Generator):
    """Target at the centre, comparisons on a ring, field stars elsewhere."""
    centre = np.array([spec.size / 2, spec.size / 2])
    n_comp = len(spec.comparison_amplitudes)
    angles = 2 * np.pi * (np.arange(n_comp) + 0.3) / n_comp
    radius = 0.3 * spec.size
    comps = centre + radius * np.column_stack([np.cos(angles), np.sin(angles)])
    if spec.neighbour_distance is not None:
        comps[0] = centre + [0, spec.neighbour_distance]
    margin = 0.12 * spec.size
    field_xy = []
    while len(field_xy) < spec.n_field_stars:
        xy = rng.uniform(margin, spec.size - margin, 2)
        placed = (
            np.vstack([centre, comps, *field_xy])
            if field_xy
            else np.vstack([centre, comps])
        )
        if np.min(np.linalg.norm(placed - xy, axis=1)) > 6 * spec.fwhm:
            field_xy.append(xy)
    field_amp = rng.uniform(800, 3000, spec.n_field_stars)
    xy = np.vstack([centre, comps, np.array(field_xy).reshape(-1, 2)])
    amplitude = np.concatenate(
        [[spec.target_amplitude], spec.comparison_amplitudes, field_amp]
    )
    return xy, amplitude


def _offsets(spec: NightSpec, rng: np.random.Generator) -> np.ndarray:
    ramp = np.linspace(-0.5, 0.5, spec.n_frames)[:, None]
    jitter = rng.normal(0, spec.jitter_pix, (spec.n_frames, 2))
    shift = ramp * np.asarray(spec.drift_pix)[None, :] + jitter
    return shift - shift[0]  # the first frame is the reference


def _transmission(spec: NightSpec, phase: np.ndarray) -> np.ndarray:
    transmission = 1 + spec.transparency_amp * np.sin(2 * np.pi * (phase + 0.1))
    if spec.cloud is not None:
        first, n, level = spec.cloud
        transmission[first : first + n] *= level
    return transmission


def _vignetted_flat(size: int) -> np.ndarray:
    y, x = np.indices((size, size))
    r = np.hypot(x - size / 2, y - size / 2) / (size / 2)
    return 1.0 - 0.15 * r**2


def simulate_night(spec: NightSpec, destination: Path) -> SimulatedNight:
    """Write the night's FITS files under ``destination`` and return the truth."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(spec.seed)
    noise_rng = np.random.RandomState(spec.seed)

    n = spec.n_frames
    start = START_JD + np.arange(n) * spec.cadence_s / 86400
    midpoint = start + spec.exptime / 2 / 86400
    phase = np.linspace(0, 1, n)
    in_transit = np.abs(phase - 0.5) < spec.transit_duration_frac / 2
    airmass = np.linspace(*spec.airmass, n)

    xy, amplitude = _star_layout(spec, rng)
    offsets = _offsets(spec, rng)
    positions = xy[:, :, None] + offsets.T[None, :, :]  # (star, xy, time)
    fluxes = np.repeat(amplitude[:, None], n, axis=1)
    fluxes[0] *= np.where(in_transit, 1 - spec.depth, 1.0)
    if spec.variable_comparison:
        fluxes[1] *= 1 + spec.variable_comparison * np.sin(2 * np.pi * 1.5 * phase)

    obs = ObservationSimulation(spec.size, Telescope.from_name(TELESCOPE_NAME, False))
    obs.set_psf((spec.fwhm / spec.psf_axis_ratio, spec.fwhm), 0, spec.beta)
    obs.add_stars(len(xy), start, positions=positions, fluxes=fluxes, atmosphere=None)
    obs.atmosphere = _transmission(spec, phase)

    flat = _vignetted_flat(spec.size) if spec.calibration else 1.0
    offset = BIAS_LEVEL + DARK_RATE * spec.exptime if spec.calibration else 0.0
    science = []
    for i in range(n):
        data = obs.image(i, SKY_LEVEL, rng=noise_rng) * flat + offset
        path = destination / f"sim-{i:03d}.fits"
        fits_image(
            data.astype(np.float32),
            dict(
                TELESCOP=TELESCOPE_NAME,
                JD=start[i],
                EXPTIME=spec.exptime,
                AIRMASS=float(airmass[i]),
                FILTER="sim",
                OBJECT="SIM-TARGET",
                RA=TARGET_RA_DEG,
                DEC=TARGET_DEC_DEG,
            ),
            str(path),
            TIMEPIXR=0.0,
            **{"DATE-OBS": Time(start[i], format="jd", scale="utc").isot},
            **_wcs_keywords(spec.size, offsets[i]),
        )
        science.append(str(path))

    night = dict(
        spec=spec,
        science=science,
        start_jd=start,
        midpoint_jd=midpoint,
        airmass=airmass,
        offsets=offsets,
        target_xy=tuple(xy[0]),
        comparison_xy=xy[1 : 1 + len(spec.comparison_amplitudes)],
        in_transit=in_transit,
    )
    if spec.calibration:
        night.update(_write_calibration(spec, destination, start[0], flat))
    return SimulatedNight(**night)


def _write_calibration(spec, destination, jd, flat) -> dict:
    rng = np.random.default_rng(spec.seed + 1000)
    shape = (spec.size, spec.size)
    frames = {"bias": [], "darks": [], "flats": []}
    kinds = [
        ("bias", "bias", 0.0, lambda: BIAS_LEVEL + rng.normal(0, 5, shape)),
        (
            "darks",
            "dark",
            spec.exptime,
            lambda: BIAS_LEVEL + DARK_RATE * spec.exptime + rng.normal(0, 5, shape),
        ),
        (
            "flats",
            "flat",
            1.0,
            lambda: BIAS_LEVEL + 20000 * flat + rng.normal(0, 140, shape),
        ),
    ]
    for key, imagetyp, exptime, make in kinds:
        for i in range(5):
            path = destination / f"cal-{imagetyp}-{i}.fits"
            fits_image(
                make().astype(np.float32),
                dict(
                    TELESCOP=TELESCOPE_NAME,
                    JD=jd,
                    EXPTIME=exptime,
                    IMAGETYP=imagetyp,
                    FILTER="sim",
                ),
                str(path),
                **{"DATE-OBS": Time(jd, format="jd", scale="utc").isot},
            )
            frames[key].append(str(path))
    return frames
