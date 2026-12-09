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
* optional bias, dark and flat frames with a vignetted flat field;
* optional seeing that changes through the night (total flux conserved, so
  peaks rise as the PSF sharpens), per-star scintillation drawn from the
  Osborn et al. (2015) model, a detector full well with an LCO-style
  ``SATURATE`` keyword, and individual bad frames (opaque cloud, wind-shake
  defocus, a satellite trail across a comparison star);
* optional cosmic-ray hits, random or planted on chosen stars, and a stellar
  flare on the target (a real brightening that must survive rejection).

Everything is seeded, so a scenario produces identical FITS files every run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time

from prose import Telescope
from prose.scintillation import scintillation_sigma
from prose.simulations import ObservationSimulation, fits_image

TELESCOPE_NAME = "prose-sim"
TARGET_RA_DEG = 150.0
TARGET_DEC_DEG = 20.0
PIXEL_SCALE_ARCSEC = 0.36
SKY_LEVEL = 300.0  # electrons per pixel
BIAS_LEVEL = 500.0
DARK_RATE = 0.5  # electrons per pixel per second
START_JD = 2460000.70
DEFOCUS_FACTOR = 3.0  # FWHM blow-up of a wind-shaken "defocus" bad frame
TRAIL_PEAK = 4000.0  # electrons per pixel along a satellite trail
TRAIL_SIGMA = 1.2  # pixels, Gaussian cross-section of the trail
BAD_FRAME_KINDS = ("opaque", "defocus", "trail")
# Single-pixel cosmic-ray deposits [e-], about 1-2 hits per cm^2 per minute.
COSMIC_RAY_RANGE = (2000.0, 20000.0)
# A planted hit sits inside the photometric aperture but outside the stellar
# core, where a hit is indistinguishable from starlight in a single image.
PLANTED_HIT_OFFSET = (3.0, 2.0)
FLARE_DECAY_FRAMES = 2.0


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
    fwhm_end: float | None = None  # FWHM drifts linearly to this by the last frame
    scintillation: float = 0.0  # Osborn C_Y; 0 disables the injected scatter
    saturate: float | None = None  # full well [e-]; written as SATURATE
    bad_frames: tuple[tuple[int, str], ...] = ()  # (frame, kind in BAD_FRAME_KINDS)
    filter_name: str = "sim"
    site: str | None = None  # SITE keyword (an astropy site name)
    cosmic_rays: int = 0  # random single-pixel hits per frame
    planted_hits: tuple[tuple[int, int, float], ...] = ()  # (frame, star, e-)
    flare: tuple[int, float] | None = None  # (peak frame, fractional amplitude)

    def __post_init__(self):
        for frame, kind in self.bad_frames:
            if kind not in BAD_FRAME_KINDS:
                raise ValueError(f"unknown bad-frame kind {kind!r}")
            if not 0 < frame < self.n_frames:
                # frame 0 is the positional reference and must stay clean
                raise ValueError(f"bad frame {frame} outside 1..{self.n_frames - 1}")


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
    fwhm: np.ndarray = None  # (n_frames,) injected major-axis FWHM
    scintillation_sigma: np.ndarray = None  # (n_frames,) relative scatter, or zeros
    peaks: np.ndarray = None  # (n_stars, n_frames) noiseless star peak + sky [e-]
    star_xy: np.ndarray = None  # (n_stars, 2) reference-frame positions
    hits: np.ndarray = None  # (n_hits, 4): frame, x, y, deposit [e-]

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


def _fwhm_per_frame(spec: NightSpec) -> np.ndarray:
    end = spec.fwhm if spec.fwhm_end is None else spec.fwhm_end
    fwhm = np.linspace(spec.fwhm, end, spec.n_frames)
    for frame, kind in spec.bad_frames:
        if kind == "defocus":
            fwhm[frame] *= DEFOCUS_FACTOR
    return fwhm


def _scintillation_per_frame(spec, telescope, airmass) -> np.ndarray:
    if not spec.scintillation:
        return np.zeros(spec.n_frames)
    return scintillation_sigma(
        telescope.diameter / 100,
        spec.exptime,
        airmass,
        telescope.altitude,
        spec.scintillation,
    )


def _trail(size: int, through: np.ndarray, away_from: np.ndarray) -> np.ndarray:
    """A satellite trail through ``through``, perpendicular to the direction
    towards ``away_from`` so it passes the target at their full separation."""
    y, x = np.indices((size, size))
    direction = np.arctan2(*(through - away_from)[::-1]) + np.pi / 2
    distance = np.abs(
        (x - through[0]) * np.sin(direction) - (y - through[1]) * np.cos(direction)
    )
    return TRAIL_PEAK * np.exp(-0.5 * (distance / TRAIL_SIGMA) ** 2)


def _flare_profile(spec: NightSpec, n: int) -> np.ndarray:
    """Instant rise at the peak frame, exponential decay afterwards."""
    peak, amplitude = spec.flare
    after = np.arange(n) - peak
    return np.where(after >= 0, amplitude * np.exp(-after / FLARE_DECAY_FRAMES), 0.0)


def _cosmic_ray_hits(spec, positions, rng) -> np.ndarray:
    """Random and planted hits as rows of (frame, x, y, deposit)."""
    rows = []
    for frame in range(spec.n_frames):
        xy = rng.integers(0, spec.size, (spec.cosmic_rays, 2))
        deposit = rng.uniform(*COSMIC_RAY_RANGE, spec.cosmic_rays)
        rows += [(frame, x, y, e) for (x, y), e in zip(xy, deposit)]
    for frame, star, deposit in spec.planted_hits:
        x, y = np.round(positions[star, :, frame] + PLANTED_HIT_OFFSET)
        rows.append((frame, x, y, deposit))
    return np.array(rows, dtype=float).reshape(-1, 4)


def _deposit(size: int, hits: np.ndarray) -> np.ndarray:
    image = np.zeros((size, size))
    x, y = hits[:, 1].astype(int), hits[:, 2].astype(int)
    np.add.at(image, (y, x), hits[:, 3])
    return image


def _frame_header(spec: NightSpec, jd: float, airmass: float) -> dict:
    """Keywords ``fits_image`` copies from its ``header`` argument."""
    return dict(
        TELESCOP=TELESCOPE_NAME,
        JD=jd,
        EXPTIME=spec.exptime,
        AIRMASS=airmass,
        FILTER=spec.filter_name,
        OBJECT="SIM-TARGET",
        RA=TARGET_RA_DEG,
        DEC=TARGET_DEC_DEG,
    )


def _extra_keywords(spec: NightSpec) -> dict:
    """Keywords ``fits_image`` only writes when passed as keyword arguments."""
    extra = {}
    if spec.site is not None:
        extra["SITE"] = spec.site
    if spec.saturate is not None:
        # The pipeline reads a frame's full well through the LCO keywords.
        extra.update(SATURATE=spec.saturate, TELID="1m0a", SITEID="lsc")
    return extra


def simulate_night(spec: NightSpec, destination: Path) -> SimulatedNight:
    """Write the night's FITS files under ``destination`` and return the truth."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(spec.seed)
    noise_rng = np.random.RandomState(spec.seed)
    # Separate streams, so enabling an effect leaves the others unchanged.
    scint_rng = np.random.default_rng(spec.seed + 2000)
    telescope = Telescope.from_name(TELESCOPE_NAME, False)

    n = spec.n_frames
    start = START_JD + np.arange(n) * spec.cadence_s / 86400
    midpoint = start + spec.exptime / 2 / 86400
    phase = np.linspace(0, 1, n)
    in_transit = np.abs(phase - 0.5) < spec.transit_duration_frac / 2
    airmass = np.linspace(*spec.airmass, n)
    fwhm = _fwhm_per_frame(spec)
    scint = _scintillation_per_frame(spec, telescope, airmass)

    xy, amplitude = _star_layout(spec, rng)
    offsets = _offsets(spec, rng)
    positions = xy[:, :, None] + offsets.T[None, :, :]  # (star, xy, time)
    fluxes = np.repeat(amplitude[:, None], n, axis=1)
    fluxes[0] *= np.where(in_transit, 1 - spec.depth, 1.0)
    if spec.variable_comparison:
        fluxes[1] *= 1 + spec.variable_comparison * np.sin(2 * np.pi * 1.5 * phase)
    if spec.scintillation:
        fluxes *= 1 + scint[None, :] * scint_rng.standard_normal(fluxes.shape)
    if spec.flare is not None:
        fluxes[0] *= 1 + _flare_profile(spec, n)
    # Amplitudes are PSF peaks; total flux scales with FWHM**2 at fixed shape.
    fluxes *= (fwhm[0] / fwhm)[None, :] ** 2

    transmission = _transmission(spec, phase)
    trails = {}
    for frame, kind in spec.bad_frames:
        if kind == "opaque":
            transmission[frame] = 0.0
        elif kind == "trail":
            trails[frame] = _trail(
                spec.size, positions[2, :, frame], positions[0, :, frame]
            )

    hits = _cosmic_ray_hits(spec, positions, np.random.default_rng(spec.seed + 3000))
    obs = ObservationSimulation(spec.size, telescope)
    obs.set_psf((fwhm[0] / spec.psf_axis_ratio, fwhm[0]), 0, spec.beta)
    obs.add_stars(len(xy), start, positions=positions, fluxes=fluxes, atmosphere=None)
    obs.atmosphere = transmission

    flat = _vignetted_flat(spec.size) if spec.calibration else 1.0
    offset = BIAS_LEVEL + DARK_RATE * spec.exptime if spec.calibration else 0.0
    science = []
    for i in range(n):
        obs.set_psf((fwhm[i] / spec.psf_axis_ratio, fwhm[i]), 0, spec.beta)
        data = obs.image(i, SKY_LEVEL, rng=noise_rng)
        if i in trails:
            data = data + trails[i]
        data = data + _deposit(spec.size, hits[hits[:, 0] == i])
        data = data * flat + offset
        if spec.saturate is not None:
            data = np.minimum(data, spec.saturate)
        path = destination / f"{spec.filter_name}-{i:03d}.fits"
        fits_image(
            data.astype(np.float32),
            _frame_header(spec, float(start[i]), float(airmass[i])),
            str(path),
            TIMEPIXR=0.0,
            **{"DATE-OBS": Time(start[i], format="jd", scale="utc").isot},
            **_wcs_keywords(spec.size, offsets[i]),
            **_extra_keywords(spec),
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
        fwhm=fwhm,
        scintillation_sigma=scint,
        peaks=fluxes * transmission[None, :] + SKY_LEVEL,
        star_xy=xy,
        hits=hits,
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
