"""Unit tests for cosmic-ray detection across exposures (prose.cosmic, #129).

Each test builds a star's stamps over a night, with photon and read noise and
sub-pixel jitter, and checks which ``(aperture, star, frame)`` samples are
flagged. The hazards are the ones single-image detection gets wrong: bright
compact cores, defocused rims, seeing changes and flares. Profiles are
sampled with a FWHM of at least 3 px: shifting an undersampled star by a
fraction of a pixel cannot be modelled (see ``prose.cosmic.MIN_FWHM_PIX``).
"""

import numpy as np
import pytest
from scipy import ndimage

from prose import cosmic

GAIN = 1.0
READ_NOISE = 9.0
SKY = 200.0
HALF = 10
RADII = (2.0, 5.0, 8.0)
N_FRAMES = 30
HIT_FRAME = 12


def _gaussian(fwhm, dx, dy, half=HALF, axis_ratio=1.0):
    """Elliptical Gaussian, major axis along x, ``fwhm`` along the major axis."""
    yy, xx = np.indices((2 * half + 1, 2 * half + 1)) - half
    sigma = fwhm / 2.3548
    profile = np.exp(-((xx - dx) ** 2 + ((yy - dy) / axis_ratio) ** 2) / (2 * sigma**2))
    return profile / profile.sum()


def _donut(radius, width, dx, dy, half=HALF):
    yy, xx = np.indices((2 * half + 1, 2 * half + 1)) - half
    r = np.hypot(xx - dx, yy - dy)
    # a defocused pupil: a ring with a sharp outer edge
    profile = np.clip(1 - np.abs(r - radius) / width, 0, None) ** 0.3
    return profile / profile.sum()


def _night(
    flux=2e5,
    fwhm=None,
    profile=_gaussian,
    flare=None,
    hits=(),
    seed=0,
    prnu=0.0,
    axis_ratio=1.0,
):
    """Stamps, centres, sky and errors of one star over ``N_FRAMES`` frames.

    ``hits`` holds ``(frame, dx, dy, electrons)`` deposits relative to the
    stamp centre; ``prnu`` is a fixed pixel response pattern on the detector
    that the jittering star moves across.
    """
    rng = np.random.default_rng(seed)
    fwhm = np.full(N_FRAMES, 4.0) if fwhm is None else np.asarray(fwhm, dtype=float)
    jitter = rng.uniform(-0.5, 0.5, (N_FRAMES, 2))
    total = np.full(N_FRAMES, float(flux))
    if flare is not None:
        frame, amplitude = flare
        after = np.arange(N_FRAMES) - frame
        total *= 1 + np.where(after >= 0, amplitude * np.exp(-after / 2.0), 0.0)
    detector = 1 + prnu * rng.standard_normal((2 * HALF + 41, 2 * HALF + 41))
    stamps = np.empty((N_FRAMES, 1, 2 * HALF + 1, 2 * HALF + 1))
    for t in range(N_FRAMES):
        if profile is _gaussian:
            shape = _gaussian(fwhm[t], *jitter[t], axis_ratio=axis_ratio)
        else:
            shape = profile(jitter[t])
        expected = total[t] * shape + SKY
        offset = 20 + (t % 7)  # the star drifts across the detector
        response = detector[
            offset : offset + 2 * HALF + 1, offset : offset + 2 * HALF + 1
        ]
        image = rng.poisson(expected * response) + rng.normal(
            0, READ_NOISE, expected.shape
        )
        for frame, dx, dy, electrons in hits:
            if frame == t:
                image[HALF + dy, HALF + dx] += electrons
        stamps[t, 0] = image
    xy = (100.0 + jitter)[:, None, :]  # integer part irrelevant; stamps centred
    radii = np.tile(RADII, (N_FRAMES, 1))
    area = np.pi * np.asarray(RADII) ** 2
    errors = np.sqrt(total[None, :] + area[:, None] * (SKY + READ_NOISE**2))
    sky = np.full((N_FRAMES, 1), SKY)
    return stamps, xy, sky, radii, errors[:, None, :]


def _flags(night, **kwargs):
    return cosmic.flag_cosmic_rays(*night, gain=GAIN, read_noise=READ_NOISE, **kwargs)


def test_a_hit_is_flagged_in_the_apertures_that_contain_it():
    # 3 px from the centre: outside the 2 px aperture, inside the others
    flags = _flags(_night(hits=[(HIT_FRAME, 3, 0, 3000.0)]))

    assert flags[:, 0, HIT_FRAME].tolist() == [False, True, True]
    assert flags.sum() == 2


def test_a_hit_does_not_leak_into_the_neighbouring_frames():
    # the hit frame is itself a neighbour of the others' references
    flags = _flags(_night(hits=[(HIT_FRAME, 1, 1, 20000.0)]))

    assert np.flatnonzero(flags.any(axis=(0, 1))).tolist() == [HIT_FRAME]


def test_a_hit_on_the_stellar_core_is_flagged():
    # a single image cannot see it; neighbouring frames can
    flags = _flags(_night(flux=5e4, hits=[(HIT_FRAME, 0, 0, 2000.0)]))

    assert flags[:, 0, HIT_FRAME].all()


def test_threads_give_the_same_flags():
    stamps, xy, sky, radii, errors = _night(hits=[(HIT_FRAME, 3, 0, 3000.0)])

    def copies(array):  # four copies of the star
        return np.repeat(array, 4, axis=1)

    night = (copies(stamps), copies(xy), copies(sky), radii, copies(errors))

    serial = _flags(night, workers=1)

    np.testing.assert_array_equal(_flags(night, workers=4), serial)
    assert serial[:, :, HIT_FRAME].all(axis=1).tolist() == [False, True, True]


def test_a_quiet_night_has_no_flags_despite_jitter():
    assert not _flags(_night()).any()


def test_a_bright_star_on_a_nonuniform_detector_has_no_flags():
    # 1% pixel response moving under a 10^7 e- star: L.A.Cosmic flags cores
    assert not _flags(_night(flux=1e7, prnu=0.01)).any()


def test_seeing_changes_are_not_hits():
    # 3 to 6 px over the night, as in the hazards suite, with 5% jitter
    rng = np.random.default_rng(1)
    fwhm = np.linspace(3, 6, N_FRAMES) * (1 + 0.05 * rng.standard_normal(N_FRAMES))

    assert not _flags(_night(flux=1e6, fwhm=fwhm)).any()


def test_seeing_changes_of_an_elongated_star_are_not_hits():
    # 2:1 PSF (bad tracking) under seeing drift; minor axis 3 to 4.5 px
    rng = np.random.default_rng(2)
    fwhm = np.linspace(6, 9, N_FRAMES) * (1 + 0.05 * rng.standard_normal(N_FRAMES))

    assert not _flags(_night(flux=1e6, fwhm=fwhm, axis_ratio=0.5)).any()


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("flux", [1e5, 1e6, 3e6])
def test_seeing_changes_are_not_hits_at_any_brightness(flux, seed):
    rng = np.random.default_rng(10 + seed)
    fwhm = np.linspace(3, 6, N_FRAMES) * (1 + 0.05 * rng.standard_normal(N_FRAMES))

    assert not _flags(_night(flux=flux, fwhm=fwhm, seed=seed)).any()


def test_a_defocused_ring_has_no_flags():
    # a pupil image blurred by 3 px seeing, much brighter than any hit
    def ring(jitter):
        sharp = _donut(6.0, 2.5, *jitter)
        return ndimage.gaussian_filter(sharp, 3.0 / 2.3548)

    assert not _flags(_night(flux=2e6, profile=ring)).any()


def test_a_hit_on_a_defocused_ring_is_flagged():
    def ring(jitter):
        return ndimage.gaussian_filter(_donut(6.0, 2.5, *jitter), 3.0 / 2.3548)

    # on the ring, 4 px out: inside the 5 and 8 px apertures only
    flags = _flags(_night(flux=2e5, profile=ring, hits=[(HIT_FRAME, 4, 0, 4000.0)]))

    assert flags[:, 0, HIT_FRAME].tolist() == [False, True, True]
    assert flags.sum() == 2


def test_a_flare_is_not_a_hit():
    # the whole profile brightens by 30%, then decays
    assert not _flags(_night(flux=1e6, flare=(HIT_FRAME, 0.3))).any()


def test_a_hit_below_the_aperture_noise_is_ignored():
    # 300 e- on a 10^7 e- star (sigma ~3000 e-): no effect on its photometry
    flags = _flags(_night(flux=1e7, hits=[(HIT_FRAME, 3, 0, 300.0)]))

    assert not flags.any()


def test_a_camera_without_read_noise_and_negative_pixels_still_works():
    # prose's default read noise is 0; sky-subtracted noise dips below zero
    stamps, xy, sky, radii, errors = _night(hits=[(HIT_FRAME, 3, 0, 3000.0)])
    stamps = stamps - SKY  # data already sky subtracted, many pixels < 0

    flags = cosmic.flag_cosmic_rays(
        stamps, xy, np.zeros_like(sky), radii, errors, gain=GAIN, read_noise=0.0
    )

    assert flags[:, 0, HIT_FRAME].tolist() == [False, True, True]


def test_frames_without_enough_neighbours_are_not_flagged():
    night = _night(hits=[(1, 3, 0, 5000.0)])
    stamps, xy, sky, radii, errors = night
    xy = xy.copy()
    xy[3:] = np.nan  # only frames 0-2 measured

    flags = _flags((stamps, xy, sky, radii, errors))

    assert not flags.any()


def test_stamps_are_nan_beyond_the_image():
    data = np.arange(100.0).reshape(10, 10)

    stamps = cosmic.star_stamps(data, np.array([[0.4, 9.2], [5.0, 5.0]]), half=2)

    assert stamps.shape == (2, 5, 5)
    assert np.isnan(stamps[0, :, :2]).all() and np.isnan(stamps[0, 3:, :]).all()
    assert stamps[0, 2, 2] == data[9, 0]
    np.testing.assert_array_equal(stamps[1], data[3:8, 3:8])


def test_stamp_half_size_covers_the_largest_aperture():
    assert cosmic.stamp_half_size(7.2) == 8 + cosmic.STAMP_MARGIN
    with pytest.raises(ValueError):
        cosmic.stamp_half_size(0.0)


def test_fill_flagged_replaces_only_flagged_samples():
    rng = np.random.default_rng(3)
    level = 1 + 0.1 * np.sin(np.linspace(0, 3, 20))  # transparency
    fluxes = np.array([[[1000.0], [2000.0], [1500.0]]]) * level
    fluxes = fluxes + rng.normal(0, 1, fluxes.shape)
    flagged = np.zeros_like(fluxes, dtype=bool)
    flagged[0, 0, 7] = True
    hit = fluxes.copy()
    hit[0, 0, 7] += 500.0

    filled = cosmic.fill_flagged(hit, flagged, np.array([False, True, True]))

    np.testing.assert_array_equal(filled[~flagged], hit[~flagged])
    assert filled[0, 0, 7] == pytest.approx(1000.0 * level[7], rel=0.01)


def test_stamp_grows_to_cover_measured_frame_aperture():
    from types import SimpleNamespace
    from prose.scripts.run_photometry import StarStamps

    frame = SimpleNamespace(
        data=np.ones((61, 61)),
        sources=SimpleNamespace(coords=[[30, 30]]),
        aperture={"radii": [12.0]},
        computed={},
    )
    StarStamps(5).run(frame)
    large = frame.computed["stamps"]
    assert large.shape == (1, 29, 29)
    stacked = cosmic.stack_stamps([large[:, 9:20, 9:20], large])
    assert stacked.shape == (2, 1, 29, 29)
    assert np.isfinite(stacked[1, 0, 14, 26])
    assert np.isnan(stacked[0, 0, 14, 26])


def test_three_covering_neighbours_can_flag_an_outer_pixel():
    y, x = np.indices((25, 25)) - 12
    r = np.hypot(x, y)
    signal = 500 * np.exp(-(r**2) / 18)
    refs = np.repeat(signal[None], 4, axis=0)
    refs[0, :, 19:] = np.nan
    signal[12, 20] += 5000
    hit, _ = cosmic._hit_pixels(signal, refs, r, 100.0, 1.0, 3.0, 4, 5.0)
    assert hit[12, 20]
