"""#106: AdaptiveCentroid on ring-shaped defocused stars whose per-frame FWHM
stays below the defocus threshold. The quadratic fit locks onto the
brightest part of the ring, so the block must use COM for such stars, keep
one method per source across frames, and not let the sky pull COM."""

import numpy as np
import pytest

from prose import Image
from prose.blocks.centroids import AdaptiveCentroid
from prose.core.source import PointSource, Sources

SIZE = 121
CENTER = 60.0
RING_FWHM = 9.9  # per-frame FWHM of a ring is far below its size (#56)


def _ring(center, radius=4.0, width=2.5, asym=0.1, sky=0.0, noise=0.0, rng=None):
    yy, xx = np.mgrid[:SIZE, :SIZE]
    r = np.hypot(xx - center[0], yy - center[1])
    theta = np.arctan2(yy - center[1], xx - center[0])
    data = 3000 * np.exp(-0.5 * ((r - radius) / width) ** 2)
    data *= 1 + asym * np.cos(theta - 3 * np.pi / 4)  # brighter toward -x/+y
    data += sky
    if noise:
        data += rng.normal(0, noise, data.shape)
    return data


def _gaussian(center, sigma=2.0):
    yy, xx = np.mgrid[:SIZE, :SIZE]
    return 1000 * np.exp(
        -((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * sigma**2)
    )


def _image(data, starts, fwhm):
    im = Image(data=data)
    im.sources = Sources(
        [PointSource(coords=np.asarray(s, dtype=float)) for s in starts]
    )
    im.fwhm = fwhm
    return im


def _jittered_ring_frames(n=60, seed=1):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        truth = CENTER + rng.uniform(-0.7, 0.7, 2)
        start = truth + rng.uniform(-1.0, 1.0, 2)
        yield truth, _image(_ring(truth, noise=60, rng=rng), [start], RING_FWHM)


def test_ring_below_defocus_threshold_uses_com_on_every_frame():
    methods, errors = [], []
    for truth, im in _jittered_ring_frames():
        AdaptiveCentroid().run(im)
        methods.append(im.centroid_methods[0])
        errors.append(np.linalg.norm(im.sources.coords[0] - truth))
    assert set(methods) == {"com"}
    assert np.max(errors) < 1.0
    assert np.median(errors) < 0.5


def test_compact_star_still_uses_quadratic():
    truth = np.array([60.35, 59.65])
    im = _image(_gaussian(truth), [[59.5, 60.5]], fwhm=4.7)
    AdaptiveCentroid().run(im)
    assert im.centroid_methods[0] == "quadratic"
    np.testing.assert_allclose(im.sources.coords[0], truth, atol=0.2)


def test_compact_pair_keeps_target_center_across_defocus_threshold():
    truth = np.array([60.0, 60.0])
    data = _gaussian(truth) + 0.4 * _gaussian(truth + [8, 0])
    ref = _image(data, [truth], fwhm=4.7)
    methods = AdaptiveCentroid().choose_methods(ref)
    assert methods.tolist() == ["quadratic"]
    block = AdaptiveCentroid(source_methods=methods)
    for fwhm in (15.7, 15.8, 15.7):
        frame = _image(data, [truth], fwhm=fwhm)
        block.run(frame)
        assert frame.centroid_methods.tolist() == ["quadratic"]
        np.testing.assert_allclose(frame.sources.coords[0], truth, atol=0.1)


@pytest.mark.parametrize("sigma", [1.5, 2.0])
@pytest.mark.parametrize("separation", [10.0, 11.0])
def test_noisy_equal_pair_at_detection_limit_is_not_a_ring(sigma, separation):
    from photutils.centroids import centroid_quadratic, centroid_sources

    rng = np.random.default_rng(7)
    a = np.array([CENTER - separation / 2, CENTER])
    b = a + [separation, 0.0]
    for _ in range(40):
        data = _gaussian(a, sigma) + _gaussian(b, sigma) + 100.0
        data += rng.normal(0, 150, data.shape)
        im = _image(data, [a, b], fwhm=2.355 * sigma)
        methods = AdaptiveCentroid().choose_methods(im)
        quad = np.column_stack(
            centroid_sources(
                data,
                [a[0], b[0]],
                [a[1], b[1]],
                box_size=21,
                centroid_func=centroid_quadratic,
            )
        )
        fitted = np.all(np.isfinite(quad), axis=1)
        assert set(methods[fitted]) <= {"quadratic"}


@pytest.mark.parametrize("sky", [0.0, 200.0, 1000.0])
def test_com_is_not_pulled_toward_the_start_by_the_sky(sky):
    truth = np.array([CENTER, CENTER])
    im = _image(_ring(truth, radius=5.0, asym=0.0, sky=sky), [truth + [2.5, 0]], 26.0)
    AdaptiveCentroid().run(im)
    assert im.centroid_methods[0] == "com"
    np.testing.assert_allclose(im.sources.coords[0], truth, atol=0.3)


def test_choose_methods_marks_rings_com_and_compact_stars_quadratic():
    data = _ring([30.0, 30.0]) + _gaussian([90.0, 90.0])
    im = _image(data, [[30.5, 29.5], [89.5, 90.5]], fwhm=RING_FWHM)
    np.testing.assert_array_equal(
        AdaptiveCentroid().choose_methods(im), ["com", "quadratic"]
    )


def test_sharp_reference_with_late_rings_fixes_methods_before_workers_start():
    from prose import Block
    from prose.scripts.run_photometry import _photometry_centroid_block

    class AlreadyAligned(Block):
        def run(self, image):
            pass

    xy = [[30.0, 30.0], [90.0, 90.0]]
    sharp = _gaussian(xy[0]) + _gaussian(xy[1])
    later = _ring(xy[0]) + _gaussian(xy[1])
    ref = _image(sharp, xy, 4.7)
    exposures = [
        _image(data, xy, RING_FWHM) for data in (sharp, sharp, sharp, later, later)
    ]
    block = _photometry_centroid_block(
        "auto", ref, exposures, lambda: [AlreadyAligned()]
    )
    np.testing.assert_array_equal(block.source_methods, ["com", "quadratic"])


def test_fixed_source_methods_override_the_per_frame_decision():
    truth = np.array([60.35, 59.65])
    im = _image(_gaussian(truth), [[59.5, 60.5]], fwhm=4.7)
    AdaptiveCentroid(source_methods=["com"]).run(im)
    assert im.centroid_methods[0] == "com"


def test_fixed_methods_of_another_length_fall_back_to_per_frame_decision():
    truth = np.array([60.35, 59.65])
    im = _image(_gaussian(truth), [[59.5, 60.5]], fwhm=4.7)
    AdaptiveCentroid(source_methods=["com", "com"]).run(im)
    assert im.centroid_methods[0] == "quadratic"


def test_unknown_fixed_method_is_rejected():
    with pytest.raises(ValueError, match="source_methods"):
        AdaptiveCentroid(source_methods=["peak"])


def test_choose_methods_without_pixels_returns_none():
    class NoPixels:
        sources = Sources(np.array([[1.0, 1.0]]))

    assert AdaptiveCentroid().choose_methods(NoPixels()) is None
