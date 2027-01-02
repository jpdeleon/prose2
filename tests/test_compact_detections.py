"""Detections too compact for their brightness (cosmic rays, #86)."""

import numpy as np
import pytest

from prose import Image
from prose.blocks import AutoSourceDetection, PointSourceDetection
from prose.compact_detections import (
    MIN_FIT_REGIONS,
    area_deficit_sigma,
    too_compact,
    validate_min_area_sigma,
)

HIT_XY = (150, 150)


def _stars_and_hit(n_stars=20, seed=0):
    """Gaussian stars of a range of brightness, plus one 2x2 cosmic-ray hit
    as bright as the brightest of them."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((300, 300))
    data = 100 + rng.normal(0, 5, x.shape)
    grid = [(30 + 55 * (k % 5), 30 + 55 * (k // 5)) for k in range(n_stars)]
    peaks = np.geomspace(300, 20000, n_stars)
    for (sx, sy), peak in zip(grid, peaks):
        data += peak * np.exp(-0.5 * ((x - sx) ** 2 + (y - sy) ** 2) / 2.5**2)
    hx, hy = HIT_XY
    data[hy : hy + 2, hx : hx + 2] += 15000
    return Image(data)


def _detected(block):
    image = _stars_and_hit()
    block.run(image)
    return image, {tuple(np.round(s.coords).astype(int)) for s in image.sources}


def _near_hit(coords):
    return any(np.hypot(cx - HIT_XY[0], cy - HIT_XY[1]) < 3 for cx, cy in coords)


# --- the area-peak fit ------------------------------------------------------


def _relation(n=40, seed=0):
    rng = np.random.default_rng(seed)
    peaks = np.geomspace(300, 150000, n)
    areas = 20 * (peaks / 300) ** 0.65 * 10 ** rng.normal(0, 0.03, n)
    return areas, peaks


def test_a_star_bright_area_with_few_pixels_lies_far_below_the_relation():
    areas, peaks = _relation()
    areas[20] = 23.0  # the #86 hit: a mid-field peak in 23 pixels
    deficit = area_deficit_sigma(areas, peaks)

    assert deficit[20] < -10
    assert np.all(np.abs(np.delete(deficit, 20)) < 5)


def test_saturated_stars_do_not_pull_the_fit():
    areas, peaks = _relation()
    peaks[-5:] = peaks[-6]  # flat-topped: wider area, same peak
    areas[-5:] *= np.linspace(2, 6, 5)
    areas[20] = 23.0
    deficit = area_deficit_sigma(areas, peaks)

    assert deficit[20] < -10
    assert too_compact(areas, peaks, 10).tolist() == [i == 20 for i in range(40)]


def test_hit_brighter_than_every_star_does_not_pull_the_fit():
    peaks = np.geomspace(300, 2000, 20)
    scatter = np.random.default_rng(0).normal(0, 0.03, len(peaks))
    areas = np.rint(20 * (peaks / 300) ** 0.65 * 10**scatter)

    rejected = too_compact(np.r_[areas, 23], np.r_[peaks, 40000], 10)

    assert np.flatnonzero(rejected).tolist() == [20]


def test_too_few_regions_skips_the_cut():
    areas, peaks = _relation(n=MIN_FIT_REGIONS - 1)
    areas[3] = 1.0
    assert area_deficit_sigma(areas, peaks) is None
    assert not too_compact(areas, peaks, 10).any()


def test_unusable_regions_get_nan_and_are_kept():
    areas, peaks = _relation()
    peaks[0] = 0.0
    areas[1] = np.nan
    deficit = area_deficit_sigma(areas, peaks)
    assert np.isnan(deficit[:2]).all()
    assert not too_compact(areas, peaks, 10)[:2].any()


def test_zero_scatter_skips_the_cut():
    peaks = np.geomspace(300, 150000, 20)
    areas = 20 * (peaks / 300) ** 0.5
    assert area_deficit_sigma(areas, peaks) is None


def test_lengths_must_match():
    with pytest.raises(ValueError, match="differ in length"):
        area_deficit_sigma([1.0, 2.0], [1.0])


def test_cut_off_flags_nothing():
    areas, peaks = _relation()
    areas[20] = 1.0
    assert not too_compact(areas, peaks, 0).any()


@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_invalid_threshold_raises(value):
    with pytest.raises(ValueError, match="min_area_sigma"):
        validate_min_area_sigma(value)


# --- the detection blocks ---------------------------------------------------


def test_default_keeps_the_hit():
    image, coords = _detected(PointSourceDetection())
    assert _near_hit(coords)
    assert image.computed["compact_rejected"] == []


def test_min_area_sigma_rejects_the_hit_and_keeps_every_star():
    _, kept_all = _detected(PointSourceDetection())
    image, coords = _detected(PointSourceDetection(min_area_sigma=10))

    assert not _near_hit(coords)
    assert coords == {c for c in kept_all if not _near_hit([c])}
    (record,) = image.computed["compact_rejected"]
    assert np.hypot(record["x"] - HIT_XY[0] - 0.5, record["y"] - HIT_XY[1] - 0.5) < 1
    assert record["area"] <= 4


def test_freed_slot_goes_to_the_next_star():
    # n counts sources after the cut, so the hit does not cost a real star
    _, coords = _detected(PointSourceDetection(n=5, min_area_sigma=10))
    assert len(coords) == 5 and not _near_hit(coords)


def test_auto_source_detection_accepts_min_area_sigma():
    _, coords = _detected(AutoSourceDetection(min_area_sigma=10))
    assert not _near_hit(coords)


def test_block_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="min_area_sigma"):
        PointSourceDetection(min_area_sigma=-1)


def test_rejections_are_logged_at_debug(caplog):
    caplog.set_level("DEBUG", logger="prose")
    _detected(PointSourceDetection(min_area_sigma=10))
    assert "min_area_sigma=10 rejected 1 compact detection" in caplog.text


# --- faint real stars ---------------------------------------------------------


def _threshold_areas(peaks, threshold=25.0, sigma=2.5):
    """Pixels of a Gaussian star above the threshold: the area falls to zero
    near it, far faster than the line through brighter stars."""
    return 2 * np.pi * sigma**2 * np.log(np.asarray(peaks) / threshold)


def test_faint_stars_near_the_detection_threshold_are_kept():
    rng = np.random.default_rng(0)
    peaks = np.r_[60.0, 90.0, 150.0, np.geomspace(3000, 40000, 30)]
    areas = _threshold_areas(peaks) * 10 ** rng.normal(0, 0.005, peaks.size)

    assert area_deficit_sigma(areas, peaks)[0] < -10  # below the line, yet real
    assert not too_compact(areas, peaks, 10).any()


def test_a_hit_among_faint_and_bright_stars_is_still_rejected():
    rng = np.random.default_rng(0)
    peaks = np.r_[60.0, 90.0, 150.0, np.geomspace(3000, 40000, 30), 20000.0]
    areas = _threshold_areas(peaks) * 10 ** rng.normal(0, 0.005, peaks.size)
    areas[-1] = 23.0

    assert np.flatnonzero(too_compact(areas, peaks, 10)).tolist() == [33]
