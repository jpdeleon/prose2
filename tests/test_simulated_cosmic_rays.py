"""Cosmic-ray rejection (#129) on simulated nights, against the injected truth.

The night is the suite's 1% transit, with single-pixel hits of 2,000-20,000 e-
at random positions (30 per frame, about 1-2 per cm^2 per minute in 60 s) and
one hit planted inside the target aperture and one inside each comparison's.
Without rejection the hits more than triple the scatter; with
``--reject_cosmic_rays`` the light curve matches a night without them. The
option must also leave a clean night, changing seeing and a flare alone.
"""

import numpy as np
import pytest

from prose.precision import PrecisionOptions
from tests.simulated_night import PLANTED_HIT_OFFSET, NightSpec, simulate_night
from tests.simulated_pipeline import (
    kept_frames,
    offline_pipeline,
    reduce_night,
    source_index,
    transit_depth,
)

pytestmark = pytest.mark.simulation

SEED = 11
HITS_PER_FRAME = 30
TARGET_HIT_FRAME = 9  # out of transit
FIRST_COMPARISON_HIT_FRAME = 31  # comparison i is hit in frame 31 + i
PLANTED_ELECTRONS = 8000.0
FLARE_FRAME = 30
FLARE_AMPLITUDE = 0.05
REJECT = PrecisionOptions(cosmic_rays=True)
REJECT_AND_CLIP = PrecisionOptions(cosmic_rays=True, clip_sigma=5.0)


def _summary(night, result) -> dict:
    diff = result["diff"]
    flux, error = np.asarray(diff.flux), np.asarray(diff.error)
    kept = kept_frames(night, np.asarray(diff.time))
    outside = ~night.in_transit[kept]
    depth, depth_error = transit_depth(flux, night.in_transit[kept])
    return dict(
        diff=diff,
        kept=kept,
        flux=flux,
        scatter=float(np.std(flux[outside])),
        ratio=float(np.std(flux[outside]) / np.median(error[outside])),
        depth=depth,
        depth_error=depth_error,
        hits=diff.metadata.get("cosmic_rays"),
    )


def _reduce(night, precision=None) -> dict:
    with offline_pipeline():
        result = reduce_night(night, precision=precision)
    return dict(_summary(night, result), result=result)


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    night = simulate_night(
        NightSpec(seed=SEED, depth=0.01), tmp_path_factory.mktemp("c")
    )
    return night, _reduce(night), _reduce(night, REJECT)


@pytest.fixture(scope="module")
def hit(tmp_path_factory):
    spec = NightSpec(
        seed=SEED,
        depth=0.01,
        cosmic_rays=HITS_PER_FRAME,
        planted_hits=((TARGET_HIT_FRAME, 0, PLANTED_ELECTRONS),)
        + tuple(
            (FIRST_COMPARISON_HIT_FRAME + i, 1 + i, PLANTED_ELECTRONS)
            for i in range(len(NightSpec().comparison_amplitudes))
        ),
    )
    night = simulate_night(spec, tmp_path_factory.mktemp("h"))
    runs = {
        "none": _reduce(night),
        "reject": _reduce(night, REJECT),
        "reject+clip": _reduce(night, REJECT_AND_CLIP),
    }
    return night, runs


def test_a_clean_night_is_left_unchanged(clean):
    _night, plain, rejected = clean

    assert rejected["hits"] == {"target_frames": 0, "comparison_samples": 0}
    np.testing.assert_array_equal(rejected["flux"], plain["flux"])


def test_the_hits_are_a_real_hazard_without_rejection(clean, hit):
    _night, base, _ = clean
    _night, runs = hit

    assert runs["none"]["scatter"] > 3 * base["scatter"]


@pytest.mark.parametrize(
    "run, max_ratio, max_excess",
    [("reject", 1.3, 1.5), ("reject+clip", 1.1, 1.15)],
)
def test_rejection_recovers_the_clean_light_curve(
    clean, hit, run, max_ratio, max_excess
):
    _night, base, _ = clean
    _night, runs = hit
    curve = runs[run]

    assert 0.6 < curve["ratio"] < max_ratio
    assert curve["scatter"] < max_excess * base["scatter"]
    assert curve["depth"] == pytest.approx(0.01, abs=3 * curve["depth_error"])


def _hit_frames(night, xy, radius) -> set[int]:
    """Frames with an injected hit within ``radius`` of the star at ``xy``."""
    frames = set()
    for frame, x, y, _e in night.hits:
        at = np.asarray(xy) + night.offsets[int(frame)]
        if np.hypot(x - at[0], y - at[1]) <= radius:
            frames.add(int(frame))
    return frames


def _droppable_frames(night, result, radius_pad=1.0) -> set[int]:
    """Frames the reduction may drop: an injected hit inside the target's
    chosen aperture, or inside every weighted comparison's, which leaves the
    exposure no clean denominator."""
    diff = result["diff"]
    radius = float(np.asarray(diff.apertures)[0, diff.aperture]) + radius_pad
    frames = _hit_frames(night, night.target_xy, radius)
    weights = np.asarray(diff.weights)
    weights = weights[diff.aperture] if weights.ndim > 1 else weights
    coords = result["ref"].sources.coords
    star_xy = np.asarray(night.star_xy)
    comparison_hits = [
        _hit_frames(
            night,
            star_xy[np.argmin(np.linalg.norm(star_xy - coords[i], axis=1))],
            radius,
        )
        for i in np.flatnonzero(weights > 0)
    ]
    if comparison_hits:
        frames |= set.intersection(*comparison_hits)
    return frames


def test_the_planted_target_hit_drops_its_frame_only_if_hit(hit):
    night, runs = hit
    run = runs["reject+clip"]
    dropped = set(np.flatnonzero(~run["kept"]).tolist())

    assert TARGET_HIT_FRAME in dropped
    # no clean frame is lost: every dropped frame has a true hit in the
    # target aperture, or in every comparison's, so no clean denominator
    # (with a pixel of margin for the hit's own spread)
    assert dropped <= _droppable_frames(night, run["result"])


def test_planted_comparison_hits_leave_the_ensemble(hit):
    night, runs = hit
    run = runs["reject"]
    diff = run["diff"]
    weights = np.asarray(diff.weights)[diff.aperture]
    kept = np.flatnonzero(run["kept"]).tolist()
    level = np.median(run["flux"][~night.in_transit[run["kept"]]])
    target_hits = _droppable_frames(night, run["result"])
    used = []
    for i, xy in enumerate(night.comparison_xy):
        frame = FIRST_COMPARISON_HIT_FRAME + i
        if weights[source_index(run["result"], xy)] > 0:
            used.append(frame)
        if frame not in kept:
            # dropped only for a random hit of its own on the target or
            # on every comparison
            assert frame in target_hits, frame
            continue
        # a kept planted frame is on the clean light curve
        expected = 1 - 0.01 * night.in_transit[frame]
        point = run["flux"][kept.index(frame)] / level
        assert point == pytest.approx(expected, abs=4 * run["scatter"]), frame

    assert used, "the ensemble uses none of the planted comparisons"
    assert run["hits"]["comparison_samples"] >= len(used)


def test_the_planted_hits_sit_where_intended(hit):
    night, _runs = hit
    planted = night.hits[-6:]
    target = np.asarray(night.target_xy) + night.offsets[TARGET_HIT_FRAME]

    np.testing.assert_array_equal(
        planted[0, 1:3], np.round(target + PLANTED_HIT_OFFSET)
    )
    assert planted[1:, 0].tolist() == [31.0, 32.0, 33.0, 34.0, 35.0]


@pytest.fixture(scope="module")
def flare(tmp_path_factory):
    spec = NightSpec(seed=SEED, depth=0.0, flare=(FLARE_FRAME, FLARE_AMPLITUDE))
    night = simulate_night(spec, tmp_path_factory.mktemp("f"))
    return night, _reduce(night, REJECT)


def test_a_flare_on_the_target_is_kept(flare):
    night, run = flare

    assert run["hits"]["target_frames"] == 0
    assert run["kept"].all()
    level = np.median(run["flux"][: FLARE_FRAME - 2])
    peak = run["flux"][FLARE_FRAME] / level - 1
    assert peak == pytest.approx(FLARE_AMPLITUDE, abs=0.005)


@pytest.fixture(scope="module")
def changing_seeing(tmp_path_factory):
    spec = NightSpec(
        seed=41,
        depth=0.01,
        fwhm=3.0,
        fwhm_end=6.0,
        target_amplitude=40000.0,
        comparison_amplitudes=(48000, 36000, 30000, 44000, 24000),
    )
    night = simulate_night(spec, tmp_path_factory.mktemp("s"))
    return night, _reduce(night), _reduce(night, REJECT)


def test_changing_seeing_flags_nothing(changing_seeing):
    _night, plain, rejected = changing_seeing

    assert rejected["hits"] == {"target_frames": 0, "comparison_samples": 0}
    np.testing.assert_array_equal(rejected["flux"], plain["flux"])
