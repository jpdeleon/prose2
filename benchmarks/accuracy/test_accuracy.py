from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scene import DEPTH, endpoints, event_fraction
from score import depth_interval
from report import classify
from plan import requirements
from reduce import fixed_measurements, match_reference_sources
import scene
import score
import auto_score
import run
import sys


def test_exposure_and_transparency_step():
    exposure = np.array([30, 30, 60, 60])
    throughput = np.array([1, 1, 0.8, 0.8])
    phase = np.array([0, 0, 1, 1])
    flat = 100 * exposure * throughput
    transit = flat * (1 - DEPTH * phase)
    comp = 200 * exposure * throughput
    assert transit[-1] == 4752 and comp[-1] == 9600
    np.testing.assert_allclose(
        endpoints(flat / comp, transit / comp, phase), 0, atol=1e-13
    )


def test_truth_and_partial_exposure():
    phase = event_fraction(np.array([0, 30, 60]) / 86400, 30, 15 / 86400, 60 / 86400)
    np.testing.assert_allclose(phase, [0.5, 1, 0])
    np.testing.assert_allclose(
        endpoints(1 - 0.0008 * phase, 1 - 0.0116 * phase, phase),
        [0.0008, 0.0008, 0.0016],
        atol=1e-12,
    )


def test_night_level_decision_and_coverage():
    assert classify(np.zeros((2, 3)), 3)[0] == "inconclusive"
    assert classify(np.zeros((5, 3)), 4)[0] == "equivalent"
    assert classify(np.tile([0.0008, 0.0008, 0.0016], (5, 1)), 4)[0] == "biased"
    phase = np.tile([0, 0, 1, 1], 8)
    np.testing.assert_allclose(
        depth_interval(1 - 0.01 * phase, phase, np.arange(32)), 0.01
    )
    with pytest.raises(ValueError):
        endpoints([1, 1], [1, 1], [0, 0])


def test_one_visit_cannot_size_a_stratum():
    one = pd.DataFrame(
        dict(
            visit=["MuSCAT3-230605-gp"] * 6,
            release="3.11.0",
            sn=60,
            method="production",
            flat=0,
            paired=0,
            depth_error=0,
        )
    )
    assert requirements(one).projected_nights.isna().all()


def test_written_images_share_the_sky_and_only_lose_in_event_photons(
    tmp_path, monkeypatch
):
    from astropy.io import fits

    n = 12
    jd = 2459000 + np.arange(n) / 1440
    sky = np.full((n, 25, scene.SIZE, scene.SIZE), 30, dtype=np.float32)
    psf = np.exp(-(scene.R**2) / 8)
    rows = pd.DataFrame(
        {"exptime": np.full(n, 30), "filename": list(map(str, range(n)))}
    )
    measured = scene.Sky(sky, psf / psf.sum(), np.ones(n), [], [], [], jd, [], [])
    monkeypatch.setattr(scene, "read_sky", lambda *_: measured)
    visit = SimpleNamespace(instrument="test", date=241112, band="gp")
    scene.write_scene(visit, rows, tmp_path)
    with np.load(tmp_path / "truth.npz") as truth:
        removed = []
        for i, phase in enumerate(truth["phase"]):
            name = f"gp-{i:03}.fits"
            loss = fits.getdata(tmp_path / "flat" / name) - fits.getdata(
                tmp_path / "transit" / name
            )
            assert np.all(loss >= 0)
            by_source = (
                loss.reshape(5, scene.SIZE, 5, scene.SIZE).sum(axis=(1, 3)).ravel()
            )
            assert np.all(by_source[phase == 0] == 0)
            removed.extend(by_source[phase == 1])
        assert removed and np.sum(removed) > 0


def test_phase_order_shuffles_each_brightness_independently():
    levels = np.array([20, 60, 150] * 6 + [0])
    key = "MuSCAT3-241120-gp"
    order = scene.phase_order(key, levels)

    np.testing.assert_array_equal(scene.phase_order(key, levels), order)
    for sn in (20, 60, 150):
        assert sorted(order[levels == sn]) == list(range(6))
    assert order[-1] == -1
    assert not np.array_equal(order[levels == 20], order[levels == 60])
    assert not np.array_equal(order, scene.phase_order("MuSCAT3-240331-gp", levels))


def test_fixed_fluxes_use_the_reference_id_even_if_another_source_moves_closer():
    expected = np.array([[0.0, 0.0], [100.0, 100.0]])
    ids = match_reference_sources(expected, np.array([[0, 0], [5, 0], [110, 100]]))
    image = SimpleNamespace(sources=SimpleNamespace(coords=np.array([[6, 0], [1, 0]])))
    getters = {
        "_fluxes": lambda _: np.array([[110.0], [210.0]]),
        "_bkg": lambda _: np.array([2.0, 2.0]),
        "_areas": lambda _: np.array([[5.0], [5.0]]),
        "_errors": lambda _: np.array([[4.0], [8.0]]),
    }

    np.testing.assert_array_equal(ids, [0, -1])
    flux, err, shifts = fixed_measurements(image, expected, ids, getters)
    np.testing.assert_allclose(flux[:, 0], [100, np.nan])
    np.testing.assert_allclose(err[:, 0], [4, np.nan])
    np.testing.assert_allclose(shifts, [6, np.nan])

    image.sources.coords[0] = [9, 0]
    flux, err, _ = fixed_measurements(image, expected, ids, getters)
    assert np.isnan(flux).all()
    assert np.isnan(err).all()


def moving_field(folder, shifts, shape=(900, 900)):
    """Write frames whose stars and one faint neighbour all move together."""
    from astropy.io import fits

    rng = np.random.default_rng(1)
    yy, xx = np.indices(shape)
    grid = [(y, x) for y in (130, 450, 770) for x in (130, 450, 770)]
    stars = [(y, x, 2e4 + 500 * k) for k, (y, x) in enumerate(grid) if k != 4]
    stars.append((300, 300, 3e3))
    paths = []
    for i, (dy, dx) in enumerate(shifts):
        image = rng.normal(100, 1, shape)
        for y, x, peak in stars:
            image += peak * np.exp(-((yy - y - dy) ** 2 + (xx - x - dx) ** 2) / 18)
        path = folder / f"{i}.fits"
        header = fits.Header({"DATE-OBS": f"2024-01-01T00:{i:02}:00"})
        fits.writeto(path, image.astype(np.float32), header)
        paths.append(path)
    return pd.DataFrame({"path": paths, "exptime": 30.0, "jd_start": 0.0})


def test_patches_follow_a_drifting_field(tmp_path):
    from types import SimpleNamespace

    shifts = np.array([(0, 0), (3, -2), (17, 9), (41, -30), (62, 25)])
    rows = moving_field(tmp_path, shifts)
    sky = scene.read_sky(SimpleNamespace(instrument="MuSCAT3"), rows)
    np.testing.assert_array_equal(sky.displacement, shifts)
    moved = np.broadcast_to(shifts[:, None], sky.patches.shape)
    np.testing.assert_array_equal(sky.patches - sky.patches[0], moved)
    assert (sky.patches >= 0).all() and (sky.patches + scene.SIZE <= 900).all()
    # Patches chosen blank in the first frame remain blank as the field moves.
    assert sky.backgrounds.max() < 120
    assert sky.tracking_stars.min() >= 3


@pytest.mark.parametrize("shape", [(60, 64), (61, 63)])
def test_coarse_shift_has_no_offset(shape):
    image = np.zeros(shape)
    image[20, 30] = 1
    np.testing.assert_array_equal(scene.coarse_shift(image, image), [0, 0])
    moved = np.roll(image, (2, -3), axis=(0, 1))
    np.testing.assert_array_equal(scene.coarse_shift(moved, image), [8, -12])


def test_field_motion_ignores_mismatches_and_holds_through_clouds():
    nan = [np.nan, np.nan]
    motion = np.array(
        [
            [[0, 0]] * 7,
            [[5, -7], [5, -8], [4, -7], [-1, -56], [-30, 30], [-13, 20], nan],
            [[23, -3], [-8, 24], [10, -24], [0, 16], [-18, 26], nan, nan],
            [nan] * 7,
        ],
        float,
    )
    displacement, agreeing = scene.field_motion(motion)
    np.testing.assert_array_equal(displacement, [[0, 0], [5, -7], [5, -7], [5, -7]])
    np.testing.assert_array_equal(agreeing, [7, 3, 0, 0])


def test_patches_leaving_the_detector_are_rejected():
    grid = np.array([[60, 60], [200, 200], [700, 200]])
    kept = scene.on_detector(grid, np.array([[0, 0], [-70, 0]]), (900, 900))
    np.testing.assert_array_equal(kept, [[200, 200], [700, 200]])
    kept = scene.on_detector(grid, np.array([[0, 0], [130, 0]]), (900, 900))
    np.testing.assert_array_equal(kept, [[60, 60], [200, 200]])


def test_losses_are_attributed_to_the_release_that_had_them(tmp_path):
    n = 32
    phase = np.zeros((n, 25))
    phase[10:20, 0] = 1
    phase[10:20, 1] = 1
    level = np.zeros(25)
    level[:2] = 60
    jd = 2459000 + np.arange(n) / 1440
    np.savez(tmp_path / "truth.npz", phase=phase, level=level, jd=jd)
    np.save(tmp_path / "blank.npy", np.zeros((n, 25)))
    for release in score.RELEASES:
        for arm in ("flat", "transit"):
            out = tmp_path / release / arm
            out.mkdir(parents=True)
            (out / "status.txt").write_text("0")
            for i in range(n):
                flux = np.full((25, 1), 1e4)
                if arm == "transit":
                    flux[:2, 0] *= 1 - DEPTH * phase[i, :2]
                    flux[1, 0] += 100 * (-1) ** i
                if release == "3.10.0" and arm == "flat" and i < 8:
                    flux[0] = np.nan
                oracle = np.column_stack((np.full((25, 2), 1e4), np.full(25, 100.0)))
                oracle[1, :2] = flux[1, 0]
                np.savez(
                    out / f"gp-{i:03}.npz",
                    flux=flux,
                    error=np.ones_like(flux),
                    oracle=oracle,
                    error_px=np.zeros(25),
                )
    rows = pd.DataFrame(score.score_visit(tmp_path))
    lost = rows[(rows.method == "production") & (rows.cell == 0)].set_index("release")
    assert lost.matched.tolist() == [24, 24]
    assert lost.release_matched.to_dict() == {"3.10.0": 24, "3.11.0": 32}
    assert lost.release_usable.to_dict() == {"3.10.0": False, "3.11.0": True}
    complete = rows[(rows.release == "3.11.0") & (rows.cell == 1)].set_index("method")
    assert complete.loc["production", "coverage_1sigma"] == 0
    assert complete.loc["exact", "coverage_1sigma"] == 1
    assert np.isnan(complete.loc["exact_plane", "coverage_1sigma"])
    assert np.isnan(complete.loc["exact_minus_blank", "coverage_1sigma"])
    frozen = complete.loc[score.FROZEN_METHOD]
    assert frozen.matched == 32
    assert frozen.depth_error == pytest.approx(frozen.anchor_depth_error)


def test_frozen_ensemble_uses_flat_only_and_preserves_its_normalization(monkeypatch):
    flat = np.array([[100, 10, 20, 8], [110, 20, 20, 9], [112, 30, np.nan, 10]])
    transit = np.array([[95, 20, 40, 1], [105, np.nan, 40, 1], [108, 60, 40, 1]])
    constants = np.array([1, 2])

    def select(training, i):
        # Cell 2 is unavailable in the flat arm. Cell 3 is another injection.
        np.testing.assert_array_equal(training, flat[:, [0, 1]].T)
        assert i == 0
        return None, np.array([0, 3]), None

    monkeypatch.setattr(score, "auto_diff_1d", select)
    (f, t), ensemble = score.frozen_curves(flat, transit, 0, constants)
    np.testing.assert_allclose(f, [200, 110, 112 / 1.5])
    np.testing.assert_allclose(t, [95, np.nan, 36])
    assert ensemble == [{"cell": 1, "weight": 1.0, "flat_mean": 20.0}]


def test_frozen_ensemble_without_a_flat_comparison_has_no_score():
    flat = np.array([[100, -3], [100, np.nan], [100, 5]])
    transit = np.array([[99, 10], [99, 10], [99, 10]])
    curves, ensemble = score.frozen_curves(flat, transit, 0, np.array([1]))
    assert np.isnan(curves).all()
    assert ensemble == []


def test_frozen_and_anchor_scores_share_the_same_exposures(tmp_path, monkeypatch):
    levels = np.full(25, 60)
    levels[[12, 24]] = 0
    phase = np.zeros(32)
    phase[9:20] = 1
    arms = {
        (release, arm): np.full((len(phase), len(levels), 1), 100.0)
        for release in score.RELEASES
        for arm in ("flat", "transit")
    }
    for release in score.RELEASES:
        arms[release, "transit"][:, 0, 0] *= 1 - DEPTH * phase
    arms["3.10.0", "transit"][0, 24, 0] = np.nan
    arms["3.11.0", "transit"][1, 12, 0] = np.nan
    monkeypatch.setattr(
        score, "auto_diff_1d", lambda training, i: (None, np.array([0, 0, 1]), None)
    )
    rows = score.score_frozen(tmp_path, arms, 0, levels, phase)
    for row in rows:
        assert row["release_matched"] == 31
        assert row["matched"] == 30
        assert row["depth_error"] == pytest.approx(0)
        assert row["anchor_depth_error"] == pytest.approx(0)


def test_automatic_arms_with_different_settings_are_flagged():
    flat = {"aperture_radius_px": 10.0, "comparison_stars": [3, 1]}
    assert auto_score.same_selection(flat, dict(flat, comparison_stars=[1, 3]))
    assert not auto_score.same_selection(flat, dict(flat, comparison_stars=[3]))
    assert not auto_score.same_selection(flat, dict(flat, aperture_radius_px=11.0))
    assert auto_score.same_selection({}, flat) is None


def test_a_stuck_reduction_is_stopped_and_recorded(tmp_path):
    with (tmp_path / "log").open("w") as log:
        sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
        assert run.execute(sleep, log, tmp_path, 0.5) == "timeout"
        assert run.execute([sys.executable, "-c", "exit(3)"], log, tmp_path, 60) == 3
