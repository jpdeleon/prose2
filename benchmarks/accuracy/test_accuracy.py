import numpy as np
import pandas as pd
import pytest
from scene import DEPTH, endpoints, event_fraction
from score import depth_interval
from report import classify
from plan import requirements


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
    import scene
    from astropy.io import fits

    n = 12
    jd = 2459000 + np.arange(n) / 1440
    sky = np.full((n, 25, scene.SIZE, scene.SIZE), 30, dtype=np.float32)
    psf = np.exp(-(scene.R**2) / 8)
    rows = pd.DataFrame(
        {"exptime": np.full(n, 30), "filename": list(map(str, range(n)))}
    )
    monkeypatch.setattr(
        scene, "read_sky", lambda *_: (sky, psf / psf.sum(), np.ones(n), [], [], [], jd)
    )
    scene.write_scene(None, rows, tmp_path)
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
