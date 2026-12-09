import numpy as np
import pytest
from astropy.wcs import WCS

from prose import Image
from prose.position_validation import MatchExposureSources, verified_positions
from prose.scripts import run_photometry as rp
from prose.fluxes import Fluxes
from prose import datacube


def image_with(coords):
    im = Image(np.zeros((128, 128)))
    im.sources = np.asarray(coords, dtype=float)
    im.fwhm = 6.0
    return im


def test_check_uses_detections_before_transform_and_centers_after_centroid():
    coords = np.array([[12.0, 10.0], [90.0, 15.0], [65.0, 45.0], [95.0, 85.0]])
    frame_coords = coords + [5, -3]
    ref = image_with(coords)
    science = image_with(frame_coords[[3, 0, 1]])  # star 2 is missing
    MatchExposureSources(ref).run(science)
    centers = frame_coords.copy()
    centers[0] = frame_coords[3]  # an actual star with the wrong identity
    centers[1] += [1, -1]
    science.sources = centers
    np.testing.assert_equal(verified_positions(science), [False, True, False, True])


def test_refuses_two_equally_supported_translations():
    ref = image_with([[20, 20], [70, 20], [23, 63]])
    coords = ref.sources.coords
    science = image_with(np.vstack([coords, coords + [15, 10]]))
    MatchExposureSources(ref).run(science)
    science.sources = coords
    assert not verified_positions(science).any()


@pytest.mark.parametrize("bad_wcs", [False, True])
def test_rotated_field_uses_solved_wcs(bad_wcs):
    ref = image_with([[20, 10], [70, 15], [38, 62], [89, 90]])
    w = WCS(naxis=2)
    w.wcs.crpix = [64, 64]
    w.wcs.cdelt = [-0.001, 0.001]
    w.wcs.crval = [121, 45]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    ref.wcs = w
    rotated = w.deepcopy()
    rotated.wcs.pc = [[0, -1], [1, 0]]
    coords = np.column_stack(
        rotated.world_to_pixel(w.pixel_to_world(*ref.sources.coords.T))
    )
    science = image_with(coords[::-1])
    science.wcs = rotated
    science.header["WCSERR"] = 4 if bad_wcs else 0
    MatchExposureSources(ref).run(science)
    science.sources = coords
    assert verified_positions(science).all() == (not bad_wcs)


@pytest.mark.parametrize("explicit", [True, False])
def test_bad_selected_positions_cannot_be_imputed_or_exported(explicit):
    rng = np.random.default_rng(27)
    vals = rng.normal([1000, 2000, 3000], [2, 2, 2], (40, 3)).T[None, ...]
    obs = Fluxes(
        target=0,
        fluxes=vals,
        time=np.arange(40.0),
        errors=np.sqrt(vals),
        data={"frame": np.arange(40)},
    )
    pos = np.ones((40, 3), bool)
    pos[4, 0] = pos[11, 1] = pos[12, 2] = False
    obs.fluxes[0, 0, 4] = obs.fluxes[0, 1, 11] = 1e8
    result = rp.differential_photometry(
        obs,
        0,
        cids=[1] if explicit else None,
        avoid_cids=[2],
        position_valid=pos,
        keep_datacube=True,
    )
    good = pos[:, :2].all(axis=1)
    np.testing.assert_equal(result.time, obs.time[good])
    np.testing.assert_equal(result.data["frame"], np.flatnonzero(good))
    assert "_position_valid" not in result.df.columns
    expected = obs.mask(good).diff(comps=[1])
    np.testing.assert_allclose(result.flux, expected.flux)
    np.testing.assert_allclose(result.error, expected.error)
    raw = result.metadata["flux_datacube"]
    assert np.isnan(raw["fluxes"][:, 2, result.time == 12]).all()
    assert np.isnan(raw["errors"][:, 2, result.time == 12]).all()
    cube = datacube.band_cube_from_reduction("g", result, result.time, [3], "pix", 0)
    np.testing.assert_allclose(
        datacube.default_lightcurve(cube)[0], result.flux, rtol=1e-6
    )


def test_native_anchor_preserves_shared_ids_and_rejects_switched_centers():
    from skimage.transform import AffineTransform

    shared = image_with([[16, 20], [62, 22], [35, 65], [95, 83], [11, 100]])
    native = shared.sources.coords.copy()
    native[0] += [5, 0]  # color-dependent centroid outside the 3-pixel match radius
    anchor = image_with(native[[3, 1, 2, 0, 4]])
    anchor.transform = AffineTransform()
    matcher = MatchExposureSources.from_native_frame(shared, anchor, [0, 1])
    assert matcher is not None
    frame = image_with(native[[4, 1, 3, 2, 0]] + [19, -11])
    matcher.run(frame)
    frame.sources = native + [19, -11]
    assert verified_positions(frame).all()
    frame.sources = frame.sources.coords[[1, 0, 2, 3, 4]]
    np.testing.assert_equal(verified_positions(frame), [False, False, True, True, True])

    blended = image_with(np.vstack([native, native[1] + [1, 0]]))
    blended.transform = AffineTransform()
    assert MatchExposureSources.from_native_frame(shared, blended, [0, 1]) is None


def test_report_names_rejected_frame_and_distinguishes_failed_checks(tmp_path):
    import pandas as pd
    from prose.position_validation import position_checks

    coords = np.array([[15, 20], [50, 20], [30, 70], [90, 70], [95, 105]], float)
    ref = image_with(coords)
    im = image_with(coords[[0, 2, 3, 4]])
    MatchExposureSources(ref).run(im)
    centers = coords.copy()
    centers[0] += [0, 7]
    im.sources = centers
    path = tmp_path / "positions.csv"
    rp._write_position_checks(
        path,
        ["a.fits", "discarded.fits", "c.fits"],
        {"alignment": ["1"]},
        np.stack([position_checks(im), position_checks(im)]),
        0,
        [1],
        [9, 4, 3, 2, 1],
    )
    rows = pd.read_csv(path)
    assert rows.frame.tolist() == ["a.fits", "a.fits", "c.fits", "c.fits"]
    assert rows.source_id.tolist() == [9, 4, 9, 4]
    assert rows.reason.tolist() == ["center_too_far", "missing_detection"] * 2
    assert rows.role.tolist() == ["target", "comparison"] * 2
    np.testing.assert_allclose(
        rows.iloc[0][
            [
                "prediction_distance_px",
                "center_distance_px",
                "match_tolerance_px",
                "center_tolerance_px",
            ]
        ].astype(float),
        [0, 7, 3, 6],
    )


@pytest.mark.parametrize("support", [2, 3])
def test_large_shift_from_solved_wcs_requires_a_third_field_star(support):
    coords = np.array([[12, 10], [33, 18], [48, 70], [90, 30]], dtype=float)
    displaced = coords + [35, 40]
    ref = image_with(coords)
    science = image_with(np.vstack([displaced[:support], [15, 94], [84, 91]]))
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [64, 64]
    wcs.wcs.cdelt = [-0.001, 0.001]
    wcs.wcs.crval = [121, 45]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    ref.wcs = science.wcs = wcs
    MatchExposureSources(ref).run(science)
    science.sources = displaced
    np.testing.assert_array_equal(
        verified_positions(science), (np.arange(len(coords)) < support) & (support >= 3)
    )


def test_rejected_explicit_comparison_preserves_otherwise_verified_exposures():
    rng = np.random.default_rng(17)
    vals = rng.normal([1000, 2000, 3000], [2, 2, 2], (40, 3)).T[None, ...]
    vals[:, 2, :] = np.nan
    obs = Fluxes(target=0, fluxes=vals, time=np.arange(40.0), errors=np.sqrt(vals))
    flags = np.ones((40, 3), dtype=bool)
    flags[:30, 2] = False
    result = rp.differential_photometry(obs, 0, cids=[1, 2], position_valid=flags)
    np.testing.assert_array_equal(result.comparisons, [1])
    np.testing.assert_array_equal(result.time, obs.time)
    target, comparison = vals[0, :2]
    expected = (target / target.mean()) / (comparison / comparison.mean())
    np.testing.assert_allclose(result.flux, expected)


@pytest.mark.parametrize("faint_copy", [True, False])
@pytest.mark.parametrize("swap_catalogs", [True, False])
def test_competing_translation_anywhere_in_catalogs(faint_copy, swap_catalogs):
    coords = np.array([[20, 20], [65, 32], [38, 50]])
    first, second = coords + [2, 15], coords + [40, 42]
    other = np.random.default_rng(51).uniform(0, 128, (12, 2))
    detections = [first, other, second] if faint_copy else [first, second, other]
    reference, observed = coords, np.vstack(detections)
    if swap_catalogs:
        reference, observed = observed, reference
    science = image_with(observed)
    MatchExposureSources(image_with(reference)).run(science)
    science.sources = reference + ([-2, -15] if swap_catalogs else [2, 15])
    assert not verified_positions(science).any()


@pytest.mark.parametrize("method", ["none", "linear"])
def test_position_cuts_preserve_duplicate_time_frame_identity(method):
    vals = np.random.default_rng(17).normal([1000, 2000, 3000], 2, (40, 3)).T[None, ...]
    vals[:, 2] = np.nan  # This rejected comparison must not cut any epochs.
    time = np.arange(40.0)
    time[10] = time[9]
    obs = Fluxes(target=0, fluxes=vals, time=time, errors=np.sqrt(vals))
    flags = np.ones((40, 3), dtype=bool)
    flags[10, 1] = False
    flags[:30, 2] = False
    result = rp.differential_photometry(
        obs,
        0,
        cids=[1, 2],
        position_valid=flags,
        keep_datacube=True,
        nan_imputation_method=method,
    )
    expected = flags[:, 1]
    np.testing.assert_array_equal(result.comparisons, [1])
    np.testing.assert_array_equal(result.time, time[expected])
    raw = result.metadata["flux_datacube"]
    np.testing.assert_array_equal(raw["fluxes"][:, :2], vals[:, :2, expected])
    cube = datacube.band_cube_from_reduction("g", result, result.time, [3], "pix", 0)
    np.testing.assert_allclose(
        datacube.default_lightcurve(cube)[0], result.flux, rtol=1e-6
    )


def test_report_mismatch_warns_and_skips_instead_of_failing_the_band(tmp_path, caplog):
    checks = np.zeros((3, 2, 5))
    path = tmp_path / "positions.csv"
    written = rp._write_position_checks(
        path, ["a.fits", "b.fits"], {}, checks, 0, [1], None
    )
    assert written is False
    assert not path.exists()
    assert "position diagnostics not written" in caplog.text
    assert "light curve is unaffected" in caplog.text


def _checks_with_target_reasons(reasons):
    checks = np.zeros((len(reasons), 2, 5))
    checks[:, 0, 0] = reasons
    return checks


def test_many_unverified_target_exposures_warn_with_reasons(caplog):
    # 3 of 10 exposures fail (30% > 20%): two unregistered, one missing.
    checks = _checks_with_target_reasons([0] * 7 + [1, 1, 2])
    assert rp._warn_position_failures("gp", checks, 0) is True
    message = caplog.records[-1].getMessage()
    for detail in [
        "[gp]",
        "3/10",
        "unregistered_field=2",
        "missing_detection=1",
        "--no_position_check",
    ]:
        assert detail in message


@pytest.mark.parametrize(
    "reasons, target",
    [([0] * 8 + [1, 1], 0), ([1] * 10, 5), ([], 0)],
    ids=["at-threshold", "target-out-of-range", "no-exposures"],
)
def test_position_failure_warning_stays_quiet(reasons, target, caplog):
    checks = _checks_with_target_reasons(reasons)
    assert rp._warn_position_failures("gp", checks, target) is False
    assert not caplog.records


@pytest.mark.parametrize("enabled", [True, False])
def test_photometry_sequence_position_check_switch(monkeypatch, enabled):
    # Gaussian2D needs a fitted reference ePSF; replace it, keep the rest real.
    monkeypatch.setattr(rp.blocks, "Gaussian2D", lambda ref: rp.blocks.Trim(0))
    from prose.core.source import Sources
    from types import SimpleNamespace

    ref = SimpleNamespace(sources=Sources(np.array([[2, 2], [4, 9], [10, 3]])))
    seq = rp.photometry_sequence(ref, np.array([3.0]), 5.0, 8.0, position_check=enabled)
    matchers = [b for b in seq.blocks if isinstance(b, MatchExposureSources)]
    assert len(matchers) == int(enabled)
    assert ("_position_checks" in seq.data[0].getters) is enabled


def test_no_position_check_flag_parses():
    base = ["--target_name", "x", "--data_dir", ".", "--results_dir", "."]
    assert rp.parse_args(base).position_check is True
    for flag in ("--no_position_check", "--no-position-check"):
        assert rp.parse_args([*base, flag]).position_check is False
