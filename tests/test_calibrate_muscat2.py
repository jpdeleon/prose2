"""Tests for ``prose.scripts.calibrate_muscat2``.

Uses minimal fake FITS files created on-the-fly so tests are deterministic
and need no network or real observation data.
"""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from prose import utils
from prose.scripts import calibrate_muscat as cm1
from prose.scripts import calibrate_muscat2 as cm
from prose.scripts import solve_wcs_astrometry as swa

CCD_FILTERS = {0: "g", 1: "r", 2: "i", 3: "z_s"}
CCD_BANDS = {0: "gp", 1: "rp", 2: "ip", 3: "zs"}
DATA_TYP = "OBJECT"  # MuSCAT2 FITS convention


def _fake_fits(
    path: Path,
    object_val: str,
    exptime: float = 1.0,
    filter_value: str | None = "g",
) -> None:
    """Create a minimal valid FITS file with MuSCAT2-like headers."""
    data = np.random.default_rng().poisson(1000, size=(32, 32)).astype(np.int16)
    hdu = fits.PrimaryHDU(data)
    hdu.header["DATA-TYP"] = DATA_TYP
    hdu.header["OBJECT"] = object_val
    if filter_value is not None:
        hdu.header["FILTER"] = filter_value
    hdu.header["EXPTIME"] = exptime
    hdu.header["MJD-STRT"] = 60000.0
    hdu.header["NAXIS1"] = 32
    hdu.header["NAXIS2"] = 32
    hdu.writeto(path, overwrite=True)


# ---------- helper to build a fake data directory ----------


@pytest.fixture
def fake_data_dir(tmp_path):
    """Build a minimal MuSCAT2-like data dir with known file counts."""
    # Per CCD: 15 darks, 50 flats (same exposure), variable science frames
    flat_exptimes = {0: 12.5, 1: 3.2, 2: 1.1, 3: 0.9}
    science_counts = {0: 5, 1: 7, 2: 6, 3: 4}

    for ccd, raw_filter in CCD_FILTERS.items():
        prefix = f"MCT2{ccd}_250310"
        seq = 0

        # 50 flats
        for _ in range(50):
            seq += 1
            _fake_fits(
                tmp_path / f"{prefix}{seq:04d}.fits",
                "FLAT",
                exptime=flat_exptimes[ccd],
                filter_value=raw_filter,
            )

        # 15 darks (same exptime as flats)
        for _ in range(15):
            seq += 1
            _fake_fits(
                tmp_path / f"{prefix}{seq:04d}.fits",
                "DARK",
                exptime=flat_exptimes[ccd],
                filter_value=raw_filter,
            )

        # science frames for TOI00663.02
        for _ in range(science_counts[ccd]):
            seq += 1
            _fake_fits(
                tmp_path / f"{prefix}{seq:04d}.fits",
                "TOI00663.02",
                exptime=20.0,
                filter_value=raw_filter,
            )

        # science frames for other target (not our target)
        for _ in range(3):
            seq += 1
            _fake_fits(
                tmp_path / f"{prefix}{seq:04d}.fits",
                "TOI04717.01",
                exptime=20.0,
                filter_value=raw_filter,
            )

    return tmp_path


# ---------- find_files ----------


class TestFindFiles:
    def test_returns_three_dicts(self, fake_data_dir):
        darks, flats = cm.find_files(fake_data_dir)
        assert list(darks) == ["gp", "rp", "ip", "zs"]
        assert list(flats) == ["gp", "rp", "ip", "zs"]

    @pytest.mark.parametrize("band", ["gp", "rp", "ip", "zs"])
    def test_per_band_counts(self, fake_data_dir, band):
        darks, flats = cm.find_files(fake_data_dir)
        assert len(darks[band]) == 15, f"{band} darks"
        assert len(flats[band]) == 50, f"{band} flats"

    def test_returns_paths_to_existing_files(self, fake_data_dir):
        darks, flats = cm.find_files(fake_data_dir)
        for fp in darks["gp"] + flats["gp"]:
            assert Path(fp).is_file()

    def test_empty_directory(self, tmp_path):
        darks, flats = cm.find_files(tmp_path)
        assert all(len(darks[b]) == 0 for b in cm.BAND_ORDER)
        assert all(len(flats[b]) == 0 for b in cm.BAND_ORDER)

    def test_skips_non_muscat2_files(self, tmp_path):
        _fake_fits(tmp_path / "random.fits", "DARK")
        darks, flats = cm.find_files(tmp_path)
        assert all(len(darks[b]) == 0 for b in cm.BAND_ORDER)

    def test_filter_header_overrides_ccd_index_when_layout_differs(self, tmp_path):
        # Regression: classification must follow FILTER, not the filename CCD index.
        # This catches nights where CCD1/CCD3 carry a non-standard r/z_s layout.
        z_flat = tmp_path / "MCT21_0001.fits"
        z_dark = tmp_path / "MCT21_0002.fits"
        z_science = tmp_path / "MCT21_0003.fits"
        r_flat = tmp_path / "MCT23_0001.fits"
        r_dark = tmp_path / "MCT23_0002.fits"
        r_science = tmp_path / "MCT23_0003.fits"
        for path, kind in ((z_flat, "FLAT"), (z_dark, "DARK"), (z_science, "TOI")):
            _fake_fits(path, kind, filter_value="z_s")
        for path, kind in ((r_flat, "FLAT"), (r_dark, "DARK"), (r_science, "TOI")):
            _fake_fits(path, kind, filter_value="r")

        darks, flats, sciences = cm.find_frames(tmp_path, "TOI")

        assert flats["zs"] == [str(z_flat)]
        assert darks["zs"] == [str(z_dark)]
        assert sciences["zs"] == [str(z_science)]
        assert flats["rp"] == [str(r_flat)]
        assert darks["rp"] == [str(r_dark)]
        assert sciences["rp"] == [str(r_science)]


# ---------- find_science_files ----------


class TestFindScienceFiles:
    def test_finds_target_per_ccd(self, fake_data_dir):
        sciences = cm.find_science_files(fake_data_dir, "TOI00663.02")
        expected = {"gp": 5, "rp": 7, "ip": 6, "zs": 4}
        for band, count in expected.items():
            assert len(sciences[band]) == count, f"{band}"

    def test_other_target_counts(self, fake_data_dir):
        sciences = cm.find_science_files(fake_data_dir, "TOI04717.01")
        for band in cm.BAND_ORDER:
            assert len(sciences[band]) == 3, f"{band}"

    def test_nonexistent_target(self, fake_data_dir):
        sciences = cm.find_science_files(fake_data_dir, "NONEXIST")
        for band in cm.BAND_ORDER:
            assert len(sciences[band]) == 0

    def test_excludes_empty_str(self, fake_data_dir):
        sciences = cm.find_science_files(fake_data_dir, "")
        for band in cm.BAND_ORDER:
            assert len(sciences[band]) == 0


# ---------- calibrate_band (integration) ----------


class TestCalibrateBand:
    @pytest.mark.parametrize("band", ["gp", "rp", "ip", "zs"])
    def test_calibrates_all_science_frames(self, fake_data_dir, tmp_path, band):
        darks, flats = cm.find_files(fake_data_dir)
        sciences = cm.find_science_files(fake_data_dir, "TOI00663.02")
        cm.calibrate_band(darks[band], flats[band], sciences[band], tmp_path, band)
        out_files = sorted(tmp_path.glob("*_calibrated.fits"))
        assert len(out_files) == len(sciences[band])

    @pytest.mark.parametrize("band", ["gp", "rp", "ip", "zs"])
    def test_output_valid_fits(self, fake_data_dir, tmp_path, band):
        darks, flats = cm.find_files(fake_data_dir)
        sciences = cm.find_science_files(fake_data_dir, "TOI00663.02")
        master_dark, master_flat = cm.calibrate_band(
            darks[band], flats[band], sciences[band], tmp_path, band
        )
        out_files = sorted(tmp_path.glob("*_calibrated.fits"))
        for fp in out_files:
            hdr = fits.getheader(fp)
            data = fits.getdata(fp)
            assert data.dtype.kind == "f" and data.dtype.itemsize == 4
            assert data.shape == (32, 32)
            raw_path = fake_data_dir / fp.name.replace("_calibrated.fits", ".fits")
            raw = fits.getdata(raw_path)
            with np.errstate(divide="ignore", invalid="ignore"):
                expected = (raw - master_dark) / master_flat
            expected[~np.isfinite(expected)] = np.nan
            # Invalid flat pixels stay invalid; signed finite measurements
            # must agree with the calibration equation, not a -1 sentinel.
            np.testing.assert_allclose(
                data, expected, rtol=1e-5, atol=1e-4, equal_nan=True
            )
            assert hdr.get("CALSTAGE") == "calibrated"

    def test_skips_band_without_darks(self, tmp_path):
        cm.calibrate_band([], ["fake.fits"], [], tmp_path, "g")
        assert len(list(tmp_path.glob("*_calibrated.fits"))) == 0

    def test_skips_band_without_sciences(self, fake_data_dir, tmp_path):
        darks = ["fake.fits"]
        flats = ["fake.fits"]
        cm.calibrate_band(darks, flats, [], tmp_path, "g")
        assert len(list(tmp_path.glob("*_calibrated.fits"))) == 0

    def test_output_files_have_calstage(self, fake_data_dir, tmp_path):
        darks, flats = cm.find_files(fake_data_dir)
        sciences = cm.find_science_files(fake_data_dir, "TOI00663.02")
        cm.calibrate_band(darks["gp"], flats["gp"], sciences["gp"], tmp_path, "gp")
        hdr = fits.getheader(sorted(tmp_path.glob("*_calibrated.fits"))[0])
        assert hdr["CALSTAGE"] == "calibrated"

    def test_solve_wcs_graceful_failure(self, fake_data_dir, tmp_path, monkeypatch):
        """A failed astrometry.net solve must not crash calibration. The solve
        is faked to fail, so the test needs no key or network (#176)."""
        attempts = []
        monkeypatch.setattr(swa, "_api_key", lambda: "key")
        monkeypatch.setattr(
            swa, "upload_and_solve", lambda path, key, **_: attempts.append(path)
        )
        darks, flats = cm.find_files(fake_data_dir)
        sciences = cm.find_science_files(fake_data_dir, "TOI00663.02")
        cm.calibrate_band(
            darks["gp"], flats["gp"], sciences["gp"], tmp_path, "gp", solve_wcs=True
        )
        out_files = sorted(tmp_path.glob("*_calibrated.fits"))
        assert len(out_files) == len(sciences["gp"])
        assert attempts, "the failing solve was never tried"
        assert all("CTYPE1" not in fits.getheader(fp) for fp in out_files)

    @pytest.mark.parametrize("module,instrument", [(cm1, "muscat"), (cm, "muscat2")])
    def test_astrometry_net_only_updates_current_band(
        self, module, instrument, tmp_path, monkeypatch
    ):
        dark = tmp_path / f"{instrument}_dark.fits"
        flat = tmp_path / f"{instrument}_flat.fits"
        science = tmp_path / f"{instrument}_science.fits"
        for path, kind in ((dark, "DARK"), (flat, "FLAT"), (science, "OBJECT")):
            _fake_fits(path, kind)

        output_dir = tmp_path / instrument
        output_dir.mkdir()
        foreign = output_dir / "other_band_calibrated.fits"
        _fake_fits(foreign, "OBJECT")

        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        uploaded = []
        injected = []
        monkeypatch.setattr(swa, "_api_key", lambda: "key")
        monkeypatch.setattr(
            swa, "upload_and_solve", lambda path, key, **_: uploaded.append(path) or wcs
        )
        monkeypatch.setattr(swa, "validate_wcs", lambda value, name: True)
        monkeypatch.setattr(
            swa,
            "inject_wcs_into_file",
            lambda path, value: injected.append(path) or True,
        )

        module.calibrate_band(
            [str(dark)],
            [str(flat)],
            [str(science)],
            output_dir,
            "gp",
            solve_wcs="astrometry.net",
        )

        expected = output_dir / f"{science.stem}_calibrated.fits"
        assert uploaded == [expected]
        assert injected == [expected]
        assert foreign not in injected


# ---------- CLI argument parsing ----------


class TestCLI:
    def test_parse_args_minimal(self):
        args = cm.parse_args(["--data_dir", "/data", "--output_dir", "/out"])
        assert args.data_dir == Path("/data")
        assert args.output_dir == Path("/out")
        assert args.target is None
        assert args.verbose is False

    def test_parse_args_full(self):
        args = cm.parse_args(
            [
                "--data_dir",
                "/data/MuSCAT2/250310",
                "--target",
                "TOI00663.02",
                "--output_dir",
                "/tmp/out",
                "--verbose",
            ]
        )
        assert args.target == "TOI00663.02"
        assert args.verbose is True

    def test_parse_args_requires_data_dir(self):
        with pytest.raises(SystemExit):
            cm.parse_args(["--output_dir", "/out"])

    def test_solve_wcs_flag(self):
        args = cm.parse_args(["--data_dir", "/d", "--output_dir", "/o", "--solve-wcs"])
        assert args.solve_wcs == "twirl"

    def test_solve_wcs_defaults_to_none(self):
        args = cm.parse_args(["--data_dir", "/d", "--output_dir", "/o"])
        assert args.solve_wcs is None

    def test_solve_wcs_astrometry_net(self):
        args = cm.parse_args(
            ["--data_dir", "/d", "--output_dir", "/o", "--solve-wcs", "astrometry.net"]
        )
        assert args.solve_wcs == "astrometry.net"

    def test_fallback_calib_days_defaults_to_30(self):
        args = cm.parse_args(["--data_dir", "/d", "--output_dir", "/o"])
        assert args.fallback_calib_days == 30

    def test_fallback_calib_days_flag(self):
        args = cm.parse_args(
            ["--data_dir", "/d", "--output_dir", "/o", "--fallback-calib-days", "7"]
        )
        assert args.fallback_calib_days == 7

    def test_fallback_calib_days_can_be_disabled(self):
        args = cm.parse_args(
            ["--data_dir", "/d", "--output_dir", "/o", "--fallback-calib-days", "0"]
        )
        assert args.fallback_calib_days == 0

    def test_fallback_calib_days_rejects_negative(self):
        with pytest.raises(SystemExit):
            cm.parse_args(
                [
                    "--data_dir",
                    "/d",
                    "--output_dir",
                    "/o",
                    "--fallback-calib-days",
                    "-1",
                ]
            )

    def test_solve_wcs_main_flag(self, fake_data_dir, tmp_path):
        """End-to-end with --solve-wcs: WCS may fail on fake data but must not crash."""
        out_dir = tmp_path / "out"
        rc = cm.main(
            [
                "--data_dir",
                str(fake_data_dir),
                "--target",
                "TOI00663.02",
                "--output_dir",
                str(out_dir),
                "--solve-wcs",
            ]
        )
        assert rc == 0
        calibrated = sorted(out_dir.glob("*_calibrated.fits"))
        assert len(calibrated) > 0
        assert (out_dir / "master_dark.png").is_file()
        assert (out_dir / "master_flat.png").is_file()


# ---------- exposure-matched dark selection ----------


class TestExposureMatching:
    def test_read_exposures_from_headers(self, tmp_path):
        a = tmp_path / "MCT20_0001.fits"
        _fake_fits(a, "DARK", exptime=12.5)
        assert cm.read_exposures([str(a)])[str(a)] == pytest.approx(12.5)

    def test_group_by_exposure(self):
        groups = cm.group_by_exposure(["a", "b"], {"a": 12.5, "b": 20.0})
        assert groups[12.5] == ["a"] and groups[20.0] == ["b"]

    def test_selects_matching_subset(self, tmp_path):
        m = tmp_path / "MCT20_0001.fits"
        x = tmp_path / "MCT20_0002.fits"
        _fake_fits(m, "DARK", exptime=20.0)
        _fake_fits(x, "DARK", exptime=12.5)
        darks, status = cm.select_darks_for_exposure([str(m), str(x)], 20.0)
        assert status == "matched" and darks == [str(m)]

    def test_no_match_falls_back_with_warning(self, tmp_path, caplog):
        d = tmp_path / "MCT20_0001.fits"
        _fake_fits(d, "DARK", exptime=12.5)
        with caplog.at_level("WARNING", logger="calibrate_muscat2"):
            darks, status = cm.select_darks_for_exposure([str(d)], 20.0)
        assert status == "no-match" and darks == [str(d)]
        assert any("no darks match" in r.message.lower() for r in caplog.records)

    def test_fixture_is_no_match_but_still_calibrates(self, fake_data_dir, tmp_path):
        """Fixture darks (12.5s) differ from science (20s): no-match fallback runs."""
        darks, flats = cm.find_files(fake_data_dir)
        sciences = cm.find_science_files(fake_data_dir, "TOI00663.02")
        _, status = cm.select_darks_for_exposure(darks["gp"], 20.0, "gp")
        assert status == "no-match"
        cm.calibrate_band(darks["gp"], flats["gp"], sciences["gp"], tmp_path, "gp")
        assert len(list(tmp_path.glob("*_calibrated.fits"))) == len(sciences["gp"])

    def test_mixed_exposure_calibrates_every_frame(self, tmp_path):
        """A target with both 10s and 5s science frames: all must be calibrated."""
        flat = tmp_path / "flat.fits"
        dark_10s = tmp_path / "dark_10s.fits"
        dark_5s = tmp_path / "dark_5s.fits"
        _fake_fits(flat, "FLAT", exptime=1.0)
        _fake_fits(dark_10s, "DARK", exptime=10.0)
        _fake_fits(dark_5s, "DARK", exptime=5.0)

        sci_10s = [tmp_path / f"sci10_{i}.fits" for i in range(3)]
        sci_5s = [tmp_path / f"sci5_{i}.fits" for i in range(2)]
        for fp in sci_10s:
            _fake_fits(fp, "KOI-3510", exptime=10.0)
        for fp in sci_5s:
            _fake_fits(fp, "KOI-3510", exptime=5.0)
        sciences = [str(fp) for fp in sci_10s + sci_5s]

        cm.calibrate_band(
            [str(dark_10s), str(dark_5s)], [str(flat)], sciences, tmp_path, "gp"
        )
        assert len(list(tmp_path.glob("*_calibrated.fits"))) == len(sciences)

    def test_mixed_exposure_matches_darks_per_group(self, tmp_path, monkeypatch):
        """Each exposure group must query darks for its own exposure, not just
        the first science frame's exposure."""
        flat = tmp_path / "flat.fits"
        dark_10s = tmp_path / "dark_10s.fits"
        dark_5s = tmp_path / "dark_5s.fits"
        _fake_fits(flat, "FLAT", exptime=1.0)
        _fake_fits(dark_10s, "DARK", exptime=10.0)
        _fake_fits(dark_5s, "DARK", exptime=5.0)

        sci_10s = tmp_path / "sci10.fits"
        sci_5s = tmp_path / "sci5.fits"
        _fake_fits(sci_10s, "KOI-3510", exptime=10.0)
        _fake_fits(sci_5s, "KOI-3510", exptime=5.0)

        queried_exposures = []
        real_select = cm.select_darks_for_exposure

        def spy_select(darks, science_exposure, band="?"):
            queried_exposures.append(science_exposure)
            return real_select(darks, science_exposure, band)

        monkeypatch.setattr(cm, "select_darks_for_exposure", spy_select)

        cm.calibrate_band(
            [str(dark_10s), str(dark_5s)],
            [str(flat)],
            [str(sci_10s), str(sci_5s)],
            tmp_path,
            "gp",
        )

        assert sorted(queried_exposures) == [5.0, 10.0]


# ---------- cross-night calibration fallback ----------


class TestCalibrationFallback:
    """Integration tests for calibrate_band's --fallback-calib-days wiring.

    Builds a two-night layout (target night + a nearby night with usable
    darks) under an obslog root, monkeypatching ``utils.OBSLOG_ROOT`` so
    ``find_frames_in_other_nights`` can resolve it without touching real data.
    """

    def _write_source_night(self, data_root, obslog_root, night, exptime):
        source_dir = data_root / night
        source_dir.mkdir(parents=True)
        dark = source_dir / f"MCT21_{night}0001.fits"
        _fake_fits(dark, "DARK", exptime=exptime, filter_value="r")
        obslog_dir = obslog_root / "muscat2" / night
        obslog_dir.mkdir(parents=True)
        (obslog_dir / f"obslog-muscat2-{night}-ccd1.csv").write_text(
            f"FRAME,OBJECT,EXPTIME (s),FILTER\n{dark.stem},DARK,{exptime},r\n"
        )
        return dark

    def test_borrows_missing_darks_when_enabled(self, tmp_path, monkeypatch):
        obslog_root = tmp_path / "obslog"
        monkeypatch.setattr(utils, "OBSLOG_ROOT", str(obslog_root))
        data_root = tmp_path / "data" / "muscat2"
        target_dir = data_root / "260804"
        target_dir.mkdir(parents=True)
        self._write_source_night(data_root, obslog_root, "260818", exptime=10.0)

        flat = target_dir / "flat.fits"
        sci = target_dir / "sci.fits"
        _fake_fits(flat, "FLAT", exptime=1.0, filter_value="r")
        _fake_fits(sci, "KOI-3510", exptime=10.0, filter_value="r")

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        md, mf = cm.calibrate_band(
            [],  # no local darks
            [str(flat)],
            [str(sci)],
            out_dir,
            "rp",
            data_dir=target_dir,
            fallback_calib_days=30,
        )
        assert md is not None and mf is not None
        assert len(list(out_dir.glob("*_calibrated.fits"))) == 1

    def test_explicitly_disabled_still_skips_band(self, tmp_path, monkeypatch):
        obslog_root = tmp_path / "obslog"
        monkeypatch.setattr(utils, "OBSLOG_ROOT", str(obslog_root))
        data_root = tmp_path / "data" / "muscat2"
        target_dir = data_root / "260804"
        target_dir.mkdir(parents=True)
        self._write_source_night(data_root, obslog_root, "260818", exptime=10.0)

        flat = target_dir / "flat.fits"
        sci = target_dir / "sci.fits"
        _fake_fits(flat, "FLAT", exptime=1.0, filter_value="r")
        _fake_fits(sci, "KOI-3510", exptime=10.0, filter_value="r")

        out_dir = tmp_path / "out"
        md, mf = cm.calibrate_band(
            [],
            [str(flat)],
            [str(sci)],
            out_dir,
            "rp",
            data_dir=target_dir,
            fallback_calib_days=0,  # explicitly disabled
        )
        assert md is None and mf is None
        assert len(list(out_dir.glob("*_calibrated.fits"))) == 0

    def test_enabled_by_default_borrows_missing_darks(self, tmp_path, monkeypatch):
        """``fallback_calib_days`` now defaults to 30 (not 0): the borrow this
        module exists for should fire without the caller opting in."""
        obslog_root = tmp_path / "obslog"
        monkeypatch.setattr(utils, "OBSLOG_ROOT", str(obslog_root))
        data_root = tmp_path / "data" / "muscat2"
        target_dir = data_root / "260804"
        target_dir.mkdir(parents=True)
        self._write_source_night(data_root, obslog_root, "260818", exptime=10.0)

        flat = target_dir / "flat.fits"
        sci = target_dir / "sci.fits"
        _fake_fits(flat, "FLAT", exptime=1.0, filter_value="r")
        _fake_fits(sci, "KOI-3510", exptime=10.0, filter_value="r")

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        md, mf = cm.calibrate_band(
            [],  # no local darks
            [str(flat)],
            [str(sci)],
            out_dir,
            "rp",
            data_dir=target_dir,
            # fallback_calib_days omitted -> now defaults to 30, so this
            # should borrow from the 14-day-away night above without opt-in.
        )
        assert md is not None and mf is not None
        assert len(list(out_dir.glob("*_calibrated.fits"))) == 1

    def test_prefers_borrowed_exposure_match_over_local_mismatch(
        self, tmp_path, monkeypatch
    ):
        """Local darks exist but at the wrong exposure; an exposure-matched
        night should be preferred over the local mismatched-dark fallback."""
        obslog_root = tmp_path / "obslog"
        monkeypatch.setattr(utils, "OBSLOG_ROOT", str(obslog_root))
        data_root = tmp_path / "data" / "muscat2"
        target_dir = data_root / "260804"
        target_dir.mkdir(parents=True)
        matched_dark = self._write_source_night(
            data_root, obslog_root, "260818", exptime=10.0
        )

        flat = target_dir / "flat.fits"
        sci = target_dir / "sci.fits"
        local_dark = target_dir / "local_dark.fits"
        _fake_fits(flat, "FLAT", exptime=1.0, filter_value="r")
        _fake_fits(sci, "KOI-3510", exptime=10.0, filter_value="r")
        _fake_fits(local_dark, "DARK", exptime=4.7, filter_value="r")  # mismatched

        borrowed_calls = []
        real_find = cm.find_frames_in_other_nights

        def spy_find(*args, **kwargs):
            result = real_find(*args, **kwargs)
            borrowed_calls.append((kwargs.get("exposure"), result))
            return result

        monkeypatch.setattr(cm, "find_frames_in_other_nights", spy_find)

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        md, mf = cm.calibrate_band(
            [str(local_dark)],
            [str(flat)],
            [str(sci)],
            out_dir,
            "rp",
            data_dir=target_dir,
            fallback_calib_days=30,
        )
        assert len(list(out_dir.glob("*_calibrated.fits"))) == 1
        assert (10.0, ([str(matched_dark)], "260818")) in borrowed_calls

    def test_borrows_missing_flats_when_enabled(self, tmp_path, monkeypatch):
        obslog_root = tmp_path / "obslog"
        monkeypatch.setattr(utils, "OBSLOG_ROOT", str(obslog_root))
        data_root = tmp_path / "data" / "muscat2"
        target_dir = data_root / "260804"
        target_dir.mkdir(parents=True)

        source_dir = data_root / "260818"
        source_dir.mkdir(parents=True)
        flat = source_dir / "MCT21_2608180002.fits"
        _fake_fits(flat, "FLAT", exptime=3.0, filter_value="r")
        obslog_dir = obslog_root / "muscat2" / "260818"
        obslog_dir.mkdir(parents=True)
        (obslog_dir / "obslog-muscat2-260818-ccd1.csv").write_text(
            "FRAME,OBJECT,EXPTIME (s),FILTER\nMCT21_2608180002,FLAT,3.0,r\n"
        )

        dark = target_dir / "dark.fits"
        sci = target_dir / "sci.fits"
        _fake_fits(dark, "DARK", exptime=10.0, filter_value="r")
        _fake_fits(sci, "KOI-3510", exptime=10.0, filter_value="r")

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        md, mf = cm.calibrate_band(
            [str(dark)],
            [],  # no local flats
            [str(sci)],
            out_dir,
            "rp",
            data_dir=target_dir,
            fallback_calib_days=30,
        )
        assert md is not None and mf is not None
        assert len(list(out_dir.glob("*_calibrated.fits"))) == 1


# ---------- main ----------


class TestMain:
    def test_missing_data_dir_returns_1(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        rc = cm.main(
            [
                "--data_dir",
                str(tmp_path / "nonexistent"),
                "--output_dir",
                str(tmp_path / "out"),
            ]
        )
        assert rc == 1

    def test_end_to_end(self, fake_data_dir, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        out_dir = tmp_path / "out"
        rc = cm.main(
            [
                "--data_dir",
                str(fake_data_dir),
                "--target",
                "TOI00663.02",
                "--output_dir",
                str(out_dir),
                "--verbose",
            ]
        )
        assert rc == 0
        calibrated = sorted(out_dir.glob("*_calibrated.fits"))
        assert len(calibrated) > 0
        assert (out_dir / "master_dark.png").is_file()
        assert (out_dir / "master_flat.png").is_file()

    def test_bands_limits_calibrated_ccds(self, tmp_path, monkeypatch):
        (tmp_path / "MCT20_0001.fits").touch()
        calls = []
        empty_frames = {band: [] for band in cm.BAND_ORDER}

        monkeypatch.setattr(
            cm,
            "find_frames",
            lambda data_dir, target: (empty_frames, empty_frames, empty_frames),
        )
        monkeypatch.setattr(cm, "save_master_plots", lambda frames, output_dir: None)

        def fake_calibrate_band(darks, flats, sciences, output_dir, band, **kwargs):
            calls.append(band)
            return np.zeros((1, 1)), np.ones((1, 1))

        monkeypatch.setattr(cm, "calibrate_band", fake_calibrate_band)

        rc = cm.main(
            [
                "--data_dir",
                str(tmp_path),
                "--target",
                "TOI00663.02",
                "--output_dir",
                str(tmp_path / "out"),
                "--bands",
                "zs",
            ]
        )

        assert rc == 0
        assert calls == ["zs"]

    def test_main_without_target(self, fake_data_dir, tmp_path):
        out_dir = tmp_path / "out"
        rc = cm.main(
            [
                "--data_dir",
                str(fake_data_dir),
                "--output_dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        assert len(list(out_dir.glob("*.fits"))) == 0
        # master plots are only written when master frames actually exist
        assert not (out_dir / "master_dark.png").is_file()
        assert not (out_dir / "master_flat.png").is_file()
