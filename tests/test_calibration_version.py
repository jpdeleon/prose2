"""Calibrated frames made by an older calibration must not be reused (#150)."""

import logging

import numpy as np
import pytest
from astropy.io import fits

from prose import FITSImage
from prose.scripts import calibrate_muscat, calibrate_muscat2
from prose.scripts.calibration_fallback import (
    CALIBRATION_VERSION,
    CALIBRATION_VERSION_KEY,
    count_outdated_calibrated_frames,
)


def _write_calibrated(calib_dir, stem, version=None):
    hdu = fits.PrimaryHDU(np.zeros((4, 4), dtype="float32"))
    if version is not None:
        hdu.header[CALIBRATION_VERSION_KEY] = version
    hdu.writeto(calib_dir / f"{stem}_calibrated.fits")


def _raw(stems):
    return [f"/raw/night/{stem}.fits" for stem in stems]


def test_frames_without_a_version_are_outdated(tmp_path):
    _write_calibrated(tmp_path, "MCT20_1")

    assert count_outdated_calibrated_frames(tmp_path, _raw(["MCT20_1"])) == 1


def test_current_frames_are_not_outdated(tmp_path):
    _write_calibrated(tmp_path, "MCT20_1", CALIBRATION_VERSION)

    assert count_outdated_calibrated_frames(tmp_path, _raw(["MCT20_1"])) == 0


def test_interrupted_recalibration_is_detected(tmp_path):
    _write_calibrated(tmp_path, "MCT20_1", CALIBRATION_VERSION)
    _write_calibrated(tmp_path, "MCT20_2", CALIBRATION_VERSION - 1)

    raw = _raw(["MCT20_1", "MCT20_2"])
    assert count_outdated_calibrated_frames(tmp_path, raw) == 1


def test_other_targets_in_the_same_folder_are_ignored(tmp_path):
    _write_calibrated(tmp_path, "MCT20_1", CALIBRATION_VERSION)
    _write_calibrated(tmp_path, "MCT20_9")

    assert count_outdated_calibrated_frames(tmp_path, _raw(["MCT20_1"])) == 0


def test_missing_frames_are_not_counted(tmp_path):
    assert count_outdated_calibrated_frames(tmp_path, _raw(["MCT20_1"])) == 0


@pytest.mark.parametrize("module", [calibrate_muscat, calibrate_muscat2])
def test_calibrated_frames_record_the_version(tmp_path, module):
    raw = tmp_path / "frame_1.fits"
    fits.PrimaryHDU(np.ones((4, 4), dtype="float32")).writeto(raw)

    module.SaveCalibratedFITS(tmp_path).run(FITSImage(raw))

    header = fits.getheader(tmp_path / "frame_1_calibrated.fits")
    assert header[CALIBRATION_VERSION_KEY] == CALIBRATION_VERSION


@pytest.mark.parametrize("module", [calibrate_muscat, calibrate_muscat2])
def test_negative_sky_warning_reaches_the_calibration_log(tmp_path, module):
    """run_photometry forwards only the calibration module's logger to the log."""
    frames = {}
    for name, level, exposure in (
        ("dark", 900, 8),
        ("flat", 30900, 8),
        ("sci", 100, 8),
    ):
        hdu = fits.PrimaryHDU(np.full((8, 8), level, dtype="float32"))
        hdu.header["EXPTIME"] = exposure
        frames[name] = tmp_path / f"{name}_1.fits"
        hdu.writeto(frames[name])
    log_path = tmp_path / "target.log"
    handler = logging.FileHandler(log_path)
    module.logger.addHandler(handler)
    try:
        module.calibrate_band(
            [str(frames["dark"])],
            [str(frames["flat"])],
            [str(frames["sci"])],
            tmp_path,
            "rp",
        )
    finally:
        module.logger.removeHandler(handler)
        handler.close()

    assert "negative sky" in log_path.read_text()
