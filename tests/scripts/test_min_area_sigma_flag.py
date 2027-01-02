"""run_photometry --min_area_sigma: parsing and wiring to every detection (#86)."""

import ast
import inspect
from pathlib import Path

import pytest

from prose.blocks import PointSourceDetection
from prose.scripts import run_photometry as rp

BASE_ARGS = ["--target_name", "T1", "--data_dir", ".", "--results_dir", "."]
SOURCE = Path(inspect.getsourcefile(rp)).read_text()


def _detection_blocks(sequence):
    return [b for b in sequence.blocks if isinstance(b, PointSourceDetection)]


def test_compact_cut_is_disabled_by_default():
    assert rp.parse_args(BASE_ARGS).min_area_sigma == 0.0
    (block,) = _detection_blocks(rp.reference_sequence())
    assert block.min_area_sigma == 0.0


@pytest.mark.parametrize("flag", ["--min_area_sigma", "--min-area-sigma"])
def test_accepts_a_nonnegative_value(flag):
    assert rp.parse_args(BASE_ARGS + [flag, "10"]).min_area_sigma == 10.0


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "abc"])
def test_rejects_invalid_values(value):
    with pytest.raises(SystemExit):
        rp.parse_args(BASE_ARGS + ["--min_area_sigma", value])


def test_reference_sequence_forwards_the_threshold():
    (block,) = _detection_blocks(rp.reference_sequence(min_area_sigma=10))
    assert block.min_area_sigma == 10


def test_frame_alignment_sequence_forwards_the_threshold():
    sequence = rp._frame_alignment_sequence(
        ccd_trim_size_yx=(0, 0),
        max_num_stars=20,
        min_star_separation=10,
        min_area=20,
        bad_pixel_map=None,
        min_area_sigma=10,
    )
    (block,) = _detection_blocks(sequence)
    assert block.min_area_sigma == 10


def _params(node):
    return {a.arg for a in node.args.args + node.args.kwonlyargs}


def test_every_function_taking_min_area_takes_min_area_sigma():
    # Detection settings travel together: a helper that forwards min_area
    # must also forward min_area_sigma, or the flag silently stops applying.
    tree = ast.parse(SOURCE)
    missing = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and "min_area" in _params(node)
        and "min_area_sigma" not in _params(node)
    ]
    assert missing == []


def test_every_call_passing_min_area_passes_min_area_sigma():
    tree = ast.parse(SOURCE)
    missing = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and "min_area" in {kw.arg for kw in node.keywords}
        and "min_area_sigma" not in {kw.arg for kw in node.keywords}
    ]
    assert missing == []


def _image_with_rejections(rejected):
    return type("Img", (), {"computed": {"compact_rejected": rejected}})()


def test_reference_rejections_logged_at_info(caplog):
    caplog.set_level("INFO", logger="prose_run_photometry")
    image = _image_with_rejections(
        [{"x": 3704.5, "y": 1073.9, "peak": 39680.0, "area": 23.0}]
    )
    rp._log_compact_rejections(image, 10, "zs reference")
    assert "[zs reference] min_area_sigma=10 removed 1 detection(s)" in caplog.text
    assert "(3704, 1074) peak=39680 area=23" in caplog.text


def test_no_reference_rejections_logs_nothing(caplog):
    caplog.set_level("INFO", logger="prose_run_photometry")
    rp._log_compact_rejections(_image_with_rejections([]), 10, "zs reference")
    assert "min_area_sigma" not in caplog.text


def test_build_reference_logs_reference_rejections():
    assert "_log_compact_rejections(" in inspect.getsource(rp.build_reference)
