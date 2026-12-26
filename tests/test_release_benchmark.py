"""Release benchmark harness on synthetic light curves (no raw data needed)."""

import json
import stat
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from prose.scripts import release_benchmark as rb

REPO_DATASETS = Path(__file__).resolve().parents[1] / "benchmarks/datasets.yaml"


def _curve(n=200, flux_offset=0.0, bjd_offset_s=0.0, seed=1):
    rng = np.random.default_rng(seed)
    gjd = 2460000.5 + np.arange(n) * 60 / 86400
    return pd.DataFrame(
        {
            "BJD_TDB": gjd + 0.003 + bjd_offset_s / 86400,
            "Flux": 1 + 1e-3 * rng.standard_normal(n) + flux_offset,
            "Err": np.full(n, 1e-3),
            "Peak(e-)": np.full(n, 1e4),
            "GJD_UTC": gjd,
        }
    )


VALID = {
    "name": "a",
    "kind": "fixed",
    "data_dir": "/data/X",
    "target_name": "T",
    "target_coord": "10.0 -20.0",
    "bands": ["gp"],
    "args": ["--cID", 1],
}


def _entry(**changes):
    """VALID with fields replaced; a value of None removes the field."""
    entry = {**VALID, **changes}
    return {key: value for key, value in entry.items() if value is not None}


def _write(tmp_path, *entries):
    path = tmp_path / "datasets.yaml"
    path.write_text(yaml.safe_dump({"datasets": list(entries)}))
    return path


# --------------------------------------------------------------- datasets


def test_repository_datasets_load_and_cover_both_kinds():
    datasets = rb.load_datasets(REPO_DATASETS)
    assert {d.kind for d in datasets} == {"fixed", "auto"}
    assert len({d.name for d in datasets}) == len(datasets)


def test_load_datasets_reads_fields(tmp_path):
    (dataset,) = rb.load_datasets(_write(tmp_path, VALID))
    assert dataset.bands == ("gp",)
    assert dataset.args == ("--cID", "1")
    assert dataset.calib_cache is None


@pytest.mark.parametrize(
    "entries, message",
    [
        ((), "no 'datasets' list"),
        (("gp",), "must be a mapping"),
        ((_entry(kind="other"),), "kind must be"),
        ((_entry(bands=None),), "missing"),
        ((_entry(bands=[]),), "must not be empty"),
        ((_entry(target_coord=10.0),), "target_coord must be"),
        ((VALID, VALID), "duplicate"),
    ],
)
def test_load_datasets_rejects_invalid_entries(tmp_path, entries, message):
    with pytest.raises(ValueError, match=message):
        rb.load_datasets(_write(tmp_path, *entries))


def test_select_datasets_filters_and_rejects_unknown_names(tmp_path):
    datasets = rb.load_datasets(REPO_DATASETS)
    assert all(d.kind == "fixed" for d in rb.select_datasets(datasets, kind="fixed"))
    name = datasets[0].name
    assert [d.name for d in rb.select_datasets(datasets, only=[name])] == [name]
    with pytest.raises(SystemExit):
        rb.select_datasets(datasets, only=["nope"])


# ---------------------------------------------------------------- command


def test_negative_declination_is_not_read_as_a_flag():
    assert rb.coord_args("252.2 -44.2") == ["252.2", " -44.2"]
    assert rb.coord_args("252.2 44.2") == ["252.2", "44.2"]


def test_build_command_passes_dataset_args_and_private_calibration(tmp_path):
    (dataset,) = rb.load_datasets(_write(tmp_path, _entry(calib_cache="/c")))
    command = rb.build_command("/py", dataset, tmp_path, workers=3)
    assert command[:4] == ["/py", "-I", "-m", "prose.scripts.run_photometry"]
    assert command[command.index("--cID") + 1] == "1"
    assert command[command.index("--workers") + 1] == "3"
    assert command[command.index("--calib_dir") + 1] == str(tmp_path / "calibrated")
    assert command[command.index("--plots") + 1] == "none"


# ---------------------------------------------------------- fixed compare


def test_identical_fixed_curves_pass():
    assert rb.compare_fixed(_curve(), _curve()) == []


def test_legacy_peak_radius_column_can_move_to_band_metadata():
    assert rb.compare_fixed(_curve().assign(**{"PeakRadius(pix)": 5}), _curve()) == []


def test_fixed_compare_matches_frames_by_time_not_row():
    baseline = _curve()
    candidate = baseline.drop(index=[5]).sample(frac=1, random_state=0)
    candidate = candidate.sort_values("GJD_UTC").reset_index(drop=True)
    assert rb.compare_fixed(baseline, candidate) == []


def test_fixed_compare_fails_on_a_flux_change():
    (failure,) = rb.compare_fixed(_curve(), _curve(flux_offset=2e-3))
    assert "flux differs" in failure


def test_fixed_compare_allows_epoch_bjd_shift_but_not_more():
    assert rb.compare_fixed(_curve(), _curve(bjd_offset_s=0.01)) == []
    (failure,) = rb.compare_fixed(_curve(), _curve(bjd_offset_s=0.2))
    assert "BJD_TDB" in failure


def test_fixed_compare_fails_on_frame_loss_and_removed_columns():
    failures = rb.compare_fixed(_curve(), _curve().iloc[:150].drop(columns="Peak(e-)"))
    assert any("frames 200 -> 150" in f for f in failures)
    assert any("columns removed" in f for f in failures)


def test_fixed_compare_fails_on_unmatched_and_invalid_frames():
    candidate = _curve()
    candidate.loc[3, "GJD_UTC"] += 30 / 86400
    candidate.loc[7, "Err"] = 0
    failures = rb.compare_fixed(_curve(), candidate)
    assert any("no baseline counterpart" in f for f in failures)
    assert any("non-positive errors" in f for f in failures)


# ------------------------------------------------------------ auto review


def _summary(frames=200, ptp=1000.0, binned=300.0):
    return {"frames": frames, "ptp_ppm": ptp, "binned_ppm": binned}


def test_review_flags_noisier_or_missing_bands_only():
    assert rb.review_flags(_summary(), _summary(ptp=1100)) == []
    assert rb.review_flags(_summary(), _summary(binned=413)) == [
        "binned_ppm 300 -> 413"
    ]
    assert rb.review_flags(_summary(), None) == ["candidate produced no light curve"]
    assert rb.review_flags(None, _summary()) == []
    assert rb.review_flags(_summary(), _summary(frames=150)) == ["frames 200 -> 150"]


def test_binned_scatter_averages_ten_minute_bins():
    time_days = np.arange(600) * 10 / 86400  # 10-s cadence, 100 min
    flux = np.where(np.arange(600) < 300, 1.0, 1.01)
    assert rb.binned_scatter(time_days, flux) == pytest.approx(0.005, rel=0.05)
    assert np.isnan(rb.binned_scatter(time_days[:2], flux[:2]))


# ---------------------------------------------------------------- outputs


def _write_outputs(directory, band="gp", curve=None, radii=(8.0, 10.0), aperture=1):
    directory.mkdir(parents=True, exist_ok=True)
    (curve if curve is not None else _curve()).to_csv(
        directory / f"T_inst_{band}_200101.csv", index=False
    )
    pd.DataFrame({"x": [1]}).to_csv(
        directory / f"T_inst_{band}_200101_nearby_stars.csv"
    )
    np.savez(
        directory / "T_inst_200101.npz",
        **{
            f"{band}__aper_radii": np.array(radii),
            f"{band}__aperture": np.array(aperture),
            f"{band}__comparisons": np.array([2, 0]),
        },
    )


def test_band_outputs_reads_curve_and_selected_aperture(tmp_path):
    _write_outputs(tmp_path)
    curve, meta = rb.band_outputs(tmp_path, "gp")
    assert len(curve) == 200
    assert meta == {"aperture_pix": 10.0, "comparisons": [2, 0]}
    assert rb.band_outputs(tmp_path, "rp") == (None, {})


def test_evaluate_fails_fixed_band_when_target_was_not_located(tmp_path):
    (dataset,) = rb.load_datasets(_write(tmp_path, VALID))
    runs = {}
    for label in ("baseline", "candidate"):
        _write_outputs(tmp_path / label)
        log = "Target not found in detected sources" if label == "candidate" else ""
        runs[label] = rb.RunResult(tmp_path / label, 0, 1.0, log)
    (result,) = rb.evaluate(dataset, runs)
    assert result.failures == ("candidate log: 'Target not found'",)


def test_evaluate_reports_added_columns_and_nonzero_exit(tmp_path):
    (dataset,) = rb.load_datasets(_write(tmp_path, _entry(kind="auto")))
    _write_outputs(tmp_path / "baseline")
    _write_outputs(tmp_path / "candidate", curve=_curve().assign(New=1.0))
    runs = {
        "baseline": rb.RunResult(tmp_path / "baseline", 0, 1.0, ""),
        "candidate": rb.RunResult(tmp_path / "candidate", 3, 2.0, ""),
    }
    (result,) = rb.evaluate(dataset, runs)
    assert result.failures == () and result.flags == ()
    assert result.notes == ("candidate exit 3", "new columns: ['New']")
    report = rb.render_report([result], "/b", "/c", skipped=("gone",))
    assert "| a | auto | gp | 200 → 200 | 10.00 → 10.00 | (2, 0) → (2, 0) |" in report
    assert "Skipped (raw data not found): gone" in report


# ------------------------------------------------------------------- main

FAKE_ENGINE = """#!{python}
import sys
from pathlib import Path
import numpy as np
argv = sys.argv
supports_utc_option = Path(argv[0]).name == "candidate.py"
if "--help" in argv:
    print("--include_gjd_utc" if supports_utc_option else "legacy CLI")
    sys.exit(0)
assert ("--include_gjd_utc" in argv) == supports_utc_option
out = Path(argv[argv.index("--results_dir") + 1])
assert argv[argv.index("--target_coord") + 2] == " -20.0"
n = 100
gjd = 2460000.5 + np.arange(n) * 60 / 86400
flux = 1 + 1e-3 * np.sin(np.arange(n)) + {offset}
rows = ["BJD_TDB,Flux,Err,GJD_UTC"] + [
    f"{{g + 0.003!r}},{{f!r}},0.001,{{g!r}}" for g, f in zip(gjd, flux)
]
(out / "T_x_gp_200101.csv").write_text("\\n".join(rows) + "\\n")
print("HOME", __import__("os").environ["HOME"])
"""


def _fake_engine(path, offset):
    path.write_text(FAKE_ENGINE.format(python=sys.executable, offset=offset))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.mark.parametrize("offset, code", [(0.0, 0), (5e-3, 1)])
def test_main_runs_both_installs_and_exits_on_fixed_failure(tmp_path, offset, code):
    data = tmp_path / "raw"
    data.mkdir()
    datasets = _write(tmp_path, _entry(data_dir=str(data)), _entry(name="missing"))
    baseline = _fake_engine(tmp_path / "baseline.py", 0.0)
    candidate = _fake_engine(tmp_path / "candidate.py", offset)
    telescopes = tmp_path / "telescopes"
    telescopes.mkdir()
    (telescopes / "muscat2_g.telescope").write_text("name: muscat2_g\n")
    out = tmp_path / "out"
    argv = ["--baseline", baseline, "--candidate", candidate,
            "--datasets", str(datasets), "--out", str(out),
            "--telescopes", str(telescopes)]  # fmt: skip
    assert rb.main(argv) == code
    report = (out / "report.md").read_text()
    assert "Skipped (raw data not found): missing" in report
    (record,) = json.loads((out / "report.json").read_text())
    assert bool(record["failures"]) == bool(code)
    log = (out / "a" / "candidate" / "run.log").read_text()
    assert f"HOME {out / 'a' / 'candidate' / 'home'}" in log
    for label in ("baseline", "candidate"):
        prose_home = out / "a" / label / "home" / ".prose"
        assert (prose_home / "muscat2_g.telescope").read_text() == "name: muscat2_g\n"


def test_repository_telescope_files_cover_every_instrument():
    names = {p.name for p in rb.telescope_files(REPO_DATASETS.parents[1] / "data")}
    for instrument in ("muscat_g", "muscat2_g", "muscat3_gp", "muscat4_gp",
                       "sinistro", "sbig", "qhy600"):  # fmt: skip
        assert f"{instrument}.telescope" in names


def test_main_refuses_a_directory_without_telescope_files(tmp_path):
    datasets = _write(tmp_path, VALID)
    argv = ["--baseline", sys.executable, "--candidate", sys.executable,
            "--datasets", str(datasets), "--out", str(tmp_path / "out"),
            "--telescopes", str(tmp_path)]  # fmt: skip
    with pytest.raises(ValueError, match="no \\*.telescope files"):
        rb.main(argv)
    assert not (tmp_path / "out").exists()


def _cone_frame():
    return pd.DataFrame(
        {"designation": ["Gaia DR2 1"], "source_id": [1], "ra": [10.0],
         "dec": [20.0], "pmra": [1.0], "pmdec": [-1.0],
         "phot_g_mean_mag": [12.0], "ref_epoch": [2017.5]}
    )  # fmt: skip


def test_private_home_seeds_the_gaia_cone_cache(tmp_path, monkeypatch):
    import gzip

    from astropy.coordinates import SkyCoord

    from prose import gaia_cache, utils

    packed = tmp_path / "cones" / "ra10.00000_dec+20.00000_gaiadr4_r15.0am.csv.gz"
    packed.parent.mkdir()
    with gzip.open(packed, "wt") as handle:
        _cone_frame().to_csv(handle, index=False)
    home = rb._private_home(
        tmp_path / "run", tmp_path / "seed", [], rb.gaia_cone_files(packed.parent)
    )
    monkeypatch.setattr(utils, "CACHE_DIR", home / ".cache" / "prose_photometry")
    rows = gaia_cache.cached_gaia_cone(SkyCoord(10.0, 20.0, unit="deg"), 13.0)
    pd.testing.assert_frame_equal(rows, _cone_frame())


def test_gaia_cone_files_rejects_names_the_cache_ignores(tmp_path):
    (tmp_path / "v1298tau.csv.gz").write_bytes(b"")
    with pytest.raises(ValueError, match="not named like a Gaia cone"):
        rb.gaia_cone_files(tmp_path)


def test_gaia_cone_files_of_a_missing_directory_is_empty(tmp_path):
    assert rb.gaia_cone_files(tmp_path / "absent") == []


# Frame diagonals measured on the benchmark nights' frames.
FRAME_DIAGONAL_ARCMIN = {"muscat": 8.6, "muscat2": 10.6, "muscat3": 13.0,
                         "muscat4": 13.0, "sinistro": 37.6, "sbig": 35.5,
                         "qhy600": 41.9}  # fmt: skip


def test_every_benchmark_target_has_a_committed_gaia_cone(tmp_path):
    """Each dataset's target lies inside a committed cone covering its frame
    diagonal (MuSCAT 8.6 arcmin, MuSCAT2 10.6, MuSCAT3/4 up to 13.0, SBIG
    35.5, Sinistro 37.6, QHY600 41.9), so the pipeline's requests are served
    without querying Gaia."""
    from astropy.coordinates import SkyCoord

    from prose import gaia_cache

    home = rb._private_home(
        tmp_path, tmp_path / "seed", [], rb.gaia_cone_files(rb.GAIA_CONES_DIR)
    )
    cones = gaia_cache.list_cones(
        home / ".cache" / "prose_photometry" / gaia_cache.GAIA_CONE_SUBDIR
    )
    assert cones
    for dataset in rb.load_datasets(REPO_DATASETS):
        ra, dec = map(float, dataset.target_coord.split())
        target = SkyCoord(ra, dec, unit="deg")
        instrument = dataset.name.split("_")[1]
        diagonal = FRAME_DIAGONAL_ARCMIN[instrument]
        assert any(c.covers(target, diagonal) for c in cones), dataset.name


@pytest.mark.parametrize("baseline_has_frames", [False, True])
def test_fixed_reports_only_discrepant_candidate_frames(baseline_has_frames):
    old = _curve()
    new = old.copy()
    new["Frame"] = [f"f{i}.fits" for i in range(len(new))]
    if baseline_has_frames:
        old["Frame"] = new["Frame"]
    new.loc[2, "Flux"] -= 0.003
    (failure,) = rb.compare_fixed(old, new)
    assert "f2.fits -0.003000" in failure
    assert "f1.fits" not in failure


def test_repository_fixed_datasets_pin_aperture_annulus_and_comparisons():
    """A fixed dataset must not depend on selection, or it cannot fail fairly."""
    fixed = [d for d in rb.load_datasets(REPO_DATASETS) if d.kind == "fixed"]
    for dataset in fixed:
        for option in ("--aper_radii", "--annulus", "--aper_unit", "--cID"):
            assert option in dataset.args, (dataset.name, option)
        radii = dataset.args[dataset.args.index("--aper_radii") + 1].split(",")
        assert radii[0] == radii[1], dataset.name
        if len(dataset.bands) > 1:
            # Each band numbers its own stars (V1298 Tau 231021: the target is
            # star 3 in gp but 2 in ip), so --cID only names the same stars in
            # every band when given in one reference band's numbering.
            assert "--ref_band" in dataset.args, dataset.name
            ref_band = dataset.args[dataset.args.index("--ref_band") + 1]
            assert ref_band in dataset.bands, dataset.name
    instruments = {d.name.split("_")[1] for d in fixed}
    assert {"muscat2", "muscat3", "sinistro"} <= instruments
    assert any(len(d.bands) > 1 for d in fixed)


# --------------------------------------------------------- known transits

TRANSIT = {
    "t0_bjd": 2460000.5,
    "period_days": 3.0,
    "duration_hours": 2.0,
    "depth": 0.01,
    "source": "test ephemeris",
}


def _transit_curve(depth=0.01, shift_min=0.0, hours=6.0, noise=5e-4, seed=2):
    """A night centred on a transit of TRANSIT's ephemeris (epoch 1)."""
    rng = np.random.default_rng(seed)
    tc = TRANSIT["t0_bjd"] + TRANSIT["period_days"] + shift_min / 1440
    t = tc + np.arange(-hours / 2, hours / 2, 2 / 60) / 24
    half = TRANSIT["duration_hours"] / 48
    # Trapezoid with 15-minute ingress and egress.
    ramp = 15 / 1440
    shape = np.clip((half - np.abs(t - tc)) / ramp, 0, 1)
    flux = (1 + 2e-3 * (t - tc)) * (1 - depth * shape)
    flux = flux + noise * rng.standard_normal(len(t))
    return pd.DataFrame({"BJD_TDB": t, "Flux": flux, "Err": noise, "GJD_UTC": t})


def test_load_datasets_reads_a_known_transit(tmp_path):
    (dataset,) = rb.load_datasets(_write(tmp_path, _entry(transit=TRANSIT)))
    assert dataset.transit == rb.Transit(2460000.5, 3.0, 2.0, 0.01, "test ephemeris")
    (plain,) = rb.load_datasets(_write(tmp_path, VALID))
    assert plain.transit is None


@pytest.mark.parametrize(
    "change, message",
    [
        ({"depth": 1.5}, "depth must be between 0 and 1"),
        ({"period_days": 0}, "period_days must be positive"),
        ({"duration_hours": "long"}, "duration_hours must be a number"),
        ({"source": ""}, "source must name"),
        ({"t0_bjd": None}, "transit missing"),
        ({"t0_bjd": float("nan")}, "t0_bjd must be finite"),
        ({"period_days": float("inf")}, "period_days must be finite"),
        ({"duration_hours": float("nan")}, "duration_hours must be finite"),
        ({"depth": float("nan")}, "depth must be finite"),
    ],
)
def test_load_datasets_rejects_invalid_transits(tmp_path, change, message):
    transit = {k: v for k, v in {**TRANSIT, **change}.items() if v is not None}
    with pytest.raises(ValueError, match=message):
        rb.load_datasets(_write(tmp_path, _entry(transit=transit)))


def test_transit_fit_recovers_depth_and_mid_time():
    transit = rb.Transit(**TRANSIT)
    fit = rb.transit_fit(_transit_curve(shift_min=4.0), transit)
    assert fit["depth"] == pytest.approx(0.01, rel=0.05)
    assert fit["offset_min"] == pytest.approx(4.0, abs=1.0)


def test_transit_fit_needs_both_sides_of_the_transit():
    transit = rb.Transit(**TRANSIT)
    curve = _transit_curve()
    tc = TRANSIT["t0_bjd"] + TRANSIT["period_days"]
    assert rb.transit_fit(curve[curve.BJD_TDB < tc + 0.5 / 24], transit) is None
    assert rb.transit_fit(curve[curve.BJD_TDB > tc - 0.5 / 24], transit) is None


def test_transit_fit_accepts_a_baseline_shorter_than_the_search_window():
    # 2 h transit with 25 min of baseline on each side: fully covered, even
    # though the mid-time search reaches 30 min.
    transit = rb.Transit(**TRANSIT)
    curve = _transit_curve(shift_min=3.0, hours=2 + 50 / 60)
    fit = rb.transit_fit(curve, transit)
    assert fit is not None
    assert fit["depth"] == pytest.approx(0.01, rel=0.1)
    assert fit["offset_min"] == pytest.approx(3.0, abs=1.0)


def test_transit_fit_reports_an_unconstrained_mid_time_without_contacts():
    # Only the baselines and the central half are observed: every shift fits
    # alike, so the mid-time must not be reported as the first search step.
    transit = rb.Transit(**TRANSIT)
    curve = _transit_curve(shift_min=5.0)
    tc = TRANSIT["t0_bjd"] + TRANSIT["period_days"]
    half_min = TRANSIT["duration_hours"] * 30
    from_contact = np.abs(np.abs(curve.BJD_TDB - tc) * 1440 - half_min)
    fit = rb.transit_fit(curve[from_contact > 35], transit)
    assert fit["offset_min"] is None
    assert fit["depth"] == pytest.approx(0.01, rel=0.1)
    assert rb.transit_flags(fit, transit) == [
        "transit mid-time not constrained: no frames in ingress or egress"
    ]


@pytest.mark.parametrize(
    "depth, shift_min, flag",
    [
        (0.01, 0.0, None),
        (0.005, 0.0, "transit depth"),
        (0.01, 25.0, "transit mid-time"),
    ],
)
def test_transit_flags(depth, shift_min, flag):
    fit = rb.transit_fit(_transit_curve(depth, shift_min), rb.Transit(**TRANSIT))
    flags = rb.transit_flags(fit, rb.Transit(**TRANSIT))
    if flag is None:
        assert flags == []
    else:
        (message,) = flags
        assert message.startswith(flag)


def test_transit_flags_when_the_transit_is_not_covered():
    assert rb.transit_flags(None, rb.Transit(**TRANSIT)) == [
        "transit not covered by the light curve"
    ]


def test_evaluate_and_report_score_a_known_transit(tmp_path):
    (dataset,) = rb.load_datasets(
        _write(tmp_path, _entry(kind="auto", transit=TRANSIT))
    )
    _write_outputs(tmp_path / "baseline", curve=_transit_curve())
    _write_outputs(tmp_path / "candidate", curve=_transit_curve(depth=0.005))
    runs = {
        label: rb.RunResult(tmp_path / label, 0, 1.0, "")
        for label in ("baseline", "candidate")
    }
    (result,) = rb.evaluate(dataset, runs)
    assert result.baseline["transit_depth"] == pytest.approx(0.01, rel=0.05)
    assert [f.split(" ")[:2] for f in result.flags] == [["transit", "depth"]]
    report = rb.render_report([result], "/b", "/c")
    assert "## Known transits" in report
    assert "| a | gp | 1.000% (test ephemeris) |" in report


def test_fixed_band_with_a_wrong_transit_is_flagged_not_failed(tmp_path):
    (dataset,) = rb.load_datasets(_write(tmp_path, _entry(transit=TRANSIT)))
    curve = _transit_curve(depth=0.005)
    _write_outputs(tmp_path / "baseline", curve=curve)
    _write_outputs(tmp_path / "candidate", curve=curve)
    runs = {
        label: rb.RunResult(tmp_path / label, 0, 1.0, "")
        for label in ("baseline", "candidate")
    }
    (result,) = rb.evaluate(dataset, runs)
    assert result.failures == ()
    assert result.flags and result.flags[0].startswith("transit depth")


def test_repository_transits_are_covered_by_their_nights():
    for dataset in rb.load_datasets(REPO_DATASETS):
        if dataset.transit is None:
            continue
        assert dataset.kind == "auto", dataset.name
        assert 0 < dataset.transit.depth < 0.2, dataset.name


def test_repository_datasets_cover_every_shipped_instrument():
    """Each instrument with a telescope file in data/ has a dataset."""
    names = {d.name.split("_")[1] for d in rb.load_datasets(REPO_DATASETS)}
    assert {"muscat", "muscat2", "muscat3", "muscat4", "sinistro", "sbig",
            "qhy600"} <= names  # fmt: skip
