"""Score the upstream-vs-prose2 differential light curves against the truth.

Reads ``RUNS/diff/<extraction>_<engine>/<night>.npz`` (written by
``diffphot.py``) and each night's ``truth.npz``/``truth.json``. Writes
``metrics.csv``, ``summary.md`` and figures into ``OUT``.

Usage: ``uv run python analyze.py DATA RUNS OUT``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COMBOS = ("up_up", "up_p2", "p2_up", "p2_p2")  # extraction_engine
LABELS = {
    "up_up": "upstream",
    "up_p2": "upstream extraction + prose2 diff",
    "p2_up": "prose2 extraction + upstream diff",
    "p2_p2": "prose2",
}
COLORS = {
    "up_up": "#c0392b",
    "up_p2": "#e59866",
    "p2_up": "#85c1e9",
    "p2_p2": "#1f4e79",
}
BIN_SECONDS = 20 * 60
VARIABLE_STAR = 1  # truth index of the comparison made variable
MAD_TO_SIGMA = 1.4826
CLIP_SIGMA = 5.0
CLIP_ITERATIONS = 10


def _normalise(flux, error, in_transit):
    oot = ~in_transit
    scale = np.median(flux[oot]) if oot.any() else np.median(flux)
    return flux / scale, error / scale


def _robust_sigma(x):
    return MAD_TO_SIGMA * np.median(np.abs(x - np.median(x)))


def _fit_depth(flux, box):
    """Least squares ``flux = a * (1 - depth * box)`` with 5-sigma clipping.

    Returns depth, its 1-sigma, the residuals of every frame and the mask of
    frames kept by the clipping (robust sigma, iterated to convergence).
    """
    design = np.column_stack([np.ones_like(flux), box.astype(float)])
    keep = np.ones(len(flux), bool)
    for _ in range(CLIP_ITERATIONS):
        coef, *_ = np.linalg.lstsq(design[keep], flux[keep], rcond=None)
        resid = flux - design @ coef
        new_keep = np.abs(resid) < CLIP_SIGMA * _robust_sigma(resid[keep])
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    sigma = np.std(resid[keep], ddof=2)
    cov = sigma**2 * np.linalg.inv(design[keep].T @ design[keep])
    a, b = coef
    depth = -b / a
    depth_err = np.sqrt(cov[1, 1] / a**2 + b**2 * cov[0, 0] / a**4)
    return depth, depth_err, resid, keep


def _binned_rms(resid, time, start):
    # Round to milliseconds so float JD precision does not move an exposure
    # at a bin boundary into the preceding bin.
    elapsed_seconds = np.round((time - start) * 86400, decimals=3)
    _, bins, counts = np.unique(
        np.floor(elapsed_seconds / BIN_SECONDS),
        return_inverse=True,
        return_counts=True,
    )
    return (
        np.std(np.bincount(bins, weights=resid) / counts) if counts.size > 2 else np.nan
    )


def score(night_dir: Path, result: Path) -> dict:
    truth = np.load(night_dir / "truth.npz")
    meta = json.loads((night_dir / "truth.json").read_text())
    status = json.loads(result.with_suffix(".json").read_text())
    row = {"night": night_dir.name, "scenario": meta["scenario"], "seed": meta["seed"]}
    if not status["ok"]:
        return {**row, "ok": False, "error": status["error"]}
    if not result.is_file():
        return {**row, "ok": False, "error": "missing differential fluxes"}
    r = np.load(result)
    frame_index = r["frame_index"]
    box = truth["in_transit"][frame_index]
    start_jd = truth["start_jd"]
    flux, error = _normalise(r["flux"], r["error"], box)
    try:
        depth, depth_err, resid, keep = _fit_depth(flux, box)
    except np.linalg.LinAlgError:
        n_in, n_out = int(box.sum()), int((~box).sum())
        return {
            **row,
            "ok": False,
            "error": f"depth fit failed: {n_in} in-transit, {n_out} out frames",
        }
    weights = r["weights"]
    var_id = r["matched"][VARIABLE_STAR]
    var_weight = (
        weights[var_id] / weights.sum() if var_id >= 0 and weights.sum() > 0 else 0.0
    )
    return {
        **row,
        "ok": True,
        "n_frames": len(flux),
        "n_total": len(truth["in_transit"]),
        "depth_ppt": 1e3 * depth,
        "depth_err_ppt": 1e3 * depth_err,
        "depth_bias_ppt": 1e3 * (depth - meta["depth"]),
        "rms_ppt": 1e3 * np.std(resid),
        "rms_robust_ppt": 1e3 * _robust_sigma(resid),
        "n_outliers": int(np.sum(~keep)),
        "rms_binned_ppt": 1e3
        * _binned_rms(resid[keep], start_jd[frame_index[keep]], start_jd[0]),
        "median_error_ppt": 1e3 * np.median(error),
        "error_ratio": _robust_sigma(resid) / np.median(error),
        "aperture_px": float(r["aperture_radius"]),
        "n_comparisons": int(np.sum(weights > 0)),
        "variable_weight": float(var_weight),
    }


def collect(data: Path, runs: Path) -> pd.DataFrame:
    rows = []
    for night_dir in sorted(p for p in data.iterdir() if p.is_dir()):
        for combo in COMBOS:
            result = runs / "diff" / combo / f"{night_dir.name}.npz"
            if not result.with_suffix(".json").exists():
                extraction = combo.split("_")[0]
                status = runs / extraction / night_dir.name / "status.json"
                error = (
                    json.loads(status.read_text()).get("error", "no raw fluxes")
                    if status.exists()
                    else "not run"
                )
                rows.append(
                    {
                        "night": night_dir.name,
                        "scenario": night_dir.name.rsplit("_s", 1)[0],
                        "combo": combo,
                        "ok": False,
                        "error": error,
                    }
                )
                continue
            rows.append({**score(night_dir, result), "combo": combo})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df.ok]
    g = ok.groupby(["scenario", "combo"])
    out = pd.DataFrame(
        {
            "runs_ok": df.groupby(["scenario", "combo"]).ok.sum(),
            "runs": df.groupby(["scenario", "combo"]).ok.size(),
            "frames_kept": g.n_frames.mean(),
            "depth_bias_ppt": g.depth_bias_ppt.mean(),
            "depth_abs_err_ppt": g.depth_bias_ppt.apply(lambda x: np.mean(np.abs(x))),
            "depth_sigma_ppt": g.depth_err_ppt.mean(),
            "rms_ppt": g.rms_ppt.mean(),
            "rms_robust_ppt": g.rms_robust_ppt.mean(),
            "outliers": g.n_outliers.mean(),
            "rms_20min_ppt": g.rms_binned_ppt.mean(),
            "error_ratio": g.error_ratio.mean(),
            "aperture_px": g.aperture_px.mean(),
            "variable_weight": g.variable_weight.mean(),
        }
    )
    return out.reset_index()


def plot_examples(data: Path, runs: Path, out: Path, seed: int) -> None:
    scenarios = sorted(
        {p.name.rsplit("_s", 1)[0] for p in data.iterdir() if p.is_dir()}
    )
    fig, axes = plt.subplots(
        len(scenarios), 1, figsize=(9, 2.3 * len(scenarios)), sharex=True
    )
    for ax, scenario in zip(np.atleast_1d(axes), scenarios):
        night = data / f"{scenario}_s{seed}"
        truth = np.load(night / "truth.npz")
        depth = json.loads((night / "truth.json").read_text())["depth"]
        t0 = truth["start_jd"][0]
        model = 1 - depth * truth["in_transit"]
        ax.plot(24 * (truth["start_jd"] - t0), model, color="k", lw=1, label="injected")
        for k, combo in enumerate(("up_up", "p2_p2")):
            path = runs / "diff" / combo / f"{night.name}.npz"
            if not path.exists():
                continue
            r = np.load(path)
            box = truth["in_transit"][r["frame_index"]]
            flux, _ = _normalise(r["flux"], r["error"], box)
            ax.plot(
                24 * (r["time"] - t0),
                flux - 0.012 * k,
                ".",
                ms=3,
                color=COLORS[combo],
                label=LABELS[combo],
            )
            ax.plot(24 * (truth["start_jd"] - t0), model - 0.012 * k, color="k", lw=1)
        ax.set_title(f"{scenario} (seed {seed})", fontsize=9, loc="left")
        ax.set_ylabel("rel. flux")
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=3, loc="lower left")
    np.atleast_1d(axes)[-1].set_xlabel("hours since first frame")
    fig.tight_layout()
    fig.savefig(out / "example_lightcurves.png", dpi=130)
    plt.close(fig)


def plot_summary(summary: pd.DataFrame, out: Path) -> None:
    metrics = [
        ("depth_abs_err_ppt", "|depth error| [ppt]"),
        ("rms_robust_ppt", "robust rms per frame [ppt]"),
        ("rms_20min_ppt", "20-min binned rms, clipped [ppt]"),
        ("error_ratio", "robust scatter / reported error"),
        ("frames_kept", "frames kept (of 120)"),
    ]
    scenarios = list(dict.fromkeys(summary.scenario))
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 3.8))
    width = 0.2
    x = np.arange(len(scenarios))
    for ax, (key, label) in zip(axes, metrics):
        for k, combo in enumerate(COMBOS):
            sub = summary[summary.combo == combo].set_index("scenario")
            values = [sub[key].get(s, np.nan) for s in scenarios]
            ax.bar(
                x + (k - 1.5) * width,
                values,
                width,
                color=COLORS[combo],
                label=LABELS[combo],
            )
        ax.set_xticks(x, scenarios, rotation=30, ha="right", fontsize=8)
        ax.set_title(label, fontsize=9)
        if key == "error_ratio":
            ax.axhline(1, color="k", lw=0.8, ls="--")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--example-seed", type=int, default=11)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = collect(args.data, args.runs)
    df.to_csv(args.out / "metrics.csv", index=False)
    summary = summarise(df)
    summary.to_csv(args.out / "summary.csv", index=False)
    (args.out / "summary.md").write_text(
        summary.to_markdown(index=False, floatfmt=".3g")
    )
    failures = df[~df.ok].reindex(columns=["night", "combo", "error"])
    if len(failures):
        (args.out / "failures.md").write_text(failures.to_markdown(index=False))
    plot_examples(args.data, args.runs, args.out, args.example_seed)
    plot_summary(summary, args.out)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    if len(failures):
        print("\nfailures:\n" + failures.to_string(index=False))


if __name__ == "__main__":
    main()
