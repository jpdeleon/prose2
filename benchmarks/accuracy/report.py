"""Summarize paired depth recovery by visit, stratum and observing mode."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from auto_score import auto_scores
from score import FROZEN_METHOD, score_visit
from plan import METRICS

HERE = Path(__file__).parent
PRIMARY = {
    "MuSCAT3-240331-gp": "MuSCAT3-compact-g",
    "MuSCAT3-241120-gp": "MuSCAT3-ring-g",
}


def classify(means, required, margin=0.001):
    # One value per independent night, each computed using the whole time series.
    if not np.isfinite(required) or len(means) < max(3, required):
        return "inconclusive", None
    rng = np.random.default_rng(140)
    draws = np.concatenate(
        [
            means[rng.integers(len(means), size=(20, len(means)))].mean(axis=1)
            for _ in range(500)
        ]
    )
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    if np.any((lo > margin) | (hi < -margin)):
        return "biased", (lo, hi)
    if np.all((lo > -margin) & (hi < margin)):
        return "equivalent", (lo, hi)
    return "inconclusive", (lo, hi)


def summarize(root, blended, dest):
    dest.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(HERE / "visits.csv")
    rows, automatic, coverage, pairs, frozen = [], [], [], [], []
    for v in manifest.itertuples():
        key = f"{v.instrument}-{v.date}-{v.band}"
        folder = root / key
        meta = {
            "visit": key,
            "inference": "held-out primary"
            if key in PRIMARY
            else (
                "planning"
                if v.split in ("pilot", "replication")
                else "descriptive only"
            ),
            "split": v.split,
            "instrument": v.instrument,
            "target": v.target,
            "band": v.band,
        }
        if not (folder / "truth.npz").is_file():
            reason = folder / "qualification.txt"
            coverage.append(
                dict(
                    meta,
                    qualification=reason.read_text() if reason.exists() else "missing",
                )
            )
            continue
        z = np.load(folder / "truth.npz")
        template = z["template"]
        meta.update(
            radius=z["radius"].item(),
            core_peak=template[25:28, 25:28].mean() / template.max(),
            hours=np.ptp(z["jd"]) * 24,
            exptime_min=min(z["exptime"]),
            exptime_max=max(z["exptime"]),
            guides=len(z["guides"]),
            guide_relative_mad=np.median(z["guide_scatter"]),
            field_motion_px=np.linalg.norm(z["displacement"], axis=1).max(),
            fewest_tracking_stars=z["tracking_stars"].min(),
            untracked_exposures=(z["tracking_stars"] == 0).sum(),
        )
        blankpath = folder / "blank.npy"
        if blankpath.is_file():
            blank = np.load(blankpath)[:, z["level"] > 0]
            meta.update(
                blank_median_abs_e=np.median(abs(blank)),
                blank_max_abs_e=abs(blank).max(),
            )
        rows0 = score_visit(folder)
        for row in rows0:
            row.update(scene="observed_sky", split=v.split)
            (frozen if row["method"] == FROZEN_METHOD else pairs).append(row)
        if blended and (blended / key / "truth.npz").is_file():
            rows1 = score_visit(blended / key)
            for row in rows1:
                row.update(scene="added_neighbor", split=v.split)
                (frozen if row["method"] == FROZEN_METHOD else pairs).append(row)
        auto = auto_scores(folder)
        for row in auto:
            row["split"] = v.split
        automatic += auto
        fixed = sum(
            "depth_error" in row for row in rows0 if row["method"] == "production"
        )
        coverage.append(
            dict(
                meta,
                qualification="prepared",
                fixed_scored_of_36=fixed,
                auto_scored_of_2=sum("depth_error" in row for row in auto),
            )
        )
    df = pd.DataFrame(pairs)
    df.to_csv(dest / "pairs.csv", index=False, float_format="%.9g")
    grouped = df.groupby(["scene", "split", "visit", "release", "method", "sn"])
    visits = grouped[
        METRICS
        + [
            "med_abs",
            "p95_abs",
            "coverage_1sigma",
            "depth95_covers_truth",
            "median_sn",
            "center_px",
        ]
    ].mean()
    visits["scored"] = grouped.depth_error.count()
    visits["attempted"] = grouped.size()
    visits["release_usable"] = grouped.release_usable.sum()
    visits["release_exposures"] = grouped.release_matched.sum()
    visits = visits.reset_index()
    visits.to_csv(dest / "visit_results.csv", index=False, float_format="%.7g")
    frozen_pairs = pd.DataFrame(frozen)
    frozen_pairs.to_csv(dest / "frozen_pairs.csv", index=False, float_format="%.9g")
    frozen_metrics = METRICS + ["anchor_" + metric for metric in METRICS]
    for metric in frozen_metrics:
        if metric not in frozen_pairs:
            frozen_pairs[metric] = np.nan
    for metric in ("depth_error", "paired"):
        for prefix in ("", "anchor_"):
            column = prefix + "abs_" + metric
            frozen_pairs[column] = frozen_pairs[prefix + metric].abs()
            frozen_metrics.append(column)
    selected = frozen_pairs.groupby(["scene", "split", "visit", "release", "sn"])
    frozen_visits = selected[frozen_metrics + ["comparisons"]].mean()
    frozen_visits["scored"] = selected.depth_error.count()
    frozen_visits["attempted"] = selected.size()
    frozen_visits["release_usable"] = selected.release_usable.sum()
    frozen_visits["release_exposures"] = selected.release_matched.sum()
    frozen_visits.to_csv(dest / "frozen_visit_results.csv", float_format="%.7g")
    pd.DataFrame(automatic).to_csv(
        dest / "automatic.csv", index=False, float_format="%.7g"
    )
    pd.DataFrame(coverage).to_csv(
        dest / "coverage.csv", index=False, float_format="%.7g"
    )
    plan = pd.read_csv(HERE / "pilot_plan.csv")
    for cell in plan.itertuples():
        for version in ("3.10.0", "3.11.0"):
            q = visits[
                (visits.scene == "observed_sky")
                & (visits.method == "production")
                & (visits.split == "panel")
                & (visits.visit.map(PRIMARY) == cell.family)
                & (visits.sn == cell.input_sn)
                & (visits.release == version)
                & (visits.scored == cell.pairs_per_night)
            ]
            values = q[METRICS].to_numpy()
            verdict, intervals = classify(values, cell.projected_nights)
            row = dict(
                family=cell.family,
                input_sn=cell.input_sn,
                release=version,
                complete_heldout_nights=len(q),
                projected_nights=cell.projected_nights,
                verdict=verdict,
            )
            if intervals is not None:
                for metric, lower, upper in zip(METRICS, *intervals):
                    row[metric + "_lo"] = lower
                    row[metric + "_hi"] = upper
            rows.append(row)
    pd.DataFrame(rows).to_csv(dest / "decisions.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--blended", type=Path)
    a = p.parse_args()
    summarize(a.root, a.blended, a.destination)
