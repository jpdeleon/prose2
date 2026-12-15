"""Score paired reductions at identical times and report lost pairs explicitly."""

from pathlib import Path
import argparse
import json
import warnings
import numpy as np
import pandas as pd
from prose.fluxes import auto_diff_1d
from scene import DEPTH, endpoints

RELEASES = ("3.10.0", "3.11.0")
ANCHOR = 12
FROZEN_METHOD = "production_flat_frozen"


def depth_interval(flux, phase, times):
    """Within-visit diagnostic with eight fixed time blocks and all sign patterns."""
    X = np.column_stack((np.ones(len(phase)), -phase))
    pinv = np.linalg.pinv(X)
    beta = pinv @ flux
    residual = (flux - X @ beta) / np.sqrt(1 - np.sum(X * pinv.T, axis=1))
    block = np.minimum((8 * (times - times.min()) / np.ptp(times)).astype(int), 7)
    contributions = np.array(
        [pinv[:, block == i] @ residual[block == i] for i in np.unique(block)]
    )
    signs = (
        2
        * (
            (
                np.arange(2 ** len(contributions))[:, None]
                >> np.arange(len(contributions))
            )
            & 1
        )
        - 1
    )
    fits = beta + signs @ contributions
    return np.quantile(fits[:, 1] / fits[:, 0], [0.025, 0.975])


def enough(good, phase):
    """Require 90% of the exposures, four fully in event and eight outside it."""
    g = phase[good]
    return bool(
        good.sum() >= 0.9 * len(good)
        and (g > 0.99).sum() >= 4
        and (g < 0.01).sum() >= 8
    )


def frozen_curves(flat, transit, target, constants):
    """Learn the ensemble on the flat twin and reuse its flux scale in both arms."""
    training = flat[np.isfinite(flat[:, target])]
    curves = np.full((2, len(flat)), np.nan)
    if len(training) < 2 or training[:, target].mean() <= 0:
        return curves, []
    candidates = training[:, constants]
    usable = np.all(np.isfinite(candidates) & (candidates > 0), axis=0)
    ids = constants[usable]
    if not len(ids):
        return curves, []
    try:
        with warnings.catch_warnings():
            # Trial ensembles can leave an unused star without comparisons.
            warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
            warnings.filterwarnings("ignore", "Degrees of freedom <= 0", RuntimeWarning)
            _, weights, _ = auto_diff_1d(training[:, np.r_[target, ids]].T, i=0)
    except ValueError:
        return curves, []
    weights = weights[1:]
    selected = np.isfinite(weights) & (weights > 0)
    if not selected.any():
        return curves, []
    ids, weights = ids[selected], weights[selected]
    weights = weights / weights.sum()
    means = training[:, ids].mean(axis=0)
    coefficients = weights / means

    for arm, curve in zip((flat, transit), curves):
        comparisons = arm[:, ids]
        denominator = comparisons @ coefficients
        good = (
            np.isfinite(arm[:, target])
            & np.all(np.isfinite(comparisons) & (comparisons > 0), axis=1)
            & np.isfinite(denominator)
            & (denominator > 0)
        )
        np.divide(arm[:, target], denominator, out=curve, where=good)
    ensemble = [
        {"cell": int(i), "weight": float(w), "flat_mean": float(m)}
        for i, w, m in zip(ids, weights, means)
    ]
    return curves, ensemble


def score_frozen(folder, arms, target, levels, phase):
    """Compare the frozen ensemble with the fixed anchor on identical exposures."""
    constants = np.flatnonzero(levels == 0)
    fitted = {}
    anchor = {}
    alone = {}
    for release in RELEASES:
        flat, transit = (arms[release, arm][:, :, 0] for arm in ("flat", "transit"))
        fitted[release] = frozen_curves(flat, transit, target, constants)
        anchor[release] = []
        for arm in (flat, transit):
            values = arm[:, ANCHOR]
            valid = np.isfinite(values) & (values > 0)
            anchor[release].append(
                np.divide(
                    arm[:, target], values, out=np.full(len(phase), np.nan), where=valid
                )
            )
        alone[release] = np.all(
            np.isfinite([*fitted[release][0], *anchor[release]]), axis=0
        )

    good = np.logical_and.reduce(list(alone.values()))
    output = []
    for release in RELEASES:
        curves, ensemble = fitted[release]
        row = dict(
            visit=folder.name,
            release=release,
            cell=target,
            sn=int(levels[target]),
            method=FROZEN_METHOD,
            matched=int(good.sum()),
            total=len(phase),
            release_matched=int(alone[release].sum()),
            release_usable=enough(alone[release], phase),
            comparisons=len(ensemble),
            ensemble=json.dumps(ensemble),
        )
        if enough(good, phase):
            row["flat"], row["paired"], row["depth_error"] = endpoints(
                curves[0][good], curves[1][good], phase[good]
            )
            f, t = anchor[release]
            row["anchor_flat"], row["anchor_paired"], row["anchor_depth_error"] = (
                endpoints(f[good], t[good], phase[good])
            )
        output.append(row)
    return output


def score_visit(folder):
    truth = np.load(folder / "truth.npz")
    phases, levels = truth["phase"], truth["level"]
    n, stars = phases.shape
    blank_path = folder / "blank.npy"
    blank = np.load(blank_path) if blank_path.exists() else None
    arms = {}
    for release in RELEASES:
        for name in ("flat", "transit"):
            path = folder / release / name
            values = np.full((n, stars, 7), np.nan)
            if (path / "status.txt").is_file() and (
                path / "status.txt"
            ).read_text() == "0":
                for f in path.glob("gp-*.npz"):
                    i = int(f.stem.split("-")[-1])
                    with np.load(f) as a:
                        values[i, :, :5] = np.column_stack(
                            (a["flux"][:, 0], a["oracle"], a["error_px"])
                        )
                        values[i, :, 6] = a["error"][:, 0]
            if blank is not None:
                values[:, :, 5] = values[:, :, 1] - blank
            arms[release, name] = values
    output = []
    for c in np.flatnonzero(levels):
        phase = phases[:, c]
        for method, col in (
            ("production", 0),
            ("exact", 1),
            ("exact_plane", 2),
            ("exact_all", 1),
            ("exact_minus_blank", 5),
        ):
            if col == 5 and blank is None:
                continue
            # Count each release alone before intersecting, or its losses are hidden.
            alone = {release: np.ones(n, bool) for release in RELEASES}
            for (release, _), v in arms.items():
                alone[release] &= np.isfinite(v[:, c, col]) & (v[:, ANCHOR, col] > 0)
                if method != "exact_all":
                    alone[release] &= np.isfinite(v[:, c, 0]) & (v[:, ANCHOR, 0] > 0)
            good = np.logical_and.reduce(list(alone.values()))
            for release in RELEASES:
                f, t = (arms[release, arm][good] for arm in ("flat", "transit"))
                # All releases and arms use one comparison and common surviving exposures.
                g = phase[good]
                row = {
                    "visit": folder.name,
                    "release": release,
                    "cell": c,
                    "sn": int(levels[c]),
                    "method": method,
                    "matched": int(good.sum()),
                    "total": n,
                    "release_matched": int(alone[release].sum()),
                    "release_usable": enough(alone[release], phase),
                }
                if enough(good, phase):
                    flat, trans = (
                        f[:, c, col] / f[:, ANCHOR, col],
                        t[:, c, col] / t[:, ANCHOR, col],
                    )
                    row["flat"], row["paired"], row["depth_error"] = endpoints(
                        flat, trans, g
                    )
                    lo, hi = depth_interval(trans, g, truth["jd"][good])
                    row.update(
                        depth95_lo=lo,
                        depth95_hi=hi,
                        depth95_covers_truth=float(lo <= DEPTH <= hi),
                    )
                    base = np.mean(trans[g == 0])
                    residual = trans / base - (1 - DEPTH * g)
                    # The plane and blank-subtracted controls have no matching error model.
                    coverage = np.nan
                    if col in (0, 1):
                        err_col = 6 if col == 0 else 3
                        err = np.hypot(
                            t[:, c, err_col], abs(trans) * t[:, ANCHOR, err_col]
                        ) / (t[:, ANCHOR, col] * base)
                        finite = np.isfinite(err) & (err > 0)
                        if finite.any():
                            coverage = np.mean(abs(residual[finite]) <= err[finite])
                    centering = t[:, c, 4]
                    measured = centering[np.isfinite(centering)]
                    row.update(
                        med_abs=np.median(abs(residual)),
                        p95_abs=np.quantile(abs(residual), 0.95),
                        coverage_1sigma=coverage,
                        median_sn=np.median(t[:, c, 1] / t[:, c, 3]),
                        center_px=np.median(measured) if measured.size else np.nan,
                    )
                output.append(row)
        output.extend(score_frozen(folder, arms, c, levels, phase))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    rows = []
    for folder in sorted(a.directory.glob("*/truth.npz")):
        rows += score_visit(folder.parent)
    pd.DataFrame(rows).to_csv(a.output, index=False)
