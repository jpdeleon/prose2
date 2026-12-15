"""Score paired reductions at identical times and report lost pairs explicitly."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scene import DEPTH, endpoints

RELEASES = ("3.10.0", "3.11.0")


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
                alone[release] &= np.isfinite(v[:, c, col]) & (v[:, 12, col] > 0)
                if method != "exact_all":
                    alone[release] &= np.isfinite(v[:, c, 0]) & (v[:, 12, 0] > 0)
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
                        f[:, c, col] / f[:, 12, col],
                        t[:, c, col] / t[:, 12, col],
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
                            t[:, c, err_col], abs(trans) * t[:, 12, err_col]
                        ) / (t[:, 12, col] * base)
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
