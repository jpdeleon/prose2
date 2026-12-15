"""Differential photometry on raw fluxes, with whichever prose is importable.

Runs unchanged under upstream prose and prose2, and takes the raw fluxes of
either reduction, so extraction and differential photometry can be crossed
(2 x 2). It follows the upstream tutorial: ``sigma_clipping_data(bkg=3)`` then
``autodiff()``, which picks the comparison weights and the aperture.

Neither ``autodiff`` accepts NaNs, so both get the same preparation first:
apertures in which the target is non-finite in more than
``MAX_TARGET_BAD_FRACTION`` of the frames are dropped (e.g. large apertures
reaching a masked column); among the rest, a comparison candidate with any
non-finite flux or error is excluded, then the frames where the target is
non-finite are dropped. Upstream never writes NaN fluxes (its calibration
turns bad pixels into -1), so this only changes prose2 runs.

Usage: ``python diffphot.py RAW_NPZ TRUTH_NPZ OUT_NPZ``
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np

MATCH_RADIUS_PIX = 3.0
MAX_TARGET_BAD_FRACTION = 0.1


def match_truth(ref_coords: np.ndarray, star_xy: np.ndarray) -> np.ndarray:
    """Detected-source index of each true star, or -1 when none is close."""
    distance = np.linalg.norm(ref_coords[None, :, :] - star_xy[:, None, :], axis=-1)
    nearest = np.argmin(distance, axis=1)
    return np.where(distance.min(axis=1) < MATCH_RADIUS_PIX, nearest, -1)


def prepare(raw: dict, target: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Apertures, stars and frames kept, and the target's kept-star index."""
    finite = np.isfinite(raw["fluxes"]) & np.isfinite(raw["errors"])
    apertures = (1 - finite[:, target, :].mean(-1)) <= MAX_TARGET_BAD_FRACTION
    if not np.any(apertures):
        raise ValueError("the target is non-finite in every aperture")
    finite = finite[apertures]
    stars = np.all(finite, axis=(0, 2))
    stars[target] = True
    frames = np.all(finite[:, target, :], axis=0)
    return apertures, stars, frames, int(np.sum(stars[:target]))


def run(raw_path: Path, truth_path: Path) -> dict:
    import prose
    from prose import Fluxes

    raw = dict(np.load(raw_path))
    truth = np.load(truth_path)
    matched = match_truth(raw["ref_coords"], truth["star_xy"])
    target = int(matched[0])
    if target < 0:
        raise ValueError("target not detected in the reference frame")
    apertures, stars, frames, kept_target = prepare(raw, target)
    raw_apertures = raw["apertures"][frames][:, apertures]  # (time, aperture)

    fluxes = Fluxes(
        time=raw["time"][frames],
        fluxes=raw["fluxes"][apertures][:, stars][..., frames],
        errors=raw["errors"][apertures][:, stars][..., frames],
        data={
            "bkg": raw["bkg"][frames],  # mean annulus level per frame
            "frame_index": raw["frame_index"][frames].astype(float),
        },
        apertures=raw_apertures,
        target=kept_target,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clipped = fluxes.sigma_clipping_data(bkg=3)
        diff = clipped.autodiff()

    star_ids = np.flatnonzero(stars)  # detected index of each kept star
    weights = np.zeros(len(raw["ref_coords"]))
    weights[star_ids] = np.asarray(diff.weights, float).reshape(-1, len(star_ids))[
        diff.aperture
    ]
    return dict(
        prose_file=prose.__file__,
        time=np.asarray(diff.time, float),
        frame_index=np.asarray(diff.data["frame_index"]).astype(int),
        flux=np.asarray(diff.flux, float),
        error=np.asarray(diff.error, float),
        aperture=int(np.flatnonzero(apertures)[diff.aperture]),
        aperture_radius=float(np.median(raw_apertures[:, diff.aperture])),
        n_apertures_kept=int(apertures.sum()),
        weights=weights,
        matched=matched,
        n_stars_kept=int(stars.sum()),
        n_frames_prepared=int(frames.sum()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        result = run(args.raw, args.truth)
        np.savez(args.out, **{k: v for k, v in result.items() if k != "prose_file"})
        status = {"ok": True, "prose_file": result["prose_file"]}
    except Exception as exc:  # recorded as a result, not hidden
        status = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    args.out.with_suffix(".json").write_text(json.dumps(status, indent=1))
    print(json.dumps({k: v for k, v in status.items() if k != "traceback"}))
    sys.exit(0 if status["ok"] else 1)


if __name__ == "__main__":
    main()
