"""Run under one isolated release interpreter. Capture its per-star fixed photometry."""

import argparse
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.stats import sigma_clip
from astropy.utils import iers
from photutils.aperture import CircularAperture, CircularAnnulus
from scipy.spatial.distance import cdist
import json

from prose import blocks
from prose.scripts import run_photometry as rp

MATCH_RADIUS = 8


def match_reference_sources(expected, coords):
    """Identify each planted source once on the release's reference frame."""
    ids = np.full(len(expected), -1, dtype=int)
    if len(coords):
        distance = cdist(expected, coords)
        distance[~np.isfinite(distance)] = np.inf
        nearest = np.argmin(distance, axis=1)
        matched = distance[np.arange(len(ids)), nearest] < MATCH_RADIUS
        ids[matched] = nearest[matched]
    return ids


def fixed_measurements(image, expected, ids, getters):
    """Read the release's flux and error for the same source in every frame."""
    coords = image.sources.coords
    error_px = np.full(len(ids), np.nan)
    present = (ids >= 0) & (ids < len(coords))
    error_px[present] = np.linalg.norm(coords[ids[present]] - expected[present], axis=1)
    usable = error_px < MATCH_RADIUS
    net = getters["_fluxes"](image) - (
        getters["_areas"](image) * getters["_bkg"](image)[:, None]
    )
    uncertainty = getters["_errors"](image)
    flux = np.full((len(ids), net.shape[1]), np.nan)
    error = np.full_like(flux, np.nan)
    flux[usable] = net[ids[usable]]
    error[usable] = uncertainty[ids[usable]]
    return flux, error, error_px


def controls(data, xy, radius):
    aperture = CircularAperture(xy, radius)
    gross = aperture.do_photometry(data)[0]
    rows = []
    for (x, y), s, mask in zip(
        xy, gross, CircularAnnulus(xy, radius + 6, radius + 14).to_mask(method="center")
    ):
        ys, xs = mask.bbox.get_overlap_slices(data.shape)[0]
        patchdata = data[ys, xs]
        yy, xx = np.mgrid[ys, xs]
        used = mask.data.astype(bool)
        vals = patchdata[used].astype(float)
        keep = ~sigma_clip(vals, sigma=3).mask
        basis = np.column_stack((np.ones(len(vals)), (xx[used] - x), (yy[used] - y)))
        plane = np.linalg.lstsq(basis[keep], vals[keep], rcond=None)[0][0]
        sky = np.median(vals[keep])
        net = s - aperture.area * sky
        var = max(net, 0) + np.var(vals[keep], ddof=1) * aperture.area * (
            1 + np.pi * aperture.area / (2 * sum(keep))
        )
        rows.append((net, s - aperture.area * plane, np.sqrt(var)))
    return np.array(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("arm", choices=["flat", "transit"])
    p.add_argument("release")
    p.add_argument("--auto", action="store_true")
    a = p.parse_args()
    assert version("prose") == a.release
    folder = a.folder.resolve()
    inputs = folder / (("auto-" if a.auto else "") + a.arm)
    out = folder / (a.release + ("-auto" if a.auto else "")) / a.arm
    out.mkdir(parents=True, exist_ok=True)
    truth = np.load(folder / "truth.npz")
    radius = float(truth["radius"])
    xy = truth["xy"]
    photometry_sequence = rp.photometry_sequence

    def with_capture(ref, *args, **kwargs):
        sequence = photometry_sequence(ref, *args, **kwargs)
        if a.auto:
            return sequence
        ref_path = Path(ref.metadata["path"])
        ref_index = int(ref_path.stem.split("-")[-1])
        ids = match_reference_sources(xy[ref_index], ref.sources.coords)
        getters = sequence.data[0].getters

        def capture_oracle(im):
            path = Path(im.metadata["path"])
            frame = int(path.stem.split("-")[-1])
            im.set("accuracy_oracle", controls(im.data, xy[frame], radius))

        def capture(im):
            path = Path(im.metadata["path"])
            frame = int(path.stem.split("-")[-1])
            flux, error, error_px = fixed_measurements(im, xy[frame], ids, getters)
            np.savez(
                out / f"{path.stem}.npz",
                flux=flux,
                error=error,
                error_px=error_px,
                oracle=im.accuracy_oracle,
                ids=ids,
                radii=im.aperture["radii"],
            )

        # Compute the oracle before the worker deletes the pixels. Keep the
        # production getters in the parent, where GetFluxes normally runs.
        blocks_before_delete = sequence.blocks[:-1]
        delete = sequence.blocks[-1]
        sequence.blocks = [
            *blocks_before_delete,
            blocks.Apply(capture_oracle, name="capture_oracle"),
            delete,
        ]
        sequence.data.blocks = [
            *sequence.data.blocks,
            blocks.Apply(capture, name="capture_fixed_measurements"),
        ]
        return sequence

    iers.conf.auto_download = False
    args = [
        "--target_name",
        "SIM-TARGET",
        "--target_coord",
        "150",
        "20",
        "--data_dir",
        str(inputs),
        "--results_dir",
        str(out),
        "--bands",
        "gp",
        "--workers",
        "1",
        "--plots",
        "none",
        "--min_star_area",
        "5",
        "--max_num_stars",
        "50",
        "--overwrite",
    ]
    if not a.auto:
        args += [
            "--aper_radii",
            f"{radius},{radius},1",
            "--annulus",
            f"{radius + 6},{radius + 14}",
            "--aper_unit",
            "pix",
        ]
    with (
        patch.object(rp, "photometry_sequence", with_capture),
        patch.multiple(
            rp,
            _gaia_catalog_df=lambda *args: None,
            _gaia_field_coords=lambda *args: None,
            resolve_target_at_epoch=lambda coord, _: coord,
            gaia_query=lambda *a, **k: None,
        ),
    ):
        status = rp.main(args)
        if status != 0:
            return status
        if a.auto:
            record = json.loads((out / "band_outcomes.json").read_text())["bands"]["gp"]
            if record.get("identification_method") != "wcs_match":
                raise ValueError(f"automatic target not WCS-matched: {record}")
        elif not any(out.glob("gp-*.npz")):
            raise ValueError("fixed photometry captured no exposures")
        return status


if __name__ == "__main__":
    raise SystemExit(main())
