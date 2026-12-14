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
    original = blocks.Del.run

    def capture(self, im):
        path = Path(im.metadata["path"])
        if not a.auto and path.parent == inputs and "annulus" in im.computed:
            i = int(path.stem.split("-")[-1])
            expected = truth["xy"][i]
            coords = im.sources.coords
            distance = cdist(expected, coords)
            ids = np.argmin(distance, axis=1)
            error = distance[np.arange(len(ids)), ids]
            usable = error < 8
            # Keep unmatched sources explicitly missing in the production arm.
            flux = np.full((len(ids), len(im.aperture["radii"])), np.nan)
            raw = (
                im.aperture["fluxes"]
                - im.aperture["areas"] * im.annulus["median"][:, None]
            )
            flux[usable] = raw[ids[usable]]
            oracle = controls(im.data, expected, radius)
            check = (
                controls(im.data, coords[ids[usable]], radius)
                if usable.any()
                else np.empty((0, 3))
            )
            np.testing.assert_allclose(
                check[:, 0], flux[usable, 0], rtol=1e-7, atol=0.02
            )
            np.savez(
                out / f"{path.stem}.npz",
                flux=flux,
                error_px=error,
                oracle=oracle,
                ids=ids,
                radii=im.aperture["radii"],
            )
        return original(self, im)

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
        patch.object(blocks.Del, "run", capture),
        patch.multiple(
            rp,
            _gaia_catalog_df=lambda *args: None,
            _gaia_field_coords=lambda *args: None,
            resolve_target_at_epoch=lambda coord, _: coord,
            gaia_query=lambda *a, **k: None,
        ),
    ):
        status = rp.main(args)
        if a.auto and status == 0:
            record = json.loads((out / "band_outcomes.json").read_text())["bands"]["gp"]
            if record.get("identification_method") != "wcs_match":
                raise ValueError(f"automatic target not WCS-matched: {record}")
        return status


if __name__ == "__main__":
    raise SystemExit(main())
