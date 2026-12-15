"""Measure blank-aperture residuals on the same sky pixels before injection."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from astropy.io import fits
from photutils.aperture import CircularAperture, CircularAnnulus
from astropy.stats import sigma_clip
from scene import SIZE, INST


def measure(visit, folder, archive, cache):
    z = np.load(folder / "truth.npz")
    radius = z["radius"].item()
    sky = []
    inst = INST.get(visit.instrument, visit.instrument.lower())
    north = inst in ("muscat", "muscat2")
    base = (
        cache / inst / (str(visit.date) + "_calibrated")
        if north
        else archive / visit.instrument / str(visit.date)
    )
    for i, frame in enumerate(z["frames"]):
        with fits.open(
            base / (frame + ("_calibrated.fits" if north else ".fits"))
        ) as h:
            data = (h["SCI"] if "SCI" in h else h[0]).data
            pos = z["xy"][i].copy()
            for j, (y, x) in enumerate(z["patches"][i]):
                pos[j] += [x - (j % 5) * SIZE, y - (j // 5) * SIZE]
            apertures = CircularAperture(pos, radius)
            flux = apertures.do_photometry(data)[0]
            masks = CircularAnnulus(pos, radius + 6, radius + 14).to_mask(
                method="center"
            )
            bkg = [np.ma.median(sigma_clip(m.get_values(data), sigma=3)) for m in masks]
            gain = 1.04 if inst == "muscat2" else 1
            sky.append(gain * (flux - apertures.area * np.asarray(bkg)))
    return np.array(sky)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path, default=Path("/data"))
    p.add_argument("--cache", type=Path, default=Path("~/ql/prose").expanduser())
    args = p.parse_args()
    for v in pd.read_csv(Path(__file__).with_name("visits.csv")).itertuples():
        folder = args.output / f"{v.instrument}-{v.date}-{v.band}"
        if (folder / "truth.npz").is_file():
            np.save(folder / "blank.npy", measure(v, folder, args.archive, args.cache))
