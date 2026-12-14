"""Build the single-variable-source scene for automatic selection."""

from pathlib import Path
import sys

import numpy as np
from astropy.io import fits
from scene import SIZE


def build(folder):
    truth = np.load(folder / "truth.npz")
    cell = 1  # middle input S/N, first phase and pre-screened site
    y, x = np.array(divmod(cell, 5)) * SIZE
    for i, xy in enumerate(truth["xy"]):
        name = f"gp-{i:03}.fits"
        image, h = fits.getdata(folder / "flat" / name, header=True)
        h["CRPIX1"], h["CRPIX2"] = xy[cell] + 1
        for arm in ("flat", "transit"):
            out = folder / ("auto-" + arm)
            out.mkdir(exist_ok=True)
            if arm == "transit":
                injected = fits.getdata(folder / arm / name)
                image[y : y + SIZE, x : x + SIZE] = injected[y : y + SIZE, x : x + SIZE]
            fits.writeto(out / name, image, h, overwrite=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        build(Path(arg))
