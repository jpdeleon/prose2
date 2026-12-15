"""Add the same known neighbor to both arms of a completed pilot field."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
from astropy.io import fits
from scipy.ndimage import shift
from scene import SIZE


def build(folder, output):
    output.mkdir(parents=True, exist_ok=False)
    copyfile(folder / "truth.npz", output / "truth.npz")
    z = np.load(folder / "truth.npz")
    rad = z["radius"].item()
    q = z["throughput"] * z["exptime"]
    # Use 20% of the measured median flat counts of each injected star. Fix
    # the rate before imposing the transit; all neighbors are constant.
    n = len(q)
    inputs = folder / "3.11.0" / "flat"
    rates = np.nanmedian(
        [
            np.load(inputs / f"gp-{i:03}.npz")["oracle"][:, 0] / q[i]
            for i in range(n)
            if (inputs / f"gp-{i:03}.npz").exists()
        ],
        axis=0,
    )
    rng = np.random.default_rng(703)
    for arm in ("flat", "transit"):
        (output / arm).mkdir()
    for i, xy in enumerate(z["xy"]):
        name = f"gp-{i:03}.fits"
        blend = np.zeros((5 * SIZE, 5 * SIZE), dtype=np.float32)
        for c in np.flatnonzero(z["level"]):
            x, y = xy[c] + [rad * 0.65 * (1 if c % 5 < 3 else -1), 0]
            ix, iy = round(x), round(y)
            template = shift(
                z["template"], (y - iy, x - ix), order=1, prefilter=False
            ).clip(min=0)
            blend[iy - 26 : iy + 27, ix - 26 : ix + 27] += rng.poisson(
                0.2 * max(0, rates[c]) * q[i] * template / template.sum()
            )
        for arm in ("flat", "transit"):
            image, h = fits.getdata(folder / arm / name, header=True)
            fits.writeto(output / arm / name, image + blend, h)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.folder, a.output)
