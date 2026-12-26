"""Reduce one synthetic night with whichever prose is importable.

Runs unchanged under upstream prose and prose2. The pipeline is the upstream
photometry tutorial (``docs/ipynb/photometry.ipynb``): calibration, point-source
detection, median ePSF, twirl alignment, quadratic centroids, FWHM-scaled
apertures, annulus background, ``GetFluxes``. Two departures, applied to both:

* ``Trim`` is left out because the simulated frames have no overscan.
* The ePSF is fitted with ``Gaussian2D``, not ``Moffat2D``. In both versions
  ``Moffat2D`` reports ``gaussian_sigma_to_fwhm * alpha`` as the FWHM, about
  2.7x the true Moffat FWHM at beta = 4, which inflates every FWHM-scaled
  aperture and annulus. prose2's ``run_photometry`` also uses ``Gaussian2D``.

Writes ``<out>/raw.npz`` with the raw fluxes and the frames kept.

Usage: ``python reduce.py NIGHT_DIR OUT_DIR``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from glob import glob
from pathlib import Path

import numpy as np

RADII = np.linspace(0.2, 4, 30)  # in FWHM units, as in the tutorial


def _night_files(night: Path) -> dict:
    return {
        "science": sorted(glob(str(night / "sim-*.fits"))),
        "bias": sorted(glob(str(night / "cal-bias-*.fits"))),
        "darks": sorted(glob(str(night / "cal-dark-*.fits"))),
        "flats": sorted(glob(str(night / "cal-flat-*.fits"))),
    }


def reduce_night(night: Path, out: Path) -> dict:
    import prose
    from prose import FITSImage, Sequence, blocks

    files = _night_files(night)
    calibration = Sequence(
        [
            blocks.Calibration(
                darks=files["darks"], bias=files["bias"], flats=files["flats"]
            ),
            blocks.PointSourceDetection(),
            blocks.Cutouts(21),
            blocks.MedianEPSF(),
            blocks.psf.Gaussian2D(),
        ]
    )
    ref = FITSImage(files["science"][0])
    calibration.run(ref, show_progress=False)

    get = blocks.GetFluxes("fwhm")
    photometry = Sequence(
        [
            *calibration,
            blocks.ComputeTransformTwirl(ref),
            blocks.AlignReferenceSources(ref),
            blocks.CentroidQuadratic(),
            blocks.AperturePhotometry(radii=RADII),
            blocks.AnnulusBackground(),
            get,
        ]
    )
    t0 = time.time()
    photometry.run(files["science"], loader=FITSImage, show_progress=False)
    elapsed = time.time() - t0

    raw = get.fluxes
    jd_all = np.array([_jd(f) for f in files["science"]])
    frame_index = np.array([int(np.argmin(np.abs(jd_all - t))) for t in raw.time])
    np.savez(
        out / "raw.npz",
        time=np.asarray(raw.time, float),
        frame_index=frame_index,
        fluxes=np.asarray(raw.fluxes, float),  # (aperture, star, time)
        errors=np.asarray(raw.errors, float),
        apertures=np.asarray(raw.apertures, float),
        bkg=np.asarray(raw.data["bkg"], float),
        fwhm=np.asarray(raw.data.get("fwhm", np.full(len(raw.time), np.nan)), float),
        ref_coords=np.asarray(ref.sources.coords, float),
        ref_fwhm=float(ref.fwhm),
    )
    return {
        "prose_file": prose.__file__,
        "n_frames": len(files["science"]),
        "n_kept": len(raw.time),
        "n_sources": len(ref.sources),
        "seconds": round(elapsed, 1),
    }


def _jd(path: str) -> float:
    from astropy.io import fits

    return float(fits.getheader(path)["JD"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("night", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    night = args.night.resolve()
    # upstream Calibration writes shared memmaps into the working directory
    os.chdir(args.out)
    try:
        status = {"ok": True, **reduce_night(night, args.out)}
    except Exception as exc:  # recorded, not hidden: a failed night is a result
        status = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    (args.out / "status.json").write_text(json.dumps(status, indent=1))
    print(json.dumps({k: v for k, v in status.items() if k != "traceback"}))
    sys.exit(0 if status["ok"] else 1)


if __name__ == "__main__":
    main()
