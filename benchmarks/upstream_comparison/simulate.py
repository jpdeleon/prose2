"""Write synthetic nights, with their truth, for the upstream comparison.

Runs in the prose2 environment (it uses ``tests/simulated_night.py``). Every
scenario is reduced later by both upstream prose and prose2 from the same FITS
files, so differences come from the engines, not from the data.

Usage: ``uv run python benchmarks/upstream_comparison/simulate.py OUT_DIR``
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests import simulated_night  # noqa: E402
from tests.simulated_night import (  # noqa: E402
    BIAS_LEVEL,
    DARK_RATE,
    NightSpec,
    simulate_night,
)

DEPTH = 0.005
N_FRAMES = 120
SEEDS = (11, 12, 13, 14)
# Cosmic rays: (hits per frame on the 256x256 detector, per-pixel charge range
# in electrons). "Realistic" is ~10x the sea-level muon rate for 15 um pixels
# in a 60 s exposure, standing in for longer exposures and thick CCDs; "storm"
# is a further ~7x with ~5x the charge, a stress test for heavy-tailed noise.
COSMICS_REALISTIC = (3, (500.0, 4000.0))
COSMICS_STORM = (20, (2000.0, 20000.0))

DEAD_LEVEL = BIAS_LEVEL + DARK_RATE * 60.0  # matches BASE.exptime

BASE = NightSpec(
    n_frames=N_FRAMES,
    depth=DEPTH,
    calibration=True,
    cadence_s=120.0,
)
REALISTIC = dict(
    scintillation=1.5,
    fwhm=3.5,
    fwhm_end=6.0,
    transparency_amp=0.03,
    cloud=(45, 6, 0.7),
)
SCENARIOS = {
    "clean": (dict(), dict()),
    "realistic": (REALISTIC, dict(cosmics=COSMICS_REALISTIC)),
    "variable_comp": (
        {**REALISTIC, "variable_comparison": 0.01},
        dict(cosmics=COSMICS_REALISTIC),
    ),
    "bad_frames": (
        {**REALISTIC, "bad_frames": ((30, "trail"), (60, "opaque"), (90, "defocus"))},
        dict(cosmics=COSMICS_REALISTIC),
    ),
    "bad_pixels": (REALISTIC, dict(cosmics=COSMICS_REALISTIC, bad_columns=True)),
    "cr_storm": (REALISTIC, dict(cosmics=COSMICS_STORM)),
}


_regular_layout = simulated_night._star_layout
MAX_PLACEMENT_TRIES = 200


def _irregular_layout(spec: NightSpec, rng: np.random.Generator):
    """The stock layout with its comparison pentagon broken up.

    ``simulated_night`` puts the comparisons on a regular ring around the
    target. That symmetry makes asterism hashes ambiguous: upstream twirl then
    solves a wrong transform on most frames. Real fields are not symmetric, so
    each comparison is moved by a random angle and radius before the field
    stars are placed (which keep their minimum separation).
    """
    xy, amplitude = _regular_layout(spec, rng)
    centre = np.array([spec.size / 2, spec.size / 2])
    n_comp = len(spec.comparison_amplitudes)
    jitter = np.random.default_rng(spec.seed + 7000)
    for k in range(1, 1 + n_comp):
        if spec.neighbour_distance is not None and k == 1:
            continue
        base = np.arctan2(*(xy[k] - centre)[::-1])
        others = np.delete(xy, k, axis=0)
        for _ in range(MAX_PLACEMENT_TRIES):
            angle = base + jitter.uniform(-0.45, 0.45)
            radius = spec.size * jitter.uniform(0.18, 0.36)
            candidate = centre + radius * np.array([np.cos(angle), np.sin(angle)])
            if np.min(np.linalg.norm(others - candidate, axis=1)) > 6 * spec.fwhm:
                xy[k] = candidate
                break
    return xy, amplitude


LAYOUTS = {"irregular": _irregular_layout, "regular": _regular_layout}


def _add_cosmics(data: np.ndarray, rng: np.random.Generator, cosmics) -> None:
    """Add short (1-3 pixel) cosmic-ray tracks."""
    rate, charge = cosmics
    size = data.shape[0]
    for _ in range(rate):
        x, y = rng.integers(2, size - 2, 2)
        peak = rng.uniform(*charge)
        length = rng.integers(1, 4)
        dx, dy = rng.choice([-1, 0, 1], 2)
        for k in range(length):
            data[y + k * dy, x + k * dx] += peak * rng.uniform(0.5, 1.0)


def _apply_defects(night, options: dict, seed: int) -> dict:
    """Edit the raw science frames in place; return what was injected."""
    rng = np.random.default_rng(seed + 5000)
    injected = {}
    columns = []
    if options.get("bad_columns"):
        # A masked (NaN) column grazing comparison 2 and a dead column (bias
        # level only, i.e. no signal) through comparison 3, all night long.
        comps = night.comparison_xy
        columns = [
            (int(round(comps[1][0] + 2)), "nan"),
            (int(round(comps[2][0] - 1)), "dead"),
        ]
        injected["bad_columns"] = columns
    for path in night.science:
        with fits.open(path, mode="update") as hdul:
            data = hdul[0].data.astype(np.float32)
            if options.get("cosmics"):
                _add_cosmics(data, rng, options["cosmics"])
            for column, kind in columns:
                if kind == "nan":
                    data[:, column] = np.nan
                else:  # bias + dark pedestal with read noise, no photons
                    data[:, column] = DEAD_LEVEL + rng.normal(0, 5, data.shape[0])
            hdul[0].data = data
    if options.get("cosmics"):
        injected["cosmics"] = options["cosmics"]
    return injected


def write_scenario(name: str, seed: int, out: Path, layout: str = "irregular") -> None:
    overrides, options = SCENARIOS[name]
    simulated_night._star_layout = LAYOUTS[layout]
    spec = replace(BASE, seed=seed, **overrides)
    dest = out / f"{name}_s{seed}"
    night = simulate_night(spec, dest)
    injected = _apply_defects(night, options, seed)
    np.savez(
        dest / "truth.npz",
        start_jd=night.start_jd,
        in_transit=night.in_transit,
        star_xy=night.star_xy,
        offsets=night.offsets,
        fwhm=night.fwhm,
    )
    meta = {
        "scenario": name,
        "seed": seed,
        "layout": layout,
        "depth": spec.depth,
        "n_comparisons": len(spec.comparison_amplitudes),
        "variable_comparison": spec.variable_comparison,
        "bad_frames": [list(b) for b in spec.bad_frames],
        "injected": injected,
        "spec": {k: v for k, v in asdict(spec).items() if k != "bad_frames"},
    }
    (dest / "truth.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"wrote {dest} ({len(night.science)} frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--layout", choices=list(LAYOUTS), default="irregular")
    args = parser.parse_args()
    for name in args.scenarios:
        for seed in args.seeds:
            write_scenario(name, seed, args.out, args.layout)


if __name__ == "__main__":
    main()
