"""Freeze pilot-derived night requirements before opening held-out outcomes."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

METRICS = ["flat", "paired", "depth_error"]
FAMILIES = {
    "MuSCAT3-compact-g": ["MuSCAT3-230605-gp", "MuSCAT3-240219-gp"],
    "MuSCAT3-ring-g": ["MuSCAT3-241112-gp", "MuSCAT3-231021-gp"],
    "MuSCAT4-compact-g": ["MuSCAT4-250416-gp", "MuSCAT4-250512-gp"],
}


def requirements(pilot):
    rows = []
    for family, nights in FAMILIES.items():
        for sn in (20, 60, 150):
            components = []
            for _, data in pilot[
                (pilot.visit.isin(nights))
                & (pilot.sn == sn)
                & (pilot.method == "production")
            ].groupby("release"):
                stats = data.groupby("visit")[METRICS]
                if len(stats) != 2 or (stats.count().to_numpy() < 3).any():
                    break
                within = stats.var().mean().to_numpy()
                # Use the raw between-night variance of the means as a conservative
                # planning estimate. Two pilot nights give only a rough projection.
                between = stats.mean().var().to_numpy()
                components.extend((between + within / 6).tolist())
            else:
                if len(components) == 6:
                    required = max(
                        3, int(np.ceil(1.96**2 * max(components) / 0.0005**2))
                    )
                    rows.append((family, sn, 6, required))
                    continue
            rows.append((family, sn, 6, None))
    return pd.DataFrame(
        rows, columns=["family", "input_sn", "pairs_per_night", "projected_nights"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pilot")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    requirements(pd.read_csv(a.pilot)).to_csv(a.output, index=False)
