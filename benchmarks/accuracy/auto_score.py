"""Score single-target automatic-selection CLI outputs by exposure midpoint or FITS name."""

import json
import numpy as np
import pandas as pd
from scene import endpoints
from score import RELEASES


def same_selection(flat, transit):
    """Tell whether both arms used one aperture and one comparison set."""
    if not flat or not transit:
        return None
    return bool(
        np.isclose(flat["aperture_radius_px"], transit["aperture_radius_px"])
        and set(flat["comparison_stars"]) == set(transit["comparison_stars"])
    )


def auto_scores(folder):
    z = np.load(folder / "truth.npz")
    n = len(z["jd"])
    t = z["jd"] + z["exptime"] / 172800
    curves = {}
    settings = {}
    errors = {}
    for version in RELEASES:
        for arm in ("flat", "transit"):
            out = folder / (version + "-auto") / arm
            result = np.full(n, np.nan)
            err = np.full(n, np.nan)
            if (out / "status.txt").exists() and (
                out / "status.txt"
            ).read_text() == "0":
                (csv,) = (
                    f
                    for f in out.glob("*_gp_*.csv")
                    if not f.name.endswith("_nearby_stars.csv")
                )
                a = pd.read_csv(csv)
                if "Frame" in a:
                    idx = np.array([int(f[3:6]) for f in a.Frame])
                else:
                    d = abs(a.GJD_UTC.to_numpy()[:, None] - t)
                    idx = np.argmin(d, axis=1)
                    assert np.all(d[np.arange(len(idx)), idx] * 86400 < 0.01)
                assert len(set(idx)) == len(idx)
                result[idx] = a.Flux
                err[idx] = a.Err
                settings[version, arm] = json.loads(
                    (out / "band_outcomes.json").read_text()
                )["bands"]["gp"]
            curves[version, arm] = result
            errors[version, arm] = err
    common = np.logical_and.reduce([np.isfinite(v) for v in curves.values()])
    g = z["phase"][common, 1]
    rows = []
    for version in RELEASES:
        row = dict(
            visit=folder.name, release=version, matched=int(common.sum()), total=n
        )
        if common.sum() >= 0.9 * n and (g > 0.99).sum() >= 4 and (g < 0.01).sum() >= 8:
            f, t = [curves[version, arm][common] for arm in ("flat", "transit")]
            row["flat"], row["paired"], row["depth_error"] = endpoints(f, t, g)
            base = t[g == 0].mean()
            residual = t / base - (1 - 0.01 * g)
            row["coverage_1sigma"] = np.mean(
                abs(residual) <= errors[version, "transit"][common] / base
            )
            row["p95_abs"] = np.quantile(abs(residual), 0.95)
        row["same_selection"] = same_selection(
            *(settings.get((version, arm)) for arm in ("flat", "transit"))
        )
        for arm in ("flat", "transit"):
            record = settings.get((version, arm), {})
            row[arm + "_radius"] = record.get("aperture_radius_px")
            row[arm + "_comparisons"] = " ".join(
                map(str, record.get("comparison_stars") or [])
            )
        rows.append(row)
    return rows
