# Upstream prose vs prose2 on synthetic nights

This benchmark measures whether prose2's core photometry changes (see
[`CHANGES.md`](../../CHANGES.md)) improve light curves against a known truth.
`run_photometry` is not used. Both versions run the same block pipeline: the
upstream photometry tutorial, which only uses APIs both versions share.

Compared against upstream [`lgrcia/prose`](https://github.com/lgrcia/prose)
`c729297` (v3.3.4), installed with its own pinned dependencies (numpy 1.26,
astropy 5.3, photutils 1.13).

## Method

**Data** (`simulate.py`, built on `tests/simulated_night.py`)

Each night has:

- 120 frames of 256×256 pixels;
- bias, dark and flat calibration frames (the flat is vignetted);
- a Moffat PSF (β = 4);
- photon, sky and read noise;
- field drift plus pointing jitter;
- a 5 ppt box transit on the target, with 5 comparison stars and 15 field
  stars.

Six scenarios with 4 seeds each, so 24 nights:

| Scenario | What is added |
|---|---|
| `clean` | Nothing beyond the basic night: no scintillation and no cosmic rays |
| `realistic` | Scintillation (C_Y = 1.5), FWHM growing from 3.5 to 6 px, 3% transparency swings, a 6-frame cloud at 70% transmission, and cosmic rays at about 3 hits per frame |
| `variable_comp` | `realistic` with one comparison star varying sinusoidally by 1% |
| `bad_frames` | `realistic` plus a satellite trail, an opaque frame and a defocused frame |
| `bad_pixels` | `realistic` plus a NaN column grazing one comparison star and a dead column through another |
| `cr_storm` | `realistic` with about 7× the cosmic-ray rate and about 5× the charge; a stress test |

The stock simulator puts the comparison stars on a regular pentagon around the
target. The main set moves each one by a random angle and radius. See the
findings below for why.

**Reduction** (`reduce.py`)

Both versions run the same block pipeline:

`Calibration` → `PointSourceDetection` → `Cutouts(21)` → `MedianEPSF` →
`Gaussian2D` → `ComputeTransformTwirl` → `AlignReferenceSources` →
`CentroidQuadratic` → `AperturePhotometry(0.2–4 × FWHM, 30 radii)` →
`AnnulusBackground` → `GetFluxes`

It departs from the tutorial in two places:

- `Trim` is left out, because the simulated frames have no overscan.
- The ePSF is fitted with `Gaussian2D` instead of `Moffat2D`, because of a FWHM
  bug both versions share (see the findings).

Each version runs in its own `HOME`.

**Differential photometry** (`diffphot.py`)

- It follows the tutorial: `sigma_clipping_data(bkg=3)`, then `autodiff()`.
  `autodiff` chooses the comparison weights and the aperture.
- Each version's raw fluxes are also passed to the other version's differential
  step. This 2×2 cross separates the flux measurement (extraction) from the
  differential photometry.
- Neither `autodiff` accepts NaN, so both get the same preparation first:
  1. drop apertures in which the target is invalid in more than 10% of frames;
  2. drop comparison candidates that have any invalid value;
  3. drop frames where the target is invalid.

  Upstream never writes NaN fluxes, so this step only changes prose2 runs.

**Scoring** (`analyze.py`)

- The light curve is normalized by its out-of-transit median.
- The depth is fitted with `flux = a(1 − d·box)`, iteratively clipping at 5σ
  (MAD-based). The transit timing is known.
- Reported per run: depth error, robust (MAD) scatter per frame, 20-minute
  binned scatter, robust scatter ÷ median reported error, frames kept, and the
  weight given to the variable comparison star.
- The 20-minute scatter is the standard deviation of the mean residuals in
  occupied time bins. Bins start at the first simulated exposure and keep
  their boundaries when frames are dropped or clipped.

**To reproduce:**

```bash
uv run python benchmarks/upstream_comparison/simulate.py ~/tmp/cmp/data
benchmarks/upstream_comparison/run_all.sh ~/tmp/cmp <upstream-src> <upstream-python> .venv/bin/python
uv run python benchmarks/upstream_comparison/analyze.py ~/tmp/cmp/data ~/tmp/cmp/runs ~/tmp/cmp/results
```

To run upstream from a source checkout, set `PYTHONPATH=<upstream-src>` and
install `setuptools<81`. Upstream's `pdm` build packages only its `.sql`
files.

Rerunning the same work directory replaces the generated outputs for each
night. Differential photometry uses the raw fluxes from that invocation.

## Results

Means over the 4 seeds. The typical 1σ depth uncertainty is 0.34–0.48 ppt.
The `cr_storm` uncertainties are larger. Columns are labelled by extraction /
differential step. The full table is `results/summary.csv` and the per-run
values are in `results/metrics.csv`.

| Scenario | Metric | upstream | up / p2 | p2 / up | prose2 |
|---|---|---|---|---|---|
| `clean` | \|depth error\| [ppt] | 0.34 | 0.28 | 0.34 | 0.35 |
| `realistic` | \|depth error\| [ppt] | 0.37 | 0.43 | 0.42 | 0.38 |
| `bad_frames` | \|depth error\| [ppt] | 0.94 | 0.54 | 0.73 | 0.45 |
| `bad_pixels` | \|depth error\| [ppt] | 0.46 | 0.71 | 0.50 | 0.54 |
| `bad_pixels` | frames kept | 120 | 119 | 110 | 110 |
| `variable_comp` | depth bias [ppt] | **−1.14** | −1.25 | −0.26 | **+0.45** |
| `variable_comp` | weight on the variable star | 0.095 | 0.118 | 0.035 | **0** |
| `cr_storm` | \|depth error\| [ppt] | **0.75** | 9.29 | 0.76 | **1.43** |
| `cr_storm` | robust rms per frame [ppt] | 5.08 | 12.4 | 5.34 | 6.97 |
| all except `cr_storm` | robust scatter ÷ reported error | 0.67–0.86 | 0.86–1.06 | 0.66–0.80 | 0.83–1.05 |

![summary](results/summary.png)

![examples](results/example_lightcurves.png)

### Findings

1. **On ordinary nights the two versions match.** In the `clean`,
   `realistic`, `bad_frames` and `bad_pixels` scenarios, depth error, scatter
   and binned scatter agree within the seed-to-seed noise. Four seeds per
   scenario can't resolve differences smaller than about 0.3 ppt.
2. **Neither version reliably keeps a variable comparison star out.** On
   `main`, prose2 gave the 1%-variable star zero weight on all 4 seeds (mean
   depth bias +0.45 ppt), while upstream weighted it at about 0.14 on 3 of the
   4 seeds (bias −0.8 to −2.0 ppt, 2–4σ). Tracing the selection showed that
   prose2's exclusion was incidental, not a property of its MAD weights.
   - `auto_diff_1d` adds comparison stars in weight order and stops at the
     first one that makes the target's binned scatter worse.
   - On `main`, a noisy faint field star ranked just above the variable star.
     Adding it made the target worse, so the search stopped before reaching the
     variable star.
   - With correctly ranked weights (see the Broeg weight fix below), the
     variable star comes next and is included, as in upstream.
   - Nothing in either version tests a comparison star for smooth variability.
3. **prose2's error bars match the scatter; upstream's are too large.**
   With prose2's differential step, the robust scatter divided by the
   reported error is 0.83–1.05. With upstream's it is 0.66–0.86, so upstream
   reports errors about 15–50% larger than the actual scatter. The cross runs
   put this in the differential step's error propagation, not in the `GetFluxes`
   error model.
4. **Regression: prose2's comparison weighting is fragile under heavy-tailed
   noise.** In `cr_storm`, prose2's differential step gives worse depths:
   1.43 ppt end to end against 0.75 for upstream, and 9.3 ppt on upstream's
   raw fluxes, with one seed off by 24 ppt.
   - The Broeg iteration builds each artificial comparison light curve as a
     weighted mean. Uncapped outliers of any weighted star therefore leak into
     every other star's differential light curve.
   - A scale estimated with the MAD ignores each star's own outliers, but the
     shared leaked noise inflates every star's MAD alike. Faint stars hit by
     frequent cosmic rays end up weighted like bright ones.
   - Switching back to a plain 1/std scale does not fix it either: a
     prototype with std weights inside prose2's `autodiff` still erred by
     8 ppt on upstream's fluxes, and one hit demotes a good star.
   - On a test night with heavier cosmic rays, prose2 picked a single
     comparison star about 10× fainter than the target.
   - Fixed on the `fix/broeg-weights-heavy-tails` branch; see below.
5. **Bad pixels: prose2 discards, upstream silently fills.** In `bad_pixels`,
   prose2 drops about 10 frames per night in which the target's aperture
   touches the masked column, and drops the larger apertures. Upstream turns
   the NaN pixels into −1 and measures through them. Here that costs upstream
   no accuracy, because the column covers only a sliver of each aperture.
   prose2's rejection is correct, but on this data it gives no measurable gain.

### Broeg weight fix

`fluxes.weights` now estimates the weights on capped copies of the fluxes:
1. Each star is divided by the per-frame median of all stars, which a
   minority of outlier-hit stars cannot move.
2. That ratio is capped at 4 robust σ (`OUTLIER_CAP_SIGMA`). Frames without
   a finite ratio retain their measured values in the weight estimate.
3. The usual Broeg iteration runs on the capped fluxes, with each star's
   scale taken as the larger of its MAD-based σ and its std.

Only the weights see capped values; the differential light curves still use the
measured fluxes. A star hit in many frames keeps a larger scatter, a single hit
no longer demotes a good star, and a constant star still gets zero weight.

Results with the fix are in `results/broeg_fix/`. Upstream's own columns are
unchanged. Rows below are prose2's differential step on prose2's fluxes (end
to end) and on upstream's fluxes:

| Scenario | Fluxes | \|depth error\| main → fix [ppt] | robust rms main → fix [ppt] | 20-min rms main → fix [ppt] |
|---|---|---|---|---|
| `cr_storm` | prose2 | 1.43 → **0.51** | 6.97 → **3.35** | 3.07 → **1.12** |
| `cr_storm` | upstream | 9.29 → **0.66** | 12.4 → **3.17** | 4.18 → **1.29** |
| `clean` | prose2 | 0.35 → 0.33 | 1.64 → 1.67 | 0.61 → 0.61 |
| `realistic` | prose2 | 0.38 → 0.29 | 2.23 → 2.26 | 0.74 → 0.70 |
| `bad_frames` | prose2 | 0.45 → 0.50 | 2.58 → 2.29 | 0.75 → 0.66 |
| `bad_pixels` | prose2 | 0.54 → 0.47 | 2.87 → 2.28 | 0.87 → 0.83 |
| `variable_comp` | prose2 | 0.45 → 0.94 | 2.39 → 2.32 | 0.83 → 0.81 |

On the storm nights prose2 now beats upstream (0.51 against 0.75 ppt, and a
binned scatter of 1.12 against 1.91 ppt). The other scenarios stay within the
seed noise, except `variable_comp`, where prose2 now includes the variable
star like upstream does (finding 2).

### Bugs and harness issues found along the way

- **`Moffat2D` reports the FWHM about 2.7× too large, in both versions.**
  `_PSFModelBase.run` returns `gaussian_sigma_to_fwhm * mean(sigma_x, sigma_y)`.
  For a Moffat profile, `sigma` is the core width α, whose FWHM is
  `2α√(2^(1/β) − 1)` (0.87α at β = 4), not 2.355α. Any pipeline that scales
  apertures from `Moffat2D` gets apertures and annuli 2.7× too wide. The
  upstream tutorial does this. prose2's `run_photometry` uses `Gaussian2D`
  and is unaffected.
- **Symmetric fields can break upstream alignment.** With the stock pentagon
  layout and the `cr_storm` cosmic-ray rate, upstream's quad matcher solved a
  transform off by about 66 px. Upstream discarded 77–79 of 120 frames;
  prose2's transform check and fallbacks kept every frame.
  - With realistic cosmic rays, the same pentagon layout aligns correctly in
    both versions (`results/summary_regular_layout.csv`: 119 and 120 frames,
    same depths). The failure needs the symmetric field and spurious
    detections on the reference frame together.
- **NaN preparation.** A first version of the harness dropped every frame
  where any kept star had a NaN. That threw away most of the `bad_pixels`
  night for prose2. It was replaced by the aperture-first rule described in
  the method.

### Caveats

- These are 4 seeds per scenario from one simulator with a single PSF model
  (Moffat, β = 4) and no crowding. Treat the results as directional; a real-data
  benchmark is still needed.
- The cosmic-ray rate in `realistic` is about 10× the sea-level rate, standing
  in for longer exposures on thick CCDs. `cr_storm` is deliberately extreme.
- Neither version rejects cosmic rays (prose2 PR #130 is open). The depth fit
  clips at 5σ, which hides most single-frame hits from both versions.
