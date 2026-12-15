# prose2 vs upstream prose: core module differences

Compared against upstream [`lgrcia/prose`](https://github.com/lgrcia/prose) master
(`c729297`, Jul 2025). This covers the core library only: `run_photometry` and
`prose/scripts/` are left out, and so are changes that touch only docstrings.

## Photometry and flux (the changes that alter numbers)

### `blocks/photometry.py`

- **`AperturePhotometry`:** pixels that aren't finite (NaN or inf) are masked.
  For each aperture the block stores:
  - `areas`, the unmasked area;
  - `masked_area`;
  - `truncated`, for an aperture cut by the frame edge;
  - `valid`.

  An aperture that touches any bad pixel is rejected instead of having its
  flux scaled up to cover the missing area.
- **`AnnulusBackground`:**
  - It uses `sigma_clip` on the finite annulus pixels instead of
    `sigma_clipped_stats`.
  - It also stores `median_variance` (a Gaussian approximation,
    π/2 · var / n) and `n_pixels`.
  - It fixes an upstream bug where the output stored `"rout": rin`.

### `fluxes.py`

- **Broeg weights:** the weights are estimated on capped copies of the
  fluxes. Each star is divided by the per-frame median of all stars and capped
  at 4 robust σ. Each star's scale is the larger of its MAD-based σ and its std.
  Upstream uses the plain std of the uncapped fluxes. Constant or masked stars
  get zero weight. (An earlier prose2 version used the MAD alone, which failed
  under frequent cosmic rays; see `benchmarks/upstream_comparison`.)
- **`diff()`:**
  - The artificial comparison light curve is built with a numerically stable
    sum over all other stars (`_sum_other`) instead of upstream's `~eye`
    matrix product.
  - Error propagation is corrected: the comparison-star variance is scaled by
    the differential flux, then divided by the artificial light curve.
    Upstream just adds the two in quadrature.
- **`auto_diff_1d`:**
  - Upstream let the target take one of the comparison-search slots and used
    an off-by-one `best_weights(j-1)`. Here only eligible, finite stars with
    positive flux are ranked.
  - It raises an error when no comparison set gives a finite result.
- **`optimal_flux`:**
  - Frame rejection uses the median and MAD on both sides of the median.
    Upstream used a one-sided `< sigma*std` cut.
  - It uses `nanargmin`, and raises an error instead of quietly returning 0.
- **New functions:**
  - `impute_nans`, offered through `autodiff(nan_imputation_method=...)`;
  - `flux_sigma_clip_mask` and `Fluxes.sigma_clip_flux_poly`, which clip
    after removing a polynomial trend.
- Binned errors are summed in quadrature.
- `Fluxes.sigma_clip` uses the median and MAD, and skips columns that have no
  scatter.
- `Fluxes.load` uses `safe_pickle_load`.

### `blocks/utils.py` (`GetFluxes`)

- **Error model:** upstream's per-aperture variance is
  `signal + area * (read_noise² + (gain/2)² + sky)`, with a TODO noting the CCD
  equation is unsettled. It mixes ADU and electrons and leaves out the
  uncertainty of the background estimate. prose2 uses
  `max(flux, 0)/gain + area * (read_noise/gain)² + area² * var(sky median)`,
  with the last term taken from `AnnulusBackground`.
- Fluxes from apertures marked invalid become NaN. The background is
  subtracted using each aperture's actual unmasked area instead of `πr²`.
- If every frame was discarded, `fluxes` is `None` instead of raising an error.

### `blocks/utils.py` (`Calibration`)

- Upstream sets negative calibrated pixels to NaN and then every non-finite
  pixel to −1. prose2 keeps negative pixels and leaves non-finite ones as NaN.
  The aperture masking above depends on this.
- Shared memmaps live in a separate folder for each instance, at an absolute
  path. The new methods are `cleanup_shared()`, `get_master()` and
  `terminate()`.
- New blocks: `MaskSaturatedPixels` and `RejectSaturatedSources`.

## Centroids, detection, PSF

- **`blocks/centroids.py`:**
  - The new `AdaptiveCentroid` block picks the quadratic fit or a center of
    mass above the local sky, depending on the PSF shape (ring-shaped
    defocused stars, #106). The method is fixed per source for the whole run,
    and a confirmed local profile fit can replace a centroid on a peak spoiled
    by noise or a spike.
  - The new `centroid_com_local_sky` function removes the pull toward the box
    center.
  - `CentroidBallet` was rewritten to use JAX/Flax (`prose/ballet.py`). It
    replaces the stub TensorFlow `_CNNCentroid` and `_OldNNCentroid`.
- **`blocks/detection.py`:**
  - A new `min_sources` option discards frames with too few detections.
  - `Peaks` searches a circle (`radius`, optionally scaled by FWHM) instead of
    a fixed 11×11 box. The new helper is `peak_in_circle`.
- **`blocks/psf.py`:**
  - Guards against cutouts that are empty, all-NaN or zero-sum, and against an
    empty ePSF stack.
  - Fixes an upstream shape check that used `np.all(... != ...)`.

## Alignment and geometry

- **`ComputeTransformTwirl`:** upstream's single quad matcher is replaced by
  three strategies tried in order. The frame is discarded only if all three
  fail.
  1. twirl quads;
  2. a transform from the WCS, checked against the stars
     (`transform_agrees_with_stars`);
  3. a translation that at least two stars agree on (`match_translation`).
- **`AlignReferenceSources`:** a singular matrix discards the frame instead of
  crashing, and discards are logged with the match counts.
- **`Cutouts`:** fixes the coordinate offset (`+ origin_cutout`).

## Core

- **`core/sequence.py`:**
  - `mp.Pool` with a Manager is replaced by `ProcessPoolExecutor`, with
    configurable `processes` and `chunksize`.
  - Large arrays (`worker_shared_arrays`) are sent to each worker once.
  - A frame that fails is discarded and its error recorded, instead of
    stopping the run. The run raises an error only if every frame fails or a
    worker dies.
  - Block names from a config are looked up safely
    (`_resolve_block_class`) instead of with `eval`.
- **`core/image.py`:**
  - New `midpoint_jd` property, using `TIMEPIXR` or the start/midpoint/end
    convention.
  - Gain and read noise come from each frame's header when present.
  - FITS loading prefers the `SCI` extension, and skips the WCS when BANZAI's
    `WCSERR` says the solve failed.
  - A missing date gives `None` instead of upstream's 1800-01-02.
  - The `fits_header` alias was removed.
- **`core/block.py`:** a frame with zero sources or no WCS is discarded instead
  of raising an error.
- **`core/source.py`:** guards against `a = 0` in the elongation ratio, and
  fixes how `DiscardedSource` is built.

## Telescope, catalogs, utils

- **`telescope.py`:** adds `time_reference`, `keyword_gain` and
  `keyword_read_noise`, and band-specific telescope variants. A missing date
  gives `None`.
- **`blocks/catalogs.py`:** Gaia proper-motion epochs come from each source
  instead of a fixed 2015.5. TIC queries now have a timeout.
- **`utils.py`** (+775 lines):
  - saturation levels from headers (LCO);
  - coordinate and SIMBAD caching;
  - ESA, TAP and VizieR Gaia queries;
  - `safe_pickle_load`;
  - a timeout wrapper for network queries;
  - helpers for scanning headers and observation logs.

## New modules (not in upstream)

| Module | Purpose |
|---|---|
| `precision.py` | Opt-in choices of comparison stars, aperture and outliers for faint targets |
| `scintillation.py` | Atmospheric scintillation noise for per-star flux errors |
| `cross_band.py` | Find the target in one band from another camera's target (#126) |
| `ballet.py` | JAX/Flax Ballet centroiding model |
| `datacube.py` | Flux datacube for each star and aperture, kept after differential photometry |
| `reference_wcs.py` | Check a reference frame's WCS against Gaia, and refit it when they disagree |
| `target_epoch.py` | Identify the target as a Gaia source and place it at the observation epoch |
| `gaia_cache.py` | On-disk cache of raw Gaia DR4 cones, shared by every run of a target (#105) |

## Bottom line

The light curve itself changes in five places:

1. NaN-aware aperture and annulus photometry;
2. the calibration no longer setting bad pixels to −1;
3. outlier-capped Broeg weights with corrected error propagation;
4. the fixed comparison-star search;
5. robust selection of the best aperture.

Most of the other changes are about robustness or provenance and don't change
the light-curve values.
