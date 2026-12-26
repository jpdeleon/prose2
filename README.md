# prose2

prose2 extends the [prose](https://github.com/lgrcia/prose) astronomical
image-processing framework with an **end-to-end, command-line multi-band
photometry pipeline**: `prose/scripts/run_photometry.py`.

> For the base prose package — `Sequence`s, `blocks`, and the core pipeline
> concepts — see the original
> [prose README](https://github.com/lgrcia/prose/blob/main/README.md) and
> [documentation](https://prose.readthedocs.io/en/latest). prose2 reuses that
> machinery; this README documents only the `run_photometry` tool.

## `run_photometry`

For reproducible deployments, set `PROSE_CONFIG_FILE` before importing prose to
load one authoritative, read-only settings/telescope file. See
[read-only configuration](docs/READONLY_CONFIGURATION.md) for the schema,
checksum verification and worker-process behavior. Without an explicit file,
the existing `~/.prose` configuration remains the default.

Given a directory of science frames for a single target, `run_photometry`
produces calibrated multi-band light curves with a single command:

```shell
python -m prose.scripts.run_photometry \
    --target_name TOI-6715 \
    --data_dir /data/MuSCAT4/250416 \
    --results_dir output
```

### Pipeline

```mermaid
flowchart TD
    A["Frames<br/>--data_dir"] --> B{"Instrument?"}
    B -->|"MuSCAT / MuSCAT2<br/>(raw)"| C["Calibrate dark/flat<br/>+ WCS solve (twirl + Gaia)"]
    B -->|"MuSCAT3/4, Sinistro<br/>(calibrated BANZAI)"| D["Group frames per band"]
    C --> D
    D --> E["Per-band reference<br/>+ source detection"]
    E --> F["Identify target<br/>WCS / Gaia x-match or --tID"]
    F --> G["Sky annulus from Gaia<br/>contamination + aperture radii"]
    G --> H["Parallel aperture photometry<br/>(SequenceParallel)"]
    H --> I["Differential photometry<br/>(Broeg 2005 or --cID)"]
    I --> J["GJD-UTC → BJD-TDB"]
    J --> K[("Products<br/>CSV / PNG / GIF / NPZ / log")]

    click C "#supported-instruments--input" "Calibration & instrument support"
    click F "#options" "Target selection options"
    click G "#custom-aperture-grid" "Custom aperture grid"
    click I "#reliability-notes" "Comparison-star handling"
    click K "#output-products" "Output products"

    classDef io fill:#e8f0fe,stroke:#4285f4,color:#111;
    classDef proc fill:#e6f4ea,stroke:#34a853,color:#111;
    class A,K io;
    class C,D,E,F,G,H,I,J proc;
```

> Tip: on GitHub the diagram pans/zooms, and the highlighted nodes are
> clickable — they jump to the matching section below.

#### Production block sequence

The source detector in the production pipeline is prose's connected-region
detector, not `DAOStarFinder`. The reference frame establishes the source list
and PSF model; each science frame repeats detection and PSF measurement before
alignment, centroid refinement, and photometry.

```mermaid
flowchart LR
    subgraph REF["Per-band reference frame"]
        direction LR
        R1["Trim<br/>prose"] --> R2["Bad-pixel mask<br/>prose"]
        R2 --> R3["PointSourceDetection<br/>scikit-image connected regions"]
        R3 --> R4["Cutouts<br/>prose"]
        R4 --> R5["Median ePSF<br/>prose"]
        R5 --> R6["Gaussian2D PSF fit<br/>Astropy + SciPy"]
        R6 --> R7["Adaptive centroid refinement<br/>Photutils quadratic / COM"]
        R7 --> R8["Aperture photometry<br/>Photutils"]
        R8 --> R9["Annulus background<br/>Photutils apertures + Astropy statistics"]
    end

    subgraph SCI["Each science frame"]
        direction LR
        S1["Trim<br/>prose"] --> S2["Bad-pixel mask<br/>prose"]
        S2 --> S3["PointSourceDetection<br/>scikit-image connected regions"]
        S3 --> S4["Cutouts + median ePSF<br/>prose"]
        S4 --> S5["Gaussian2D PSF fit<br/>Astropy + SciPy"]
        S5 --> S6["Transform + reference alignment<br/>Twirl + prose"]
        S6 --> S7["Adaptive centroid refinement<br/>Photutils quadratic / COM"]
        S7 --> S8["Aperture photometry<br/>Photutils"]
        S8 --> S9["Annulus background<br/>Photutils apertures + Astropy statistics"]
        S9 --> S10["Peak measurement + data cleanup<br/>prose2"]
    end

    R9 -. "reference model and source positions" .-> S5
```

Centroid refinement uses a quadratic peak fit for compact PSFs and switches to
center-of-mass for broad or defocused PSFs. A source also uses center-of-mass
when its quadratic and center-of-mass positions disagree by more than
max(1 px, 0.15 FWHM) and the rim around the center of mass is brighter than
its center by more than three times the local background noise (MAD of the
centroid box border). This distinguishes a ring from a compact star with a nearby
companion. A quadratic fit can lock onto the brightest part of a
ring-shaped defocused star, whose per-frame FWHM can be far below its size
(#106). The center of mass is taken above the median of the box border, so the
sky does not pull it toward the starting position. Under `auto`, each source's
method is chosen from the reference and up to five aligned exposures spread
over that band's run. A broad frame without per-source ring evidence abstains,
so sharper frames can distinguish a compact pair even when the reference is
defocused. Sources seen only in broad frames still use COM. A ring identified
on the reference keeps COM. Two sampled COM votes also select COM (one when
only one sample casts a vote).
The resulting method is shared by all workers, so the
aperture center does not alternate between the two estimators. A quadratic
fit that lands on a distant peak is retried near the aligned position. An
invalid or excessive quadratic correction falls back to center-of-mass in
that frame. Its cutout and displacement limit
scale with measured FWHM; invalid or excessive corrections fall back to the
original connected-region centroid. Per-source method, shift, and validity
diagnostics are retained on each image.
Select `--centroid_method auto` (default), `quad`, or `com` to use the adaptive
policy, reproduce the former quadratic-only reduction, or force
center-of-mass, respectively.

### What it does

For each photometric band it:

1. groups frames per band for the requested target,
2. builds a per-band reference image and detects sources,
3. identifies the target via WCS / Gaia cross-match (or an explicit `--tID`),
4. sizes the star cutouts to the reference FWHM, then sets aperture radii and a
   sky annulus from where the stacked star's light actually lies, kept clear of
   Gaia contaminants (≥10 % of the target flux, Δmag < 2.5),
5. runs aperture photometry in parallel (`prose.SequenceParallel`),
6. performs automatic differential photometry (Broeg et al. 2005), or uses the
   comparison stars you pass with `--cID`,
7. converts GJD-UTC to BJD-TDB (astropy light-travel by default;
   `--use_barycorrpy` to use barycorrpy — requires `barycorrpy`), and
8. writes per-band and multi-band data products.

### Supported instruments & input

| Instrument | Input | Notes |
|---|---|---|
| LCO MuSCAT3 / MuSCAT4 | calibrated BANZAI frames (e.g. `*-e91.fits`) | each band is a separate camera; bands self-reference by default |
| LCO Sinistro | calibrated BANZAI frames | single band (supply `--tID` manually for some datasets) |
| MuSCAT (1) | raw frames | calibrated on the fly (dark/flat) and WCS-solved via twirl + Gaia; pass `--calib_dir` to keep the calibrated FITS |
| MuSCAT2 | raw frames | calibrated on the fly and WCS-solved; pass `--calib_dir` |

Multi-camera MuSCAT bands each self-reference their own first frame, which is
correct when every band is a separate camera. Pass `--ref_band gp` to instead
align all bands to one band's frame.

#### Reference selection and transient rejection

`--ref_select position` is the default and preserves the fast, deterministic
single-frame behavior. For BANZAI data it chooses the nearest frame to the
normal first or middle exposure with `WCSERR=0` and an on-detector target projection.
Explicit frame and time selections retain their requested reference. A nonzero
`WCSERR` disables the header transform even when it projects onto a detection. `--ref_select quality --ref_select_top_k 5` uses the
existing header and pixel-quality ranking to choose a local top-K candidate
window, registers the candidate source catalogs to the selected frame, and
keeps sources detected in at least 60% of the registered candidates. This
prevents transient cosmic-ray events from entering the reference star catalog
while allowing normal telescope drift. The WCS-matched target and an explicit
`--tID` are always retained; explicit target indices are remapped after the
catalog is filtered.

Under persistence filtering `--tID` is read in the numbered chart's labels,
which are the anchor frame's detection indices and can skip the dropped
detections. On a rerun using the same anchor, an explicit `--tID` protects
that detection before filtering, even if it was absent from the previous
chart. This can select a transient detection. The value one past the last
anchor detection (22 when the anchor detected 22 sources, whatever number
were kept) adds the target at `--target_coord`; it can never select a
detected star. If a sparse reference is replaced, the pipeline appends the
target to the replacement catalog as well.

The `*_ref_selection.txt` product records every candidate, registration
success, the persistence threshold, and the number of retained sources. If
fewer than two catalogs register successfully, persistence filtering is
disabled and the selected frame's original detections are used.

### Output products

Everything is written to `--results_dir`:

- **per band:** `…_ref.png`, `…_apertures.png`, `…_alignment.png`,
  `…_band_covariates.png`, `…_{band}.csv`, and an optional `….gif`.
  `…_band_covariates.png` puts the light curve (raw and binned, with the binned
  scatter in ppt) above airmass, dx, dy, FWHM, peak and background, each on its
  own axis in physical units, sharing the time axis
- **multi-band:** `…_lightcurves.png`, `…_raw_flux.png`, `…_covariates.png`,
  `…_stacks.png`
- a single `….npz` archive and a timestamped `.log`. Per band, the log and
  the npz (`{band}__noise__*` keys) carry the expected noise per point
  (photon, sky, read, comparison stars, in ppt) next to the achieved
  point-to-point scatter and standard deviation, and their ratio
- with `--save_flux_datacube`, a `…_flux_datacube.npz` (see
  [Re-differencing from the flux datacube](#re-differencing-from-the-flux-datacube))

Every light-curve CSV row identifies its science exposure in `Frame`, the
input FITS basename including its extension. Use it to join retained
measurements to per-exposure settings such as focus, gain, and exposure time.
`BJD_TDB` is the default time column. Add `--include_gjd_utc` to write the
UTC exposure midpoint as `GJD_UTC` too. The per-band `__time` and `__bjd_tdb`
arrays in the summary NPZ retain both time axes.

Raw aperture flux and pixel diagnostics keep the input FITS units: electrons
for BANZAI-reduced Sinistro, QHY600, MuSCAT3 and MuSCAT4; ADU for MuSCAT
and MuSCAT2. CSV background/peak columns are named `Bkg(e-)`/`Peak(e-)`
or `Bkg(ADU)`/`Peak(ADU)` accordingly. `Peak` is the brightest pixel within
the largest photometric aperture radius around the source, so it captures the
ring of a defocused star while excluding neighbours outside the aperture. It
includes the sky; subtract `Bkg` for the peak above background.
`band_outcomes.json` records the largest configured radius as `peak_search_radius`
and its unit as `peak_search_radius_unit` (`pix` or `fwhm`). For `fwhm`, multiply
by the row's `FWHM(pix)`. The search has a one-pixel minimum in either mode.
Earlier CSVs may carry the effective radius as `PeakRadius(pix)`. Products
predating aperture-based peak measurement used a fixed 11×11 box and
under-report `Peak` for frames with a ring radius above ~7 px. Exported
differential `Flux` and `Err` remain dimensionless.

How to read `…_stacks.png` (one row per band):

- **Pixel units.** No gain is applied, so pixels keep the unit of the input
  FITS. The unit comes from `BUNIT`, or is `e-` for BANZAI-reduced frames
  (`GAIN=1` with `SATURATE`), and `ADU` otherwise. Every axis and label in
  a row uses that unit.
- **max pixel in ring / mean pixel in ring** (left axis): the brightest and
  the average pixel in each 1-px ring around the target, sky included. These
  are pixel values, not flux.
- **enclosed flux** (right axis, sienna): sky-subtracted flux within radius
  r, normalized to 1 at the inner sky radius. A good aperture sits at the
  knee where this curve starts to level off (typically 0.9–0.98), not
  necessarily at 1.
- **nearest Gaia star** (cyan dash-dot line): distance and ΔG of the closest
  Gaia neighbour, in the same cyan as the `+` markers on the cutout. With
  `--plot_gaia_sources` off, only that neighbour gets a `+`.
- **saturation**: the per-frame limit from the header. MuSCAT and MuSCAT2
  headers carry none, so their limit comes from the matched `.telescope` file
  (55,000 and 62,000 ADU); the log says which source was used. When a row shows a
  stack, its title says so (`radial profile (median of N aligned frames)`);
  a stacked peak under the line does not rule out a saturated single frame. The peak note (`% sat.`) uses only pixels inside the aperture.
  All LCO instruments use their frame's positive, finite `SATURATE` directly:
  BANZAI has already converted both pixels and this limit to electrons, so
  no detector-gain division is applied. A missing/invalid LCO limit is unknown;
  it is not replaced with a hardcoded camera limit. `MAXLIN` is reported for
  reference but is not used as the saturation cutoff. Comparison stars are
  screened twice. Before photometry, self-reference mode checks the reference
  frame's detection peaks; with `--ref_band`, each band instead screens its
  middle science frame using its own limit and native, unstacked pixels
  (shared source positions are transformed onto that frame, a saturated pixel
  inside the largest requested aperture excludes that ID, and unmeasurable
  apertures are excluded too). After photometry, every frame's `Peak` for
  every source is compared with the band's own limit: a comparison at or
  above it in more than 2% of frames, and in more than one frame (so a single
  cosmic ray does not reject a star), is excluded from automatic and explicit
  selection. This catches stars that saturate later in the night as seeing or
  focus changes. The target is never excluded; the log warns with the
  fraction of frames in which it reaches the limit, and the run result keeps
  it as `target_saturated_fraction`. In both modes, a saturation screen that
  would leave no comparison star fails the band rather than re-admitting
  saturated stars, and failed `--ref_band` alignment fails the band too.
  Missing saturation metadata is logged as unknown (the per-frame screen is
  then skipped with a warning), without borrowing another band's exclusions.
  MuSCAT/MuSCAT2 fallback requires a loaded telescope configuration. If its
  `.telescope` file is not registered, saturation is unknown rather than the
  generic 55,000 default, even when the default telescope has the instrument's
  name. Register the band-specific files to enable their measured ADU limits.
- **aperture r / sky annulus**: radii in pixels (arcsec too when the pixel
  scale is known). Colours match the circles in the target cutout.
- **Legend**: one legend per band row, below both panels.

SIMBAD objects on `…_ref.png` and `…_cutouts.png` are labelled without
overlap. Entries within a few points of each other on screen share one
diamond, labelled with each type once (e.g. `EclBin/X/IR`). The diamond takes
the eclipsing-binary colour if any entry is flagged. Each label takes the
first free spot on rings around its diamond, avoiding other labels, diamonds,
existing text such as star IDs, and the panel edge
(`prose/scripts/plot_labels.py`).
SIMBAD answers are read in both astroquery formats: lowercase columns with
RA/Dec in degrees (astroquery >= 0.4.8) and uppercase ones with RA in
sexagesimal hours (older versions, and SIMBAD cache files they wrote). An
answer that cannot be read is logged as such, not as an outage, and the
cached table is used. A successful query with zero sources returns no markers
for that run and preserves any existing disk cache for a later offline run.

### Options

| Group | Options |
|---|---|
| Target | `--target_name` (required), `--target_coord`, `--tID`, `--cID`, `--avoid_cids` |
| Input / output | `--data_dir`, `--results_dir`, `--glob`, `--overwrite` |
| Bands & reference | `--bands`, `--ref_band`, `--refid`, `--ref_select`, `--ref_select_top_k` |
| Apertures | `--annulus_gap`, `--annulus_pix`, `--aper_radii`, `--annulus`, `--aper_unit` (see below) |
| Detection / PSF / alignment | `--min_star_separation`, `--min_star_area`, `--max_num_stars`, `--n_stars_align`, `--cutout_size`, `--centroid_method`, `--ccd_trim` |
| Time & plots | `--use_barycorrpy`, `--bin_size_minutes`, `--plot_gaia_sources`, `--gif`, `--gif_stride` |
| Light-curve cleaning | `--sig_bkg`, `--sig_fwhm`, `--sig_dx`, `--sig_dy`, `--sig_flux`, `--flux_poly_deg` |
| Flux errors | `--scintillation [C_Y]` (see [Scintillation](#scintillation)) |
| Comparison ensemble & aperture | `--comp_ensemble`, `--comp_criterion`, `--comp_min_flux_frac`, `--clip_star_sigma`, `--clip_star_window` (see [Precision options](#precision-options-for-faint-targets)) |
| MuSCAT raw calibration | `--calib_dir` |
| Run control | `--test_run`, `--test_run_frames`, `--verbose` |

Frame alignment requires at least three reference sources. Both `--n_stars_align`
and `--max_num_stars` must allow at least three. Each frame is registered by the
first of these that succeeds:

1. Twirl quad matching, which needs at least four alignment stars and five
   detections in the frame. Up to 15 stars per catalog seed the search. The
   fitted transform must match distinct stars within 2 science-frame pixels
   across at least 40% of the smaller full catalog, with a minimum of five
   matches (four when the smaller catalog has only four stars).
2. Celestial WCS, when both the reference and the frame have one and the
   frame's stars agree with it (at least two within 2 px of reference stars).
   MuSCAT and MuSCAT2 calibration solves one WCS per band and writes it into
   every frame, so it goes stale as the pointing drifts. Such a WCS is
   rejected and the frame goes to the next step. A frame with fewer than two
   detections cannot be checked and keeps its WCS.
3. A translation-only shift that at least two stars agree on, for sparse
   fields without WCS (for example MuSCAT2 frames that astrometry could not
   solve). A shift is rejected when only one star matches or when two
   different shifts fit equally well. It cannot correct rotation or scale.

After registration, a frame is kept when at least 40% of the shorter source list
(frame or reference) matches, and at least three distinct stars. Frames with
five or fewer detections need only 40% of them, so two stars can be enough.
Extra detections such as ghosts or noise do not raise the requirement.
Frames that cannot be registered are discarded so each flux column keeps the
same reference star.
If an automatically selected reference contains fewer than three detections,
the pipeline tries nearby frames from the same reference band and logs each
substitution. Source IDs refer to the chosen catalog. Set `--refid` to pin a
particular catalog; a sparse pinned frame fails the band.

`--gif` is off by default because GIF rendering is the slowest stage; throttle
it with `--gif_stride`. `--test_run` reduces each band to `--test_run_frames`
frames for a quick smoke test — centered on the `--refid` frame when given,
otherwise the first frames of each band.

`--refid` selects the reference frame by its **FITS file number** (the 4-digit
number after the date in the filename, e.g. `1480` for `MCT20_1911191480.fits`),
matching the closest science frame in each band (default: 0 for self-reference,
the middle frame when `--ref_band` is set).

Under per-band self-reference (no `--ref_band`), `--refid` is rejected with an
error when the bands' reference frames have different `EXPTIME` values. Bands
with different cadences do not share frame numbers, so the number is either
missing in some bands (replaced by the nearest frame) or lands far apart in
time, where pointing drift can change the FOV between bands. Use `--ref_band`
or omit `--refid` in that case.

`--ref_select time` (requires `--ref_time`; per-band self-reference only)
keeps frames simultaneous across bands with different cadences: each band's
reference is its frame whose header time is closest to `--ref_time`. The time
can be `HH:MM[:SS]` UT (placed on the night of the data, UT-midnight crossings
handled), `YYYY-MM-DDTHH:MM:SS` UTC, or a Julian date. The offset is logged
(warned above 60 s) and written to the ref-selection report. It cannot be
combined with `--refid` or `--ref_band`, and the exposure-time check above does
not apply. With `--test_run` each band's window is centred on its time-matched
frame.

The `--sig_*` flags sigma-clip the differential light curve on the sky
background (`--sig_bkg`), FWHM (`--sig_fwhm`), and drift in X/Y (`--sig_dx`,
`--sig_dy`). All four are **disabled by default**; pass a sigma threshold to
clip outliers (e.g. cloud-affected frames) on that axis. Each clips around the
median using a MAD-based sigma. A frame whose value is NaN is not clipped by
that criterion, and a criterion that is constant or entirely NaN (e.g. `dx`
when fewer than three stars are aligned) is skipped with a warning instead of
removing every frame.

The best aperture is the one with the smallest point-to-point scatter, after
removing frames where any aperture is NaN or lies more than 4 MAD-based sigma
from its median, on either side. If no aperture leaves a finite score, the
selection raises instead of returning the first aperture.

Scatter alone does not show steps or slow drifts. When the focus changes, a
small aperture can lose light that larger ones keep, which leaves a false step
in a quiet light curve. The chosen aperture is therefore compared with the
largest one in 10-minute bins (or five exposures, if longer). Transits and
stellar variability are the same in both and cancel. Every aperture is compared
with the same comparison stars, those of the first choice, and a replacement
keeps them. If the RMS drift exceeds half the point-to-point scatter, the
drifts of the apertures in between are compared with aperture area. A sky-level
error changes the flux in proportion to area, so the larger apertures drift
too; light lost outside a small aperture falls off much faster with radius.
Only a drift that falls off faster than area (below 75% of it, at the median)
counts as light loss. Then each aperture is scored by its scatter and twice its
drift, added in quadrature. The smallest aperture within 5% of the best score
is used instead, with at most 25% more scatter. The log warns when this
happens. `--comp_criterion check` skips this step.

`--sig_flux` clips outliers on the **raw target flux time series**: a
polynomial of degree `--flux_poly_deg` (default 2) is fitted to flux versus
time and frames whose residual deviates by more than `--sig_flux` standard
deviations are rejected. Detrending first keeps a slow trend (airmass ramp,
collimation drift) from inflating the scatter used for the sigma threshold,
so transients such as satellite streaks or cosmic-ray hits on the target
aperture stand out and are removed. It is also **disabled by default**.

`--plot_gaia_sources` overlays the queried Gaia source positions (projected
into each cutout's WCS) on the target zoom panels of the `*_apertures.png` and
`*_stacks.png` figures. Neighbouring sources are labelled with their delta G
magnitude in the aperture plot; the stack plot shows markers without magnitude
text. This lets you see which Gaia stars the sky annulus was sized to exclude.
It reuses the cached Gaia cone, so the only extra query happens when you
combine it with an explicit `--aper_radii` grid (which otherwise skips Gaia
entirely).

### Custom aperture grid

By default the geometry is sized from where the target-band reference star's
light actually lies, not from its Gaussian FWHM alone. A defocused star is a
ring, and a Gaussian fit to a ring overstates its size: 99% of a ring's light
falls within about 0.6–0.9 FWHM, against 1.29 FWHM for a Gaussian. The pipeline
therefore measures **r90** and **r99**, the radii enclosing 90% and 99% of the
light, by summing sky-subtracted pixels in circular rings around the stacked
reference star (the ePSF). This includes light along the major axis of elongated
stars. Ring medians locate the target peak even when a brighter neighbour
lies beyond its profile. A renewed rise in ring brightness
beyond the target outskirts cuts the sum off at the intervening valley, even
when the neighbour raises the ring mean before the median reaches the outskirts. If the
ring mean stays elevated through the measurement boundary, the remaining
positive ring flux beyond the median edge must fit within the 1% light
budget for r99. Otherwise the pipeline uses the Gaussian estimate
(0.91 and 1.29 FWHM) and logs the fallback (`PSF light: r90=…, r99=…`).

| Quantity | Default |
|---|---|
| Aperture radii | r90 → 2 × r99 (inclusive), in 2 px steps |
| Inner sky radius | largest aperture + `--annulus_gap` (default 0.5 × r99, at least 10 px) |
| Outer sky radius | sky area ≥ 5× the largest aperture's area, ring at least 10 px wide |

For example, an in-focus star with FWHM 4 px gives apertures 4–12 px and a
22–35 px ring. A ring-shaped star with outer radius 20 px (Gaussian-fit FWHM
≈ 34 px) gives apertures 20–48 px and a 60–123 px ring, instead of the 34–102 px
apertures that 1–3 FWHM would give. The gap keeps stellar wings out of the sky
estimate, and the area ratio keeps sky noise small next to the aperture's.

After photometry, the run checks the automatic pixel annulus against the science
frames. If the 90th-percentile FWHM exceeds the reference FWHM by a factor
greater than `rin / r99`, the log reports the band and fraction of measured
frames above that margin. This estimates when stellar wings could enter the
sky annulus, assuming r99 grows in proportion to FWHM. The check only warns.

**Star cutouts.** The ePSF is a median of square cutouts around the detected
stars. A fixed 35 px cutout clips any star wider than about 17 px in radius,
and the PSF fit is then wrong. By default (`--cutout_size` not given) the
cutout starts at 35 px and is resized to span ±2.5 FWHM (odd, 35–201 px). The
reference stars are re-cut and refit until the size settles (at most 4 rounds).
A width that fits the starting 35 px cutout is measured once more in a 105 px
one, because a defocused ring wider than the cutout can fit as a narrow core
that asks for 35 px again (#148). If the probe measures a width that requires
more than 35 px, later fits use a minimum cutout of 105 px to keep the full
region measured by the probe. If the probed width fits within 35 px, the
pipeline keeps the original fit. The final size is used for all frames, the plots and the default
`--edge_margin`. An explicit `--cutout_size` is kept as given, with a warning
when it is likely to clip the stars. Each image's fitted ePSF model keeps its
original pixel grid, so its profile can be plotted after the fitter is reused
on a different cutout size.

`run_photometry` fits a `Gaussian2D` ePSF. When a pipeline uses `Moffat2D` or
`JAXMoffat2D` instead, the reported FWHM is the Moffat half-maximum width,
`2 α √(2^(1/β) − 1)`, averaged over the two axes using the magnitude of
each fitted core width. Before this fix, upstream
prose and earlier prose2 versions applied the Gaussian σ→FWHM factor to α,
which overstated the FWHM about 2.7× at β ≈ 4 and scaled FWHM-based apertures
by the same factor.

The whole ring must stay 2 px inside the nearest Gaia source contributing ≥10%
of the target flux (Δmag < 2.5). When a neighbour is in the way, the pipeline
first drops the largest apertures, then shrinks the ring to its 10 px minimum
width, and finally falls back to a single r90 aperture with a reduced gap
while keeping the ring 10 px wide.
Each step that lowers the requested gap or sky area logs a warning; if even the
last step would enclose the neighbour, the run stops and asks for a custom grid.
With `--annulus_pix RIN,ROUT`, the supplied radii set the nominal ring (still
shifted inward off contaminants) and the automatic apertures extend up to its
inner edge without a gap.

If the selected aperture is the largest in the grid, the log warns that the
optimum probably lies outside the grid; inspect the field or pass a wider
`--aper_radii`/`--annulus` grid.

Gaia rows are cached as raw Gaia DR4 cones (J2017.5, each row's `ref_epoch`)
under `~/.cache/prose_photometry/gaia_cone/v3/`, named by center, release and
radius (e.g. `ra243.94088_dec+17.02390_gaiadr4_r23.9am.csv`; the radius is
rounded down, so
a name never claims more sky than was queried). A frame needs a cone of one
frame diagonal around the target, and any cached cone containing it is reused,
whatever the instrument or observing date. The rows are then propagated to the
frame date and trimmed to the frame with its WCS. Gaia is queried only when no
cached cone covers the frame (for example, a wider-field instrument), and a new
cone is 10% plus 1 arcmin wider than needed. Cones are downloaded completely,
in synchronous TAP pages of 2,000 rows keyed on Gaia `source_id` (30 s per
service attempt; later pages start with the service that answered the previous
one, so a stalled archive costs one timeout per cone, not one per page),
keeping only the designation, `source_id`, position, proper motion and G
magnitude; a cone is cached only after its last page arrives. The
reference-WCS check and target proper-motion lookup reuse covering cones. If
Gaia is unreachable, the widest overlapping cached cone is used with a warning,
and if none exists an FWHM-only annulus is used (#105). Automatic sizing logs
this fallback so muscatdb can display the completed job as “Done with
warnings.” To set an explicit grid (and skip the Gaia
query entirely), use `--aper_radii MIN,MAX,DR` together with
`--annulus RIN,ROUT`. The grid is **inclusive of MAX** (`10,20,2` →
`[10, 12, 14, 16, 18, 20]`). `--aper_unit` selects the unit for both flags:

```shell
# radii in pixels
python -m prose.scripts.run_photometry ... \
    --aper_radii 10,40,3 --annulus 44,52 --aper_unit pix

# radii in units of the per-image FWHM
python -m prose.scripts.run_photometry ... \
    --aper_radii 1,5,0.5 --annulus 6,8 --aper_unit fwhm
```

`--annulus` is required whenever `--aper_radii` is given, and `--annulus` /
`--aper_unit` only apply together with `--aper_radii`. `--annulus_gap` applies
only when both the aperture radii and sky annulus radii are automatic.

### Reliability notes

- **Malformed coordinates.** MuSCAT2/TCS headers can write a sexagesimal
  seconds field outside `[0, 60)` (e.g. DEC `+20:11:181`); these are parsed by
  carrying the overflow instead of failing, so WCS solving and Gaia queries
  proceed.
- **Network timeouts.** Every external query (Gaia, SIMBAD, MAST/TIC, and the
  BJD service) is bounded by a wall-clock timeout
  (`prose.utils.NETWORK_TIMEOUT_S`, 30 s) so an unreachable service degrades to
  a cached result or skips astrometry rather than hanging the run.
- **Gaia mirrors.** Gaia lookups read DR4 (J2017.5) from the ESA archive,
  then the [ARI Heidelberg mirror](https://gaia.ari.uni-heidelberg.de/), which
  no longer serves DR2 or DR3 (#131). VizieR is the last resort and still
  serves DR2 (J2015.5), with the catalog's native field names mapped to the
  Gaia ones. Each service has its own timeout, and every failed one is logged
  as a warning. The ESA lookup uses its TAP endpoint directly so archive
  maintenance pages stay out of the photometry log. Every row carries its `ref_epoch`, so rows from either release
  are propagated from their own epoch. A cone is never assembled from pages of
  two releases: if a later page comes from another release, the whole cone is
  re-read once from that service. A DR2 answer is used for the run but not
  cached, and DR2 cones
  cached by earlier versions (`gaia_cone/v2`) are read only when every service
  fails.
- **astrometry.net solves.** The solve log now includes the nova submission id
  and status URL, and says whether the solver failed or timed out. If the first
  calibrated frame of a band does not solve, the middle and last frames are
  tried before the band continues without astrometry.
  With `--target_coord`, the solve searches 0.5 deg around the target, not
  around the header pointing. On some MuSCAT2 nights every frame records the
  same placeholder pointing at Dec +28:17 (the site latitude), so a header hint
  sends each solve to the wrong sky; a header pointing more than 1 deg from the
  target is logged. If either header coordinate is missing or outside its sky
  range, the solver keeps the available scale hints and uses the supplied
  target coordinate when available. Without `--target_coord`, a header pointing
  that fails once is dropped for the remaining frames, which are solved with
  scale hints only.
- **Comparison-star bounds.** Out-of-range `--cID` values are dropped with a
  warning and fall back to automatic selection rather than crashing.
  `--tID`, `--cID` and `--avoid_cids` are zero-based and reject negative
  values at parse time (Python would otherwise count them from the end of the
  source list and pick another star).
- **Noise model and pixel scale.** Each band's reference logs the gain and
  read noise behind the `Err` column and where each came from (header
  keyword, `.telescope` file, or generic default); a generic default, which
  is not a measured value, is logged as a warning. The pixel scale is taken
  from `PIXSCALE`, then the instrument table; if neither exists, the MuSCAT3/4
  value 0.267 arcsec/px is assumed with a warning.
- **BJD offset.** The GJD-UTC → BJD-TDB offset warns when its magnitude
  exceeds 16.8 min, whether it is positive or negative.
- **Summary plot titles.** Multi-band figures show each band's target index
  (`tID=g:5 r:7`) when self-referenced bands number their sources differently.
- **Avoided stars.** With `--ref_band`, IDs passed to `--avoid_cids` are
  excluded from comparison-star selection and omitted from each `…_ref.png`.
- **Reference WCS check.** Before matching the target, the reference frame's
  WCS is checked against Gaia: the brightest Gaia stars it projects into the
  frame must land within 3 px of at least half of the detected sources. This
  catches a WCS copied from another frame of a drifting night (MuSCAT2 writes
  one astrometry.net solution into every frame), BANZAI's approximate
  `WCSERR != 0` solutions, and frames with no WCS at all. When the check
  fails but at least six stars match, prose first fits an affine TAN solution
  to mutual nearest neighbours. This corrects unequal axis scales and shear.
  At least four additional stars must independently match within 3 px, and
  the solution must pass the original whole-frame check. Otherwise the
  frame is solved against Gaia from the detections alone: every
  pair of bright detections is matched with every Gaia pair of the same
  length (the pixel scale is known), in both parities, and the solution must
  match at least four stars and pass the same check. Equally supported
  fits that disagree by more than 6 px at any frame corner are ambiguous. A passing solution replaces the WCS for target matching, Gaia
  aperture sizing and plots. The log names the WCS used and its match counts
  (`reference WCS gaia_refit (trusted); Gaia matches: header 0/22, refit
  22/22`). If Gaia is unreachable or there are too few detections to check,
  target matching can still use a celestial header WCS if BANZAI has not flagged it as failed. If Gaia contradicts the header
  and the refit fails, the band needs an independent target pixel from
  another band or an explicit `--tID`.
- **Unlocated target.** If no detected source lies within 5 arcsec of the
  target coordinate and a trusted WCS places it on the detector, the pipeline
  adds a source at that pixel and records `added_at_trusted_wcs`. A Gaia-verified
  solution or a solved BANZAI header qualifies, unless Gaia contradicts it.
  Without a trusted on-chip position, a self-referenced band is retried after the other
  bands, using a target pixel they independently matched with their header
  WCS or a Gaia refit. A successful refit can supply that pixel even on a
  night where all reference headers lack WCS. Cameras do not share detector
  pixels (on TOI-5012 MuSCAT4 the z_narrow camera puts the target 67 px from
  the others), so the other bands' detected fields are registered onto this
  band's detections (twirl quad matching, at least 6 agreeing stars) and their
  target is carried through that transform (#126); their raw pixel is used
  only when no field registers. A band whose WCS match disagrees with the
  registered target is excluded from both forms of inference. If registered donors
  disagree on this camera, the band requires an independent target identification. If that also fails, or
  no band located the target, the band fails with an error naming the nearest
  source and its separation. The pipeline no longer reduces the brightest
  source in its place. Pass `--tID` to choose the target.
- **Target name resolution.** If MAST cannot resolve `--target_name`, the pipeline
  tries SIMBAD. It accepts both decimal-degree coordinates and the sexagesimal
  coordinates returned by older astroquery versions.
- **Proper motion.** Name resolvers (MAST, SIMBAD) return J2000 positions, so a
  star moving faster than ~0.2 arcsec/yr is more than 5 arcsec from that
  position by now. Before any matching, the target is identified as the Gaia
  source whose proper-motion track passes within 2 arcsec of the input
  coordinate (J2000, the Gaia epoch, or the observing night all match), and its
  position on the night of the first frame is used everywhere: source
  matching, Gaia aperture sizing, nearby-star screening, plots and BJD. The log
  names the Gaia source, its proper motion, and how far it moved. When several
  sources pass, the one closest to the coordinate at J2000, the Gaia epoch or
  the observing date wins, and a warning asks you to check the target. The log
  names the release and the full source ID (`target = Gaia DR4
  5967316205475394432`); DR4 IDs differ from the DR2 IDs used by TIC v8 and
  ExoFOP. Cached Gaia cones hold catalogue-epoch rows and are propagated to
  each frame's date at run time. If the target lookup fails online, a covering
  legacy DR2 cone also supplies the target proper motion. If no Gaia data are
  available, the frame has no date, or no source matches, the input
  coordinate is used unchanged with a warning. Where a step needs the target's
  Gaia row (annulus contamination, the nearby-stars table, the cutout
  overlay), it accepts only a row within 2 arcsec of the target, never just
  the nearest one; with no such row, aperture sizing falls back to FWHM-only
  geometry and the nearby-stars table is left empty, each with a warning.
- **Exit status.** `0` when every band was reduced, `1` when none was (or the
  input was invalid), and `3` when only some bands were reduced. The final
  `photometry PARTIAL FAILURE` / `photometry FAILED` line names each failed
  band with a short reason, e.g. `target not located, set --tID: gp, rp`.

### Time handling (GJD-UTC → BJD-TDB)

The per-frame time axis is read from each instrument's header via the
`prose2/data/*.telescope` definitions (`keyword_jd` + `jd_scale`).  Header
conventions differ by instrument **and changed over time**, so the telescope
files are configured per-convention:

| Instrument (era) | Header format | Time keyword | Resolves to |
|---|---|---|---|
| MuSCAT (1), all eras | `INSTRUME=MuSCAT`, date-only `DATE-OBS` | `MJD-STRT` | `muscat_*.telescope` |
| MuSCAT2, all eras | `INSTRUME=MuSCAT2`, date-only `DATE-OBS` | `MJD-STRT` | `muscat2_*.telescope` |
| MuSCAT3 (≤2020, OAO) | `INSTRUME=MuSCAT3`, date-only `DATE-OBS` | `MJD-STRT` | `muscat3_*.telescope` |
| MuSCAT3 (≥2021, LCO) / MuSCAT4 | `INSTRUME=ep0x`, full-timestamp `DATE-OBS` | `MJD-OBS` | prose built-in `2m0-0x` |

For the OAO-style MuSCAT/MuSCAT2/MuSCAT3 frames the only time in the header is
`MJD-STRT` (`DATE-OBS` carries the **date only**), so those telescope files set
`keyword_jd: MJD-STRT` and `jd_scale: mjd`; `normalize_time_to_jd` then shifts
MJD→JD. Earlier these files pointed `keyword_jd` at the non-existent `JD`
keyword, so prose silently fell back to `Time(DATE-OBS).jd` and **collapsed
every frame to midnight** — a constant, ~hours-wrong time axis (and therefore a
meaningless BJD). LCO BANZAI frames (MuSCAT3 2021+, all MuSCAT4) match prose's
built-in `2m0-0x` telescopes instead and carry a full-timestamp `DATE-OBS`, so
they are unaffected.

> `MJD-STRT` is the **exposure start**, so OAO-style timestamps precede
> mid-exposure by `EXPTIME/2` (these headers carry no mid-exposure time).

## Example datasets

* sinistro: 250523
* muscat4 (broadband): 250416, 250512
* muscat3 (narrowband): 240122
* muscat4: 240128 (supply `--tID` manually)

## Note
Note: The gain and saturation limit are reflected in the FITS header keywords GAIN and and SATURATE, respectively, and those are set for each individual camera in the network. The units of the saturation limit will be ADU for raw images, and electrons for BANZAI-processed images. prose2 never applies gain, so the `_stacks` plot labels its axes with this same unit (see *Output products*).

Per-band telescope files (`MuSCAT2_g`, `MuSCAT2_r`, …) share the same
aliases (`MuSCAT2`, `TCS`). Each frame is matched to the file for its own
`FILTER`, by first letter (`z_s`, `zs` and `z` are one channel), so it gets
that channel's gain and read noise. If no single file matches the band (e.g.
`Na_D`), the plain alias match is kept.

MuSCAT3/MuSCAT4 BANZAI headers identify each channel's camera in `INSTRUME`
(MuSCAT3: `ep04` g, `ep02` r, `ep03` i, `ep05` z; MuSCAT4: `ep06` g, `ep07`
r, `ep08` i, `ep09` z), and narrowband filters use the same cameras. Each
`muscat3_*`/`muscat4_*` file lists its camera ID as an alias, so these frames
match their channel's file and read gain and read noise from the header
(`GAIN`, `RDNOISE`).

## Installation

prose2 builds on prose (Python 3). Install prose from
[PyPI](https://pypi.org/project/prose/):

```shell
pip install prose
```

or the latest development version:

```shell
pip install 'prose @ git+https://github.com/lgrcia/prose'
```

## Versioning and releases

prose2 versions are bumped automatically by
[release-please](https://github.com/googleapis/release-please) from
[conventional commit](https://www.conventionalcommits.org/) messages:
`fix:` bumps the patch version, `feat:` the minor version, and `feat!:` or a
`BREAKING CHANGE:` footer the major version. Other types (`chore:`, `docs:`,
`test:`, `ci:`, ...) do not trigger a release.

After each merge to `main`, the `prose/release-please` workflow opens or
updates a release PR that bumps `version` in both `[project]` and
`[tool.poetry]` of `pyproject.toml` and updates `CHANGELOG.md`. Merging that
PR tags `vX.Y.Z` and publishes a GitHub release. Never edit the version by
hand; `.release-please-manifest.json` records the last released version.

Before merging a release PR, run the release benchmark on ut2
(`python -m prose.scripts.release_benchmark`, see
[benchmarks/README.md](benchmarks/README.md)). It compares the candidate with
the previous release on real MuSCAT/MuSCAT2/3/4 and Sinistro nights: a
fixed-aperture check that must pass, and an automatic-selection report to paste
into the release PR.

An editable install (`pip install -e .`) keeps the version it had when it was
installed, so reinstall it after a release if you need `prose.__version__` to
match.

## Attribution

### Ballet centroiding

The optional `blocks.CentroidBallet` block uses the current JAX/Flax Ballet
model and Eloy-compatible `centroid_15x15.npz` weights. Install the `jax` extra
and instantiate the block without arguments to download the pretrained weights,
or pass `model_file` for offline use.

Compare Ballet, quadratic Photutils, and Gaussian2D on real MuSCAT3 frames with:

```bash
uv run python scripts/compare_centroids_muscat3.py /data/MuSCAT3/260119 \
    --camera ep02 --frames 20 --stars 50
```

`run_photometry` is built on prose. If you use it for research, please cite
[Garcia et al. 2022](https://ui.adsabs.harvard.edu/abs/2022MNRAS.509.4817G):

```
@ARTICLE{Garcia2022,
       author = {{Garcia}, Lionel J. and {Timmermans}, Mathilde and {Pozuelos}, Francisco J. and {Ducrot}, Elsa and {Gillon}, Micha{\"e}l and {Delrez}, Laetitia and {Wells}, Robert D. and {Jehin}, Emmanu{\"e}l},
        title = "{PROSE: a PYTHON framework for modular astronomical images processing}",
      journal = {\mnras},
     keywords = {instrumentation: detectors, methods: data analysis, planetary systems, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Earth and Planetary Astrophysics},
         year = 2022,
        month = feb,
       volume = {509},
       number = {4},
        pages = {4817-4828},
          doi = {10.1093/mnras/stab3113},
archivePrefix = {arXiv},
       eprint = {2111.02814},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2022MNRAS.509.4817G},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

See also how to cite the dependencies of your sequences
[here](https://prose.readthedocs.io/en/latest/ipynb/acknowledgement.html).

### Suggested methods-paragraph template

If `run_photometry` produced the light curves in a paper, here is a template
Methods paragraph — adapt the calibration clause and instrument/band/date
details to your dataset, the rest matches the pipeline described above:

> Light curves were extracted from \[BANZAI-calibrated / dark-and-flat
> calibrated\] science frames using a `prose`-based pipeline
> \citep{Garcia2022} (`prose/scripts/run_photometry.py`). For each band,
> frames were grouped and a reference image was built from a quality-vetted
> frame, on which sources were detected and modeled with a median ePSF plus
> a 2D Gaussian fit. The target was located via a WCS/Gaia cross-match to the
> target coordinate, and aperture radii were scaled to the reference-frame
> FWHM and capped by a sky annulus sized to exclude Gaia neighbours
> contributing $\geq10\%$ of the target flux ($\Delta G < 2.5$ mag). Aperture
> photometry was measured frame-by-frame in parallel across the full time
> series, and relative (differential) photometry was computed with the
> automated ensemble comparison-star algorithm of \citet{Broeg2005}. Frame
> timestamps were converted from UTC to BJD$_\mathrm{TDB}$ using the
> observatory site location recorded in the header.

Per-point flux uncertainties are propagated analytically from a simplified
CCD noise model (`GetFluxes.get_error` in `prose/blocks/utils.py`): aperture
Poisson noise, sky Poisson noise, read noise, and a digitization term, summed
in quadrature over the aperture area, then combined with the Broeg (2005)
artificial-comparison-curve error in quadrature during differential
photometry. **No scintillation term is applied by default.** With
`--scintillation` the pipeline adds one per star and frame (Osborn et al.
2015, see [Scintillation](#scintillation)); without it, name that caveat
explicitly if a paper states uncertainties are "analytically propagated."

```bibtex
@ARTICLE{Garcia2022,
       author = {{Garcia}, Lionel J. and {Timmermans}, Mathilde and {Pozuelos}, Francisco J. and {Ducrot}, Elsa and {Gillon}, Micha{\"e}l and {Delrez}, Laetitia and {Wells}, Robert D. and {Jehin}, Emmanu{\"e}l},
        title = "{PROSE: a PYTHON framework for modular astronomical images processing}",
      journal = {\mnras},
     keywords = {instrumentation: detectors, methods: data analysis, planetary systems, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Earth and Planetary Astrophysics},
         year = 2022,
        month = feb,
       volume = {509},
       number = {4},
        pages = {4817-4828},
          doi = {10.1093/mnras/stab3113},
archivePrefix = {arXiv},
       eprint = {2111.02814},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2022MNRAS.509.4817G},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{Broeg2005,
       author = {{Broeg}, Ch. and {Fern{\'a}ndez}, M. and {Neuh{\"a}user}, R.},
        title = "{A new algorithm for differential photometry: computing an optimum artificial comparison star}",
      journal = {Astronomische Nachrichten},
     keywords = {methods: observational, methods: statistical, techniques: photometric},
         year = 2005,
        month = feb,
       volume = {326},
       number = {2},
        pages = {134-142},
          doi = {10.1002/asna.200410350},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2005AN....326..134B},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```


### Local astrometry.net plate solving

An optional local backend runs `solve-field` offline. It needs no nova API key
and never falls back to an upload. Existing `astrometry.net`/nova and `twirl`
methods and defaults remain available. This backend requires a POSIX host.

With either backend, the calibrators write the solved WCS into every calibrated
frame. If a write fails, they warn and name each frame that still needs a WCS,
and they report "injected into N of M files" instead of claiming the whole
batch. The solution is still saved under `.wcs/`.

Install [astrometry.net](https://astrometrynet.readthedocs.io/en/latest/build.html)
separately and make `solve-field` available on PATH (or pass `--solve-field`).
Download [prebuilt reference indexes](https://data.astrometry.net/)
covering the field sizes and sky regions you observe. The project currently
recommends Tycho-2 + Gaia-DR2 5200-series LIGHT indexes for fields below one
degree; the older 4200 series uses 2MASS. Index scale numbers describe
star-pattern diameters, not image widths. For typical full-frame MuSCAT/MuSCAT2
images, scales 0–3 (2–8 arcminute patterns), such as 5200–5203, are a starting
range to benchmark;
check the actual dimensions, binning and pixel scale before selecting indexes.
Include every required sky tile at each chosen scale. No indexes are downloaded
automatically. [Building custom indexes](https://astrometrynet.readthedocs.io/en/latest/build-index.html)
is optional.

Create a backend configuration with absolute paths, for example
`$HOME/astrometry/astrometry.cfg`:

```text
add_path /absolute/path/to/astrometry/indexes
autoindex
```

Solve one calibrated image and save a sidecar without changing the image:

```sh
solve-wcs --fits /data/example_calibrated.fits --backend local \
  --astrometry-config "$HOME/astrometry/astrometry.cfg" \
  --wcs-output /data/example.wcs.fits --timeout 120 --verbose
```

Without `--wcs-output`, the sidecar is `<input_stem>_wcs.fits` beside the input.
Local standalone solving rejects `--out-dir` unless `--dry-run` is given, and
rejects an output path equal to the input. The nova path retains its existing
explicit directory-injection behavior.

For MuSCAT/MuSCAT2 calibration, use `--solve-wcs astrometry-local` on either
`prose.scripts.calibrate_muscat` or `prose.scripts.calibrate_muscat2`. Photometry
forwards the local options to calibration:

```sh
photometry --data_dir /data/MuSCAT2/night --target_name TARGET \
  --wcs-method astrometry-local \
  --astrometry-config "$HOME/astrometry/astrometry.cfg" \
  --astrometry-timeout 120
```

Calibration tries the first, middle and last generated calibrated frames until
one yields a valid solution. It applies that solution only to this band's
generated calibrated files and caches `.wcs/<band>_astrometry-local.wcs.fits`.
Raw frames remain unchanged. BANZAI instruments retain their existing header WCS.
Header pointing and pixel-scale hints constrain the search; positive `PIXSCALE`,
`SECPIX` or `CCDSCALE` values precede instrument scale defaults. The local result
must have celestial axes and a pixel scale within 20% of that hint.

Each local attempt has a CPU limit and a wall deadline (300 seconds by default,
including lock wait). The backend configuration can impose a lower CPU limit.
Only one local solve runs per user/host at a time, even across photometry jobs.
The default lock is `~/temp/prose-astrometry.lock`; service accounts can share an
absolute `PROSE_ASTROMETRY_LOCK` path. The lock file persists and is released by
the OS when the process exits. Workspaces and child-process temporary files live
under `~/temp` or `--astrometry-temp-dir` and are cleaned after each attempt.
Timeouts, interrupts and SIGTERM cancellation of the main solving thread stop
the solver's process group. Failures log the solver output tail and return no WCS.

Offline tests exercise a real fake-executable subprocess, without indexes or
network access. To run the optional real-frame check after installing indexes:

```sh
PROSE_LOCAL_ASTROMETRY_TEST_FITS=/data/example_calibrated.fits \
PROSE_LOCAL_ASTROMETRY_TEST_CONFIG="$HOME/astrometry/astrometry.cfg" \
uv run pytest tests/scripts/test_astrometry_local.py -k real_local_solver
```


### Benchmark local versus online astrometry.net

Run the same explicitly selected calibrated frames through both backends:

```sh
uv run python -m prose.scripts.benchmark_astrometry \
  '/data/MuSCAT2/night_calibrated/*_calibrated.fits' \
  --astrometry-config "$HOME/astrometry/astrometry.cfg" \
  --index-label 'Tycho-2 + Gaia-DR2 5200-5203 LIGHT, chosen sky tiles' \
  --limit 3 --repeats 1 --astrometry-timeout 120 \
  --output-dir "$HOME/temp/astrometry-comparison"
```

This needs an installed local solver, suitable indexes, and
`ASTROMETRY_NET_API_KEY` (or astroquery's configured key). It uploads image pixels
to nova, requesting private visibility by default (`--publicly-visible n`). Public
visibility can be selected explicitly with `--publicly-visible y`. Original FITS
files are never edited. The output directory must be new.

The runner extracts the first 2D image HDU, including compressed images, into a
single-HDU probe with only pointing and pixel-scale hints. Existing WCS/SIP and
other distortion metadata are excluded so neither backend can reuse an existing
solution. Both receive the exact same probe. Local and online order alternates
between pairs. Solves run serially, with a 10-second minimum delay after a nova
attempt before the next nova attempt (`--online-delay`). Defaults limit the run
to three frames and one attempt per backend per frame; increase `--limit` or
`--repeats` explicitly for a larger experiment.

The new experiment directory contains:

- `results.json`: inputs and probe checksums, selected HDUs, settings, source-code
  hashes, package/solver versions, config checksum, per-attempt status and timing,
  per-pair WCS differences, and aggregate results.
- `results.csv`: the paired results flattened into columns for analysis.
- `inputs/`, `wcs/`, and `logs/`: exact uploaded probes, returned WCS sidecars
  (including rejected solutions), and individual solver logs.

Timing measures each backend call end to end. Local time includes extraction,
index loading/search and any lock wait; online time includes upload, queueing,
solving and polling. Staging copies, benchmark validation and request pacing are
outside these measurements. Both results undergo the same finite-parameter,
celestial-axis and header-scale validation. Reports distinguish returned solutions from accepted
solutions, include failures in overall timing and success rates, and calculate
the paired nova/local time ratio only where both solutions were accepted.
Timeouts use the existing backend contracts; nova's timeout does not cancel its
server job and is not a strict wall limit on every network operation.

WCS comparisons sample a 5-by-5 grid over the full image (`--grid-size`), using
zero-based pixel centres. They report centre separation and grid median, RMS,
95th-percentile and maximum angular differences in arcseconds. Pixel differences
transform local sky positions through the online WCS. This catches orientation
and distortion differences that a centre-only comparison misses. Aggregate WCS
agreement statistics appear alongside timing and success counts. Agreement is
not accuracy against an independent catalog. OS/index caches and nova service
load are uncontrolled, so repeated timings should not be described as guaranteed
cold-cache or solver-CPU benchmarks. Record the exact index catalog/release and
scale/tile coverage with `--index-label`; the config checksum does not checksum
the index files themselves.

Reports are checkpointed after each attempt, with unavailable metrics as null
and displayed/serialized numbers limited to six decimal places. A completed
benchmark exits successfully even if individual solves fail; setup failures exit
with code 2. Offline tests verify known positional offsets, rotation, distortion,
compressed-image staging, failure accounting, and request pacing.


#### Recorded MuSCAT2 comparison (2026-10-18)

The [JSON report](benchmarks/astrometry/2026-10-18-muscat2/results.json) and
[paired CSV](benchmarks/astrometry/2026-10-18-muscat2/results.csv) record one
calibrated TOI07475.01 frame per band from 2026-03-10 (1024 × 1024 pixels,
0.5-second exposures). Both backends received identical WCS-free copies and the
same pointing/scale hints. Original FITS checksums were unchanged after the run.
Local astrometry.net 0.98 used Tycho-2 + Gaia-DR2 5200–5203 LIGHT, XY HEALPix 26
at nside 2. Both backends received a 120-second timeout setting; local enforces a
wall deadline, whereas nova's network operations can extend beyond its solve
budget. Upload visibility was private.

| Band | Local wall time (s) | Nova wall time (s) | Grid RMS difference (arcsec) | Grid RMS difference (pixels) |
| --- | ---: | ---: | ---: | ---: |
| g | timeout at 120.01 | 10.64 | unavailable | unavailable |
| r | 15.12 | 16.58 | 3.146 | 7.240 |
| i | 2.20 | 10.09 | 0.455 | 1.047 |
| z_s | 1.90 | 12.03 | 0.772 | 1.764 |

Local returned a WCS passing the basic sanity checks in 3/4 attempts; nova did
so in 4/4. Timing comparisons among the three paired successes exclude the
local g timeout. This small, single-target run does not establish a general
speedup or a default replacement for nova. The r solutions disagree by up to
7.497 arcsec on the grid, despite passing the celestial/scale checks; neither
solution was validated against an independent truth catalog. The g source list
also differed between local and nova extraction (943 versus 270 sources); the
cause of its local timeout has not been isolated.

This was one repetition per frame with uncontrolled OS/server caches. The g
frame had earlier local and nova verification attempts. Bulk index downloads
finished before the recorded benchmark began. WCS differences use a 5-by-5 grid
covering the image, rather than just the field centre.

The host installation is user-local: `~/.local/bin/solve-field` wraps Ubuntu's
`0.98+dfsg-1build1` binaries under `~/.local/opt/astrometry-0.98`, without changing
system packages or prose conda dependencies. `~/astrometry/astrometry.cfg`
selects the installed directories. The initial installation included full-sky
2MASS 4200–4203
(192 checksum-verified files, 29.014 GiB) plus the four regional Gaia LIGHT
files used here (approximately 646 MiB); the Gaia coverage is not all sky.
The original `~/astrometry/gaia-field.cfg` used autoindex with those four Gaia
files; later downloads expanded that directory. To reproduce this initial run,
select only the four 5200–5203 tile-26 files explicitly.
Package/index checksum manifests and installation details are retained beside
the installed tools and indexes. The packaged solver's Python helpers use their
private Ubuntu dependencies; the benchmark itself runs in the prose conda env.

#### Seven-instrument comparison (2026-10-18)

A [second recorded run](benchmarks/astrometry/2026-10-18-multi-instrument/README.md)
compares 16 calibrated frames across MuSCAT, MuSCAT2, MuSCAT3, MuSCAT4, Sinistro,
SBIG, and QHY600, using Gaia LIGHT scales 5200–5206 with verified regional sky
coverage. Both backends returned WCS solutions passing the basic checks in 14/16
attempts. Local timed out on MuSCAT2 g and finished without solving one SBIG frame;
nova's two missing WCS results were connection failures. Local SBIG wall times
were 87–102 seconds versus 13–16 seconds online. MuSCAT2 r solutions disagreed by
3.146 arcsec RMS. The report includes per-instrument timings, every attempt,
logs, generated WCS metadata, exact configs, index checksums, and source-integrity
checks. Pairwise WCS agreement is not independent astrometric accuracy.

The host now has 42 regional Gaia LIGHT index files (4.279 GiB), covering XY tiles
0, 1, 26, 30, 32, and 47 at nside 2 and scales 5200–5206. This is not all-sky Gaia
coverage. The new report archives explicit per-instrument configs so subsequent
index downloads do not change their selections.

### Selective diagnostic plots

Use `--plots all` (default), `reference`, `summary`, or `none` to select diagnostic PNGs. Reference plots include source/aperture/alignment/cutout and stack views; summary plots include light curves, raw flux, covariates, and the per-band covariate figures. CSV/NPZ products and the separately requested `--gif` remain independent. SIMBAD annotation queries are skipped when reference plots are disabled.

### Re-differencing from the flux datacube

`--save_flux_datacube` (off by default, skipped under `--test_run`) writes
`…_flux_datacube.npz`: per band, every detected star's flux and error at every
aperture (float32, compressed), on exactly the frames of the final light curve
(after the missing-target cut, sigma clipping and NaN imputation), plus the
default comparison weights and the pool of stars the automatic selection could
have chosen. Star IDs are those on `…_ref.png` (reference-band IDs under
`--ref_band`).

`prose.scripts.rediff_lightcurves` re-differences the target against another
set of comparison stars or another aperture without re-running photometry.
Custom sets use equal weights, as `--cID` does; the default curve is rebuilt
from the stored weights (Broeg et al. 2005 in auto mode), so it matches the
pipeline CSV. Each mode prints one JSON object:

```bash
# selectable stars, default comparisons and weights, aperture radii
python -m prose.scripts.rediff_lightcurves RESULTS_DIR --info
# compare a custom set with the default (scatter metrics + overlay PNG); writes nothing
python -m prose.scripts.rediff_lightcurves RESULTS_DIR --select g=3,5,7@4 --preview cmp.png
# same, with the custom curve drawn 0.02 (relative flux) below the default
python -m prose.scripts.rediff_lightcurves RESULTS_DIR --select g=3,5,7@4 --preview cmp.png --offset 0.02
# adopt it: overwrite Flux/Err in the band CSV and regenerate *_lightcurves.png
python -m prose.scripts.rediff_lightcurves RESULTS_DIR --select g=3,5,7@4 --apply \
    --target TOI-1234 --inst muscat3 --date 250101
```

`--select BAND=IDS@APERTURE_INDEX` is repeatable, one per band. `--apply`
refuses when the CSV rows no longer match the datacube frames (for example
after a `postprocess_lightcurves --apply` clip), so undo that first.

### Precision options for faint targets

By default the comparison ensemble grows in Broeg-weight order until the
target's binned scatter stops improving. The Broeg weights are estimated on a
copy of the fluxes in which each star's outliers relative to the per-frame
median of all stars are capped at 4 robust σ where that ratio is defined.
Frequent cosmic-ray hits on faint stars then lower their weight, while one hit
does not demote a good star. The
aperture is the one with the
lowest target point-to-point scatter, unless its flux drifts relative to larger
apertures. On faint, defocused targets this can
keep only a few stars, and it tunes both choices on the target itself, which
biases the reported scatter low and can absorb part of a shallow transit
(muscat-team/muscatdb#445). The options below change this. All are off by
default, and `prose.precision` holds the algorithms.

| Option | Effect |
|---|---|
| `--comp_ensemble bright` | Use every comparison at least `--comp_min_flux_frac` (default 0.3) × the target's mean flux. Repeatedly drop stars whose check light curve (the star against the others) has a robust standard deviation, relative to its error model, above 2× the ensemble median. This catches noisy stars and variables. Weights are proportional to flux, so this is the same as summing the stars. |
| `--comp_criterion check` | Choose the greedy ensemble size (Broeg ranking of the comparisons only) and the aperture from a *predicted* target scatter: the target's error model plus the comparison stars' empirical noise, measured on their check light curves. The target series is never used. With `--cID` it chooses the aperture only. |
| `--clip_star_sigma N` | Find comparison-star samples more than N sigma from a running median (`--clip_star_window`, default 11 frames) of their check light curve, in any aperture, and leave each one out of that frame's comparison ensemble (#107). The other frames still use the star, and no flux value is invented. This removes single-star spikes such as cosmic rays, which `--sig_flux` (target only) misses. The target is never modified. Off by default. On a cloudy night with only a few comparison stars it can increase the light-curve scatter, because leaving one star out changes that frame's ensemble a lot (2 to 3 stars in the V1298 Tau test in #108); compare with a run without it. |

The clipping threshold widens on exposures with larger flux uncertainties or
excess scatter across the comparison stars, including low-transparency frames.
Each comparison is normalized over every frame, with its clipped samples
filled at that frame's ensemble level, so leaving a sample out does not shift
the ensemble level. The filled values are also used to choose the ensemble and
aperture, so that a spike does not skew the weights, but never enter the light
curve.

The options combine, e.g.
`--comp_ensemble bright --comp_criterion check --clip_star_sigma 5`. With
`--save_flux_datacube` the cube holds the measured fluxes, a per-band
`clipped` (star, frame) mask, and the weights actually used.
`rediff_lightcurves` leaves clipped samples out of their frames the same way,
so `--info` and the rebuilt default curve still match the pipeline CSV.

### Photometry worker controls

Use `--workers N --chunksize M` to tune science-frame multiprocessing. Defaults preserve CPU-count workers and one frame per task. Benchmark representative nights against RAM and storage throughput; for process-parallel runs, set numerical-library thread limits such as `OPENBLAS_NUM_THREADS=1` before starting Python. These flags control science photometry, not reference-quality candidate selection.

### Worker reference storage

Parallel workers initialize their immutable array store once. Each frame still unpickles block and loader state, including fresh closure state, but arrays a block lists in `worker_shared_arrays` are resolved from that store instead of being copied per frame. Those arrays become read-only within each worker. Twirl alignment retains a lightweight reference WCS instead of CCD pixels and opts its reference arrays into reuse. No memory is shared across independent runs.

### Failing frames

In a parallel sequence, a frame that raises while loading or in any block is discarded and the rest of the band continues. The stage and error are logged per frame with the file name (`frame 3 discarded: …/f003.fits: load raised OSError: …`) and kept in `SequenceParallel.errors`. If every frame fails, the sequence raises with the first error, because that points at the input set or a block rather than one bad frame.

### Worker process failures

Science frames run in a `concurrent.futures.ProcessPoolExecutor` (with the `multiprocess` context). If a worker process dies, e.g. killed for memory or crashed in native code, the sequence raises at once and the band fails. The old `multiprocessing.Pool` replaced the dead worker but never returned its task, so the run hung until it was killed from outside.

### Ensemble calculation cost

Differential ensemble sums use a total-minus-self reduction instead of constructing a dense star-by-star exclusion matrix. Arithmetic scales linearly in the number of stars per time sample; output dimensions and the existing uncertainty behavior are preserved. The separate uncertainty correction addresses its scientific formula.

### Incompatible automatic sky annuli

Automatic annulus selection raises a descriptive error when the minimum PSF clearance would re-enclose a known Gaia contaminant. Inspect the field and supply a custom aperture/annulus grid, or use neighbor modeling; the pipeline no longer presents impossible automatic geometry as uncontaminated.

### Normalization without comparison stars

`Fluxes.diff()` without comparison IDs returns normalized flux and, when supplied, normalized uncertainties. It no longer raises an uninitialized-variable exception.

### Binned measurement uncertainties

`Fluxes.bin()` combines independent measurement errors in quadrature along the time axis, retaining each aperture and star. Time-dependent covariates and aperture radii are binned with the measurements.

### Darks that do not match the science exposure

MuSCAT and MuSCAT2 darks are mostly a fixed bias level that does not grow with exposure time. Exposure-matched darks are used when available, including from nearby nights. Otherwise the master dark is subtracted unscaled, with a warning. `blocks.Calibration` scales darks by exposure only when a master bias is supplied. The log also warns when the sky is clearly negative after calibration.

Saved calibrated frames record the calibration version in the `CALVER` keyword. Frames in `--calib_dir` from an older version, including all frames saved before this keyword existed, are calibrated again automatically and overwritten.

### Signed calibration pixels

Calibration preserves finite negative pixel values, including valid bias/dark-subtracted noise. Invalid calibration results, such as division by a zero flat, remain NaN rather than becoming finite sentinel measurements.

### Photometry near detector edges

Sky annuli use only finite on-detector pixels; empty sky regions yield invalid measurements. Background subtraction uses the aperture area actually overlapping the image. Aperture metadata flags truncation: correct sky subtraction does not recover stellar light lost off the detector.

### Sparse-field comparison selection

Automatic differential photometry supports a single valid comparison, including a constant comparison. The ensemble search excludes the target and retains the best evaluated set even when improvement continues through the last candidate. No valid comparison raises a descriptive error.

### Detector and sky uncertainty units

Aperture errors use source-plus-sky Poisson variance in input count units and read noise converted from electrons by the gain. Sky subtraction adds the estimated variance of the sigma-clipped annulus median (Gaussian approximation). Correlated pixels, calibration-master uncertainty, and input variance-plane ingestion are not yet modeled; scintillation is added only with `--scintillation`.

### Scintillation

For bright stars in clear frames, atmospheric scintillation dominates the noise, so detector-only errors underestimate the real scatter. `--scintillation` adds it to every star's flux variance, frame by frame, using the modified Young approximation of Osborn et al. (2015, MNRAS 452, 1707, eq. 7):

σ² = 10⁻⁵ C_Y² D^(-4/3) t⁻¹ X³ exp(−2h / 8000 m)

with telescope diameter D [m] and site altitude h [m] from the telescope file, each frame's exposure time t [s] (`keyword_exposure_time`, normally `EXPTIME`) and airmass X (`keyword_airmass`). A frame without a valid airmass or exposure time takes the night's median. `C_Y` is the empirical correction: `--scintillation` alone uses 1.5, the median of the observatories Osborn et al. studied; site values range from about 1.3 to 1.8, e.g. `--scintillation 1.3`. Scintillation is largely uncorrelated between stars more than about an arcminute apart, so the term is per star and does not cancel in the comparison ensemble.

The larger errors feed the light-curve error column, `--clip_star_sigma`, and `--comp_criterion check` (the target's predicted scatter). The run log reports the median term, and the noise budget uses the median over the exposures retained in the light curve and lists it as `scintillation` next to photon, sky and read noise. The term is off by default while it is compared with real nights; the log warns when the telescope's diameter and altitude are generic defaults.

### Differential flux uncertainties

Differential errors propagate the variance of the weighted comparison mean and the full target/ensemble ratio. Weights and temporal normalization means are treated as fixed; covariance introduced by estimating them is not modeled.

### Target gaps in light curves

Frames with a nonfinite target measurement in any requested aperture are removed before comparison-star imputation. Target flux is never interpolated; the same frame mask is applied to times, uncertainties, covariates, and per-frame radii. This conservative policy can discard otherwise usable smaller-aperture measurements.

### Comparison-star gaps

The pipeline excludes comparison candidates missing in more than 10% of frames and logs their missing fractions. It also excludes candidates at or below zero flux in more than 10% of frames, checking each candidate across apertures before and after filling gaps. Gaps in the remaining comparisons are filled in both fluxes and uncertainties by interpolating against observation time. Samples outside the observed time range take the nearest observed value. The log reports the number of frames filled per star and the nonpositive fraction of each star excluded by that check. Explicit `--cID` comparisons get the same checks. The pipeline warns when it rejects an explicit comparison and falls back to automatic selection if none remain.

### Bad-pixel aperture validity

Aperture photometry explicitly masks nonfinite detector pixels and records effective area, masked area, and validity. Partial sums remain available on the image for diagnostics. `GetFluxes` rejects apertures touching invalid pixels, since a masked sum cannot recover missing stellar light. Unaffected apertures remain usable.

### Exposure midpoint timestamps

The production light-curve time axis uses each exposure midpoint before BJD conversion. Raw `Image.jd` remains unchanged for reference selection and JD exclusion. Telescope `time_reference` accepts `auto`, `start`, `midpoint`, or `end`. Auto recognizes MJD-STRT, MJD-OBS, and DATE-OBS as starts; generic JD remains unchanged, and FITS TIMEPIXR takes precedence. Explicit configuration overrides TIMEPIXR. Start/end corrections require a positive finite exposure time; missing timestamps are never replaced by frame numbers.

### Missing target protection

A target with no finite measurements is rejected instead of producing a normalized sentinel light curve. Target gaps are never interpolated or used as comparison stars; see Target gaps in light curves for how the affected frames are handled.

When target identification fails, each affected band writes
`*_unmatched_ref.png` in the results directory. Use the chart's source number
with `--tID` and pin its selected frame with `--refid`. Shared-reference runs
show the shared frame. Each run first removes failure charts left by earlier
runs, and a successful retry removes that band's failure chart.

Each completed reduction writes `band_outcomes.json` in its results directory,
including runs where every band failed. Version 1 records the target, test-run
flag, and one entry per requested band in request order. With automatic band
discovery, the denominator uses filters found for the target. Each entry gives
the outcome (`usable` or `failed`), zero-based target and comparison IDs in
that band's reference catalog, identification method, zero-based aperture
index, median aperture radius in pixels, and failure reason. `frames_total` and
`frames_discarded` count the frames given to the photometry and those it
dropped, for example because they could not be aligned; the log warns when more
than 10% are dropped. Unknown values are JSON null. An explicitly requested band
with no matching frames counts as failed. A partial reduction exits with code 3 and keeps its usable products.

## Testing

`uv run pytest` runs the unit tests and the end-to-end tests on simulated
nights. Two suites exercise the whole pipeline:

- **Simulated nights** (`tests/test_simulated_night.py`, marker
  `simulation`, about a minute, runs in CI). Seeded nights written by
  `tests/simulated_night.py`, after the prose photometry tutorial: Moffat PSF,
  photon, sky and read noise, a target with a known box transit, comparison
  and field stars, transparency changes, field drift with pointing jitter,
  rising airmass, exposure-start timestamps (`TIMEPIXR = 0`) and a TAN WCS.
  Each scenario goes through `run_band` offline (no Gaia) and checks the kept
  frames, the midpoint timestamps, the target identification, the airmass and
  drift covariates against the injected values, the aperture geometry, the
  recovered transit depth and the error model. Other scenarios cover a passing
  cloud, a variable comparison star (it must get no weight), and the
  tutorial's block sequence with bias, dark and vignetted flat frames. The
  calibration test also checks that the corrected sky is uniform in the corners.
  Paired nights with elongated stars check that the pipeline recovers a 1% transit
  and limits leakage from a resolved neighbour varying by 20% to 0.1% in flux.
- **Simulated hazards** (`tests/test_simulated_hazards.py`, marker
  `simulation`). Nights with the trouble real data brings, each checked
  against the injected truth:
  - **Bad frames:** an opaque-cloud frame is dropped. A wind-shake defocus
    shows up in the FWHM covariate and is clipped by `--sig_fwhm`. A
    satellite trail across a comparison star is removed by
    `--clip_star_sigma`; without that option it would leave a false dip
    deeper than 10σ.
  - **Seeing and scintillation:** the seeing degrades from 3 to 6 px while
    scintillation from the Osborn et al. (2015) model dominates the
    scatter. The FWHM covariate must follow the seeing and the transit must
    survive. The detector-only errors underestimate the scatter; with
    `--scintillation` the error model matches it again.
  - **Saturation:** comparison stars cross an LCO-style `SATURATE` limit
    only after the seeing sharpens, which the reference-frame screen cannot
    see. They must be excluded from the ensemble. A target that saturates
    must be reported with the right fraction of frames.
- **Command line** (`tests/test_simulated_cli.py`, marker `simulation`).
  Runs `run_photometry.main()` on a directory of mixed `gp`/`rp` frames and
  checks `band_outcomes.json` and each band's CSV: column layout, one row per
  exposure, `GJD_UTC` at the exposure midpoints, `BJD_TDB` equal to an astropy
  computation, airmass and transit depth. A rerun without `--overwrite` must
  not overwrite anything. `tests/test_bjd_without_site.py` covers a camera
  with no `SITE` keyword and no known instrument site. Its BJD_TDB is
  corrected at the geocentre, which is at most ~21 ms from the
  observatory's correction, and the run logs a warning; with
  `--use_barycorrpy`, which needs the site, it stops with a clear error.
- **Real nights** (`tests/test_realdata_muscat_db.py`, markers `realdata`
  and `slow`, host only). Runs `run_photometry` on the BANZAI-reduced `auto`
  datasets of `benchmarks/datasets.yaml` and checks each band's CSV against
  the per-frame records in muscat.db: at least 90% of science exposures must
  survive, each CSV timestamp must match a distinct exposure, the airmass
  agrees with that exposure's logged value, covariates are finite and the
  point-to-point scatter agrees with the error column. BJD_TDB must match an
  independent astropy computation of `DATE-OBS + EXPTIME / 2` to 50 ms; the
  database is not used for timestamps because LCO's `MJD-OBS`, which it
  stores, can differ from `DATE-OBS` by ~0.4 s (MuSCAT) to ~11 s (Sinistro).
  Multi-band nights are also checked across bands. Each camera's detected
  field is registered onto the first band's field, with no sky solution and
  the target left out of the fit. Every band's target must then land on the
  first band's target, at less than a quarter of the distance to any other
  star, and no worse than three times the field stars' median residual (with
  a one-pixel floor). Defocused nights such as V1298 Tau (FWHM 20–26 px)
  register to about 1.5 px; focused ones to about 0.2 px. The bands' time axes must also agree: each
  band's airmass, interpolated onto another band's BJD_TDB, must agree to
  0.02, which would catch a camera on a wrong clock.
  For TOI-5012, independent registrations from the g and i cameras must predict
  the selected z target within one pixel with the target excluded from each fit.
  A second reduction of the same MuSCAT4 exposures disables only the z-camera
  Gaia refit. The raw donor pixel misses every z detection by over 60 pixels.
  The cross-camera fallback must recover the control target, agree within one
  pixel with each donor's independent prediction, and retain the same exposures.
  Runs use the Gaia cones committed in `benchmarks/gaia_cones/` and never
  query Gaia, so a Gaia outage cannot change the results; a run that queries
  Gaia or falls back to the no-Gaia path fails
  (`test_runs_use_the_committed_gaia_cones`).
  Skipped unless `PROSE_REALDATA=1`:

  ```bash
  PROSE_REALDATA=1 TMPDIR=~/temp uv run pytest -m realdata tests/test_realdata_muscat_db.py
  ```

  To run just the TOI-5012 fallback regression on the first 40 science exposures per camera:

  ```bash
  PROSE_REALDATA=1 PROSE_REALDATA_ONLY=toi5012_muscat4_260802 PROSE_REALDATA_FRAMES=40 \
    uv run pytest -q tests/test_realdata_muscat_db.py::test_toi5012_recovers_z_target_when_gaia_refit_fails
  ```

  Set `PROSE_REALDATA_FRAMES=100` to reduce the first 100 science exposures
  per band in start-time order. Shorter bands use all available science
  exposures. Leave it unset to reduce the full night.
  `PROSE_REALDATA_ONLY` selects datasets by name,
  `PROSE_REALDATA_WORKERS` sets `--workers` (default 4) and `PROSE_MUSCAT_DB`
  points to another copy of the database.

The release benchmark (`benchmarks/README.md`) compares two installs on real
data and is separate from these tests.

The [upstream comparison](benchmarks/upstream_comparison/README.md) runs
upstream prose and prose2 through the same block pipeline on synthetic nights
with a known transit, and crosses flux extraction with differential photometry
to show which stage each difference comes from.
