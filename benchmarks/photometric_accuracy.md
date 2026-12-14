# Measuring absolute photometric accuracy on real observing nights

Can the reduction recover a known transit depth across instruments, focus settings and per-band brightness? In the #111 investigation, v3.10 and v3.11 agreed to 0.001 on all 120 artificial exposures but both missed the injected flux by more than 0.001 on 105. A bright defocused injection recovered a 1% transit to within 0.012 percentage points in both releases. The two faint compact injections gave depths of −0.377% and 2.111%. Each visit used one realization. Shot noise, background structure and systematic bias can all contribute. The true flux of the observed star on TOI-3884 frame 0197 remains unknown.

## Proposed target panel

Dates are observing-night identifiers. Entries identify archived visits or existing reductions to inspect. The qualification step below determines whether a visit can represent the intended condition. T is TESS magnitude, rounded to 0.1 mag. A magnitude in the TESS passband cannot stand in for measured g-band signal-to-noise.

| Instrument | Target and example night(s) | Benchmark role |
|---|---|---|
| MuSCAT | V1298 Tau, 2025-11-16 | Requested defocused control. Measure the stellar footprint separately in g, r and z-short. |
| MuSCAT | TOI-6715, requested focused control | Below the horizon at Okayama. Proposed northern substitute for review is WASP-104, 2019-03-01. Verify a compact profile before admission. |
| MuSCAT2 | V1298 Tau, 2020-11-05 | Requested defocused control, recorded as V1298Tau-c. Compare g, r, i and z-short with the three-channel MuSCAT result. |
| MuSCAT2 | TOI-6715, requested focused control | Below the horizon at Teide. Proposed substitute is WASP-104, 2020-02-27, already a fixed-ensemble release benchmark. Verify morphology independently for each band. |
| MuSCAT3 | TOI-3884, 2023-06-05 and 2024-02-19 | Faint-blue compact case, T=12.9. Retain 0197 for diagnosis. Freeze the second visit as a replication set for future algorithm changes and select a fresh blind night for final evaluation. |
| MuSCAT3 | V1298 Tau, 2024-11-12 and 2024-11-28 | Bright 6 mm defocus. Compare ring centering, aperture losses and a changing comparison ensemble. |
| MuSCAT3 | TOI-1355, 2026-10-21 and 2026-11-14 | Bright narrowband case, T=8.7. Compare g-narrow and Na D with i- and z-narrow. Retain the explicit target/comparison settings as a separate arm. |
| MuSCAT4 | TOI-6715, 2025-04-11, with 04-16 and 05-12 as additional visits | Requested target on a southern instrument, T=11.6. The April 11 broadband focus offsets are within 0.002 mm of zero. Confirm compact profiles from the images. |
| MuSCAT4 | V1298 Tau, 2023-12-30 | Same-star cross-instrument defocus control. Logged focus offsets span 5.99–6.00 mm in four broadband channels. |
| MuSCAT4 | WASP-96, 2023-10-27 | Intermediate defocus, 1.99–2.00 mm in four narrow bands. Tests the transition between a compact core and an obvious ring. |
| MuSCAT4 | TOI-5012, 2026-08-02 | In-focus narrowband case, T=11.4. Test faint channels, reference-star choice and the previously flagged scatter. |
| MuSCAT4 | TOI-3353, 2024-01-18, and TOI-3261, 2023-10-08 | Additional brightness span on one instrument, T=8.8 and 12.5. Qualify filter, sky level and focus before assigning strata. |
| Sinistro | TOI-942 b, 2026-11-02, and TOI-6715, 2025-05-09 | Existing i-band release control (T=11.0) and a cross-camera southern target. Keep telescope and site distinct; check exposure midpoints independently. |
| Sinistro | HIP 67522, 2025-06-26, and AU Mic, 2025-11-02/03 | Bright-star and variability stress tests. Use injected stars for depth truth. Test proximity to the linearity limit and preserve the site-night identifier. |
| QHY600 | HIP 67522, 2024-06-28, and TOI-5423.02, 2026-10-06 | Single-camera r-band comparison spanning a bright target and a T=12.6 target. The second night has multiple objects; filter on target and camera. |
| SBIG STL-6303 | V1298 Tau, 2022-11-07; KOI-620, 2018-06-29; TYC 1508-00669-1, 2022-09-13 and 09-20 | Archived r, wide and V observations. Check WCS success, image scale, filter and useful time baseline. Short V sequences can support pixel-level tests only. |
| kSIRIUS / optical camera (conditional on instrument support in #68) | TIC 427460223, 2026-11-03 | Extend to optical and near-infrared backgrounds after verifying supported filters, sky-subtraction state, usable dither positions and exposure count in each band. |

TOI-6715.01 is TIC 460950389 at declination −64.798°. Its maximum altitude is −9.37° at Okayama and −3.10° at Teide. Keep the two northern focused slots open until an observable compact-profile substitute is verified. Archive focus encoders for the two northern instruments use different conventions; equal numerical settings have no cross-instrument meaning. [NASA target record](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select%20toi%2Ctid%2Cdec%2Cst_tmag%20from%20toi%20where%20toi%3D%276715.01%27&format=csv) · [MuSCAT site definition](../data/muscat_g.telescope) · [MuSCAT2 site definition](../data/muscat2_g.telescope)

## Visit qualification and coverage

- Record camera, night, band, exposure and cadence, calibration provenance, gain, source counts in electrons, sky and read variance, saturation fraction, measured FWHM or ring radius, available comparisons, and nearest contaminant distance relative to the aperture. Identify the target on the reference image. Enforce the detector's linearity limit.
- Use provisional per-exposure target S/N bins of <30, 30–100 and >100. Tabulate the actual distribution and report any uncovered cells. Within each focus class inject the same faint, intermediate and bright levels so brightness and focus can be varied independently.
- Cover compact, intermediate and ring-shaped PSFs, blue/red and broad/narrow filters, low/high sky, isolated/crowded fields, passing clouds, comparison-star loss, and short/long cadence. Identify observed conditions from pixels and time series before assigning these labels. Include clean controls alongside artifact cases.
- Use independent visits for tuning and final evaluation. Freeze exact frame IDs, source identities, seeds, calibration settings, masks and exclusions before opening the held-out results. Require enough samples inside and outside the injected event for a depth estimate; report shorter sequences separately.

## Paired injection and decision rule

1. On each visit inject matched flat and 1% transit sources into several prescreened real sky locations. Use the same time sampling, drift, comparison stars and background for the pair. Couple stellar Poisson draws by thinning the flat counts for the transit. Repeat with independent seeds, locations and event phases. Record geometry and flux truth before reduction.
2. Run both releases on identical inputs with fixed aperture, annulus and comparisons. Repeat with exact injected centers, then change only the sky estimator. Exercise automatic selection separately. Include blank apertures, empirical held-out PSFs, and tests with and without known contaminants.
3. Report false depth for flat sources, recovered depth for transit sources, paired depth bias, median and tail per-frame errors, retained frames, normalized residuals and uncertainty coverage. Show individual visits alongside aggregates. Paired depth alone can hide a common sky error.
4. Predeclare a proposed equivalence margin of ±0.001 in normalized depth (0.1 percentage point). Estimate a 95% interval accounting for shared exposures, red noise and visit-level variation. Pass a qualified stratum only when the interval for mean paired bias lies inside the margin; label overlap inconclusive and intervals wholly beyond a margin biased. Report flat-source bias and interval coverage separately. A single visit cannot establish population-level performance.
5. Deliver a reproducible host benchmark, small synthetic CI tests for truth generation and scoring, a versioned manifest, per-visit results and a coverage table. Document missing strata and revisit the margin using the intended science requirement. Keep the existing release-to-release regression and its 0197 adjudication in #111 separately visible.

Related investigations cover local sky selection (#139), close-neighbor centering (#115), cosmic rays (#129) and timing on Sinistro (#127).
