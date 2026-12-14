# Measuring absolute photometric accuracy on real observing nights

Can the reduction recover a known transit depth across instruments, focus settings and per-band brightness? In the #111 investigation, v3.10 and v3.11 agreed to 0.001 on all 120 artificial exposures but both missed the injected flux by more than 0.001 on 105. A bright defocused injection recovered a 1% transit to within 0.012 percentage points in both releases. The two faint compact injections gave depths of −0.377% and 2.111%. Each visit used one realization, and for the 40-frame faint cases both depths lie about 2σ from 1%, so they do not establish a bias. Shot noise, background structure and systematic bias can all contribute. The true flux of the observed star on TOI-3884 frame 0197 remains unknown.

## Proposed target panel

Dates are observing-night identifiers. Entries identify archived visits or existing reductions to inspect. The qualification step below determines whether a visit can represent the intended condition. T is TESS magnitude, rounded to 0.1 mag. A magnitude in the TESS passband cannot stand in for measured g-band signal-to-noise.

| Instrument | Target and example night(s) | Benchmark role |
|---|---|---|
| MuSCAT | V1298 Tau, 2025-11-16 | Requested defocused control. Measure the stellar footprint separately in g, r and z-short. |
| MuSCAT | TOI-6715, requested focused control | Below the horizon at Okayama. Proposed northern substitute for review is WASP-104, 2019-03-01, which has only r and z-short frames. Verify a compact profile before admission. A focused g-band visit is still needed. |
| MuSCAT2 | V1298 Tau, 2020-11-05 | Requested defocused control, recorded as V1298Tau-c. Compare g, r, i and z-short with the three-channel MuSCAT result. |
| MuSCAT2 | TOI-6715, requested focused control | Below the horizon at Teide. Proposed substitute is WASP-104, 2020-02-27, already a fixed-ensemble release benchmark. The sequence spans 1.2 h and exposure times change within each band. Verify morphology independently for each band. |
| MuSCAT3 | TOI-3884, 2023-06-05 and 2024-02-19 | Faint-blue compact case, T=12.9. Retain 0197 for diagnosis. Freeze the second visit as a replication set for future algorithm changes and select a fresh blind night for final evaluation. |
| MuSCAT3 | V1298 Tau, 2024-11-12 and 2024-11-28 | Bright 6 mm defocus. Compare ring centering, aperture losses and a changing comparison ensemble. The visits span 1.28 h and 0.55 h; treat the second as a short sequence. |
| MuSCAT3 | TOI-1355, 2026-10-21 and 2026-11-14 | Bright defocused narrowband case, T=8.7, with focus offsets of 4.99–5.00 mm. Compare g-narrow and Na D with i- and z-narrow. Retain the explicit target/comparison settings as a separate arm. |
| MuSCAT4 | TOI-6715, 2025-04-16 and 2025-05-12 | Requested target on a southern instrument, T=11.6. The visits span 4.9 h and 4.6 h with broadband focus offsets within 0.012 mm of zero. Confirm compact profiles from the images. The 2025-04-11 visit is a 7-minute exposure test with 12 frames per band at 10, 30 and 60 s, so it can support pixel-level tests only. |
| MuSCAT4 | V1298 Tau, 2023-12-30 | Same-star cross-instrument defocus control. Logged focus offsets span 5.99–6.00 mm in four broadband channels. |
| MuSCAT4 | WASP-96, 2023-10-27 | Intermediate defocus, 1.99–2.00 mm in four narrow bands. Tests the transition between a compact core and an obvious ring. |
| MuSCAT4 | TOI-5012, 2026-08-02 | In-focus narrowband case, T=11.4. Test faint channels, reference-star choice and the previously flagged scatter. |
| MuSCAT4 | TOI-3353, 2024-01-18 | Bright broadband case, T=8.8, with focus offsets of 2.99–3.00 mm. Qualify sky level and morphology before assigning strata. |
| Sinistro | TOI-942 b, 2026-11-02, and TOI-6715, 2025-05-09 | Existing i-band release control (T=11.0) and a cross-camera southern target. Keep telescope and site distinct; check exposure midpoints independently. |
| Sinistro | TOI-3261, 2023-10-08 | Faint i-band case, T=12.5, with 117 exposures over 2.9 h. The archive has no MuSCAT4 frames of this target. |
| Sinistro | HIP 67522, 2025-06-26, and AU Mic, 2025-11-02/03 | Bright-star and variability stress tests. Use injected stars for depth truth. Testing proximity to the linearity limit requires injection into raw frames. Preserve the site-night identifier. |
| QHY600 | HIP 67522, 2024-06-28, and TOI-5423.02, 2026-10-06 | Single-camera r-band comparison spanning a bright target and a T=12.6 target. The second night has multiple objects; filter on target and camera. |
| SBIG STL-6303 | V1298 Tau, 2022-11-07; KOI-620, 2018-06-29; TYC 1508-00669-1, 2022-09-13 and 09-20 | Archived r, wide and V observations. Check WCS success, image scale, filter and useful time baseline. Short V sequences can support pixel-level tests only. |
| kSIRIUS / optical camera (conditional on instrument support in #68) | TIC 427460223, 2026-11-03 | Extend to optical and near-infrared backgrounds after verifying supported filters, sky-subtraction state, usable dither positions and exposure count in each band. |

TOI-6715.01 is TIC 460950389 at declination −64.798°. Its maximum altitude is −9.37° at Okayama and −3.10° at Teide. Keep the two northern focused slots open until an observable compact-profile substitute is verified. Archive focus encoders for the two northern instruments use different conventions; equal numerical settings have no cross-instrument meaning. [NASA target record](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select%20toi%2Ctid%2Cdec%2Cst_tmag%20from%20toi%20where%20toi%3D%276715.01%27&format=csv) · [MuSCAT site definition](../data/muscat_g.telescope) · [MuSCAT2 site definition](../data/muscat2_g.telescope)

## Visit qualification and coverage

- Record camera, night, band, exposure and cadence, calibration provenance, gain, source counts in electrons, sky and read variance, saturation fraction, measured FWHM or ring radius, available comparisons, and nearest contaminant distance relative to the aperture. Identify the target on the reference image. Enforce the detector's linearity limit.
- Use provisional per-exposure target S/N bins of <30, 30–100 and >100. Tabulate the actual distribution and report any uncovered cells. Within each focus class inject the same faint, intermediate and bright levels so brightness and focus can be varied independently.
- Cover compact, intermediate and ring-shaped PSFs, blue/red and broad/narrow filters, low/high sky, isolated/crowded fields, passing clouds, comparison-star loss, and short/long cadence. Identify observed conditions from pixels and time series before assigning these labels. Include clean controls alongside artifact cases.
- Use independent visits for tuning and final evaluation. Freeze exact frame IDs, source identities, seeds, calibration settings, masks and exclusions before opening the held-out results. Require enough samples inside and outside the injected event for a depth estimate; report shorter sequences separately.

## Paired injections and controls

For exposure `i` in a given band, define `q_i = exposure_seconds_i × relative_throughput_i`. Estimate relative throughput from stable field stars using their sky-subtracted counts **per second**, excluding the target. For a source with reference electron rate `R`, inject `R × q_i` expected electrons into the flat scene. In the transit scene multiply only the target expectation by `1 − d_i`, with `d_i` the injected depth averaged over that exposure. Apply the same `q_i` to every artificial comparison. Real comparisons already carry the exposure and transparency changes in their pixels.

Use paired copies of the same sky patch with identical drift, comparison stars and time sampling. Reuse the comparison draws and thin the flat target's stellar Poisson counts with retention probability `1 − d_i`. Keep the measured background in both copies. Repeat across seeds, locations and event phases, recording the truth before reduction. Use raw-frame injections when testing linearity, saturation or flat-fielding.

Include a noiseless control with target and comparison rates of 100 and 200 electrons/s. Double the exposure from 30 to 60 s during a 1% event and change relative throughput from 1.0 to 0.8. The out-of-event counts are 3,000 and 6,000. During the event the comparison has 9,600 electrons, the flat target has 4,800 and the transit target has 4,752. After normalization by the out-of-event ratio, require recovered depths of zero and 0.01 to numerical precision.

Run both releases on identical inputs with fixed aperture, annulus and comparisons. Repeat with exact injected centers, then change only the sky estimator. Exercise automatic selection separately. Include blank apertures, held-out empirical stellar profiles, and clean and contaminated fields.

## Depth estimates and acceptance

Use the same depth estimator, event window and matched exposures for each flat/transit pair. Record losses in each arm and flag pairs with insufficient common coverage. For a 1% injection, compute three quantities per pair:

| Quantity | Definition | What it measures |
|---|---|---|
| Flat-source false depth | `D_flat` | Spurious signal in a constant star |
| Paired bias | `(D_transit − D_flat) − 0.01` | Error in the response to the injected event |
| Recovered transit-depth error | `D_transit − 0.01` | Error in the science measurement |

The third quantity equals the sum of the first two. For example, `D_flat = 0.0008` and `D_transit = 0.0116` give a paired bias of 0.0008 but a transit-depth error of 0.0016. Conversely, a shared sky error can shift both depths equally and disappear from their difference.

For each release and qualified stratum, estimate the mean and a 95% interval for **each** quantity. Compute the third interval directly from the paired observations, preserving their covariance. Pass only if all three intervals lie wholly inside the predeclared ±0.001 science margin (0.1 percentage point). If any interval lies wholly beyond a boundary, flag that endpoint as biased. Otherwise, an interval reaching or crossing a boundary makes the result inconclusive. Report per-visit results, median and tail per-frame errors, retention, normalized residuals and uncertainty coverage alongside the depth estimates.

## Independent visits and sample size

Use the pilot visits on TOI-3884, V1298 Tau (2024-11-12) and TOI-6715 (2025-04-16) to estimate within-visit variability. Add independent pilot nights within a stratum to estimate between-night variability. Injections on a single night can support a conclusion about that visit only.

Before the held-out run, record **two counts per stratum**: the required number of independent observing nights and the number of paired injections per night. Plan both using the pilot variance components for all three endpoints and a target 95% half-width of 0.0005. If pilot nights are too few to size a stratum, collect more or mark it inconclusive. More seeds on one sky sequence cannot supply missing nights.

Give independent nights equal weight in the stratum mean. Use the night as the outer resampling unit, retaining simultaneous bands, shared sky patches and the paired depth estimates together. Preserve time correlations within each light curve. Report achieved counts and intervals. If independent nights fall short of the plan or the intervals are too wide to establish equivalence, report insufficient evidence and retain the ±0.001 margin.

Deliver a reproducible host benchmark, small synthetic CI tests for count generation and scoring, a versioned manifest, per-visit results and a coverage table. Keep the release-to-release regression and its 0197 adjudication in #111 separately visible.

Related investigations cover local sky selection (#139), close-neighbor centering (#115), cosmic rays (#129) and timing on Sinistro (#127).
