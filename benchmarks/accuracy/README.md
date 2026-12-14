# Recovering a known transit on real detector backgrounds

This host benchmark tests whether aperture photometry recovers an exposure-integrated 1% transit. Its flat twin measures how much apparent transit the sky and reduction alone produce. The input stars are artificial, even on visits labeled with an astronomical target. The measurements below concern planted stars in that field.

## Results

The panel attempted 25 visit-band combinations on seven instruments. Two fields supplied fewer than three matched guide stars. Of the 23 prepared fields, the Kepler-41b synthetic field failed during PSF fitting in both releases. The other 22 were measured with fixed photometry in both releases, and 313 injected source pairs could be compared. Source positions on one night share sky and throughput and count as one night for population inference.

### Depth recovery on the pilot skies

The table shows v3.11.0 visit means over the six nominal S/N 60 sources. All entries are **percentage points**. Uncertainties are standard errors over the six sources and exclude the sky and throughput they share. The last column uses the same sky pixels measured before the stars were added, information available only in an injection experiment.

| Sky used for injection | Apparent depth of flat twin | Bias in transit minus flat | Error on 1% transit | Error with true center | Error with true center and measured blank removed |
| --- | ---: | ---: | ---: | ---: | ---: |
| TOI-3884, MuSCAT3 g, 2023-06-05 | −1.77 ± 1.35 | +0.04 ± 0.06 | −1.72 ± 1.33 | −2.00 | +0.07 |
| V1298 Tau, MuSCAT3 g, 2024-11-12 | −0.33 ± 0.24 | +0.02 ± 0.01 | −0.31 ± 0.26 | −0.37 | −0.21 |
| TOI-6715, MuSCAT4 g, 2025-04-16 | −0.10 ± 0.41 | +0.01 ± 0.04 | −0.09 ± 0.38 | −0.05 | +0.13 |

The paired response stays close to 1% on all three skies. None of the three mean depth errors is significant. Individual sources scatter far more on the TOI-3884 sky, from −6.6 to +2.4 points. Throughput that night ranged from 0.12 to 2.27 times its median while the sky brightened about 25-fold. Removing the measured blank there brings the mean error close to zero, so the scatter comes from the sky. The result does not identify the cause of any excursion of an actual astronomical target in #111.

In the deliberately blended pilot fields a constant neighbor was added at 0.65 aperture radii, with a rate of 20% of the measured flat source rate. For S/N 150, the equal-visit mean v3.11 paired bias changed from −0.016 to −0.159 percentage points, about the dilution expected from that much extra light.

### v3.10.0 against v3.11.0

Both releases reduced identical images. With the true centers their depths are identical, so every fixed-aperture difference comes from where each release placed the aperture.

- **Centering improved.** At S/N 60 the median center error over 22 visits fell from 0.60 to 0.33 px. Seven visits exceeded 1 px in v3.10.0 and two in v3.11.0. The largest gains are on broad or ring-shaped profiles, for example 5.98 to 0.28 px on V1298 Tau (MuSCAT3, 2024-11-12). The defocused KOI-620 field stayed at 2.2 px in both.
- **Fewer exposures were lost.** v3.11.0 alone recovered 323 scorable source pairs and v3.10.0 alone recovered 313, of 414 attempted. The scored counts are equal by construction because only exposures that survive in both releases enter the comparison.
- **Better depth accuracy is not established.** The mean absolute depth error fell by 0.20 ± 0.16 points at S/N 60 and 0.05 ± 0.03 points at S/N 150, averaging visits equally. Depths differ by more than 0.1 point in 20 of 54 visit and S/N combinations, and v3.11.0 is closer to the truth in 14 of those.

### Automatic selection

Automatic light curves could be compared on 21 fields. The median absolute depth error is 0.63 points in v3.10.0 and 0.57 in v3.11.0, for one star per field. Large failures remain:

- On the MuSCAT V1298 Tau field (2026-01-24), v3.10.0 chose a 63-pixel aperture and the error was +38.1 points. It was −2.2 points with v3.11.0.
- The v3.11.0 errors were −4.8 points on TOI-5012 and −4.7 on TIC 434398831. Clouds nearly blacked out the last exposure of each field.
- On the SBIG V 1298 Tau field (2022-11-07), neither v3.11.0 run finished within 20 minutes, while v3.10.0 finished both. The cause is unknown. This field has no automatic score.

In 22 of the 43 runs with both arms complete, the flat and transit images led to different apertures or comparison stars. `same_selection` in the table is false for these. Their `paired` value mixes the change of selection with the transit response and should not be read as a transit bias. The −5.4 point value for TOI-5012 is an example.

### Population decisions

**All 18 primary population decisions are inconclusive** at ±0.001 normalized depth (±0.1 percentage point). The two MuSCAT3 g families each have one independent held-out night, and the MuSCAT4 compact g family has none. Pilot projections needed at least 38 independent nights even in the best-sized condition. One faint MuSCAT3 condition lost too many pairs for sizing. Estimates from two pilot nights per family are highly sensitive to outliers. A projection of thousands of nights diagnoses a precision problem with this design and is unsuitable as an observing allocation.

### Correction to the first run

The first version of this benchmark read the sky patches at fixed detector pixels. Where the pointing drifted, field stars crossed the planted apertures. On TOI-6715 the field moved 220 pixels, which produced a spurious −6.6 point depth error and a projection of 57,997 nights. Patches now move with the field, and the whole campaign was rerun. The projections were frozen again before the panel was reduced with the final code, but held-out outcomes from earlier runs had already been seen. The decision rule, panel and margin did not change.

### Tables

- [Coverage](results/coverage.csv) identifies every attempted field and its role. V1298 Tau supplied ring-shaped northern controls. TIC 434398831c and TOI07464 supplied compact northern controls for MuSCAT and MuSCAT2 respectively. These identifications use the measured profile. The table also gives the field motion, the fewest stars that agreed on it, and the scatter of the guide stars. No limit is applied to that scatter. Treat MuSCAT2 2021-12-26 (11%) and MuSCAT 2025-11-18 (6.5%) with caution, because their throughput is poorly known. TOI-6715 is below the horizon at both northern sites. The two supplemental MuSCAT2 visits were added after the panel freeze and are descriptive.
- [Fixed measurements](results/visit_results.csv) report each release, nominal S/N, method, attempted and scored count. Depths and errors are in normalized flux. A missing result with zero scored sources denotes attrition. `release_usable` and `release_exposures` count the sources and exposures each release would have kept alone. The S/N column labels planted brightness. The median measured S/N is reported separately.
- [Automatic measurements](results/automatic.csv) use the production aperture and comparison selection on one intermediate-brightness star per field. Only this star varies. Comparisons are detected-source indices within the corresponding reduction.
- [Population decisions](results/decisions.csv) apply to the three pilot families. Other instruments, filters and the neighbor experiment have descriptive results only. The [frozen projections](pilot_plan.csv) use six paired realizations per night and a target interval half-width of 0.0005.

## Method and scope

The manifest selects 32 approximately evenly spaced usable exposures per field. The generator mosaics 25 sky patches, the quietest on the first frame among those that stay on the detector all night. Every patch follows the field, as the surroundings of a real target do. The motion is the median over the largest group of candidate stars that agree within 3 pixels, rounded to one pixel. When fewer than three agree, the last position is held. This happened in two exposures, both under heavy cloud. It takes an empirical PSF from one field star and estimates transparency using three to five other stars. It preserves measured exposure lengths and sky pixels. Simulated stars share the visit's transparency and a prescribed subpixel motion. A deterministic random stream plants six locations and event phases per nominal S/N of 20, 60 and 150. Binomial thinning of the very same photon draws creates the transit twin. Images, source positions, original frame IDs, throughput, phases and templates are recorded on the data host.

Fixed extraction uses an aperture enclosing approximately 95% of the empirical template, bounded to 6–18 pixels, with sky annulus from radius + 6 to radius + 14 pixels. Both releases use identical inputs and one constant comparison. Controls use the true centers, a locally fitted planar sky, or the underlying blank aperture. Fixed scores require at least 90% common exposures, four in event and eight outside. The code fits the exposure-integrated box and intercept. In the output, `flat` is the fitted false depth, `paired` is the difference between fitted transit and flat depths minus 0.01, and `depth_error` is the fitted transit depth minus 0.01. Within-visit depth interval coverage uses an eight-block wild bootstrap. Night-level decisions require independent held-out nights. All three endpoints must meet the margin for an equivalence claim.

Input calibration and empirical profile shape belong to the named instrument. Extraction uses simulated WCS, a common gp header, a fixed per-visit template, and offline catalog lookup. The northern g data use effective gains of 1.00 and 1.04 for MuSCAT and MuSCAT2. These assumptions limit interpretation of electron counts and uncertainty coverage. This experiment does not qualify native-camera calibration, detector linearity, changes of PSF during a night, or astronomical reference-star identity. kSIRIUS awaits instrument support under #68. The ±0.001 margin remains a proposed science requirement.

## Reproduction on the archive host

Run from the repository root in the prose conda environment. Set `PROSE_BENCH_BASELINE` and `PROSE_BENCH_CANDIDATE` to isolated Python interpreters with v3.10.0 and v3.11.0 installed. The campaign candidate used commit c1a48f72. Only the separate release benchmark reporter changed under prose/ between that commit and the v3.11.0 release. Set `OUT`, `BLENDED` and `REPORT` to fresh output directories. Preparation accepts overrides for the read-only observation database, archive and northern calibrated-frame cache.

```bash
set -eu
b=benchmarks/accuracy
for split in pilot replication panel supplement northern; do
    uv run "$b/prepare.py" "$split" "$OUT"
    uv run "$b/run.py" "$split" "$OUT" || echo "Inspect per-arm status.txt and cli.log"
done
for truth in "$OUT"/*/truth.npz; do
    uv run "$b/auto_scene.py" "$(dirname "$truth")"
done
for split in pilot replication panel supplement northern; do
    uv run "$b/run.py" "$split" "$OUT" --auto || echo "Inspect per-arm status.txt and cli.log"
done
uv run "$b/blank.py" "$OUT"
for visit in MuSCAT3-230605-gp MuSCAT3-241112-gp MuSCAT4-250416-gp; do
    uv run "$b/blend.py" "$OUT/$visit" "$BLENDED/$visit"
done
uv run "$b/run.py" pilot "$BLENDED"
uv run "$b/report.py" "$OUT" "$REPORT" --blended "$BLENDED"
```

To reproduce pilot sizing alone, run score.py on the prepared pilot and replication reductions, then pass its output CSV to plan.py. A reduction that exceeds 20 minutes is stopped and recorded as `timeout`. Change the limit with `--limit`. The report writes an additional per-injection pairs.csv locally. Keep real pixel data on the archive host.
