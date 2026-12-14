# Recovering a known transit on real detector backgrounds

This host benchmark tests whether aperture photometry recovers an exposure-integrated 1% transit. Its flat twin measures how much apparent transit the sky and reduction alone produce. The input stars are artificial, even on visits labeled with an astronomical target. The measurements below concern planted stars in that field.

## Results

The panel attempted 25 visit-band combinations on seven instruments. Two fields supplied fewer than three matched guide stars. Of the 23 prepared fields, the Kepler-41b synthetic field failed during PSF fitting in both releases. The other 22 produced automatic light curves in both releases. Across those fields the fixed comparison analysis scored 312 matching injected source pairs per release. Source positions on one night share sky and throughput and count as one night for population inference.

The table shows v3.11.0 visit means over the six nominal S/N 60 sources in the pilot. All entries are **percentage points**. The last column uses the same sky pixels measured before the stars were added, information available only in an injection experiment.

| Sky used for injection | Apparent depth of flat twin | Bias in transit minus flat | Error on 1% transit | Error with true center | Error with true center and measured blank removed |
| --- | ---: | ---: | ---: | ---: | ---: |
| TOI-3884, MuSCAT3 g, 2023-06-05 | −2.063 | +0.031 | −2.032 | −1.875 | −0.029 |
| V1298 Tau, MuSCAT3 g, 2024-11-12 | −0.170 | +0.004 | −0.166 | −0.214 | −0.037 |
| TOI-6715, MuSCAT4 g, 2025-04-16 | −6.600 | +0.015 | −6.585 | −6.488 | −0.202 |

In these pilots the paired response could be close to 1% while the absolute depth was substantially wrong. The blank control implicates sky residuals, particularly on the TOI-3884 and TOI-6715 backgrounds. The result does not identify the cause of any excursion of an actual astronomical target in #111. In the deliberately blended pilot fields a constant neighbor was added at 0.65 aperture radii, with a rate of 20% of the measured flat source rate. For S/N 150, the equal-visit mean v3.11 paired bias changed from −0.004 to −0.133 percentage points.

**All 18 primary population decisions are inconclusive** at ±0.001 normalized depth (±0.1 percentage point). The two MuSCAT3 g families each have one independent held-out night, and the MuSCAT4 compact g family has none. Pilot projections needed at least 31 independent nights even in the best-sized condition. Two faint MuSCAT3 conditions lost too many pairs for sizing. Estimates from two pilot nights per family are highly sensitive to outliers. A projection of thousands of nights diagnoses a precision problem with this design and is unsuitable as an observing allocation.

- [Coverage](results/coverage.csv) identifies every attempted field and its role. V1298 Tau supplied ring-shaped northern controls. TIC 434398831c and TOI07464 supplied compact northern controls for MuSCAT and MuSCAT2 respectively. These identifications use the measured profile. TOI-6715 is below the horizon at both northern sites. The two supplemental MuSCAT2 visits were added after the panel freeze and are descriptive.
- [Fixed measurements](results/visit_results.csv) report each release, nominal S/N, method, attempted and scored count. Depths and errors are in normalized flux. A missing result with zero scored sources denotes attrition. The S/N column labels planted brightness. The median measured S/N is reported separately.
- [Automatic measurements](results/automatic.csv) use the production aperture and comparison selection on one intermediate-brightness star per field. Only this star varies. Comparisons are detected-source indices within the corresponding reduction.
- [Population decisions](results/decisions.csv) apply to the three pilot families. Other instruments, filters and the neighbor experiment have descriptive results only. The [frozen projections](pilot_plan.csv) use six paired realizations per night and a target interval half-width of 0.0005.

## Method and scope

The manifest selects 32 approximately evenly spaced usable exposures per field. The generator mosaics 25 sky patches selected on the first frame. It takes an empirical PSF from one field star and estimates transparency using three to five other stars. It preserves measured exposure lengths and sky pixels. Simulated stars share the visit's transparency and a prescribed subpixel motion. A deterministic random stream plants six locations and event phases per nominal S/N of 20, 60 and 150. Binomial thinning of the very same photon draws creates the transit twin. Images, source positions, original frame IDs, throughput, phases and templates are recorded on the data host.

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

To reproduce pilot sizing alone, run score.py on the prepared pilot and replication reductions, then pass its output CSV to plan.py. The original projections and panel were committed before reading held-out outcomes. The report writes an additional per-injection pairs.csv locally. Keep real pixel data on the archive host.
