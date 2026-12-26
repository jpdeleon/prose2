# 3.11.0 fixed-flux compatibility decision

The TOI-3884 MuSCAT3 g-band sequence on 2023-06-05 has a release-specific exception for 25 matched exposures. The raw comparison against v3.10 exceeds 0.001 on these exposures. The worst excursion is −0.054552 on 0197. Neither version's flux on that frame is independently established to 0.001. The exception accepts the measured impact on this night's uncertainty-weighted transit depth. Future comparisons retain the 0.001 threshold.

Affected exposure numbers (basename pattern `ogg2m001-ep04-20230605-NNNN-e91.fits`):

```
0085 0115 0116 0159 0184 0185 0187 0197 0198 0201 0209 0212 0213
0231 0232 0233 0235 0236 0237 0238 0239 0259 0261 0269 0279
```

## Paired depth comparison

Both reductions retained 227 UTC-matched exposures with positive finite uncertainties, a 12 px aperture, a 20–30 px sky annulus, and comparison 1. Use the candidate BJD_TDB timestamps for both fits (maximum inter-release difference 0.041 ms). Fix the primary transit geometry to Libby-Roberts et al. (2023): epoch 2459556.51669 BJD_TDB, period 4.5445828 d, duration 1.60 h, radius ratio 0.197 and impact parameter 0.089. Use a constant-speed chord and uniform stellar disk, averaging the overlap at 21 evenly spaced sub-exposure midpoints over each 45 s exposure. Fit an additive linear time baseline and transit amplitude by weighted least squares; divide the amplitude by the fitted baseline at mid-transit. For both fits use identical weights, the inverse of the mean of the two reported variances. These are apparent depths under a common template; stellar spot crossings affect the interpretation of their absolute values. [Published geometry](https://exoplanetarchive.ipac.caltech.edu/overview/TOI-3884%20b)

| Selection | Pre / in / post transit | v3.10 depth | v3.11 depth | Difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Full night | 84 / 115 / 28 | 0.043586 | 0.043697 | +0.000111 | [−0.000453, +0.000675] |
| Omit 0197 | 84 / 114 / 28 | 0.043750 | 0.043694 | −0.000055 | [−0.000540, +0.000433] |
| Omit all 25 | 81 / 97 / 24 | 0.042250 | 0.042255 | +0.000005 | [−0.000003, +0.000013] |

Frame 0197 falls 0.67 minutes before predicted mid-transit. Keep all 227 frames in the primary estimate. For the intervals use a fixed-design paired wild block bootstrap: correct weighted residuals for leverage (HC2), apply a common random sign to both releases in each 10-minute block measured from the first timestamp, refit, and take the 2.5th and 97.5th percentiles over 40,000 draws (NumPy seed 111). Twenty blocks contain data. The ±0.001 depth margin was set before fitting.

The full-night interval also falls inside the margin with 5- and 20-minute blocks, a linear airmass baseline, and the Almenara et al. (2022) ephemeris and geometry. Equal weighting gives +0.000002 with a wider interval of [−0.002120, +0.002134]; equivalence under equal weighting is inconclusive. The result applies to this visit and fitting procedure. The broader injection study is tracked in [#140](https://github.com/jpdeleon/prose2/issues/140).

The other fixed dataset, WASP-104b on MuSCAT2 (2020-02-27), retained 137 exposures. Two documented centroid corrections exceed the raw gate: on 0417 the v3.10 centers followed the bright rim of the defocused stars, and on 0438 comparison 2 moved closer to its stellar footprint center in v3.11. The verified candidate fluxes are 0.92944414 and 1.01280498, respectively, with the same 0.001 tolerance. These separate, frame-specific findings do not widen the TOI-3884 exception.
