# Release benchmark

Compares a candidate prose install with the previous release on real data, so
every release states what it changes in real light curves (#74). It runs on
the host that holds the raw data (ut2); GitHub-hosted runners cannot reach it.

## Datasets

`datasets.yaml` lists them. Every instrument with a telescope file in
`data/` has at least one: MuSCAT, MuSCAT2, MuSCAT3, MuSCAT4 (narrowband and
broadband), Sinistro (central 2k binned and full frame), SBIG and QHY600; a
test enforces it. Two kinds:

- **fixed**: one aperture and a fixed comparison ensemble, so a difference
  comes from the photometry, not from selection. Pass/fail: frames matched on
  their midpoint timestamp must agree in flux to 0.001 and in BJD_TDB to 50 ms,
  at most 1% of frames may be lost, no baseline CSV column may disappear, and
  the target must be located in both runs. The fixed set covers compact
  (TOI-3884, WASP-104), defocused broadband (V1298 Tau, MuSCAT3) and defocused
  narrowband (TOI-1355) stars, MuSCAT2, MuSCAT3 and Sinistro (TOI-942). Every
  fixed dataset pins `--aper_radii` to one radius, `--annulus`, `--aper_unit`
  and `--cID`, and a multi-band one also `--ref_band`, since each band
  numbers its own stars and `--cID` names the same stars in every band only
  in one reference band's numbering; a test enforces it.
- **auto**: default selection, as users run it. Reported side by side. A band
  is flagged for review, not failed, when the candidate writes no light curve,
  loses more than 1% of frames, its point-to-point or 10-min binned scatter
  grows by more than 20%, or the log reports a target-localization problem.
  Releases change selection on purpose (v3.7.0 dropped a comparison star that
  saturates during the night on V1298 Tau 231021 g, which raised the scatter),
  so a flag needs an explanation, not necessarily a fix.

Both kinds compare one release with the other, so a bug present in both
passes. A dataset that covers a full transit can also declare the published
answer:

```yaml
    transit:
      t0_bjd: 2459550.24314946   # BJD_TDB mid-time of any epoch
      period_days: 1.09141866569
      duration_hours: 3.00       # first to fourth contact
      depth: 0.01388             # (Rp/Rs)^2
      source: "Sodickson & Grunblatt 2025; Kokori et al. 2023"
```

Each release's light curve is then fitted at the predicted mid-time: a
trapezoid of that duration (ingress and egress each 15% of it) is slid by up
to ±30 min for the mid-time, and the depth is the drop of the central half of
the transit below a linear baseline. The report adds a "Known transits" table,
and a band is flagged for review, not failed, when the candidate's depth
differs from the published one by more than 30% or its mid-time from the
ephemeris by more than 10 min, or when the light curve does not cover the
transit: fewer than 5 frames in the central half of the predicted transit, or
fewer than 10 before the fitted ingress or after the fitted egress. With fewer
than 3 frames inside the fitted ingress and egress the mid-time is reported as
unconstrained (and flagged), and the depth is measured at the predicted
mid-time. The tolerance is wide on purpose: limb darkening makes the central
depth up to ~20% deeper than (Rp/Rs)^2 in blue bands, and the check is meant to
catch dilution, a wrong target or a broken comparison ensemble, not to fit the
planet.

Each run gets a private HOME whose `~/.prose` holds the `*.telescope` files
from `--telescopes` (default: this checkout's `data/`) plus `centroid.h5`
copied from your `~/.prose`. Both installs get the same files, so differences
come from the engine. The MuSCAT, Sinistro, SBIG and QHY600 definitions are
not part of a prose install, and a shared `~/.prose` holds whichever copies
were made by hand; without them MuSCAT2 frames lose their time and gain
keywords. Review telescope changes between releases as a diff of `data/`.
`PROSE_CONFIG_FILE` and `PROSE_CONFIG_SHA256` are removed from the
environment for the same reason.

The same HOME's Gaia cone cache is seeded from `--gaia_cones` (default:
`benchmarks/gaia_cones/`): one gzipped cone per target, as the pipeline
caches it (Gaia DR4 at J2017.5, 8 columns including `ref_epoch`), wider than
the target's frames. Only DR4 cones are accepted.
Runs then never query Gaia. A run during a Gaia outage otherwise takes the
no-Gaia path (unverified WCS, FWHM-only aperture geometry, no proper motion
for the target) and its light curves change: on V1298 Tau 231021 `rp` a
different comparison order and up to 1.2e-4 in flux.

To add a target, run it once with Gaia reachable; its cone is written to the
run's `home/.cache/prose_photometry/gaia_cone/v3/`. Compress it into this
directory with `gzip -9 -c <cone>.csv > benchmarks/gaia_cones/<cone>.csv.gz`,
keeping the name, which records the cone's centre and radius.
`tests/test_release_benchmark.py` checks that every dataset's target has a
cone covering its frames.

## Release procedure

1. Install the release-please candidate into its own environment, next to the
   previous release's environment.
2. Run the benchmark (about 2 workers per run; the full set takes a few hours):

   ```bash
   TMPDIR=~/temp uv run python -m prose.scripts.release_benchmark \
       --baseline ~/miniconda3/envs/<previous>/bin/python \
       --candidate ~/miniconda3/envs/<candidate>/bin/python \
       --out ~/temp/bench-<version>
   ```

   `--kind fixed` or `--only <name> ...` runs a subset. The command exits 1 if
   any fixed band fails. The fixed check alone is also available as a pytest
   run: set `PROSE_BENCH_BASELINE` and `PROSE_BENCH_CANDIDATE` and run
   `uv run pytest -m benchmark tests/test_release_benchmark_real.py`.
3. Paste `report.md` into the release PR. Every fixed band must pass; give
   every flagged automatic band a one-line explanation.

Outputs per run (light curves, npz, `run.log`) stay under
`<out>/<dataset>/<baseline|candidate>/` for follow-up.

The [photometric accuracy proposal](photometric_accuracy.md) describes the instrument and target panel, paired injections, and proposed depth-bias criterion.

See the [3.11.0 fixed-flux compatibility decision](release-3.11.0.md) for the two reviewed datasets.

## Upstream comparison

[`upstream_comparison/`](upstream_comparison/README.md) compares upstream
`lgrcia/prose` with prose2 on 24 synthetic nights with known truth, outside
`run_photometry`. Each version's flux extraction is crossed with the other's
differential photometry.
