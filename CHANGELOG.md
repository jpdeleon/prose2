# Changelog

## [3.13.0](https://github.com/jpdeleon/prose2/compare/v3.12.0...v3.13.0) (2027-01-02)


### Features

* **detection:** make --min_axis_ratio opt-in for run_photometry ([#84](https://github.com/jpdeleon/prose2/issues/84)) ([c2678a3](https://github.com/jpdeleon/prose2/commit/c2678a335785e9ff3de05a93787be50bc5a309a4))
* **detection:** reject detections too compact for their peak ([#86](https://github.com/jpdeleon/prose2/issues/86)) ([#174](https://github.com/jpdeleon/prose2/issues/174)) ([dd077ad](https://github.com/jpdeleon/prose2/commit/dd077ad697af4a1f4d78c8074dd2412c9ea5525c))


### Bug Fixes

* **comparisons:** lend solved bands' WCS in --tID runs ([#152](https://github.com/jpdeleon/prose2/issues/152)) ([#180](https://github.com/jpdeleon/prose2/issues/180)) ([a684d0c](https://github.com/jpdeleon/prose2/commit/a684d0c53d6ec4e936e568f5d1d812cd0b05f7c5))
* **comparisons:** run the Gaia neighbour check in bands without a WCS ([#152](https://github.com/jpdeleon/prose2/issues/152)) ([#173](https://github.com/jpdeleon/prose2/issues/173)) ([8364c80](https://github.com/jpdeleon/prose2/commit/8364c80baf3269e5122ac086ce8e8754e860718e))
* **photometry:** drop frames broken by a telescope move mid-exposure ([#156](https://github.com/jpdeleon/prose2/issues/156)) ([#175](https://github.com/jpdeleon/prose2/issues/175)) ([6f5129b](https://github.com/jpdeleon/prose2/commit/6f5129bbc3b5cb5dd8868f2fb4ce1b394d4a2273))

## [3.12.0](https://github.com/jpdeleon/prose2/compare/v3.11.1...v3.12.0) (2026-12-27)


### Features

* **benchmark:** check known transits against published depth and mid-time ([#164](https://github.com/jpdeleon/prose2/issues/164)) ([#165](https://github.com/jpdeleon/prose2/issues/165)) ([80f35c6](https://github.com/jpdeleon/prose2/commit/80f35c6a11b7dc012dc298dc6f911092f635a3a7))


### Bug Fixes

* **comparisons:** never use a star at zero flux on most exposures ([#146](https://github.com/jpdeleon/prose2/issues/146)) ([#168](https://github.com/jpdeleon/prose2/issues/168)) ([0a8d087](https://github.com/jpdeleon/prose2/commit/0a8d0874ca8f5242f82dad3eaa891afe26748b4a))
* **cutouts:** check a width that fits the first cutout in a larger one ([#148](https://github.com/jpdeleon/prose2/issues/148)) ([#170](https://github.com/jpdeleon/prose2/issues/170)) ([aeddb53](https://github.com/jpdeleon/prose2/commit/aeddb53526ba45b4d34120c3fd8293da60b58bb6))
* **photometry:** avoid apertures that lose light when focus changes ([#153](https://github.com/jpdeleon/prose2/issues/153)) ([#162](https://github.com/jpdeleon/prose2/issues/162)) ([ab6f4b6](https://github.com/jpdeleon/prose2/commit/ab6f4b65ac16c7524b386ed8abf8a20e53a83420))
* **simbad:** read astroquery 0.4.11 tables instead of discarding them ([#160](https://github.com/jpdeleon/prose2/issues/160)) ([#169](https://github.com/jpdeleon/prose2/issues/169)) ([5bed9cc](https://github.com/jpdeleon/prose2/commit/5bed9ccc437cb45340f043a04d4586c990058ca7))

## [3.11.1](https://github.com/jpdeleon/prose2/compare/v3.11.0...v3.11.1) (2026-12-21)


### Bug Fixes

* **alignment:** do not let spurious detections discard aligned frames ([#149](https://github.com/jpdeleon/prose2/issues/149)) ([#155](https://github.com/jpdeleon/prose2/issues/155)) ([5c5e8e8](https://github.com/jpdeleon/prose2/commit/5c5e8e872e34f95437c2ed63f2a0a981481f2749))
* **calibration:** subtract unmatched darks unscaled without a master bias ([#151](https://github.com/jpdeleon/prose2/issues/151)) ([45125e2](https://github.com/jpdeleon/prose2/commit/45125e24f5884d5d1f44ae1f9ac1071655199263)), closes [#150](https://github.com/jpdeleon/prose2/issues/150)
* **centroids:** refine compact pairs across changes in focus ([#138](https://github.com/jpdeleon/prose2/issues/138)) ([7cab7c3](https://github.com/jpdeleon/prose2/commit/7cab7c319cfa8f0b55c6063f1f46e0b5cda1e6f7))
* **fluxes:** cap outliers before estimating Broeg comparison weights ([#143](https://github.com/jpdeleon/prose2/issues/143)) ([8114ac0](https://github.com/jpdeleon/prose2/commit/8114ac04bc50564945b47a20244289c486d5c252))
* **photometry:** show correct aperture and annulus radii in plot titles ([#154](https://github.com/jpdeleon/prose2/issues/154)) ([#158](https://github.com/jpdeleon/prose2/issues/158)) ([d43c4bb](https://github.com/jpdeleon/prose2/commit/d43c4bbfe1337476df719924889a3fd822cd21cd))
* **psf:** report the Moffat FWHM for Moffat2D and JAXMoffat2D ([#144](https://github.com/jpdeleon/prose2/issues/144)) ([ef57be2](https://github.com/jpdeleon/prose2/commit/ef57be2cfce28f2a0a114681373f1c305b134736))
* **simbad:** finish reductions when SIMBAD is unavailable ([#147](https://github.com/jpdeleon/prose2/issues/147)) ([#159](https://github.com/jpdeleon/prose2/issues/159)) ([aa42a5f](https://github.com/jpdeleon/prose2/commit/aa42a5f57507eb57cd88223498cc23e95016020b))

## [3.11.0](https://github.com/jpdeleon/prose2/compare/v3.10.0...v3.11.0) (2026-12-14)


### Changed output

TOI-3884 (MuSCAT3 g, 2023-06-05) has a fixed-aperture compatibility exception for exposures 0085, 0115, 0116, 0159, 0184, 0185, 0187, 0197, 0198, 0201, 0209, 0212, 0213, 0231, 0232, 0233, 0235, 0236, 0237, 0238, 0239, 0259, 0261, 0269, 0279. The largest normalized-flux change is −0.054552 on 0197. The full-night weighted depth changes by +0.000111 (paired 95% interval −0.000453 to +0.000675). [Release benchmark and limitations](benchmarks/release-3.11.0.md)

Two columns that 3.10.0 wrote to every light-curve CSV are no longer written by default:

* `GJD_UTC` is omitted unless you pass `--include_gjd_utc`. `BJD_TDB` remains the default time axis, and the summary NPZ keeps both. ([#137](https://github.com/jpdeleon/prose2/issues/137))
* `PeakRadius(pix)` is removed. Use `peak_search_radius` and `peak_search_radius_unit` for each band in `band_outcomes.json`; when the unit is `fwhm`, multiply by the row's `FWHM(pix)`. The effective search radius is at least one pixel. ([#137](https://github.com/jpdeleon/prose2/issues/137))


### Features

* **errors:** add optional scintillation term to per-star flux errors ([#118](https://github.com/jpdeleon/prose2/issues/118)) ([f103ae0](https://github.com/jpdeleon/prose2/commit/f103ae0ed855b8f42963508839b17124e4aba870))
* **gaia:** read Gaia DR4 and propagate every row from its own epoch ([#134](https://github.com/jpdeleon/prose2/issues/134)) ([fb2ce29](https://github.com/jpdeleon/prose2/commit/fb2ce297e6943ce8c1d490dc9a103e44c608e766))
* **photometry:** identify each light-curve CSV row by its input FITS basename in `Frame` ([#136](https://github.com/jpdeleon/prose2/issues/136)) ([490cb8b](https://github.com/jpdeleon/prose2/commit/490cb8bf1913b70e1d77e8dabb7682b11b0b3858))
* **photometry:** make the UTC midpoint column `GJD_UTC` opt-in with `--include_gjd_utc` ([#137](https://github.com/jpdeleon/prose2/issues/137)) ([f78a35d](https://github.com/jpdeleon/prose2/commit/f78a35db57bf0f3bcb1c7643329ddfc7a64f844f))
* **photometry:** record the peak-search radius and unit once per band in `band_outcomes.json` ([#137](https://github.com/jpdeleon/prose2/issues/137)) ([d4c10f5](https://github.com/jpdeleon/prose2/commit/d4c10f516ac6c57327e15ddb5a6bf7ffa9981539))
* **photometry:** warn when science PSFs outgrow the reference sky margin ([#125](https://github.com/jpdeleon/prose2/issues/125)) ([f564628](https://github.com/jpdeleon/prose2/commit/f564628e09c62bfd43d837502b3a7fbb130a33a3))
* **run_photometry:** add --annulus_gap between apertures and sky annulus; it applies only to automatic geometry and defaults to 0.5 x r99, at least 10 px ([#104](https://github.com/jpdeleon/prose2/issues/104)) ([245d9a0](https://github.com/jpdeleon/prose2/commit/245d9a0938518aa7962c253f21403102995b8195))
* **run_photometry:** size aperture/sky geometry from PSF light radii and adapt cutout size ([#112](https://github.com/jpdeleon/prose2/issues/112)) ([03be8a4](https://github.com/jpdeleon/prose2/commit/03be8a427c335e1f865baa8dd5b2f6415f68daa9))


### Bug Fixes

* **alignment:** validate refined Twirl solutions and bound reference quad indexing ([#124](https://github.com/jpdeleon/prose2/issues/124)) ([07b5e54](https://github.com/jpdeleon/prose2/commit/07b5e5412ce657599ec8ad84f78eafef52957860))
* **centroids:** use COM for ring-shaped stars and fix each source's method across the night ([#109](https://github.com/jpdeleon/prose2/issues/109)) ([34b767c](https://github.com/jpdeleon/prose2/commit/34b767c08fab09fe737988fa041dd3ed8432c470)), closes [#106](https://github.com/jpdeleon/prose2/issues/106)
* **gaia:** cache one raw Gaia cone per target and propagate at run time ([#110](https://github.com/jpdeleon/prose2/issues/110)) ([1f76425](https://github.com/jpdeleon/prose2/commit/1f7642516afba91e5f14ac5e20140216cc51af7e))
* **gaia:** query ESA TAP without importing the archive status client ([#135](https://github.com/jpdeleon/prose2/issues/135)) ([6365547](https://github.com/jpdeleon/prose2/commit/6365547c691506b23412dbefa49666a73946955f))
* **precision:** follow ensemble transparency when clipping comparison outliers ([#108](https://github.com/jpdeleon/prose2/issues/108)) ([04e803b](https://github.com/jpdeleon/prose2/commit/04e803b215b41de02883b90b70714617acd6587e))
* **psf:** keep elongated PSF wings, crowded-field sky rings and resized cutouts ([#113](https://github.com/jpdeleon/prose2/issues/113)) ([6a2f3fc](https://github.com/jpdeleon/prose2/commit/6a2f3fc9f9368a9f2c969cf91d142643f5c72afb))
* **psf:** refit from scratch when the ePSF stamp size changes ([#119](https://github.com/jpdeleon/prose2/issues/119)) ([42a89fb](https://github.com/jpdeleon/prose2/commit/42a89fbe8659e5bcabbf6415ffe0f33c614e204f))
* **target:** register other cameras' fields before borrowing their target pixel ([#133](https://github.com/jpdeleon/prose2/issues/133)) ([634f727](https://github.com/jpdeleon/prose2/commit/634f727e7442cdff8b67fc9f36f22c0fd64273b8))

## [3.10.0](https://github.com/jpdeleon/prose2/compare/v3.9.0...v3.10.0) (2026-11-26)


### Features

* add an undetected target at its trusted WCS position ([fc0bc5d](https://github.com/jpdeleon/prose2/commit/fc0bc5dd8a6ca3bf3f44642d84ee917e0f691a5b))
* report per-band photometry outcomes ([082e0a2](https://github.com/jpdeleon/prose2/commit/082e0a281f24839ccfdea9a6019fa8b10204f7c0))


### Bug Fixes

* add the ARI Gaia mirror and use the indexable cone query ([a7fdcd0](https://github.com/jpdeleon/prose2/commit/a7fdcd04885c9509c9b49dbfcba5d41e3b8ce07a))
* add the ARI Gaia mirror and use the indexable cone query ([ab8bc40](https://github.com/jpdeleon/prose2/commit/ab8bc40b9a32f8eb80ca60ddbe48c0603faa797c)), closes [#102](https://github.com/jpdeleon/prose2/issues/102)
* align sparse frames without WCS by a verified translation ([ae8fe49](https://github.com/jpdeleon/prose2/commit/ae8fe49bac0eea9583998ba12450561e8c390f17))
* align sparse frames without WCS by a verified translation ([2c01412](https://github.com/jpdeleon/prose2/commit/2c01412364cf580eeb0d4e1f1edcdef0550e060d))
* exclude Gaia-rejected headers from target matching ([0158897](https://github.com/jpdeleon/prose2/commit/0158897bac5212acf5ce02330f7cfc80c15a84f2))
* ignore invalid FITS positions when building solve hints ([66bbc83](https://github.com/jpdeleon/prose2/commit/66bbc83af0943041247739d0d223562fa1e230d0))
* name the selected positional reference in the selection report ([c02876c](https://github.com/jpdeleon/prose2/commit/c02876cb34fc81c42088d5f7c505eaff35074396))
* prefer solved BANZAI positional references ([7b41f9b](https://github.com/jpdeleon/prose2/commit/7b41f9bd80e579f592b1f434833760a185b72da5))
* preserve coordinate append requests on sparse reference retries ([6212b2e](https://github.com/jpdeleon/prose2/commit/6212b2e2756e561ca623fa174db0ef4b58d138d8))
* preserve signed decimal FITS pointing coordinates ([9111fbf](https://github.com/jpdeleon/prose2/commit/9111fbf2b6ec39aa4dc748ca4fdb529d652510a1))
* query VizieR Gaia DR2 using its native column names ([76e167d](https://github.com/jpdeleon/prose2/commit/76e167d52ec9cbdb4921c1d98550341e306dd8a4))
* read --tID force-add value in the numbered chart's labels ([0b5a11a](https://github.com/jpdeleon/prose2/commit/0b5a11a75ec4dc2d2510559dcf1c3bca62b77653))
* read --tID force-add value in the numbered chart's labels ([3f06844](https://github.com/jpdeleon/prose2/commit/3f0684440f756706862e16506ede7fbc2d49684c)), closes [#93](https://github.com/jpdeleon/prose2/issues/93)
* reject tied astrometric fits that diverge across the frame ([d86a4af](https://github.com/jpdeleon/prose2/commit/d86a4af9a03045a4e101b8d560222cdd5bb69f80))
* reject WCS frame transforms that the detected stars contradict ([c5b2610](https://github.com/jpdeleon/prose2/commit/c5b26106d6431fa3ba293d68f1202fc58f5bd575))
* reject WCS frame transforms that the detected stars contradict ([e455ea6](https://github.com/jpdeleon/prose2/commit/e455ea6a0b9aa762eb6362b73d3a8ecbda5baada))
* share target positions recovered by a Gaia refit ([4a09ab0](https://github.com/jpdeleon/prose2/commit/4a09ab0012a97d2db9ad0da8bad48a971b4128d0))
* use --target_coord as the plate-solve hint instead of the header pointing ([83af690](https://github.com/jpdeleon/prose2/commit/83af690cef53cdf171f86f9b5275c6844bcc8bec))
* use --target_coord as the plate-solve hint instead of the header pointing ([b0be6a1](https://github.com/jpdeleon/prose2/commit/b0be6a1d9cf0cf0fa69bb468056b2b98f566d3ba)), closes [#99](https://github.com/jpdeleon/prose2/issues/99)
* verify the reference WCS against Gaia and refit it before target matching ([e098d27](https://github.com/jpdeleon/prose2/commit/e098d27b7546545f44a664d76b6944eb21744ea3))
* verify the reference WCS against Gaia and refit it before target matching ([5716c00](https://github.com/jpdeleon/prose2/commit/5716c005b2a4a106f641db3ebaf1d7da99a7bdd1)), closes [#94](https://github.com/jpdeleon/prose2/issues/94) [#95](https://github.com/jpdeleon/prose2/issues/95) [#77](https://github.com/jpdeleon/prose2/issues/77)


### Documentation

* explain explicit target protection during persistence filtering ([41f3221](https://github.com/jpdeleon/prose2/commit/41f32210f7eb0043813df83268c9ba06843c35ca))

## [3.9.0](https://github.com/jpdeleon/prose2/compare/v3.8.0...v3.9.0) (2026-11-20)


### Features

* **benchmark:** compare each release with the previous one on real data ([aa980a6](https://github.com/jpdeleon/prose2/commit/aa980a6645c5042edfd101315fad62c30a934de3))
* **benchmark:** compare each release with the previous one on real data ([eddc126](https://github.com/jpdeleon/prose2/commit/eddc126bae5514db0ba74681623f5e751de7b0f5)), closes [#74](https://github.com/jpdeleon/prose2/issues/74)
* **rediff:** let the caller set the preview's vertical offset ([38312bc](https://github.com/jpdeleon/prose2/commit/38312bc08047e95eb89a8c4794439204479313cf))
* **rediff:** let the caller set the preview's vertical offset ([bdea24b](https://github.com/jpdeleon/prose2/commit/bdea24b7a810540fc40cf84f7e5b8f5e606c8358))


### Bug Fixes

* parse legacy SIMBAD coordinates in target fallback ([f3ef6e2](https://github.com/jpdeleon/prose2/commit/f3ef6e2a49f7dab3330ccdffbfae4086795a8788))
* require frame alignment to preserve photometry source IDs ([4e08fbf](https://github.com/jpdeleon/prose2/commit/4e08fbf09b183dfe01b10ddb75aba73a4176cfec))
* require frame registration for photometry ([d8431da](https://github.com/jpdeleon/prose2/commit/d8431dad8672e8acbd756157e5d3436eb866b0e2))
* retry automatic references with insufficient alignment sources ([55a30f6](https://github.com/jpdeleon/prose2/commit/55a30f64f5c93ea6ee5cd8bbff89f3f66637d368))
* retry sparse automatic photometry references ([af656c2](https://github.com/jpdeleon/prose2/commit/af656c20928833dac52f23ea5b453129338bea51))
* save numbered reference charts for unmatched targets ([9265222](https://github.com/jpdeleon/prose2/commit/9265222ebc14d9715f390975f1992ffe171a809c))
* **scripts:** save numbered reference charts for unmatched targets ([1b330a0](https://github.com/jpdeleon/prose2/commit/1b330a029e5dc1941d62a427d6ecb08a58e8f474))
* support legacy SIMBAD coordinates in target name resolution ([57f5239](https://github.com/jpdeleon/prose2/commit/57f52394a33448383f2a5a485fcd8dfeadca3581))

## [3.8.0](https://github.com/jpdeleon/prose2/compare/v3.7.0...v3.8.0) (2026-11-17)


### Features

* **run_photometry:** opt-in comparison ensemble, check-LC criterion, per-star clipping and noise budget ([b57cfd8](https://github.com/jpdeleon/prose2/commit/b57cfd8a3f1dd78d6156ce02c03ea111134f6b0a))
* **run_photometry:** opt-in comparison ensemble, check-LC criterion, per-star clipping and noise budget ([aed17b0](https://github.com/jpdeleon/prose2/commit/aed17b0c6d550092b707a36567504eacf35ce126))

## [3.7.0](https://github.com/jpdeleon/prose2/compare/v3.6.2...v3.7.0) (2026-11-17)


### Features

* **run_photometry:** add a per-band covariate figure ([28a9c7e](https://github.com/jpdeleon/prose2/commit/28a9c7e0cdfa20afac531a5b1bd65fc4dce8ec3d))
* **run_photometry:** add a per-band covariate figure ([e10cc0f](https://github.com/jpdeleon/prose2/commit/e10cc0f5b7aa5c5153ff73394ffdc06f41a4516e))
* **run_photometry:** turn on minor ticks in the per-band covariate figure ([f1b6e1c](https://github.com/jpdeleon/prose2/commit/f1b6e1c4e221138b9cf1a0cae10049060f2efc30))
* **run_photometry:** turn on minor ticks in the per-band covariate figure ([37eebb9](https://github.com/jpdeleon/prose2/commit/37eebb9251ad03658b75a6efc5b0927b530c8eea))
* save a per-star flux datacube and re-difference from it ([e8c7cb4](https://github.com/jpdeleon/prose2/commit/e8c7cb40fff56702c04be0dc955cabe1b76acecd))
* save a per-star flux datacube and re-difference from it ([ce1cac9](https://github.com/jpdeleon/prose2/commit/ce1cac9ec1512b9cf44f8fd412717711e4616b04))


### Bug Fixes

* address review of the [#55](https://github.com/jpdeleon/prose2/issues/55) A1/A10/A11 fixes ([0ebf62c](https://github.com/jpdeleon/prose2/commit/0ebf62c5673e4b10f344f3222791b29afe53531f))
* close the smaller run_photometry audit items ([22309da](https://github.com/jpdeleon/prose2/commit/22309da572d6adee3800381f62f6e2a1775d6e1d))
* identify the target in Gaia and use its position on the observing night ([43c2e2e](https://github.com/jpdeleon/prose2/commit/43c2e2e8994e98af4ca042432c327b561d720fdd))
* screen comparison stars for saturation in every frame ([943f592](https://github.com/jpdeleon/prose2/commit/943f592fb568b1f486dc87157fe45004a223e2c4))
* target epoch, per-frame saturation and smaller run_photometry audit items ([#55](https://github.com/jpdeleon/prose2/issues/55) A1/A10/A11) ([03e1c8a](https://github.com/jpdeleon/prose2/commit/03e1c8aeab57fe508cbcb2fa46ab066bb529600c))

## [3.6.2](https://github.com/jpdeleon/prose2/compare/v3.6.1...v3.6.2) (2026-11-13)


### Bug Fixes

* fail the band when the target is not located; exit 3 on partial failure ([9522b3f](https://github.com/jpdeleon/prose2/commit/9522b3f05592340d8a21c3be95439f18f3155640))

## [3.6.1](https://github.com/jpdeleon/prose2/compare/v3.6.0...v3.6.1) (2026-11-13)


### Bug Fixes

* cap comparison-star imputation, never extrapolate, validate explicit cIDs ([b075b22](https://github.com/jpdeleon/prose2/commit/b075b226ca048ab455c54089654b53108200cb33))
* cap comparison-star imputation, never extrapolate, validate explicit cIDs ([17a9308](https://github.com/jpdeleon/prose2/commit/17a93089896696c9f82082deaaeb6ed0a6d721d1)), closes [#55](https://github.com/jpdeleon/prose2/issues/55)
* discard a frame that raises instead of aborting the parallel sequence ([757c5cc](https://github.com/jpdeleon/prose2/commit/757c5cc29d0c0384dbd3d9b545c7d692b2c38983))
* discard a frame that raises instead of aborting the parallel sequence ([aca1402](https://github.com/jpdeleon/prose2/commit/aca1402a6a9a06589e514c8cc49270526ff651f7)), closes [#55](https://github.com/jpdeleon/prose2/issues/55)
* NaN-safe, symmetric, MAD-based clipping in aperture selection and data clipping ([9ac7427](https://github.com/jpdeleon/prose2/commit/9ac7427cd93930d855ffa06046df912a6d220765))
* NaN-safe, symmetric, MAD-based clipping in aperture selection and data clipping ([0648af1](https://github.com/jpdeleon/prose2/commit/0648af1e32ab45bd341975a653e839729ff474a2)), closes [#55](https://github.com/jpdeleon/prose2/issues/55)
* raise when a parallel worker dies instead of hanging forever ([19b3c9d](https://github.com/jpdeleon/prose2/commit/19b3c9d16da0a958241c190f6119d72195992b41))
* raise when a parallel worker dies instead of hanging forever ([188aa34](https://github.com/jpdeleon/prose2/commit/188aa3433ed446970df7a773cc31884040bffe0a)), closes [#55](https://github.com/jpdeleon/prose2/issues/55)

## [3.6.0](https://github.com/jpdeleon/prose2/compare/v3.5.3...v3.6.0) (2026-11-12)


### Features

* share circular peak search with blocks.Peaks and export PeakRadius(pix) ([b853466](https://github.com/jpdeleon/prose2/commit/b853466d1b9f675cbcb47c447cf64f6b1adf5ae4))


### Bug Fixes

* measure source peak within the photometric aperture, not a fixed box ([c0ba3bd](https://github.com/jpdeleon/prose2/commit/c0ba3bdd7ef815e8fab347c713df16c4bccff78c))
* measure source peak within the photometric aperture, not a fixed box ([62acbad](https://github.com/jpdeleon/prose2/commit/62acbad00f20f34a7f9344e9caaf07ab3cfab50b)), closes [#53](https://github.com/jpdeleon/prose2/issues/53)

## [3.5.3](https://github.com/jpdeleon/prose2/compare/v3.5.2...v3.5.3) (2026-11-05)


### Bug Fixes

* screen shared-reference comparisons in each band's native pixels ([56570fb](https://github.com/jpdeleon/prose2/commit/56570fb5ffe8789cff20e8523b3004aeb11a2e5f))

## [3.5.2](https://github.com/jpdeleon/prose2/compare/v3.5.1...v3.5.2) (2026-11-05)


### Bug Fixes

* compare photometry saturation in native pixel units ([b55b357](https://github.com/jpdeleon/prose2/commit/b55b357443d20c6b253db2da53fd0fe16ebe2fdb))
* reject generic telescope defaults as saturation configuration ([b2d922d](https://github.com/jpdeleon/prose2/commit/b2d922d387774ec600e717bde00834853a01ef4f))

## [3.5.1](https://github.com/jpdeleon/prose2/compare/v3.5.0...v3.5.1) (2026-10-27)


### Bug Fixes

* bad-pixel aperture validity ([47d50c5](https://github.com/jpdeleon/prose2/commit/47d50c513012a5386e5aacfb3d077b33f3276202))
* bad-pixel aperture validity ([687cca5](https://github.com/jpdeleon/prose2/commit/687cca5c7d16b1d47942f9a174492113a4594778)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* binned measurement uncertainties ([629eebf](https://github.com/jpdeleon/prose2/commit/629eebff27db83d5134d6405832fea52d366e67e))
* binned measurement uncertainties ([ec2285b](https://github.com/jpdeleon/prose2/commit/ec2285b34a6526d654180f4ea4fc8f4e3509fabc)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* detector and sky uncertainty units ([c2b9ec4](https://github.com/jpdeleon/prose2/commit/c2b9ec4bd3d81cd380774ecea733fedca17e2d29))
* detector and sky uncertainty units ([379e650](https://github.com/jpdeleon/prose2/commit/379e650aa2bf4644667d9956480cc6ac24fc5d3d)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* differential flux uncertainties ([2ec2318](https://github.com/jpdeleon/prose2/commit/2ec23183df184f8cd48aaa9cdcf5e9df3f8cdd41))
* differential flux uncertainties ([c1a8bdf](https://github.com/jpdeleon/prose2/commit/c1a8bdfc30c69adc5fccd3e60962dac2ff526be2)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* drop frames with missing target samples instead of rejecting the band ([01cfe28](https://github.com/jpdeleon/prose2/commit/01cfe2841891092777cfb5ff6fd1c2e615d1ea90))
* exposure midpoint timestamps ([2cc3044](https://github.com/jpdeleon/prose2/commit/2cc304494d2d7a14abdc65823016022800314893))
* exposure midpoint timestamps ([b5b2ea4](https://github.com/jpdeleon/prose2/commit/b5b2ea499ed86522e08dab14eca1419fb1919dc2)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* incompatible automatic sky annuli ([67e8d7f](https://github.com/jpdeleon/prose2/commit/67e8d7ff51137d0af02b5fa96dc4ad509f8f9e40))
* incompatible automatic sky annuli ([e223851](https://github.com/jpdeleon/prose2/commit/e223851dc185cd08322f19265f6bb55b81fa435e)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* missing target protection ([474cb98](https://github.com/jpdeleon/prose2/commit/474cb986a35dd77b1ef81cdb36cb8c3fa28a2a25))
* missing target protection ([503db01](https://github.com/jpdeleon/prose2/commit/503db0100479bd510256637b9c92aa1e69a145f9)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* normalization without comparison stars ([f988913](https://github.com/jpdeleon/prose2/commit/f988913839a35c0f4c716d61f488ecb33db0ba45))
* normalization without comparison stars ([51cce25](https://github.com/jpdeleon/prose2/commit/51cce257ef6a963a9826d6e3fea7a60e2b12beed)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* photometry near detector edges ([6e562a0](https://github.com/jpdeleon/prose2/commit/6e562a0e7b91a997eaa3c4c83747f1ce0db5a514))
* photometry near detector edges ([7637a11](https://github.com/jpdeleon/prose2/commit/7637a1109ca2fcdc7cc35afa058e2c198a9ff710)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* reject targets with any missing sample in both comparison modes ([4fb379b](https://github.com/jpdeleon/prose2/commit/4fb379ba0bd6c56e6cee5463c8e58a431d1c9cc4))
* retain coordinate-only alignment references in workers ([ab403ba](https://github.com/jpdeleon/prose2/commit/ab403ba2e11c42e4f4e46be52fdc907ea5af8f59))
* signed calibration pixels ([3dbf7e0](https://github.com/jpdeleon/prose2/commit/3dbf7e097e7a783fc2f83662433d3c39c8eced7d))
* signed calibration pixels ([09a8cef](https://github.com/jpdeleon/prose2/commit/09a8ceff311f4b3a99f2ece437b378673bcab276)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* sparse-field comparison selection ([eaf17c6](https://github.com/jpdeleon/prose2/commit/eaf17c6fe52b8afb0e0890899f478c8d2419be77))
* sparse-field comparison selection ([db1e33f](https://github.com/jpdeleon/prose2/commit/db1e33f0a65e25c8917d9c699689ffa2b94683dc)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* target gaps in light curves ([49df061](https://github.com/jpdeleon/prose2/commit/49df061494d49a0fa75849e3fce10033b17a8e17))
* target gaps in light curves ([77bf902](https://github.com/jpdeleon/prose2/commit/77bf902e8baf9539ff1f4c48936fcd879d4af6dd)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* use stdlib unpickler for worker payloads and clarify worker store docs ([abae89f](https://github.com/jpdeleon/prose2/commit/abae89f0bf6a154ba81c36b222a44b49100c8601))


### Performance Improvements

* ensemble calculation cost ([8f04457](https://github.com/jpdeleon/prose2/commit/8f044575484ec353dd8a3401d42fd4c11a4a242e))
* ensemble calculation cost ([61c5610](https://github.com/jpdeleon/prose2/commit/61c561064e1de1f3f30ff49937a91330b2fe7ea2)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* photometry worker controls ([7096bea](https://github.com/jpdeleon/prose2/commit/7096beab7c888e074669fadff3883280adec613d))
* photometry worker controls ([5fb8a1a](https://github.com/jpdeleon/prose2/commit/5fb8a1a27a049d188c723b4d5580a6929ef15f3f)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* selective diagnostic plots ([6f370e3](https://github.com/jpdeleon/prose2/commit/6f370e3dba2aa7a60a7bcfc3c610ec8f44dbbe27))
* selective diagnostic plots ([8c76137](https://github.com/jpdeleon/prose2/commit/8c76137c3b9fba41a3310db0353453cff21196f1)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)
* worker reference storage ([49e60e1](https://github.com/jpdeleon/prose2/commit/49e60e1f3045b79d25a026e88d515122578094b5))
* worker reference storage ([c7460d9](https://github.com/jpdeleon/prose2/commit/c7460d905719725d50c9dabebf1aff0655185b15)), closes [#31](https://github.com/jpdeleon/prose2/issues/31)

## [3.5.0](https://github.com/jpdeleon/prose2/compare/v3.4.0...v3.5.0) (2026-10-26)


### Features

* **stacks:** mark nearest Gaia neighbour and share legend per row ([d4fe38b](https://github.com/jpdeleon/prose2/commit/d4fe38bb9792dfbc14a5546bd35e11fce3763f5c))


### Bug Fixes

* close five bugs found in a prose2 audit ([649f284](https://github.com/jpdeleon/prose2/commit/649f284dff80e11a6234855dc321898508c5e741))
* close five bugs found in a prose2 audit ([f6b4491](https://github.com/jpdeleon/prose2/commit/f6b4491de4f47826c60fab6d9b43be4fe71ffbe1))
* **plots:** clarify _stacks radial profile, MuSCAT saturation line, non-overlapping SIMBAD labels ([00421bb](https://github.com/jpdeleon/prose2/commit/00421bb2f0585b59ce538bfdf3a8f0441ae4d8df))
* **plots:** place SIMBAD labels without overlap on _ref and _cutouts ([4d08752](https://github.com/jpdeleon/prose2/commit/4d087522171f34665a1f709f296d0c970442a6f0))
* **saturation:** fall back to telescope file for MuSCAT and MuSCAT2 ([fe4f537](https://github.com/jpdeleon/prose2/commit/fe4f5377ea0322fadeed497078e566d599b01f3b))
* **stacks:** label pixel units from header and clarify profile curves ([9b268f7](https://github.com/jpdeleon/prose2/commit/9b268f731195970ad023069eae90dc5af7243ca7))
* **telescope:** match MuSCAT3/4 frames by camera ID ([d1fef3e](https://github.com/jpdeleon/prose2/commit/d1fef3e918377e9d880e15c959176c4a5031da78))
* **telescope:** match per-band telescope files by FILTER and MuSCAT3/4 camera ID ([de545b7](https://github.com/jpdeleon/prose2/commit/de545b7fd810ce844a0f53b6e7273f6d7116c2c2))
* **telescope:** match per-band telescope files by the frame's FILTER ([bf6932b](https://github.com/jpdeleon/prose2/commit/bf6932bc27b20acd86f426a3526883d3d2ab9a66))

## [3.4.0](https://github.com/jpdeleon/prose2/compare/v3.3.4...v3.4.0) (2026-10-23)


### Features

* add --avoid_cids to exclude comparison stars with cross-band index matching ([97ed5fe](https://github.com/jpdeleon/prose2/commit/97ed5fe392a0b4effa1b0a671027ced3608307e6))
* add --telescope filter, mirroring --site for sinistro ([71fdf99](https://github.com/jpdeleon/prose2/commit/71fdf994166758cde29f55428c0236ffb7c1a9ee))
* Add adaptive centroiding method ([bab5b45](https://github.com/jpdeleon/prose2/commit/bab5b45c7091e67faf5cccb6cf15292ce1966a67))
* Add AFPhot comparison and benchmark scripts ([136f8e9](https://github.com/jpdeleon/prose2/commit/136f8e95df84a222a8d02123c3e5a4150a07bfbc))
* add bands_from_filters utility and solve-wcs CLI entry point ([9edaa3e](https://github.com/jpdeleon/prose2/commit/9edaa3e1330987cf035d4f0aaa7e0fc0b16bb2c9))
* add image-level bad pixel masking to run_photometry ([491408f](https://github.com/jpdeleon/prose2/commit/491408f3551132f0cae6eeb3c430afa72548cc58))
* add instrument-aware filter alias mapping for MuSCAT/MuSCAT2; add NotImplementedError for unsupported WCS-lacking data ([ff8437e](https://github.com/jpdeleon/prose2/commit/ff8437ea55389edc0bc551aa3b983d745365a9f1))
* add master calibration frame plots, --test-run, safer CCD band handling to calibrate_muscat2 ([4bb980f](https://github.com/jpdeleon/prose2/commit/4bb980f3113dc609b6d84f55f482e901254477cc))
* add MinimumSources block to skip cloudy frames with no detected stars ([3e6e62b](https://github.com/jpdeleon/prose2/commit/3e6e62b50f18226036b4a979e3b68a21ba4a5060))
* add MuSCAT calibration script with dark/flat correction, WCS solving, and test-run mode ([59c9abc](https://github.com/jpdeleon/prose2/commit/59c9abccb2fbf7c81bea0674acc15b169f8feb69))
* add MuSCAT2 calibration script with optional WCS solving via twirl ([9cac7c7](https://github.com/jpdeleon/prose2/commit/9cac7c7d49a0893b2bada174f7a0160523d098a5))
* add nearby stars calculation and improve detection/PSF robustness ([e0f24fe](https://github.com/jpdeleon/prose2/commit/e0f24fe06043db3ecc335f6fd263c8e114a7cb08))
* add per-band .telescope configs for MuSCAT1-4 instruments ([f092494](https://github.com/jpdeleon/prose2/commit/f092494cee0fdc9297eb6273efc870c88ace0536))
* add raw flux plot and fix peak measurement for multi-source photometry ([67950fc](https://github.com/jpdeleon/prose2/commit/67950fccfdc9732d5782d44cae8a0b0993ec4dc4))
* add sig_dx and sig_dy outlier clipping with logging to run_photometry.py ([8ce2dee](https://github.com/jpdeleon/prose2/commit/8ce2dee43c6147116d0fd42fd18f6997bf946545))
* add target-centered fallback Gaia query and log timeouts explicitly ([fdc359c](https://github.com/jpdeleon/prose2/commit/fdc359c7babe9c69afc255d42ecbb942238f7002))
* add two-tier quality-based reference-frame selection (--ref_select) ([0d8ee40](https://github.com/jpdeleon/prose2/commit/0d8ee4027da1d365a9e74f63ca791b47931860cd))
* auto-exclude stars near CCD edge from comparison pool ([d49ef90](https://github.com/jpdeleon/prose2/commit/d49ef90f6dc1d0ae1b1e4159220e3c6675c54762))
* bound remaining external queries with timeouts and add stuck-run reaper ([3e0bd5c](https://github.com/jpdeleon/prose2/commit/3e0bd5ca770313a75b8435be5e5c8d248fea6e99))
* cache Gaia contamination query with offline fallback ([328e8c9](https://github.com/jpdeleon/prose2/commit/328e8c9a85097797493e4d1ad467d37a657802f8))
* **calibrate_muscat2:** borrow darks/flats from a nearby night when missing ([0da3bc5](https://github.com/jpdeleon/prose2/commit/0da3bc512bfc98851ebbdd1b778f0992e4b720d0))
* **calibrate_muscat2:** descriptive fallback logging, enable borrowing by default ([93e06ae](https://github.com/jpdeleon/prose2/commit/93e06aec4f4442ad3d705e6aa90f71c5719dccc5))
* compile nearby stars once per run and fix constant flux weighting bug ([1e3c930](https://github.com/jpdeleon/prose2/commit/1e3c930f3ec82dbc5566f88ff6a93c0beaefbec0))
* **config:** support explicit read-only configuration loading ([2e23152](https://github.com/jpdeleon/prose2/commit/2e23152081ece1fa1e273fbacc9634893c3d6518))
* **config:** support explicit, read-only configuration loading ([09c4ee5](https://github.com/jpdeleon/prose2/commit/09c4ee51d2a90d07e1f073041e66cb0a487aa902))
* configurable colormap, per-star cutouts plot, and color scheme constants ([e6417ac](https://github.com/jpdeleon/prose2/commit/e6417ac135d4f9f9e2b2e786b825a10644a808a4))
* dual WCS method support (twirl+Gaia / astrometry.net) ([9d0978c](https://github.com/jpdeleon/prose2/commit/9d0978cc7b30d36d6bb2ae0801ddc727d37ec7fc))
* edge exclusion, nearby-star exclusion, alignment tolerance, and test coverage ([5318eba](https://github.com/jpdeleon/prose2/commit/5318eba00cdbedfba3e969407bd18a71845b0eec))
* **fluxes:** add polynomial sigma clipping of photometric flux ([8781d76](https://github.com/jpdeleon/prose2/commit/8781d76f7a5a0eefd42b0cabadb49bd2a8dc6e98))
* nearby-star exclusion, saturated-source rejection, edge-margin, and pipeline hardening ([018a540](https://github.com/jpdeleon/prose2/commit/018a540d8a3d15c51d25170ebecfaa645448aec0))
* npz provenance metadata + calibration/target robustness guards ([3ada185](https://github.com/jpdeleon/prose2/commit/3ada185d03457b29ff1e2bf61df2796245aee91b))
* **photometry:** median-stack aligned own frames for the display reference ([30af18a](https://github.com/jpdeleon/prose2/commit/30af18a26ea4d1282719677fbc3fb7cd8947390d))
* **photometry:** show per-band own data in reference-frame plots under --ref_band ([6012685](https://github.com/jpdeleon/prose2/commit/6012685083e01571b1a1e95dc0f692708aeb5778))
* polynomial sigma-clipping of flux, in-run and post-hoc ([3eeaede](https://github.com/jpdeleon/prose2/commit/3eeaede27cc09830e77ac490cc9436e401ca5eb0))
* **postprocess:** support excluding a JD range before sigma-clipping ([b4bd246](https://github.com/jpdeleon/prose2/commit/b4bd24676567b6c074cc26e6fd2d5139f6fa3cf5))
* **run_photometry:** --ref_time for --ref_select time ([407af99](https://github.com/jpdeleon/prose2/commit/407af99ffa46ea0a9aecb9ba6ad52cdd1c3a8753))
* **run_photometry:** add --exclude_after_jd/--exclude_before_jd frame filter ([210563c](https://github.com/jpdeleon/prose2/commit/210563cae8a45cf8816cb6b2d4239b399012f50f))
* **run_photometry:** add --ref_select time ([d3989d0](https://github.com/jpdeleon/prose2/commit/d3989d0bc984e488ce13a0ee72638f969526c05f))
* **run_photometry:** add --ref_select time to pick per-band reference by header time ([82474e2](https://github.com/jpdeleon/prose2/commit/82474e2abc21c2345ad2264657d2158efd069606))
* **run_photometry:** add UTC twin x-axis to covariates and raw_flux plots ([03e4378](https://github.com/jpdeleon/prose2/commit/03e437813e74df7af1c480e4c5e3cbb5c4127ca1))
* **run_photometry:** drive --ref_select time by --ref_time instead of --refid ([6f19c95](https://github.com/jpdeleon/prose2/commit/6f19c95c0ab88564895e3d84f9d7225ba190861d))
* **run_photometry:** JD-based frame exclusion + methods template ([0187676](https://github.com/jpdeleon/prose2/commit/018767692ca09d806e02694ec13f82b8aa9989a6))
* **run_photometry:** raise default --max_num_stars and --min_star_area to 20 ([347cdab](https://github.com/jpdeleon/prose2/commit/347cdab0038c35af3c510babbd37101a609e5a59))
* **run_photometry:** raise default --max_num_stars and --min_star_area to 20 ([765bd6c](https://github.com/jpdeleon/prose2/commit/765bd6c6f9bc5b6ccc1d62d98aabebe5a9ee99ac))
* **run_photometry:** show reference frame's FITS number in ref-image title ([323eaf6](https://github.com/jpdeleon/prose2/commit/323eaf69d2b69f89fea327672797198ac940222a))
* **scripts:** add postprocess_lightcurves CLI for CSV sigma-clipping ([f54e28e](https://github.com/jpdeleon/prose2/commit/f54e28e07cda1a0b49c81612664f25c2a405bd79))
* select exposure-matched darks when building MuSCAT master dark ([cf2aa9d](https://github.com/jpdeleon/prose2/commit/cf2aa9da0fac01b9322bd9e9a4fe3101dd5d82e3))
* support sbig and qhy600 (LCO 0.4m network) instruments ([0cb8e05](https://github.com/jpdeleon/prose2/commit/0cb8e05c32a7d4727797c88f46157fe07a4bf658))
* **telescope:** opt MuSCAT3/4 into header gain and read noise ([556464f](https://github.com/jpdeleon/prose2/commit/556464fff118fe868d7df9e4ac1a1905108fd47f))
* **telescope:** read per-frame gain and read noise from header when opted in ([eb8e818](https://github.com/jpdeleon/prose2/commit/eb8e8183e94dc0fae3074836a193083e8bf8dbaa))
* **telescope:** read per-frame gain and read noise from header when opted in ([0be8b8b](https://github.com/jpdeleon/prose2/commit/0be8b8b1725e94b75a4ee50ddbe7555e3524d74c))
* **test_run:** calibrate and test around a specified frame ([77c0eda](https://github.com/jpdeleon/prose2/commit/77c0eda16f6918cd9e4dbeb920146bf75f8a7927))
* **test_run:** calibrate and test around a specified frame ([7edef10](https://github.com/jpdeleon/prose2/commit/7edef10558b9f21e8dd0f7b998659b4f6c057cb5))
* use median absolute deviation (MAD) for robust autodiff weights calculation ([14f6280](https://github.com/jpdeleon/prose2/commit/14f6280f165d0bde9b643893a2e57023216718e4))
* WCS sidecar files for fast method switching ([340baf9](https://github.com/jpdeleon/prose2/commit/340baf9908700a3c378f1c80dcb271893c185b57))
* wire MuSCAT2 calibration into run_photometry pipeline ([2789de4](https://github.com/jpdeleon/prose2/commit/2789de4ecdee89dfac2f2906c556f8789b81188d))


### Bug Fixes

* align SIMBAD overlay in plot_ref_image with refined star centroids ([bbf1c1e](https://github.com/jpdeleon/prose2/commit/bbf1c1ea56ebbd60e3d0f21210b9ab2aad9f05dd))
* allow central_2k_2x2 mode in argparse regardless of file discovery ([cf2b86f](https://github.com/jpdeleon/prose2/commit/cf2b86f1ac89e51b294d66b29e3b5d19bcf5889b))
* **calibrate_muscat2:** calibrate mixed-exptime science frames per exposure group ([e9618ff](https://github.com/jpdeleon/prose2/commit/e9618fffb11d957eaeb9ef52f62e231092d5a06e))
* **calibrate_muscat:** port exposure-grouped calibration and cross-night fallback ([48fab3c](https://github.com/jpdeleon/prose2/commit/48fab3ca5e61a1ff204fd6cb177ec979ce49bffc))
* **calibration:** isolate shared master frames per run ([65571cb](https://github.com/jpdeleon/prose2/commit/65571cb1c9b00ff88d292edb44091ae7c290486e))
* change default colormap from Greys to gray for correct star appearance ([71cbcd9](https://github.com/jpdeleon/prose2/commit/71cbcd9d72bbd3790f47a8d21221797b7531387f))
* **ci:** install dependencies with uv instead of stale poetry lock ([a79fe74](https://github.com/jpdeleon/prose2/commit/a79fe7472f90c289802a1e01e1b71856d113ade9))
* **ci:** regenerate poetry.lock for Poetry 2.x content-hash ([f0ea019](https://github.com/jpdeleon/prose2/commit/f0ea019a05124e3b8988b9a5f3b544b5800d04a7))
* correct 10 critical and high-priority bugs in prose2 ([761de4b](https://github.com/jpdeleon/prose2/commit/761de4b53dd44cb1ab6729cd263764bdba6c2c6e))
* correct autosourcedetection bugs in min_separation and None handling ([f0ec496](https://github.com/jpdeleon/prose2/commit/f0ec496922133d9d11f6ff8aea9f81d2f6ec4ce5))
* correct byte-order, ANSI, cutout, and TF-import bugs ([d126fa6](https://github.com/jpdeleon/prose2/commit/d126fa62d81787a0baaebae5c0e4f7b0cb8a5c8c))
* correct constant offset of Gaia overlay vs refined star centroids ([f75ab1b](https://github.com/jpdeleon/prose2/commit/f75ab1b97d9f18963c8bff6709258c41b61d2eda))
* detect qhy600 from FITS headers by INSTRUME prefix "sq" ([249dd10](https://github.com/jpdeleon/prose2/commit/249dd100205e4f5386a3cae7f3a36cd773c5e6ff))
* fall back to Simbad when MAST cannot resolve target name ([b5dc1bb](https://github.com/jpdeleon/prose2/commit/b5dc1bb925f1ca6029209d1461a86a1b4fc4958a))
* force-add manual target at next source index ([724b7d7](https://github.com/jpdeleon/prose2/commit/724b7d7b826cbc893bf9db0da002934ee38216a7))
* give every band a unique plot color ([e5148f7](https://github.com/jpdeleon/prose2/commit/e5148f74092ac7b17314822c7d7168e7f200a8ea))
* handle JD-prefilled MJD values and improve band failure logging ([7c90a9e](https://github.com/jpdeleon/prose2/commit/7c90a9e89c8994ed68d9efd1a94aa5b9ecf31f85))
* harden MuSCAT2 WCS and photometry against bad headers and network stalls ([6ef9dda](https://github.com/jpdeleon/prose2/commit/6ef9ddad5ff1173c0efcd7491cefef40df64e49e))
* **image:** guard WCS coord overlay for non-WCS axes ([6d99334](https://github.com/jpdeleon/prose2/commit/6d993340638473c33af03d2e469f953b539e5327))
* interpret --refid as FITS file number instead of per-band index ([bc78e9f](https://github.com/jpdeleon/prose2/commit/bc78e9f13f00ac66c4e2072b94d3615d21548981))
* isolate shared calibration memmaps ([7bfd702](https://github.com/jpdeleon/prose2/commit/7bfd70273f9e3fac1e16526edce28d1038af1949))
* migrate to PEP 621 pyproject.toml for uv compatibility and fix test failures ([ac4fb68](https://github.com/jpdeleon/prose2/commit/ac4fb685b94da1ba84e76f772af9263463e1f34e))
* obs-time header robustness + drop astroplan + env-configurable obslog ([bd201bf](https://github.com/jpdeleon/prose2/commit/bd201bf9d848c8a69d74b35ee336309c5b23f956))
* **photometry:** emit shared reference-frame plots once, not per-band duplicates ([84d3dbd](https://github.com/jpdeleon/prose2/commit/84d3dbdc49b265b18bde7cf1d8173001ed3005e1))
* **photometry:** order bands by canonical wavelength in multi-axis figures ([3bb9840](https://github.com/jpdeleon/prose2/commit/3bb984039f91258d60497f5361f81ec29490fb82))
* **plots:** keep stacked-curve labels next to their curves and inside axes ([321e26c](https://github.com/jpdeleon/prose2/commit/321e26c5cedf040d43d40c89c875a4d02aad780e))
* **plots:** keep stacked-curve labels next to their curves and inside axes ([a3d3032](https://github.com/jpdeleon/prose2/commit/a3d303273ad98dd3597aaf58ed0728d802f5dd5b))
* **postprocess:** allow disabling sigma-clipping to isolate the JD-range cut ([77e889d](https://github.com/jpdeleon/prose2/commit/77e889d8bad3d8c0e753803cab3fbc200dcb95e2))
* preserve SIP keywords and accept astropy site codes for BJD ([d4a6e1f](https://github.com/jpdeleon/prose2/commit/d4a6e1f6e0f956d6e2bc3a5f06b2fb262abc1cda))
* read airmass from telescope keyword (SECZ for MuSCAT) and guard bad values ([03b01aa](https://github.com/jpdeleon/prose2/commit/03b01aa00f99f045c5220429848044e67fcfbc98))
* read from calib._cal_paths['dark'] / calib._cal_paths['flat'] instead. ([62bc116](https://github.com/jpdeleon/prose2/commit/62bc1160d7f3b3cd38ea67ca081713bdb861d4c7))
* refine Gaia plot magnitude labels ([9f42a96](https://github.com/jpdeleon/prose2/commit/9f42a96064600974f955d93f62217e36e0254147))
* remove inner SkyCoord/u imports that caused UnboundLocalError ([46bc47d](https://github.com/jpdeleon/prose2/commit/46bc47d235388ca22180d11c51123d5981f36abd))
* replace Moffat2D with Gaussian2D in reference_sequence to avoid degenerate PSF fit on defocused data ([41afd1d](https://github.com/jpdeleon/prose2/commit/41afd1d75f85f7cf9fcab68c0203c6314ce92b7b))
* replace δ with Δ in apertures legend, handle alignment LinAlgError ([c8981f2](https://github.com/jpdeleon/prose2/commit/c8981f261fda8f957acc8fe10906f73a8e56e82a))
* **review:** address target-matching fallback, comparison pool relaxation on edge proximity, sidecar injection check, and parallel sequence cleanup ([4e26ddc](https://github.com/jpdeleon/prose2/commit/4e26ddc06bf0ab14996f48b6739ad871201cc3d1))
* **run_photometry:** apply JD exclusion before --test_run truncation ([7cc66ec](https://github.com/jpdeleon/prose2/commit/7cc66ecaeb658c1eea224701b0e781786ee6e539))
* **run_photometry:** correct the --exclude_after_jd boundary-caveat figure ([9e8856f](https://github.com/jpdeleon/prose2/commit/9e8856f1132cef5c2b99f883c334d51b666ebf8a))
* **run_photometry:** drop millisecond precision from log timestamps ([ba7ee4b](https://github.com/jpdeleon/prose2/commit/ba7ee4b7f5a29ba639a7706208e8d0f1c5b478a6))
* **run_photometry:** label covariates plot y-axis as an arbitrary offset ([4bc2abb](https://github.com/jpdeleon/prose2/commit/4bc2abb927317592c684b15745d0983e6c6d6a38))
* **run_photometry:** recover target ID via pixel fallback when own WCS match misses ([31c39b2](https://github.com/jpdeleon/prose2/commit/31c39b20dc2352c8d9438b628e8df32512b0c389))
* **run_photometry:** reject --refid with per-band self-reference when exposure times differ ([c21c13b](https://github.com/jpdeleon/prose2/commit/c21c13b0ef9c35df269a0bb2c5e25029c04df1bd))
* **run_photometry:** reject --refid with per-band self-reference when exposure times differ ([1db4e1e](https://github.com/jpdeleon/prose2/commit/1db4e1efa87260eafd386f0005fe21623f925e7b))
* **run_photometry:** show refID in reference-frame title for LCO instruments ([f562dda](https://github.com/jpdeleon/prose2/commit/f562dda1e21b6f9b8337e0244be6d966ef1c7c92))
* **run_photometry:** show refID in reference-frame title for LCO instruments ([a0b2c1f](https://github.com/jpdeleon/prose2/commit/a0b2c1f05610fd57897aafd23b846a142565d897))
* **run_photometry:** stamp GIF frames with date and time, not date-only ([fc19894](https://github.com/jpdeleon/prose2/commit/fc198949a06c273a31d184ed6907ff50a50a1933))
* **run_photometry:** use 1 s tolerance for --refid exposure-time check ([b45e339](https://github.com/jpdeleon/prose2/commit/b45e3393a952213dae96c7e2c79e32f2fd8a5680))
* **run_photometry:** warn when --exclude_after_jd/--exclude_before_jd excludes nothing ([bbde906](https://github.com/jpdeleon/prose2/commit/bbde9069e440cf1f2e8950fd323195b3de743007))
* **run_photometry:** warn when a band has no readable EXPTIME for the --refid check ([32a1019](https://github.com/jpdeleon/prose2/commit/32a101932c64d48dec37624fbbd50ccb4c3bc6ff))
* **scripts:** limit calibration to requested bands ([2214009](https://github.com/jpdeleon/prose2/commit/2214009a4bf31ad61f2492f99023ae4aee8cd1d4))
* **scripts:** stabilize MuSCAT multi-band calibration and photometry runs ([b4dd0f5](https://github.com/jpdeleon/prose2/commit/b4dd0f5e0f286734b32d28b7f9cda6499e0724ae))
* set default CCD trim to (0,0), assert tID not in cID, propagate aperture in diff, tweak plot style ([f18c8e5](https://github.com/jpdeleon/prose2/commit/f18c8e5fe304a7781115da978c713f5422d1cab3))
* set MuSCAT3/4 telescope time keywords to MJD-STRT/mjd ([0154bf5](https://github.com/jpdeleon/prose2/commit/0154bf53fe76037199816baa3e81007cf6033875))
* **sinistro:** recognise SOPHIA ep60 camera and up/Y/w saturation bands ([807e9f0](https://github.com/jpdeleon/prose2/commit/807e9f08cbbea597d1ff087e4cc7a871238a6778))
* **sinistro:** recognise SOPHIA ep60 camera and up/Y/w saturation bands ([ee8384b](https://github.com/jpdeleon/prose2/commit/ee8384ba891ddff7eef889597ea7f68fc2f70496))
* strip stale WCS keywords in SaveCalibratedFITS to prevent method cross-contamination ([cabd535](https://github.com/jpdeleon/prose2/commit/cabd535567c6feca4684d2756a941c9d02255648))
* use per-instance temp path when reading back shared master frames ([62bc116](https://github.com/jpdeleon/prose2/commit/62bc1160d7f3b3cd38ea67ca081713bdb861d4c7))
* use per-instance temp path when reading back shared master frames (muscat2) ([ef43391](https://github.com/jpdeleon/prose2/commit/ef43391fe3efd2e002bdb09630e05ffbef6e075b))
* **wcs:** log the nova submission id and retry astrometry.net on other frames ([6029ea8](https://github.com/jpdeleon/prose2/commit/6029ea8777121bd4ba4de9248735744a101ab425))
* **wcs:** log the nova submission id and retry astrometry.net on other frames ([7f6fa12](https://github.com/jpdeleon/prose2/commit/7f6fa12b414a627751970857c2f0d7e3861e7ec4)), closes [#13](https://github.com/jpdeleon/prose2/issues/13)


### Performance Improvements

* matplotlib-free GIF rendering and make GIF opt-in ([794d361](https://github.com/jpdeleon/prose2/commit/794d3612b2fe8b9824496cf7abe0ca4c2c65f239))
* resolve calibration frames via obslog + parallel scan; migrate tqdm to rich ([2481d12](https://github.com/jpdeleon/prose2/commit/2481d12b60ae6207cbd12f8a11d729b98034889d))
* **sequence:** serialize SequenceParallel blocks once per run ([8c3b0aa](https://github.com/jpdeleon/prose2/commit/8c3b0aa7779e7a6c5ecfafaa7889c447ac81b17d))
* **sequence:** serialize SequenceParallel blocks once per run ([e2f3d98](https://github.com/jpdeleon/prose2/commit/e2f3d9899f942db75319590c1461dd66e57f1f43))
* vectorize avoid_cids cross-match with KDTree, lazy-load imageio, and fix lint ([cde475b](https://github.com/jpdeleon/prose2/commit/cde475befffd24e0eabe47a8478a286463ee61cc))


### Documentation

* {"subject":"docs: add prompt clarification guidance to CLAUDE.md"} ([6ec7c66](https://github.com/jpdeleon/prose2/commit/6ec7c66102f5208b941134df8b7253a02b4d7a82))
* **readme:** add methods-paragraph template and citation guidance ([2eb9c2b](https://github.com/jpdeleon/prose2/commit/2eb9c2bdbf4e5186cf78bd1874d52d1f1d7c1146))
* refocus README on run_photometry with interactive pipeline diagram ([e8a272a](https://github.com/jpdeleon/prose2/commit/e8a272a2678cb52bfe8f1039be46a460c1519ae1))
