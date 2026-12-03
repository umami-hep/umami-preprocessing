# Changelog

### [Latest]

- Add `max_constituents` option to cut the number of constituents stored per object [#176](https://github.com/umami-hep/umami-preprocessing/pull/176)
- Update `atlas-ftag-tools` and `puma`, and rename `flavour_label` to `class_label` (breaking change) [#175](https://github.com/umami-hep/umami-preprocessing/pull/175)

### [v0.3.4](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.3.4) (12.11.2026)

- Resolve `!include` next to the config and fix issues found while testing the tutorial [#174](https://github.com/umami-hep/umami-preprocessing/pull/174)
- Update `atlas-ftag-tools` and `puma` [#173](https://github.com/umami-hep/umami-preprocessing/pull/173)
- Store the label values next to their weights in the class dict [#171](https://github.com/umami-hep/umami-preprocessing/pull/171)
- Keep class dict labels that are missing from later batches [#170](https://github.com/umami-hep/umami-preprocessing/pull/170)

### [v0.3.3](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.3.3) (02.10.2026)

- Check the documentation against the code and restructure the run docs [#167](https://github.com/umami-hep/umami-preprocessing/pull/167)
- Update `atlas-ftag-tools` and `puma` [#169](https://github.com/umami-hep/umami-preprocessing/pull/169)
- Add `estimate_object_counts` and `num_global_objects: auto` to set the object counts of the components automatically [#166](https://github.com/umami-hep/umami-preprocessing/pull/166)
- Update Puma Version to v0.5.5 [#168](https://github.com/umami-hep/umami-preprocessing/pull/168)
- Shuffle merged batches before splitting them across output files so that no output file ends in a single-flavour block [#165](https://github.com/umami-hep/umami-preprocessing/pull/165)
- Make the log level configurable via `UPP_LOG_LEVEL` or `--log-level`, add timestamps to all log messages and write warnings and errors to stderr [#163](https://github.com/umami-hep/umami-preprocessing/pull/163)
- Adding new Central Preprocessed Dataset Configs [#164](https://github.com/umami-hep/umami-preprocessing/pull/164)
- Add container image documentation and generic Slurm/HTCondor submission scripts with config-driven component enumeration [#160](https://github.com/umami-hep/umami-preprocessing/pull/160)

### [v0.3.2](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.3.2) (04.08.2026)

- Add new configs for central dataset [#159](https://github.com/umami-hep/umami-preprocessing/pull/159)
- Generalise the framework beyond jets to arbitrary global objects [#156](https://github.com/umami-hep/umami-preprocessing/pull/156)

### [v0.3.1](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.3.1) (19.06.2026)

- Make skip-resampling work end-to-end; support `num_jets: -1` to write all jets passing cuts, and record the resampling method in the output metadata [#153](https://github.com/umami-hep/umami-preprocessing/pull/153)
- Add configurable plotting settings and split-specific merge output directories [#144](https://github.com/umami-hep/umami-preprocessing/pull/144)
- Refresh setup and contributing docs, fix stale Python version and formatter references [#150](https://github.com/umami-hep/umami-preprocessing/pull/150)
- Avoid crash when git is not installed; fall back to the UPP version for the reproducibility hash [#154](https://github.com/umami-hep/umami-preprocessing/pull/154)
- Move documentation build to Zensical with per-PR previews [#151](https://github.com/umami-hep/umami-preprocessing/pull/151)
- Fix license metadata and packaging cleanups [#152](https://github.com/umami-hep/umami-preprocessing/pull/152)
- Allow configurable virtual dataset creation directory [#117](https://github.com/umami-hep/umami-preprocessing/pull/117)
- Update Puma Version [#149](https://github.com/umami-hep/umami-preprocessing/pull/149)
- Remove pytest-notebook dep, move dev to dependency-groups [#147](https://github.com/umami-hep/umami-preprocessing/pull/147)
- Update Docker development image [#145](https://github.com/umami-hep/umami-preprocessing/pull/145)
- Update atlas-ftag-tools and puma [#143](https://github.com/umami-hep/umami-preprocessing/pull/143)
- Sync pre-commit hooks and fix Ruff lint failures [#138](https://github.com/umami-hep/umami-preprocessing/pull/138)
- Update docs and CI validation for supported Python versions [#137](https://github.com/umami-hep/umami-preprocessing/pull/137)
- Refresh Umami integration docs and CLI help text [#139](https://github.com/umami-hep/umami-preprocessing/pull/139)
- Avoid expected divide warnings in reweighting weight calculation [#140](https://github.com/umami-hep/umami-preprocessing/pull/140)
- Update Python support and CI workflows [#141](https://github.com/umami-hep/umami-preprocessing/pull/141)
- Update documentation [#124](https://github.com/umami-hep/umami-preprocessing/pull/124)
- Vectorize `_assign_weights` in rw_merge for ~14x speedup and fix hardcoded "train" in output filenames [#123](https://github.com/umami-hep/umami-preprocessing/pull/123)
- Allow reweighting number of jets estimate to be larger than the minority class count [#122](https://github.com/umami-hep/umami-preprocessing/pull/122)
- Add campaign year reweighting/resampling to Xbb configs [#118](https://github.com/umami-hep/umami-preprocessing/pull/118)

### [v0.3.0](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.3.0) (23.02.2026)

- Update atlas-ftag-tools and Puma [#119](https://github.com/umami-hep/umami-preprocessing/pull/119)
- Updating variables in GN3EPCMV01 [#116](https://github.com/umami-hep/umami-preprocessing/pull/116)

### [v0.2.8](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.2.8) (26.01.2026)

- Adding new GN3 configs as GN3EPCMV01 [#115](https://github.com/umami-hep/umami-preprocessing/pull/115)
- Adding docker build for UPP [#113](https://github.com/umami-hep/umami-preprocessing/pull/113)
- Adding Resume Functionality when Merging broke [#110](https://github.com/umami-hep/umami-preprocessing/pull/110)

### [v0.2.7](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.2.7) (01.10.2025)

- Update Package Versions [#112](https://github.com/umami-hep/umami-preprocessing/pull/112)

### [v0.2.6](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.2.6) (07.08.2025)

- Added support for reweighting instead of resampling [#105](https://github.com/umami-hep/umami-preprocessing/pull/105)
- Update atlas-ftag-tools and puma [#109](https://github.com/umami-hep/umami-preprocessing/pull/109)
- Adding Sample Check in prepare Stage [#108](https://github.com/umami-hep/umami-preprocessing/pull/108)
- Adding init functions and general clean-up [#107](https://github.com/umami-hep/umami-preprocessing/pull/107)
- Adding pydoclint and Update Pre-Commit [#106](https://github.com/umami-hep/umami-preprocessing/pull/106)
- Updated config for gn3xv00 [#102](https://github.com/umami-hep/umami-preprocessing/pull/102)
- Update Repository Metadata [#104](https://github.com/umami-hep/umami-preprocessing/pull/104)

### [v0.2.5](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.2.5) (02.07.2025)

- Updating underlying ATLAS packages [#103](https://github.com/umami-hep/umami-preprocessing/pull/103)
- Update atlas-ftag-tools and puma [#101](https://github.com/umami-hep/umami-preprocessing/pull/101)
- Fix bug where num jets is not passed to the writer + version updates [#99](https://github.com/umami-hep/umami-preprocessing/pull/99/)
- updated pre-processing configs for upgrade [#98](https://github.com/umami-hep/umami-preprocessing/pull/98)

### [v0.2.4](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.2.4) (13.05.2025)

- Enable componentwise Resampling [#93](https://github.com/umami-hep/umami-preprocessing/pull/93)
- Enable Writing of Multiple Output Files in Merging [#97](https://github.com/umami-hep/umami-preprocessing/pull/97)
- Rewrite Plotting Code to Enhance Speed [#96](https://github.com/umami-hep/umami-preprocessing/pull/96)
- Add example config for open dataset [#92](https://github.com/umami-hep/umami-preprocessing/pull/92)
- Adding GN3V01 Configs & renaming old Folder [#95](https://github.com/umami-hep/umami-preprocessing/pull/95)
- Improving logger to correctly detect HPC jobs [#94](https://github.com/umami-hep/umami-preprocessing/pull/94)
- Updating atlas-ftag-tools and puma versions [#91](https://github.com/umami-hep/umami-preprocessing/pull/91)
- Removing redundent plotting code / Making labels nicer [#89](https://github.com/umami-hep/umami-preprocessing/pull/89)

### [v0.2.3](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.2.3) (28.02.2025)

- Fixing markdown autorefs version [#88](https://github.com/umami-hep/umami-preprocessing/pull/88)
- Adding parallel processing for prepare and resample steps [#84](https://github.com/umami-hep/umami-preprocessing/pull/84)
- Add config for the GN2XTau [#87](https://github.com/umami-hep/umami-preprocessing/pull/87)
- GN3Xv00 latest UPP config [#85](https://github.com/umami-hep/umami-preprocessing/pull/85)
- Update GN3v00 full stat resampling config [#86](https://github.com/umami-hep/umami-preprocessing/pull/86)

### [v0.2.2](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.2.2) (29.01.2025)

- Upgrade atlas-ftag-tools version and bump version for new release by @afroch in [#83](https://github.com/umami-hep/umami-preprocessing/pull/83)
- Adding new docstrings/inline comments + Clean Up some variable names by @afroch in [#82](https://github.com/umami-hep/umami-preprocessing/pull/82)

### [v0.2.1](https://github.com/umami-hep/umami-preprocessing/releases/tag/v0.2.1) (13.01.2025)

- Fixing publishing to PyPi by @afroch in [#80](https://github.com/umami-hep/umami-preprocessing/pull/80)
- Add resampling config for gn3_v00 training by @WeiShengL in [#76](https://github.com/umami-hep/umami-preprocessing/pull/76)
- Bump tools version by @samvanstroud in [#79](https://github.com/umami-hep/umami-preprocessing/pull/79)
- Add d0,z0 electron variables by @dkobylianskii in [#75](https://github.com/umami-hep/umami-preprocessing/pull/75)
- Quick fix for GN3 resampling by @samvanstroud in [#74](https://github.com/umami-hep/umami-preprocessing/pull/74)
- Tweaks for initial GN3 configs by @samvanstroud in [#73](https://github.com/umami-hep/umami-preprocessing/pull/73)
- Cleanup equal jets by @samvanstroud in [#70](https://github.com/umami-hep/umami-preprocessing/pull/70)
- Update xbb variables by @zcapjdb in [#71](https://github.com/umami-hep/umami-preprocessing/pull/71)
- Fix file path for gn3 config by @WeiShengL in [#69](https://github.com/umami-hep/umami-preprocessing/pull/69)
- Add track selection functionality by @samvanstroud in [#68](https://github.com/umami-hep/umami-preprocessing/pull/68)
- Config for GN3 dev by @WeiShengL in [#65](https://github.com/umami-hep/umami-preprocessing/pull/65)
- define python version for new install by @nikitapond in [#67](https://github.com/umami-hep/umami-preprocessing/pull/67)
- Update codecov by @samvanstroud in [#66](https://github.com/umami-hep/umami-preprocessing/pull/66)
- Updating with only c-jet classes split by @neelamku in [#64](https://github.com/umami-hep/umami-preprocessing/pull/64)
- Add config for GN2 extended labelling training by @neelamku in [#63](https://github.com/umami-hep/umami-preprocessing/pull/63)
