# Changelog

## Unreleased

Results do not change: reports, tables and maps are byte-identical to 0.3.0. Baselines must still be recalibrated with `protoqc calibrate`, because a baseline is bound to a hash of the source files.

- A 1 mm T1w run needs about 1.1 GB instead of 3.2 GB. 4D runs gain little, because the series itself takes most of their memory.
- `local_gibbs` evaluates all edge voxels of a slice at once instead of one by one.
- DICOM headers are read once instead of twice before the pixel data.
- `assess` and `assess_path` accept `compute_maps=False`, which skips the map volumes. `protoqc run` uses it unless `--write-maps`, `--write-mosaic` or `--html` is given.
- A profile `extends` chain may hold at most 32 files.

## 0.3.0

ProtoQC now lives in its own repository and installs as a Python package. Earlier versions shipped only inside the Neurodesk container recipe.

Baselines written by 0.2.0 must be recalibrated with `protoqc calibrate`, because a baseline is bound to the algorithm version.

### Fewer false alarms on real scans

Version 0.2.0 failed many normal scans. In 72 runs over 40 unmodified OpenNeuro scans (ds000102 and ds000114, T1w and BOLD, several slice-axis settings), 0.3.0 fails none.

- `blank_slice` compares a thin slice with the slices next to it, so a neck or crown is no longer a dropout.
- `slice_discontinuity` ignores voxels inside a defacing cut, with or without `geometry.defaced`.
- `zipper_line` requires a line that crosses the field of view at steady strength, so signal around the orbits and nose is no longer a zipper.
- `local_signal_void` judges a dark region low in the neck against tissue on the same level.
- Built-in presets report localised-quality checks (`local_noise`, `local_blur`, `local_signal_void`, `local_gibbs`, `zipper_line`, `pe_ghosting`, `rf_spike`) as `WARN` at most. Protocol and slice-integrity checks still `FAIL`. Set `checks.<id>.severity: fail` in a study profile to restore a hard failure.

### Input handling

- An undeclared NIfTI slice axis is inferred instead of defaulting to axis 2. A `SliceTiming` list whose length fits one axis names it, the phase-encoding axis is ruled out, and otherwise the axis whose matrix or voxel size differs from the other two is used.
- `geometry.slice_axis_fallback: unavailable` refuses to judge a guessed axis. It withholds the slice checks, `num_slices`, `coverage_mm`, and any slice spacing or thickness that no sidecar declares.
- `.bval` files follow BIDS inheritance, and a diffusion run without b-values warns.
- Unreadable files in a DICOM series are reported and withhold the `PASS`. Notes and READMEs in the directory are ignored.
- A negative b-value is an input error (exit 3).
- A NIfTI-style `slice_axis` on DICOM input gives an error that says what to do.
- Checks that cap their stored findings keep the full count and slice list.

### Reports and CLI

- `report.html` shows input warnings, the slice axis and its source, labelled mosaic tiles, and a thumbnail of each flagged 4D volume. It says how many findings it does not show.
- `protoqc run` prints the row or column of line findings and counts `info` and `skipped` checks.
- `protoqc summarize` tabulates many reports.
- `--help` lists injection specs, exit codes and the checks a baseline affects.

### Known limits

- `local_signal_void` misses most simulated dropouts inside real T1w brains.
- `zipper_line` no longer reports a line with air at only one end.
- A partly zeroed slab at least 4 slices deep that reaches the first or last slice counts as a defacing cut and is not reported. A loss of 10% of the tissue or less beside a cut or zeroed air can also go unreported.
- A second dataset (ds000114) still draws `WARN` on 5 of 8 clean scans from `local_noise` and `local_signal_void`.
