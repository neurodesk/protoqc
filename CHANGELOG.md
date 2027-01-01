# Changelog

## Unreleased

Baselines must be recalibrated, because a baseline is bound to the algorithm version.

- `slice_discontinuity` finds a partly lost slice or slab again when it lies next to a defacing cut or to air that was set to zero. Zeros at least 4 slices deep that reach the first or last slice still count as a cut.
- `blank_slice` gives the same answer whichever way the slices are ordered.
- An undeclared NIfTI slice axis is never the phase-encoding axis, and a `SliceTiming` list whose length fits one axis names it (`bids_slice_timing`).
- `geometry.slice_axis_fallback: unavailable` also withholds `num_slices`, `coverage_mm`, and a slice spacing or thickness that no sidecar declares.
- A damaged DICOM file without an extension withholds the `PASS` wherever it was cut off. Empty notes and READMEs in a series directory are ignored.
- `report.html` says how many findings it does not show.
- A negative b-value is an input error (exit 3).
- The package imports on Python 3.10 and 3.11 again.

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

- An undeclared NIfTI slice axis is inferred from the matrix and voxel size instead of defaulting to axis 2. `geometry.slice_axis_fallback: unavailable` refuses to run slice checks on a guess.
- `.bval` files follow BIDS inheritance, and a diffusion run without b-values warns.
- Unreadable files in a DICOM series are reported and withhold the `PASS`.
- A NIfTI-style `slice_axis` on DICOM input gives an error that says what to do.
- Checks that cap their stored findings keep the full count and slice list.

### Reports and CLI

- `report.html` shows input warnings, the slice axis and its source, labelled mosaic tiles, and a thumbnail of each flagged 4D volume.
- `protoqc run` prints the row or column of line findings and counts `info` and `skipped` checks.
- `protoqc summarize` tabulates many reports.
- `--help` lists injection specs, exit codes and the checks a baseline affects.

### Known limits

- `local_signal_void` misses most simulated dropouts inside real T1w brains.
- `zipper_line` no longer reports a line with air at only one end.
- A second dataset (ds000114) still draws `WARN` on 5 of 8 clean scans from `local_noise` and `local_signal_void`.
