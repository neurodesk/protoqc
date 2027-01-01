# ProtoQC

ProtoQC checks one MRI scan before preprocessing starts. It answers two questions.

1. Does the scan match the study's acquisition protocol?
2. Are slices missing or corrupted, or is there a localised artefact?

It reads NIfTI (with BIDS sidecars) or DICOM. It writes `report.json`, `slices.tsv`, `tiles.tsv` and, on request, an offline `report.html`. The same input and profile give byte-identical outputs on the same platform.

## Quick start

```bash
pip install "protoqc @ git+https://github.com/neurodesk/protoqc@v0.3.0"
```

```bash
protoqc run sub-01_T1w.nii.gz --preset t1w-3d --out qc/sub-01 --html
protoqc show qc/sub-01
```

Open `qc/sub-01/report.html` in a browser. It needs no network. It shows input warnings, the slice axis and where it came from, every check, and a slice mosaic. For 4D scans it also shows each flagged volume and slice.

`protoqc list-presets` lists the presets. Without `--preset` or `--profile`, ProtoQC uses `generic-3d`. Without `--out`, it writes to `protoqc_out/<input-name>/`.

## Verdicts and exit codes

| Verdict | Meaning | What to do |
|---|---|---|
| `PASS` | No check failed, warned or lacked evidence. | Read the limits below. |
| `WARN` | At least one check found something to look at. | Look at the finding. |
| `FAIL` | At least one check found a defect or a protocol breach. | Look before you use the scan. Consider re-acquiring. |
| `UNAVAILABLE` | A check could not be answered from this input. | Fix the input or the profile. Do not treat it as a pass. |

`FAIL` outranks `UNAVAILABLE`, which outranks `WARN`.

In the built-in presets, the localised quality checks report at most `WARN`.

| Exit code | Meaning |
|---|---|
| 0 | `PASS`, or `WARN` without `--fail-on-warn` |
| 1 | `FAIL`, `UNAVAILABLE`, or `WARN` with `--fail-on-warn` |
| 2 | `UNAVAILABLE` with `--strict-evidence` |
| 3 | Usage, profile or input error |

Each check also has its own status. `info` records a finding that does not change the verdict. `skipped` means the check did not run.

## Checks

`protoqc list-metrics` describes each one.

### Protocol conformance

`acquisition_conformance` compares geometry, timing and any DICOM or BIDS field with the rules in your profile. It is skipped when the profile has no rules.

### Missing or corrupted slices

| Check | Looks for |
|---|---|
| `missing_slice_header` | Gaps, duplicate positions and tilted slices in DICOM positions |
| `blank_slice` | Empty, constant or non-finite slices |
| `slice_discontinuity` | A slice that does not continue from its neighbours |
| `slice_intensity_jump` | A single slice that is much brighter or darker |
| `duplicate_slice` | Two adjacent slices with the same content |
| `interleave_modulation` | Alternating bright and dark slices |
| `temporal_slice_dropout` | Signal loss in one slice of one volume of a 4D scan |
| `slab_truncation` | Anatomy cut off at the end slices (only with `geometry.expect_unclipped_ends: true`) |

### Localised quality

| Check | Looks for |
|---|---|
| `local_noise` | A region noisier than the rest |
| `local_blur` | A region less sharp than the rest, or blur along the phase-encode axis |
| `local_signal_void` | Focal signal loss or coil dropout |
| `rf_spike` | Stripes from k-space spikes |
| `zipper_line` | A bright or dark line from RF interference |
| `pe_ghosting` | Ghosts along the phase-encode axis |
| `local_gibbs` | Ringing next to sharp edges |

## Writing a study profile

Draft a profile from a scan that you have reviewed and trust.

```bash
protoqc init-profile reference/sub-01_T1w.nii.gz --preset t1w-3d --out study.yaml
protoqc validate-profile study.yaml
protoqc run sub-02_T1w.nii.gz --profile study.yaml --out qc/sub-02
```

Then edit it. A profile only needs the settings that differ from its parent.

```yaml
profile_version: 1
name: my-study-t1w
extends: t1w-3d
geometry:
  slice_axis: "2"                    # native array axis that the slices run along
  slice_axis_fallback: unavailable   # used only when slice_axis is "auto"
acquisition:
  missing_policy: warn               # when a field is absent from the input
  num_slices: {value: 176, tol: 0}
  voxel_size_mm: {value: [1.0, 1.0, 1.0], rel_tol: 0.02}
  tr_ms: {value: 2300, rel_tol: 0.02}
  metadata_rules:
    Manufacturer: {value: Siemens}
checks:
  zipper_line: {severity: info}      # report it, but keep it out of the verdict
```

**Slice axis.** DICOM slices are always axis 2. A NIfTI file may declare its slice axis in `dim_info` or in its BIDS sidecar. When nothing declares it, ProtoQC rules out the phase-encoding axis and takes the one axis with as many slices as `SliceTiming` lists. If that does not settle it, ProtoQC infers the axis from the matrix and voxel sizes, or uses the last axis that is still possible. Those two are guesses, and the report says so. Set `geometry.slice_axis` to remove the guess. Set `geometry.slice_axis_fallback: unavailable` to make the slice checks, and acquisition rules such as `num_slices` that depend on the slice axis, `UNAVAILABLE` instead of running on a guess. The default, `guess`, runs them.

**NIfTI and DICOM.** Write a separate profile for each. Their array axes can be ordered differently.

**Diffusion.** ProtoQC reads `.bval` files with the BIDS inheritance rule, or takes `--bval`. Without b-values, all volumes are treated as one shell, and the report warns.

## Summarising many scans

```bash
protoqc summarize qc/ --out summary.tsv
```

This reads every `report.json` under `qc/`. It writes one row per scan with the verdict, profile, slice axis, a count for each status and the ids of the checks that did not pass. It exits 3 if a report cannot be read.

## Calibration

A baseline teaches the localised checks what your scanner and protocol normally look like. It affects `local_noise`, `local_blur`, `local_signal_void` and `local_gibbs`, and no other check.

```bash
protoqc calibrate good/*.nii.gz --profile study.yaml --out baseline.json
protoqc run sub-02_T1w.nii.gz --profile study.yaml --baseline baseline.json
```

Use reviewed scans from the same protocol. Calibration needs at least 3 scans, and 10 or more are recommended. It refuses reference scans that `FAIL`. A baseline is tied to the profile and the ProtoQC build. Calibrate again after you change either.

## What a PASS does not tell you

- It is not a reading of the images. Look at scans that matter.
- It covers only the checks that ran. Check the `skipped` count.
- NIfTI has no per-slice positions. Slices cut from the end of a volume can pass. Set `acquisition.num_slices` to catch this.
- It says nothing about protocol settings that your profile does not list.
- ProtoQC does not register volumes or measure head motion.
- The thresholds are general. Test them on your own good and bad scans.

## DICOM notes

Classic and Enhanced MR series are supported. Siemens mosaic images are not, and some compressed transfer syntaxes cannot be decoded. Convert those with `dcm2niix`. A file that looks like DICOM but cannot be read is reported, and the scan cannot `PASS`.

## Development

```bash
pip install -e ".[test]"
pytest                      # synthetic suite
pytest -m realdata          # real OpenNeuro scans, downloaded on demand
```

## License

MIT
