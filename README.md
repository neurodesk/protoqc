# ProtoQC

ProtoQC checks one MRI scan at intake. It answers two questions before preprocessing starts:

1. Does the scan match the study's acquisition protocol?
2. Are slices missing or corrupted, or is there a localised artefact?

It reads NIfTI (with BIDS sidecars) or DICOM, and writes `report.json`, `slices.tsv`, `tiles.tsv` and an offline `report.html`. The same input and profile always give byte-identical outputs on the same platform.

## Install

```bash
pip install protoqc
```

## Quick start

```bash
protoqc run sub-01_T1w.nii.gz --preset t1w-3d --out qc/sub-01 --html
protoqc show qc/sub-01
```

## Exit codes

| Code | Meaning |
|---|---|
| 0 | `PASS`, or `WARN` without `--fail-on-warn` |
| 1 | `FAIL`, `UNAVAILABLE`, or `WARN` with `--fail-on-warn` |
| 2 | `UNAVAILABLE` with `--strict-evidence` |
| 3 | Usage, profile or input error |

## Development

```bash
pip install -e ".[test]"
pytest                      # synthetic suite
pytest -m realdata          # real OpenNeuro scans, downloaded on demand
```

## License

MIT
