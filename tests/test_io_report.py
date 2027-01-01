"""Input handling and report content."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from protoqc.cli import main as cli_main
from protoqc.engine import assess_path, exit_code_for_report
from protoqc.io_loader import load_series
from protoqc.phantom import generate_phantom, write_phantom_dicom, write_phantom_nifti

DWI_BVALS = [0.0, 0.0, 1000.0, 1000.0, 1000.0, 1000.0]


def _bids_dwi(root: Path, *, suffix: str = "dwi") -> Path:
    """A small 4D scan at <root>/sub-01/ses-test/dwi/ inside a BIDS dataset."""
    (root / "dataset_description.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text('{"Name": "t", "BIDSVersion": "1.9.0"}')
    leaf = root / "sub-01" / "ses-test" / "dwi"
    leaf.mkdir(parents=True)
    vol, aff, meta = generate_phantom(shape=(32, 32, 16), n_volumes=len(DWI_BVALS), seed=7)
    nii, _ = write_phantom_nifti(vol, aff, meta, leaf / f"sub-01_ses-test_{suffix}.nii.gz")
    return nii


def _write_bval(path: Path, values: list[float]) -> Path:
    path.write_text(" ".join(str(int(v)) for v in values) + "\n")
    return path


def _no_bval_warning(report) -> bool:
    return any("no b-values" in w for w in report.payload["input"]["warnings"])


def test_bval_is_inherited_from_the_bids_root(tmp_path: Path) -> None:
    nii = _bids_dwi(tmp_path)
    explicit = assess_path(nii, preset="dwi-4d", bval_path=_write_bval(tmp_path / "x.txt", DWI_BVALS))
    _write_bval(tmp_path / "dwi.bval", DWI_BVALS)

    auto = assess_path(nii, preset="dwi-4d")

    assert load_series(nii).bvals == DWI_BVALS
    assert auto.payload == explicit.payload


def test_the_most_specific_bval_wins(tmp_path: Path) -> None:
    nii = _bids_dwi(tmp_path)
    _write_bval(tmp_path / "dwi.bval", DWI_BVALS)
    sibling = [0.0, 500.0, 500.0, 500.0, 500.0, 500.0]
    _write_bval(nii.parent / "sub-01_ses-test_dwi.bval", sibling)
    _write_bval(tmp_path / "sub-02_dwi.bval", [9.0] * 6)

    assert load_series(nii).bvals == sibling


def test_a_parent_bval_is_ignored_outside_a_bids_dataset(tmp_path: Path) -> None:
    nii = _bids_dwi(tmp_path)
    (tmp_path / "dataset_description.json").unlink()
    _write_bval(tmp_path / "dwi.bval", DWI_BVALS)

    assert load_series(nii).bvals is None


@pytest.mark.parametrize("how", ["preset", "extends", "filename"])
def test_diffusion_run_without_bvalues_warns(tmp_path: Path, how: str) -> None:
    nii = _bids_dwi(tmp_path, suffix="dwi" if how == "filename" else "bold")
    if how == "preset":
        report = assess_path(nii, preset="dwi-4d")
    elif how == "extends":
        prof = tmp_path / "study.yaml"
        prof.write_text(yaml.safe_dump({"profile_version": 1, "name": "study", "extends": "dwi-4d"}))
        report = assess_path(nii, profile_path=prof)
    else:
        report = assess_path(nii, preset="generic-3d")

    assert _no_bval_warning(report)


def test_functional_run_without_bvalues_does_not_warn(tmp_path: Path) -> None:
    nii = _bids_dwi(tmp_path, suffix="bold")

    assert not _no_bval_warning(assess_path(nii, preset="epi-bold"))


def _dicom_series(tmp_path: Path) -> Path:
    vol, _, meta = generate_phantom(shape=(64, 64, 32), seed=11)
    return write_phantom_dicom(vol, (1.5, 1.5, 1.5), meta, tmp_path / "dcm", seed=11)


# 64 bytes: not even a preamble. 400: parses, but has no image tags. 800: has Rows, no PixelData.
@pytest.mark.parametrize("keep_bytes", [0, 64, 400, 800])
@pytest.mark.parametrize("extension", [".dcm", ""])
def test_truncated_dicom_file_makes_the_verdict_unavailable(
    tmp_path: Path, keep_bytes: int, extension: str
) -> None:
    series_dir = _dicom_series(tmp_path)
    for path in sorted(series_dir.glob("*.dcm")):
        path.rename(path.with_suffix(extension))
    last = series_dir / f"slice_0032{extension}"
    last.write_bytes(last.read_bytes()[:keep_bytes])

    report = assess_path(series_dir)

    assert report.payload["verdict"] == "UNAVAILABLE"
    assert any("1 file(s)" in w and last.name in w for w in report.payload["input"]["warnings"])
    assert _check(report, "missing_slice_header")["status"] == "unavailable"
    assert exit_code_for_report(report, strict_evidence=True) == 2


def test_unreadable_files_are_reported_even_with_the_header_check_disabled(tmp_path: Path) -> None:
    series_dir = _dicom_series(tmp_path)
    (series_dir / "slice_0032.dcm").write_bytes(b"\0" * 64)
    prof = tmp_path / "study.yaml"
    prof.write_text(
        yaml.safe_dump(
            {"profile_version": 1, "name": "study", "checks": {"missing_slice_header": {"enabled": False}}}
        )
    )

    assert assess_path(series_dir, profile_path=prof).payload["verdict"] == "UNAVAILABLE"


def test_non_dicom_clutter_in_a_series_directory_is_ignored(tmp_path: Path) -> None:
    series_dir = _dicom_series(tmp_path)
    (series_dir / "README").write_text("exported by the scanner\n")
    (series_dir / "notes.txt").write_text("ok\n")

    report = assess_path(series_dir)

    assert report.payload["verdict"] == "PASS"
    assert report.payload["input"]["warnings"] == []


def _check(report, check_id: str) -> dict:
    return next(c for c in report.payload["checks"] if c["id"] == check_id)


def test_nifti_slice_axis_on_dicom_input_says_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    series_dir = _dicom_series(tmp_path)
    prof = tmp_path / "study.yaml"
    prof.write_text(
        yaml.safe_dump({"profile_version": 1, "name": "study", "geometry": {"slice_axis": "0"}})
    )

    assert cli_main(["run", str(series_dir), "--profile", str(prof), "--out", str(tmp_path / "out")]) == 3
    err = capsys.readouterr().err
    assert "protoqc init-profile <dicom_dir>" in err
    assert "without --slice-axis" in err

    # The advice works.
    drafted = tmp_path / "drafted.yaml"
    assert cli_main(["init-profile", str(series_dir), "--out", str(drafted)]) == 0
    assert cli_main(["run", str(series_dir), "--profile", str(drafted), "--out", str(tmp_path / "ok")]) == 0
