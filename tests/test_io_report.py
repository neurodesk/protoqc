"""Input handling and report content."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import struct
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import pytest
import yaml
from scipy import ndimage

from protoqc import phantom
from protoqc.cli import build_parser
from protoqc.cli import main as cli_main
from protoqc.engine import METRIC_CATALOG, assess, assess_path, exit_code_for_report
from protoqc.io_loader import InputLoadError, load_series
from protoqc.phantom import apply_injections, generate_phantom, write_phantom_dicom, write_phantom_nifti
from protoqc.profile import ProfileValidationError, load_profile
from protoqc.report import write_outputs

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


def test_negative_bvalue_is_an_input_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    nii = _bids_dwi(tmp_path)
    _write_bval(tmp_path / "dwi.bval", [-1.0, 0.0, 1000.0, 1000.0, 1000.0, 1000.0])

    assert cli_main(["run", str(nii), "--preset", "dwi-4d", "--html", "--out", str(tmp_path / "out")]) == 3
    err = capsys.readouterr().err
    assert "Negative b-value -1" in err and "dwi.bval" in err
    assert "internal error" not in err


def test_negative_bvalue_in_enhanced_dicom_is_an_input_error(tmp_path: Path) -> None:
    vol, _, meta = generate_phantom(shape=(32, 32, 8), n_volumes=2, seed=7)
    series_dir = write_phantom_dicom(vol, (2.0, 2.0, 2.0), meta, tmp_path / "dcm", enhanced=True, seed=7)
    path = next(series_dir.glob("*.dcm"))
    ds = pydicom.dcmread(path)
    frames = ds.PerFrameFunctionalGroupsSequence
    for number, frame in enumerate(frames):
        diffusion = pydicom.Dataset()
        diffusion.DiffusionBValue = -5.0 if number < len(frames) // 2 else 1000.0
        frame.MRDiffusionSequence = [diffusion]
    ds.save_as(path)

    with pytest.raises(InputLoadError, match="Negative b-value -5"):
        load_series(series_dir)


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


# 64 bytes: not even a preamble. 131: cut inside the "DICM" marker. 400: parses, but has no image tags. 800: has Rows, no PixelData.
@pytest.mark.parametrize("keep_bytes", [0, 64, 131, 400, 800])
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


@pytest.mark.parametrize("name", ["README", "README.txt", "notes_1.txt", "slice_0032.json", "LOCK"])
@pytest.mark.parametrize("extension", [".dcm", ""])
def test_empty_clutter_in_a_series_directory_is_ignored(tmp_path: Path, name: str, extension: str) -> None:
    series_dir = _dicom_series(tmp_path)
    for path in sorted(series_dir.glob("*.dcm")):
        path.rename(path.with_suffix(extension))
    (series_dir / name).write_bytes(b"")

    report = assess_path(series_dir)

    assert (report.payload["verdict"], report.payload["input"]["warnings"]) == ("PASS", [])


@pytest.mark.parametrize(
    "content", [b"", b"\0" * 100, b"II*\0" + b"\7" * 90, b"\7" * 128 + b"D", b"disk error"],
    ids=["empty", "zeros", "other-preamble", "first-marker-letter", "garbage"],
)
def test_damaged_file_named_like_the_series_is_part_of_it(tmp_path: Path, content: bytes) -> None:
    series_dir = _dicom_series(tmp_path)
    for path in sorted(series_dir.glob("*.dcm")):
        path.rename(path.with_name(f"1.3.12.{path.stem[-4:]}.77"))
    (series_dir / "1.3.12.0032.77").write_bytes(content)

    report = assess_path(series_dir)

    assert report.payload["verdict"] == "UNAVAILABLE"
    assert any("1.3.12.0032.77" in w for w in report.payload["input"]["warnings"])


def test_empty_file_among_hash_named_files_is_part_of_the_series(tmp_path: Path) -> None:
    series_dir = _dicom_series(tmp_path)
    for path in sorted(series_dir.glob("*.dcm")):
        last = path.rename(path.with_name(hashlib.md5(path.stem.encode()).hexdigest().upper()))
    last.write_bytes(b"")

    assert assess_path(series_dir).payload["verdict"] == "UNAVAILABLE"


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


def _fallback_profile(tmp_path: Path, **geometry: str) -> Path:
    prof = tmp_path / f"fallback_{'_'.join(geometry.values())}.yaml"
    prof.write_text(
        yaml.safe_dump({"profile_version": 1, "name": "study", "extends": "t1w-3d", "geometry": geometry})
    )
    return prof


def _bare_nifti(tmp_path: Path, shape: tuple[int, int, int], sidecar: dict | None = None) -> Path:
    vol, aff, _ = generate_phantom(shape=shape, voxel_sizes_mm=(2.0, 2.0, 2.0), seed=13)
    path = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(vol.astype(np.float32), aff), path)
    if sidecar is not None:
        (tmp_path / "scan.json").write_text(json.dumps(sidecar))
    return path


@pytest.mark.parametrize(
    "shape,source", [((64, 64, 36), "inferred_geometry"), ((48, 48, 48), "default")]
)
def test_guessed_slice_axis_withholds_slice_checks_when_asked(
    tmp_path: Path, shape: tuple[int, int, int], source: str
) -> None:
    # A SliceTiming length that disagrees with the guessed axis must not FAIL on a guess.
    nii = _bare_nifti(tmp_path, shape, sidecar={"SliceTiming": [0.0, 0.1, 0.2]})

    guess = assess_path(nii, profile_path=_fallback_profile(tmp_path, slice_axis_fallback="guess"))
    withheld = assess_path(nii, profile_path=_fallback_profile(tmp_path, slice_axis_fallback="unavailable"))

    assert withheld.payload["input"]["slice_axis_source"] == source
    assert _check(guess, "missing_slice_header")["status"] == "fail"
    assert _check(guess, "blank_slice")["status"] == "pass"
    for check_id in (
        "missing_slice_header",
        "blank_slice",
        "slice_discontinuity",
        "slice_intensity_jump",
        "duplicate_slice",
        "interleave_modulation",
    ):
        check = _check(withheld, check_id)
        assert (check["status"], check["findings"]) == ("unavailable", []), check_id
    assert _check(withheld, "temporal_slice_dropout")["status"] == "skipped"
    assert withheld.payload["verdict"] == "UNAVAILABLE"


def test_guessed_slice_axis_withholds_acquisition_rules_that_depend_on_it(tmp_path: Path) -> None:
    nii = _bare_nifti(tmp_path, (48, 64, 64), sidecar={"SliceThickness": 2.0, "RepetitionTime": 2.0})
    prof = tmp_path / "study.yaml"
    rules = {
        "num_slices": 64,
        "coverage_mm": {"min": 1.0},
        "slice_spacing_mm": 2.0,
        "slice_thickness_mm": 2.0,
        "matrix_shape": [48, 64, 64],
        "tr_ms": 2000,
    }

    def statuses(fallback: str) -> dict[str, str]:
        text = {"profile_version": 1, "name": "s", "geometry": {"slice_axis_fallback": fallback}, "acquisition": rules}
        prof.write_text(yaml.safe_dump(text))
        report = assess_path(nii, profile_path=prof)
        assert report.payload["verdict"] == ("UNAVAILABLE" if fallback == "unavailable" else "FAIL")
        return {row["field"]: row["status"] for row in report.payload["acquisition_conformance"]}

    guessed = statuses("guess")
    assert guessed.pop("num_slices") == "fail"
    assert set(guessed.values()) == {"pass"}
    # The sidecar declares the thickness; the spacing is read off the guessed axis.
    assert statuses("unavailable") == {
        "num_slices": "unavailable",
        "coverage_mm": "unavailable",
        "slice_spacing_mm": "unavailable",
        "slice_thickness_mm": "pass",
        "matrix_shape": "pass",
        "tr_ms": "pass",
    }


@pytest.mark.parametrize(
    "shape,pe,n_timed,axis,source",
    [
        ((48, 64, 64), "i", 64, 2, "default"),  # not the odd axis: it carries phase encoding
        ((48, 64, 64), "i", None, 2, "default"),
        ((64, 64, 36), "k-", None, 1, "default"),
        ((48, 64, 64), "j-", 64, 2, "bids_slice_timing"),
        ((48, 64, 64), None, 64, 2, "default"),
        ((40, 48, 64), None, 48, 1, "bids_slice_timing"),
        ((64, 64, 36), "j", 36, 2, "bids_slice_timing"),
        ((64, 64, 36), "j", None, 2, "inferred_geometry"),
        # Lost slices must not move the axis to one that happens to have the full count.
        ((64, 64, 63), "j", 64, 2, "inferred_geometry"),
        ((64, 64, 36), "j", 64, 2, "inferred_geometry"),
        ((63, 64, 64), "j", 64, 0, "inferred_geometry"),
        ((60, 64, 59), "j", 60, 2, "default"),
    ],
)
def test_sidecar_evidence_picks_or_rules_out_a_slice_axis(
    tmp_path: Path, shape: tuple[int, int, int], pe: str | None, n_timed: int | None, axis: int, source: str
) -> None:
    sidecar: dict = {} if pe is None else {"PhaseEncodingDirection": pe}
    if n_timed is not None:
        sidecar["SliceTiming"] = [0.0] * n_timed

    series = load_series(_bare_nifti(tmp_path, shape, sidecar=sidecar))

    assert (series.slice_axis, series.metadata["SliceAxisSource"]) == (axis, source)


def test_phase_encoding_axis_from_the_profile_is_not_guessed_as_slice_axis(tmp_path: Path) -> None:
    nii = _bare_nifti(tmp_path, (48, 64, 64))
    report = assess_path(nii, profile_path=_fallback_profile(tmp_path, phase_encode_axis="i"))

    assert report.payload["input"]["slice_axis"] == 2


def test_a_declared_slice_axis_is_not_a_guess(tmp_path: Path) -> None:
    nii = _bare_nifti(tmp_path, (64, 64, 36))
    prof = _fallback_profile(tmp_path, slice_axis="2", slice_axis_fallback="unavailable")

    report = assess_path(nii, profile_path=prof)

    assert _check(report, "blank_slice")["status"] == "pass"


def test_slice_axis_fallback_is_validated(tmp_path: Path) -> None:
    with pytest.raises(ProfileValidationError, match="slice_axis_fallback"):
        load_profile(_fallback_profile(tmp_path, slice_axis_fallback="maybe"))
    assert load_profile(preset="t1w-3d")["geometry"]["slice_axis_fallback"] == "guess"


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------
_DIGITS = {
    "111101101101111": "0", "010110010010111": "1", "111001111100111": "2", "111001111001111": "3",
    "101101111001001": "4", "111100111001111": "5", "111100111101111": "6", "111001001001001": "7",
    "111101111101111": "8", "111101111001111": "9",
}


def _decode_png(raw: bytes) -> np.ndarray:
    """Decode the unfiltered 8-bit RGB PNGs that protoqc writes."""
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    pos, idat, size = 8, b"", None
    while pos < len(raw):
        n, tag = struct.unpack(">I4s", raw[pos : pos + 8])
        body = raw[pos + 8 : pos + 8 + n]
        if tag == b"IHDR":
            size = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            idat += body
        pos += 12 + n
    w, h = size
    rows = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + 3 * w)
    assert not rows[:, 0].any()
    return rows[:, 1:].reshape(h, w, 3)


def _read_tile_labels(png: np.ndarray) -> list[int]:
    """Read the yellow numbers in a mosaic, in reading order."""
    ink = np.all(png == np.array([255, 220, 0]), axis=-1)
    assert ink.any(), "mosaic has no tile labels"
    ys, _ = np.nonzero(ink)
    scale = (ndimage.find_objects(ndimage.label(ink, structure=np.ones((3, 3)))[0])[0][0].stop - ys.min()) // 5
    # Join the digits of one number; gaps between tiles are wider than gaps between digits.
    words, _ = ndimage.label(ndimage.binary_dilation(ink, np.ones((1, 2 * scale + 1))))
    labels = []
    for box in sorted(ndimage.find_objects(words), key=lambda b: (b[0].start, b[1].start)):
        glyphs = ink[box][:, ink[box].any(axis=0).argmax() :]
        text = ""
        for x in range(0, glyphs.shape[1], 4 * scale):
            cell = glyphs[: 5 * scale : scale, x : x + 3 * scale : scale]
            if cell.any():
                text += _DIGITS["".join("1" if v else "0" for v in cell.ravel())]
        labels.append(int(text))
    return labels


def _html_for(report, tmp_path: Path) -> str:
    return write_outputs(report, tmp_path / "out", write_html=True)["report_html"].read_text(encoding="utf-8")


def _thumbnails(html_text: str) -> dict[tuple[int, int], np.ndarray]:
    found = re.findall(
        r'<figure data-volume="(\d+)" data-slice="(\d+)">.*?base64,([^"]+)"', html_text, re.S
    )
    return {(int(v), int(z)): _decode_png(base64.b64decode(data)) for v, z, data in found}


def _visible_text(html_text: str) -> str:
    without_images = re.sub(r"<(style|svg).*?</\1>", "", html_text, flags=re.S)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", without_images)).split())


def test_html_header_shows_what_a_reviewer_needs(tmp_path: Path) -> None:
    nii = _bare_nifti(tmp_path, (64, 64, 36), sidecar={"RepetitionTime": 2.0})
    report = assess_path(nii, preset="t1w-3d")

    text = _visible_text(_html_for(report, tmp_path))

    assert report.payload["input"]["warnings"][0] in text
    assert "Slice axis: 2 (inferred_geometry)" in text
    assert "Sidecars: scan.json" in text
    summary = report.payload["summary"]
    assert summary["skipped"] > 0
    assert f"SKIPPED {summary['skipped']}" in text
    assert f"INFO {summary['info']}" in text


def test_html_check_values_are_readable(tmp_path: Path) -> None:
    report = assess_path(_dicom_series(tmp_path), preset="t1w-3d")

    text = _visible_text(_html_for(report, tmp_path))

    assert "missing estimated: 0" in text
    assert "{'" not in text


def test_mosaic_tiles_carry_their_slice_index(tmp_path: Path) -> None:
    vol, aff, meta = generate_phantom(shape=(64, 64, 36), seed=5)
    vol, aff, meta, _ = apply_injections(vol, aff, meta, ["zero-slice:17"])
    nii, _ = write_phantom_nifti(vol, aff, meta, tmp_path / "z.nii.gz")

    out = write_outputs(assess_path(nii, preset="t1w-3d"), tmp_path / "out", write_html=True)
    labels = _read_tile_labels(_decode_png(out["mosaic_png"].read_bytes()))

    assert labels == sorted(set(labels))
    assert {0, 17, 35} <= set(labels)


def test_4d_findings_get_a_thumbnail_of_the_flagged_volume(tmp_path: Path) -> None:
    vol, aff, meta = generate_phantom(shape=(64, 64, 36), n_volumes=6, seed=3)
    vol, aff, meta, _ = apply_injections(vol, aff, meta, ["temporal-drop:3:18", "zipper:10:12"])
    nii, _ = write_phantom_nifti(vol, aff, meta, tmp_path / "bold.nii.gz")
    report = assess_path(nii, preset="epi-bold")
    zipper = _check(report, "zipper_line")["findings"][0]
    assert (zipper["volume"], zipper["slice"], zipper["axis"], zipper["index"]) == (0, 10, "col", 12)

    page = _html_for(report, tmp_path)
    thumbs = _thumbnails(page)

    assert "median of 6 volumes" in _visible_text(page)
    dropped = thumbs[(3, 18)]
    margin = (dropped.shape[0] - 64) // 2
    pixels = dropped[margin:-margin, margin:-margin, 0].ravel()
    similarity = [np.corrcoef(pixels, vol[:, :, 18, t].ravel())[0, 1] for t in range(6)]
    assert int(np.argmax(similarity)) == 3
    red = np.all(thumbs[(0, 10)] == np.array([220, 48, 48]), axis=-1)
    assert red[:margin, margin + 12].any() and red[-margin:, margin + 12].any()
    assert not red[margin:-margin, margin:-margin].any()
    assert page == _html_for(report, tmp_path)
    assert 'src="http' not in page


@pytest.mark.parametrize(
    "bvals,text",
    [
        (DWI_BVALS, "the voxelwise median of 2 volumes with b = 0"),
        ([5.0, *DWI_BVALS[2:], 1000.0], "volume 0 only"),
        ([-1.0, *DWI_BVALS[1:]], "the voxelwise median of 2 volumes with b = -1"),
        (None, "the voxelwise median of 6 volumes"),
    ],
)
def test_html_names_the_reference_volume(tmp_path: Path, bvals: list[float] | None, text: str) -> None:
    series = load_series(_bids_dwi(tmp_path))
    series.bvals = bvals
    report = assess(series, load_profile(preset="dwi-4d"))

    assert f"The mosaic shows {text} (reference volume" in _visible_text(_html_for(report, tmp_path))


def _scan_with_zippers(tmp_path: Path, n_volumes: int, slices: list[int]) -> Path:
    vol, aff, meta = generate_phantom(shape=(64, 64, 36), seed=3)
    vol, aff, meta, _ = apply_injections(vol, aff, meta, [f"zipper:{z}:12" for z in slices])
    if n_volumes > 1:
        vol = np.stack([vol] * n_volumes, axis=3)
    return write_phantom_nifti(vol, aff, meta, tmp_path / "zip.nii.gz")[0]


@pytest.mark.parametrize("max_images", [200, 10])
def test_html_says_how_many_findings_it_leaves_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_images: int
) -> None:
    monkeypatch.setattr("protoqc.report._MAX_THUMBNAILS", max_images)
    report = assess_path(_scan_with_zippers(tmp_path, 30, [10]), preset="epi-bold")
    zipper = _check(report, "zipper_line")
    total, listed = zipper["extra"]["total_findings"], len(zipper["findings"])
    assert total > listed
    others = [c for c in report.payload["checks"] if c["findings"] and c is not zipper]
    assert others == []

    page = _html_for(report, tmp_path)

    shown = len(_thumbnails(page))
    assert shown == min(listed, max_images)
    assert f"{total - shown} more finding(s) not shown." in _visible_text(page)
    assert f"{listed} of {total} finding(s) listed" in _visible_text(page)


def test_html_says_when_a_3d_check_lists_only_some_findings(tmp_path: Path) -> None:
    report = assess_path(_scan_with_zippers(tmp_path, 1, list(range(3, 33))), preset="t1w-3d")
    zipper = _check(report, "zipper_line")
    total, listed = zipper["extra"]["total_findings"], len(zipper["findings"])
    assert total > listed

    assert f"{listed} of {total} finding(s) listed" in _visible_text(_html_for(report, tmp_path))


# ---------------------------------------------------------------------------
# CLI text
# ---------------------------------------------------------------------------
def test_cli_names_the_flagged_line_and_counts_every_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vol, aff, meta = generate_phantom(shape=(64, 64, 36), seed=3)
    vol, aff, meta, _ = apply_injections(vol, aff, meta, ["zipper:10:12"])
    nii, _ = write_phantom_nifti(vol, aff, meta, tmp_path / "zip.nii.gz")
    out = tmp_path / "out"
    counts = r"pass=\d+ warn=\d+ fail=\d+ unavailable=\d+ info=\d+ skipped=[1-9]\d*"
    line = rf"verdict=[A-Z]+ {counts} report={re.escape(str(out / 'report.json'))}"

    cli_main(["run", str(nii), "--preset", "t1w-3d", "--out", str(out)])
    verbose = capsys.readouterr().out
    assert re.fullmatch(line, verbose.splitlines()[0])
    assert "slice=10, axis=col, index=12" in verbose

    cli_main(["run", str(nii), "--preset", "t1w-3d", "--out", str(out), "-q"])
    quiet = capsys.readouterr().out
    assert re.fullmatch(line + "\n", quiet)

    assert cli_main(["show", str(out)]) == 0
    assert re.search(rf"\({counts}\)", capsys.readouterr().out)


def _help_text(command: str, capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as stop:
        cli_main([command, "--help"])
    assert stop.value.code == 0
    return capsys.readouterr().out


def test_phantom_help_lists_the_registered_injections(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        phantom.INJECTIONS, "made-up", phantom.Injection("made-up[:N]", "only in this test", None)
    )

    text = _help_text("phantom", capsys)

    assert "made-up[:N]" in text
    for injection in phantom.INJECTIONS.values():
        assert injection.usage in text
    assert "temporal-drop[:T[:Z[:FACTOR]]]" in text


def test_every_registered_injection_applies() -> None:
    vol, aff, meta = generate_phantom(shape=(48, 48, 32), n_volumes=5, seed=1)
    for kind in phantom.INJECTIONS:
        truth = apply_injections(vol, aff, meta, [kind])[3]
        assert [entry["kind"] for entry in truth["injections"]] == [kind]


def test_run_and_calibrate_help(capsys: pytest.CaptureFixture[str]) -> None:
    run = " ".join(_help_text("run", capsys).split())
    assert "default preset is generic-3d" in run
    for line in ("0 PASS", "1 FAIL", "2 UNAVAILABLE with --strict-evidence", "3 usage"):
        assert line in run

    calibrate = " ".join(_help_text("calibrate", capsys).split())
    assert "local_noise, local_blur, local_signal_void, local_gibbs" in calibrate


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------
def test_summarize_prints_one_sorted_row_per_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vol, aff, meta = generate_phantom(shape=(64, 64, 36), seed=21)
    clean, _ = write_phantom_nifti(vol, aff, meta, tmp_path / "clean.nii.gz")
    bad_vol, bad_aff, bad_meta, _ = apply_injections(vol, aff, meta, ["zero-slice:18"])
    bad, _ = write_phantom_nifti(bad_vol, bad_aff, bad_meta, tmp_path / "bad.nii.gz")
    root = tmp_path / "qc"
    for scan, where in ((clean, root / "sub-02" / "anat"), (bad, root / "sub-01")):
        cli_main(["run", str(scan), "--preset", "t1w-3d", "--out", str(where), "-q"])
    capsys.readouterr()

    assert cli_main(["summarize", str(root)]) == 0
    text = capsys.readouterr().out
    header, first, second = [line.split("\t") for line in text.splitlines()]

    assert header == [
        "report", "input", "verdict", "profile", "slice_axis", "slice_axis_source",
        "pass", "warn", "fail", "unavailable", "info", "skipped", "non_pass_checks",
    ]
    bad_row, clean_row = dict(zip(header, first)), dict(zip(header, second))
    assert bad_row["report"] == str(root / "sub-01" / "report.json")
    assert (bad_row["input"], bad_row["verdict"], bad_row["profile"]) == ("bad.nii.gz", "FAIL", "t1w-3d")
    assert (bad_row["slice_axis"], bad_row["slice_axis_source"]) == ("2", "bids_sidecar")
    assert "blank_slice" in bad_row["non_pass_checks"].split(",")
    assert int(bad_row["fail"]) >= 1
    assert (clean_row["verdict"], clean_row["fail"], clean_row["non_pass_checks"]) == ("PASS", "0", "")

    # Argument order and overlapping arguments do not change the output.
    out = tmp_path / "summary.tsv"
    args = ["summarize", str(root / "sub-02" / "anat" / "report.json"), str(root), "--out", str(out)]
    assert cli_main(args) == 0
    assert out.read_text(encoding="utf-8") == text


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", '{"tool": "other"}', '{"tool": "protoqc", "verdict": "PASS", "checks": [1]}'],
)
def test_summarize_reports_unreadable_reports_and_exits_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    vol, aff, meta = generate_phantom(shape=(48, 48, 32), seed=22)
    scan, _ = write_phantom_nifti(vol, aff, meta, tmp_path / "ok.nii.gz")
    cli_main(["run", str(scan), "--out", str(tmp_path / "qc" / "ok"), "-q"])
    (tmp_path / "qc" / "broken").mkdir()
    (tmp_path / "qc" / "broken" / "report.json").write_text(content)
    capsys.readouterr()

    assert cli_main(["summarize", str(tmp_path / "qc")]) == 3
    out, err = capsys.readouterr()
    assert "broken" in err
    assert len(out.splitlines()) == 2 and "ok.nii.gz" in out


def test_summarize_exits_3_when_a_path_has_no_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "empty").mkdir()

    assert cli_main(["summarize", str(tmp_path / "empty")]) == 3
    assert cli_main(["summarize", str(tmp_path / "nowhere")]) == 3
    assert "no report.json" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------
README = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")


def _readme_blocks(language: str) -> list[str]:
    return re.findall(rf"^```{language}\n(.*?)^```", README, re.S | re.M)


def test_readme_profiles_load(tmp_path: Path) -> None:
    profiles = _readme_blocks("yaml")
    assert profiles
    for number, text in enumerate(profiles):
        path = tmp_path / f"{number}.yaml"
        path.write_text(text)
        load_profile(path)


def test_readme_commands_parse_and_cover_the_tool() -> None:
    commands = [
        line.split("#")[0].split()[1:]
        for block in _readme_blocks("bash")
        for line in block.splitlines()
        if line.startswith("protoqc ")
    ]
    for argv in commands:
        build_parser().parse_args(argv)
    assert {"run", "show", "summarize", "init-profile", "validate-profile", "calibrate"} <= {c[0] for c in commands}
    for metric in METRIC_CATALOG:
        assert f"`{metric['id']}`" in README
    assert "What a PASS does not tell you" in README
