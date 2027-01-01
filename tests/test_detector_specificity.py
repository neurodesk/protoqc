"""Normal anatomy that used to look like an artefact, next to the real artefact it resembles."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from protoqc.engine import QCReport, assess_path
from protoqc.profile import PRESET_NAMES, get_preset, load_profile

LOCAL_QUALITY_CHECKS = (
    "local_noise",
    "local_blur",
    "local_signal_void",
    "local_gibbs",
    "rf_spike",
    "zipper_line",
    "pe_ghosting",
)
ONLY_SLICES = {c: {"enabled": False} for c in LOCAL_QUALITY_CHECKS}
AXIAL = np.diag([2.0, 2.0, 2.0, 1.0])


def _assess(tmp_path: Path, vol: np.ndarray, preset: str = "t1w-3d", slice_axis: int = 2, **checks: dict) -> QCReport:
    scan = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(vol.astype(np.float32), AXIAL), scan)
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        yaml.safe_dump(
            {
                "profile_version": 1,
                "name": "specificity",
                "extends": preset,
                "geometry": {"slice_axis": str(slice_axis)},
                "checks": checks,
            }
        ),
        encoding="utf-8",
    )
    return assess_path(scan, profile_path=profile)


def _check(report: QCReport, check_id: str) -> dict:
    return next(c for c in report.payload["checks"] if c["id"] == check_id)


def _air(shape: tuple[int, ...], rng: np.random.Generator, sigma: float = 8.0) -> np.ndarray:
    """Magnitude noise, as scanners record it where there is no tissue."""
    return np.hypot(rng.normal(0, sigma, shape), rng.normal(0, sigma, shape))


def _textured(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Tissue whose pattern changes gradually from slice to slice."""
    from scipy import ndimage

    pattern = ndimage.gaussian_filter(rng.normal(0, 1, shape), 2.0)
    return 500.0 * (1.0 + 0.25 * pattern / pattern.std())


def _head_on_neck(neck_radius: float = 4.0) -> np.ndarray:
    """A head whose cross-section tapers over several slices to a long thin neck, then widens to a jaw."""
    rng = np.random.default_rng(1)
    shape = (64, 64, 60)
    radius = np.interp(np.arange(60), [0, 3, 9, 20, 30, 57, 59], [14, 13, neck_radius, neck_radius, 27, 27, 20])
    x, y = np.ogrid[:64, :64]
    body = ((x - 32) ** 2 + (y - 32) ** 2)[:, :, None] < (radius**2)[None, None, :]
    return np.where(body, _textured(shape, rng), 0.0) + _air(shape, rng)


def test_thin_neck_is_not_a_blank_slice(tmp_path: Path) -> None:
    assert _check(_assess(tmp_path, _head_on_neck()), "blank_slice")["status"] == "pass"


@pytest.mark.parametrize("lost", [[14], [34], [34, 35, 36]], ids=["in-neck", "in-head", "three-in-a-row"])
def test_lost_slices_are_blank_slices_wherever_they_are(tmp_path: Path, lost: list[int]) -> None:
    vol = _head_on_neck()
    vol[:, :, lost] *= 0.02
    check = _check(_assess(tmp_path, vol), "blank_slice")
    assert check["status"] == "fail"
    assert [f["slice"] for f in check["findings"]] == lost


def _head_with_steps() -> np.ndarray:
    """Cross-sections that grow slowly from one end and jump at the other, as a cropped scan has."""
    rng = np.random.default_rng(5)
    radius = np.r_[np.linspace(3, 9, 12), np.full(6, 24), np.linspace(24, 20, 6)]
    x, y = np.ogrid[:64, :64]
    body = ((x - 32) ** 2 + (y - 32) ** 2)[:, :, None] < (radius**2)[None, None, :]
    shape = (64, 64, len(radius))
    return np.where(body, _textured(shape, rng), 0.0) + _air(shape, rng)


@pytest.mark.parametrize(
    ("make", "lost"),
    [
        (lambda: _head_on_neck()[:, :, :21:2], [4]),
        (lambda: _head_on_neck()[:, :, :21:2], [7]),
        (lambda: _head_on_neck(6.0)[:, :, ::3], [3, 4]),
        (lambda: _head_on_neck(), [14, 15]),
        (lambda: _head_on_neck(), []),
        (lambda: _head_with_steps(), [11]),
        (lambda: _head_with_steps(), [12]),
        (lambda: _head_with_steps(), []),
        (lambda: _brain_in_air(), [3, 30]),
        (lambda: _brain_in_air(), []),
    ],
)
def test_blank_slices_do_not_depend_on_slice_order(
    tmp_path: Path, make: Callable[[], np.ndarray], lost: list[int]
) -> None:
    vol = make()
    vol[:, :, lost] *= 0.02
    last = vol.shape[2] - 1

    forward = _check(_assess(tmp_path, vol, **ONLY_SLICES), "blank_slice")
    backward = _check(_assess(tmp_path, vol[:, :, ::-1], **ONLY_SLICES), "blank_slice")

    assert [f["slice"] for f in forward["findings"]] == lost
    assert sorted(last - f["slice"] for f in backward["findings"]) == lost


def _defaced_head() -> np.ndarray:
    """A head with very bright fat in front; the defacing cut steps back into that fat at slice 20.

    The cut does not touch the image border, and its edge is torn: slice 20 loses a patch that
    the slices next to it keep.
    """
    rng = np.random.default_rng(2)
    shape = (80, 80, 48)
    vol = _textured(shape, rng)
    x, y, z = np.ogrid[:80, :80, :48]
    vol[42:66, 46:64, :] *= 3.0
    vol = np.where((x - 38) ** 2 + (y - 40) ** 2 + 0.3 * (z - 24) ** 2 < 32**2, vol, 0.0) + _air(shape, rng)
    vol[60:76, 24:70, 4:44] = 0.0
    vol[46:60, 48:62, 20] = 0.0
    return vol


def test_torn_defacing_edge_is_not_a_missing_slice(tmp_path: Path) -> None:
    assert _check(_assess(tmp_path, _defaced_head()), "slice_discontinuity")["status"] == "pass"


def test_defaced_scan_still_shows_a_corrupted_or_missing_slice(tmp_path: Path) -> None:
    half_zeroed = _defaced_head()
    half_zeroed[:, :40, 30] = 0.0
    check = _check(_assess(tmp_path, half_zeroed), "slice_discontinuity")
    assert check["status"] == "fail"
    assert 30 in [f["slice"] for f in check["findings"]]

    gap = np.delete(_defaced_head(), range(26, 31), axis=2)
    check = _check(_assess(tmp_path, gap), "slice_discontinuity")
    assert check["status"] in ("warn", "fail")
    assert [f["slice"] for f in check["findings"]] == [25]


def _brain_in_air() -> np.ndarray:
    rng = np.random.default_rng(3)
    shape = (64, 64, 36)
    x, y, z = np.ogrid[:64, :64, :36]
    head = ((x - 32) / 19) ** 2 + ((y - 26) / 19) ** 2 + ((z - 18) / 24) ** 2 < 1
    return np.where(head, _textured(shape, rng), 0.0) + _air(shape, rng)


@pytest.mark.parametrize("zeroed_air", [False, True], ids=["noisy-air", "zeroed-air"])
@pytest.mark.parametrize("depth", [1, 2, 4, 10, 16])
@pytest.mark.parametrize("width", [20, 32])
def test_partly_lost_slices_are_found_at_any_depth(tmp_path: Path, zeroed_air: bool, depth: int, width: int) -> None:
    vol = _brain_in_air()
    if zeroed_air:
        vol[vol < 55] = 0.0
    first = 18 - depth // 2
    vol[:, :width, first : first + depth] = 0.0
    check = _check(_assess(tmp_path, vol, **ONLY_SLICES), "slice_discontinuity")

    assert check["status"] == "fail"
    edges = {first} if depth == 1 else {first - 1, first + depth - 1}
    found = {f["slice"] for f in check["findings"]}
    assert found and found <= edges


def test_air_set_to_zero_is_not_a_lost_slice(tmp_path: Path) -> None:
    for vol in (_brain_in_air(), _defaced_head()):
        vol[vol < 55] = 0.0
        assert _check(_assess(tmp_path, vol, **ONLY_SLICES), "slice_discontinuity")["status"] == "pass"


def test_defaced_scan_still_shows_a_partly_lost_slab(tmp_path: Path) -> None:
    vol = _defaced_head()
    vol[:, :40, 28:33] = 0.0
    check = _check(_assess(tmp_path, vol), "slice_discontinuity")
    assert check["status"] == "fail"
    assert [f["slice"] for f in check["findings"]] == [27, 32]


def test_ghost_fading_away_from_the_head_is_not_a_zipper(tmp_path: Path) -> None:
    vol = _brain_in_air()
    vol[32, 46:, 12] += 220.0 * np.exp(-np.arange(18) / 7.0)
    assert _check(_assess(tmp_path, vol), "zipper_line")["status"] == "pass"


def test_nose_signal_on_a_faint_row_is_not_a_zipper(tmp_path: Path) -> None:
    vol = _brain_in_air()
    vol[32, :, 12] += 45.0
    vol[32, 47:56, 12] += 250.0
    assert _check(_assess(tmp_path, vol), "zipper_line")["status"] == "pass"


def test_line_across_the_field_of_view_is_a_zipper(tmp_path: Path) -> None:
    vol = _brain_in_air()
    vol[32, :, 12] += 100.0
    check = _check(_assess(tmp_path, vol), "zipper_line")
    assert check["status"] == "warn"
    assert [(f["slice"], f["axis"], f["index"]) for f in check["findings"]] == [(12, "row", 32)]


def test_capped_findings_keep_the_full_count_and_slice_list(tmp_path: Path) -> None:
    vol = _brain_in_air()
    lines = list(range(3, 33))
    vol[32, :, lines] += 100.0
    report = _assess(tmp_path, vol)
    check = _check(report, "zipper_line")
    assert len(check["findings"]) < len(lines) <= check["extra"]["total_findings"]
    assert set(lines) <= set(report.payload["summary"]["flagged_slices"])


ONLY_VOID = {c: {"enabled": False} for c in LOCAL_QUALITY_CHECKS if c != "local_signal_void"}


def _head_above_neck(neck_signal: float, dropout_at: tuple[int, int, int] | None = None) -> np.ndarray:
    """Head at signal 500 above a neck that leaves the image at z = 0; optionally one dead coil element."""
    rng = np.random.default_rng(4)
    shape = (100, 100, 100)
    x, y, z = np.ogrid[:100, :100, :100]
    r2 = (x - 50) ** 2 + (y - 50) ** 2
    vol = np.zeros(shape)
    vol[np.broadcast_to((r2 < 17**2) & (z < 32), shape)] = max(neck_signal, 190.0)
    vol[np.broadcast_to((r2 < 15**2) & (z >= 5) & (z < 32), shape)] = neck_signal
    vol[np.broadcast_to(r2 + (z - 50) ** 2 < 24**2, shape)] = 500.0
    if dropout_at is not None:
        cx, cy, cz = dropout_at
        distance = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        vol = vol * (1.0 - 0.8 / (1.0 + np.exp(distance - 11.0)))
    return vol * _textured(shape, rng) / 500.0 + _air(shape, rng, 5.0)


def test_neck_muscle_below_the_coil_is_not_a_dropout(tmp_path: Path) -> None:
    report = _assess(tmp_path, _head_above_neck(neck_signal=120.0), **ONLY_VOID)
    assert _check(report, "local_signal_void")["status"] == "pass"


@pytest.mark.parametrize(
    ("neck_signal", "dropout_at"), [(120.0, (34, 50, 50)), (500.0, (42, 50, 14))], ids=["in-head", "in-bright-neck"]
)
def test_dropout_beside_normal_tissue_is_still_found(
    tmp_path: Path, neck_signal: float, dropout_at: tuple[int, int, int]
) -> None:
    report = _assess(tmp_path, _head_above_neck(neck_signal, dropout_at), **ONLY_VOID)
    check = _check(report, "local_signal_void")
    assert check["status"] == "warn"
    assert len(check["findings"]) == 1
    assert np.linalg.norm(np.subtract(check["findings"][0]["centroid_vox"], dropout_at)) < 6


@pytest.mark.parametrize("preset", PRESET_NAMES)
def test_presets_reserve_fail_for_protocol_and_slice_integrity(preset: str) -> None:
    checks = get_preset(preset)["checks"]
    assert {c: checks[c]["severity"] for c in LOCAL_QUALITY_CHECKS if checks[c]["severity"] == "fail"} == {}
    for check_id in ("missing_slice_header", "blank_slice", "slice_discontinuity", "duplicate_slice", "temporal_slice_dropout"):
        assert checks[check_id]["severity"] == "fail"


def test_study_profile_can_make_a_local_check_fail(tmp_path: Path) -> None:
    vol = _brain_in_air()
    vol[32, :, 12] += 100.0
    assert _assess(tmp_path, vol).payload["verdict"] == "WARN"
    strict = _assess(tmp_path, vol, zipper_line={"severity": "fail"})
    assert _check(strict, "zipper_line")["status"] == "fail"
    assert strict.payload["verdict"] == "FAIL"
    assert load_profile(tmp_path / "profile.yaml")["checks"]["zipper_line"]["severity"] == "fail"
