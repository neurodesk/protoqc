"""Lower memory use and faster code paths must not change a single bit of the results."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tracemalloc
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import pytest
from scipy import ndimage

from protoqc import profile as profile_module
from protoqc.cli import main as cli_main
from protoqc.engine import assess, assess_path
from protoqc.io_loader import InputLoadError, load_series
from protoqc.local_qc import _distance_to_background, _farther_than, _gibbs_index_map, _sobel_gradients
from protoqc.phantom import apply_injections, generate_phantom, write_phantom_dicom, write_phantom_nifti
from protoqc.profile import ProfileValidationError, base_preset_name, get_preset, load_profile
from protoqc.report import write_outputs

# --- local_gibbs ---------------------------------------------------------------------------------


def _scalar_gibbs_index_map(vol_norm: np.ndarray, eval_mask: np.ndarray, edge_thr: float) -> np.ndarray:
    """The per-voxel loop that local_gibbs used up to 0.3.0, kept as the reference."""

    def profile_gibbs(prof: np.ndarray, step_h: float) -> float:
        d1 = np.diff(prof)
        tv = float(np.sum(np.abs(d1)))
        net = abs(float(prof[-1] - prof[0]))
        osc_excess = max(0.0, tv - net)
        if float(np.max(d1)) > 0.0 and float(np.min(d1)) < 0.0:
            return float(osc_excess / (2.0 * step_h))
        return 0.0

    nx, ny, nz = vol_norm.shape
    out = np.full(vol_norm.shape, np.nan, dtype=np.float64)
    for z in range(nz):
        sl = vol_norm[:, :, z]
        gx = ndimage.sobel(sl, axis=0, mode="reflect") / 8.0
        gy = ndimage.sobel(sl, axis=1, mode="reflect") / 8.0
        m2 = eval_mask[:, :, z]
        e_r = m2 & (np.abs(gx) >= edge_thr) & (np.abs(gx) > 2.0 * np.abs(gy))
        for r, c in zip(*np.where(e_r)):
            if r < 7 or r >= nx - 7:
                continue
            step_h = abs(float(sl[r + 1, c] - sl[r - 1, c]))
            if step_h < 0.08:
                continue
            side_pos = sl[r + 1 : r + 7, c]
            side_neg = sl[r - 1 : r - 7 : -1, c]
            out[r, c, z] = min(profile_gibbs(side_pos, step_h), profile_gibbs(side_neg, step_h))
        e_c = m2 & (np.abs(gy) >= edge_thr) & (np.abs(gy) > 2.0 * np.abs(gx))
        for r, c in zip(*np.where(e_c)):
            if c < 7 or c >= ny - 7:
                continue
            step_h = abs(float(sl[r, c + 1] - sl[r, c - 1]))
            if step_h < 0.08:
                continue
            side_pos = sl[r, c + 1 : c + 7]
            side_neg = sl[r, c - 1 : c - 7 : -1]
            out[r, c, z] = min(profile_gibbs(side_pos, step_h), profile_gibbs(side_neg, step_h))
    return out


def _phantom(shape: tuple[int, int, int], injections: list[str], **kwargs) -> np.ndarray:
    vol, aff, meta = generate_phantom(shape=shape, **kwargs)
    vol, *_ = apply_injections(vol, aff, meta, injections)
    return vol / np.percentile(vol, 95.0)


def _gibbs_volumes() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    head = _phantom((72, 60, 12), [], seed=3)
    return {
        "head": head,
        "head_with_ringing": _phantom((64, 64, 16), ["gibbs-ringing"], seed=4),
        "noisy_head": _phantom((56, 72, 10), [], seed=5, noise_sigma=0.15),
        "integer_steps": np.round(head * 8.0) / 8.0,  # plateaus give zero differences and ties
        "white_noise": rng.normal(size=(40, 33, 6)),
        "slices_not_contiguous": np.transpose(_phantom((48, 20, 52), [], seed=6), (0, 2, 1)),
        "only_two_rows_inside_the_margin": rng.normal(size=(16, 15, 4)),
        "smaller_than_the_margin": rng.normal(size=(5, 9, 3)),
    }


@pytest.mark.parametrize("name", sorted(_gibbs_volumes()))
def test_gibbs_index_is_bit_identical_to_the_scalar_loop(name: str) -> None:
    vol = _gibbs_volumes()[name]
    mask = vol > np.percentile(vol, 30.0)
    magnitude = np.stack([np.hypot(*_sobel_gradients(vol[:, :, z])) for z in range(vol.shape[2])], axis=2)
    for percentile in (0.0, 60.0, 90.0):
        threshold = float(np.percentile(magnitude[mask], percentile))
        expected = _scalar_gibbs_index_map(vol, mask, threshold)
        actual = _gibbs_index_map(vol, mask, threshold)
        assert np.array_equal(actual, expected, equal_nan=True)
        assert actual.tobytes() == expected.tobytes()
        if name != "smaller_than_the_margin":
            assert np.any(expected > 0.0)


# --- distance transforms -------------------------------------------------------------------------


@pytest.mark.parametrize("sampling", [(1.0, 1.0, 1.0), (0.9, 1.1, 3.3)])
@pytest.mark.parametrize("fill", [0.0, 0.5, 0.97, 1.0])
def test_distances_are_bit_identical_to_scipy(sampling: tuple[float, float, float], fill: float) -> None:
    mask = np.random.default_rng(1).random((23, 17, 11)) < fill
    expected = ndimage.distance_transform_edt(mask, sampling=sampling)
    assert _distance_to_background(mask, sampling).tobytes() == expected.tobytes()
    for radius in (0.0, 1.1, 3.3, float(np.median(expected))):
        assert np.array_equal(_farther_than(mask, sampling, radius), expected > radius)


# --- memory --------------------------------------------------------------------------------------


def test_peak_memory_on_a_128_cube(tmp_path: Path) -> None:
    """0.3.0 peaked at 2.0 volumes while loading and 37 volumes while assessing."""
    vol, aff, meta = generate_phantom(shape=(128, 128, 128), voxel_sizes_mm=(1.5, 1.5, 1.5), seed=3)
    nii, _ = write_phantom_nifti(vol, aff, meta, tmp_path / "cube.nii.gz")
    volume_bytes = vol.nbytes
    del vol
    profile = get_preset("t1w-3d")
    profile["tiling"]["stride_frac"] = 1.0  # fewer tiles: tracemalloc slows per-tile Python code, not the volumes
    tracemalloc.start()
    try:
        series = load_series(nii)
        load_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()
        assess(series, profile, compute_maps=False)
        assess_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert load_peak < 1.75 * volume_bytes
    assert assess_peak < 13.0 * volume_bytes


# --- optional maps -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def void_scan(tmp_path_factory: pytest.TempPathFactory) -> Path:
    vol, aff, meta = generate_phantom(shape=(48, 48, 28), voxel_sizes_mm=(2.5, 2.5, 2.5), seed=42)
    vol, aff, meta, _ = apply_injections(vol, aff, meta, ["signal-void:0.15"])
    nii, _ = write_phantom_nifti(vol, aff, meta, tmp_path_factory.mktemp("void") / "void.nii.gz")
    return nii


def test_skipping_maps_changes_no_result(void_scan: Path, tmp_path: Path) -> None:
    full = assess_path(void_scan, preset="t1w-3d")
    lean = assess_path(void_scan, preset="t1w-3d", compute_maps=False)
    assert "local_relative_field" in full.native_maps
    assert lean.native_maps == {}
    assert (lean.payload, lean.slice_rows, lean.tile_rows) == (full.payload, full.slice_rows, full.tile_rows)
    write_outputs(lean, tmp_path / "lean")
    for option in ("write_maps", "write_html", "write_mosaic"):
        with pytest.raises(ValueError, match="compute_maps=True"):
            write_outputs(lean, tmp_path / option, **{option: True})


def test_cli_computes_maps_when_an_output_needs_them(void_scan: Path, tmp_path: Path) -> None:
    write_outputs(
        assess_path(void_scan, preset="t1w-3d"), tmp_path / "api", write_maps=True, write_html=True, write_mosaic=True
    )
    for flags, files in (
        ([], ["report.json", "tiles.tsv", "slices.tsv"]),
        (["--write-mosaic"], ["report.json", "mosaic.png"]),
        (["--html"], ["report.json", "mosaic.png", "report.html"]),
        (["--write-maps"], ["report.json", "maps/local_relative_field.nii.gz", "maps/local_snr.nii.gz"]),
    ):
        out = tmp_path / "-".join(["cli", *flags])
        cli_main(["run", str(void_scan), "--preset", "t1w-3d", "--out", str(out), "-q", *flags])
        for name in files:
            assert (out / name).read_bytes() == (tmp_path / "api" / name).read_bytes(), (flags, name)


# --- loading -------------------------------------------------------------------------------------


def _ramp(shape: tuple[int, ...]) -> np.ndarray:
    return (np.arange(np.prod(shape), dtype=np.int64) * 7919 % 1999).astype(np.int16).reshape(shape)


@pytest.mark.parametrize(
    ("shape", "dtype", "scaling", "sha256"),
    [
        ((6, 5, 4), np.int16, None, "8bc33cc452db081eddcf867d14d7ca378a7f23a4da4df477fbe69981409f8515"),
        ((6, 5, 4), np.float32, None, "8bc33cc452db081eddcf867d14d7ca378a7f23a4da4df477fbe69981409f8515"),
        ((6, 5, 4), np.int16, (0.1, -3.0), "6910bdaeba804c02b0aa864af1d386a7e24edef98adce9cc79d33345af335d91"),
        ((6, 5, 4, 3), np.int16, None, "23c88c7f5e8e93b4c383c6e40c23b4894fe1b22e5c1733bf300fb37327ebb914"),
    ],
)
def test_nifti_identity_hash_is_unchanged(tmp_path: Path, shape, dtype, scaling, sha256: str) -> None:
    """Calibration finds duplicate scans by this hash, so it must stay as 0.3.0 computed it."""
    img = nib.Nifti1Image(_ramp(shape).astype(dtype), np.diag([2.0, 2.0, 3.0, 1.0]))
    if scaling:
        img.header.set_slope_inter(*scaling)
    nib.save(img, tmp_path / "scan.nii")
    series = load_series(tmp_path / "scan.nii")
    assert series.data.dtype == np.float64
    assert series.image_sha256 == sha256


def test_dicom_identity_hash_is_unchanged_and_each_header_is_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dcm_dir = write_phantom_dicom(_ramp((16, 12, 5)).astype(float), (2.0, 2.0, 3.0), {}, tmp_path / "dcm", seed=1)
    header_reads: list[str] = []
    dcmread = pydicom.dcmread

    def counting_dcmread(path, *args, **kwargs):
        if kwargs.get("stop_before_pixels"):
            header_reads.append(Path(path).name)
        return dcmread(path, *args, **kwargs)

    monkeypatch.setattr(pydicom, "dcmread", counting_dcmread)
    series = load_series(dcm_dir)

    assert series.data.dtype == np.float64
    assert series.image_sha256 == "e2cdb552b4348f22ec4f19e758a786ee01eaf3ba42948962bd434d5d80fa9bf7"
    names = sorted(p.name for p in dcm_dir.iterdir())
    # One read per file, and one more of the slice that the protocol metadata comes from.
    assert sorted(set(header_reads)) == names
    assert len(header_reads) == len(names) + 1


def test_unreadable_single_dicom_file_is_an_input_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.dcm"
    bad.write_bytes(b"not a DICOM file")
    with pytest.raises(InputLoadError, match="Failed to read DICOM header"):
        load_series(bad)


# --- profile extends chains ----------------------------------------------------------------------


def _write_chain(root: Path, n_files: int, last_extends: str) -> Path:
    for i in range(n_files):
        parent = f"p{i + 1}.json" if i + 1 < n_files else last_extends
        (root / f"p{i}.json").write_text(json.dumps({"profile_version": 1, "name": f"p{i}", "extends": parent}))
    return root / "p0.json"


@pytest.mark.parametrize("n_files", [1, 2, 3])
def test_cyclic_extends_is_rejected(tmp_path: Path, n_files: int) -> None:
    first = _write_chain(tmp_path, n_files, "p0.json")
    for resolve in (load_profile, base_preset_name):
        with pytest.raises(ProfileValidationError, match="Cyclic profile extends"):
            resolve(first)


def test_extends_chain_length_is_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profile_module, "MAX_EXTENDS_DEPTH", 4)
    (tmp_path / "ok").mkdir()
    (tmp_path / "long").mkdir()
    allowed = _write_chain(tmp_path / "ok", 4, "epi-bold")
    assert load_profile(allowed)["name"] == "p0"
    assert base_preset_name(allowed) == "epi-bold"
    too_long = _write_chain(tmp_path / "long", 5, "epi-bold")
    for resolve in (load_profile, base_preset_name):
        with pytest.raises(ProfileValidationError, match="longer than 4 files"):
            resolve(too_long)


# --- real-data downloads -------------------------------------------------------------------------


class _Response(io.BytesIO):
    def __init__(self, body: bytes, length: int) -> None:
        super().__init__(body)
        self.headers = {"Content-Length": str(length)}


def test_downloads_time_out_and_reject_truncated_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("realdata_tool", Path(__file__).parents[1] / "tools" / "realdata.py")
    realdata = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, realdata)
    spec.loader.exec_module(realdata)
    timeouts: list[float | None] = []
    length = 4

    def fake_urlopen(url, timeout=None):
        timeouts.append(timeout)
        return _Response(b"scan", length)

    monkeypatch.setattr(realdata.urllib.request, "urlopen", fake_urlopen)
    realdata._download("https://example.invalid/scan", tmp_path / "scan")
    assert (tmp_path / "scan").read_bytes() == b"scan"
    length = 9
    with pytest.raises(OSError, match="got 4 of 9 bytes"):
        realdata._download("https://example.invalid/scan", tmp_path / "scan")
    assert timeouts == [realdata.HTTP_TIMEOUT_S] * 2
