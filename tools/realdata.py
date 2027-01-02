#!/usr/bin/env python3
"""Real-data regression for protoqc.

Runs protoqc on unmodified OpenNeuro scans, which must not FAIL, and on the
same scans with an injected defect, which must FAIL on the named check.

    python tools/realdata.py fetch
    python tools/realdata.py run --jobs 2 --out results.tsv

Scans are cached under $PROTOQC_REALDATA_DIR (default: ./.realdata).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

S3 = "https://s3.amazonaws.com/openneuro.org"
# Seconds without any data before a download fails.
HTTP_TIMEOUT_S = 60
FLANKER_SUBJECTS = ("01", "02", "03", "04", "05", "06", "07", "08")

PROFILES = {
    "@sagittal": """\
profile_version: 1
name: realdata-sagittal-defaced
extends: t1w-3d
geometry:
  slice_axis: "0"
  defaced: true
""",
    "@axial": """\
profile_version: 1
name: realdata-axial
extends: t1w-3d
geometry:
  slice_axis: "2"
""",
}


@dataclass(frozen=True)
class Case:
    """One protoqc run and what its verdict must be.

    expect is "not_fail", "fail:<check_id>", "flag:<check_id>" (warn or fail) or "any".
    inject is None or "<kind>:<args>" applied to the scan before the run.
    """

    name: str
    scan: str
    args: tuple[str, ...]
    expect: str
    inject: str | None = None
    sidecar: str | None = None


def _t1(sub: str) -> str:
    return f"ds000102/sub-{sub}/anat/sub-{sub}_T1w.nii.gz"


def _bold(sub: str) -> str:
    return f"ds000102/sub-{sub}/func/sub-{sub}_task-flanker_run-1_bold.nii.gz"


DWI = "ds000114/sub-01/ses-test/dwi/sub-01_ses-test_dwi.nii.gz"
SUPPORT_FILES = (
    "ds000102/dataset_description.json",
    "ds000102/T1w.json",
    "ds000102/task-flanker_bold.json",
    "ds000114/dataset_description.json",
    "ds000114/dwi.bval",
    "ds000114/dwi.bvec",
)


def build_cases() -> list[Case]:
    cases: list[Case] = []
    for sub in FLANKER_SUBJECTS:
        cases.append(Case(f"t1w-preset-{sub}", _t1(sub), ("--preset", "t1w-3d"), "not_fail"))
        cases.append(Case(f"t1w-sagittal-{sub}", _t1(sub), ("--profile", "@sagittal"), "not_fail"))
        cases.append(Case(f"t1w-axial-{sub}", _t1(sub), ("--profile", "@axial"), "not_fail"))
        cases.append(Case(f"bold-preset-{sub}", _bold(sub), ("--preset", "epi-bold"), "not_fail"))
    for sub in ("01", "02"):
        t1_json = "ds000102/T1w.json"
        bold_json = "ds000102/task-flanker_bold.json"
        cases.append(
            Case(f"t1w-delete88-{sub}", _t1(sub), ("--profile", "@sagittal"), "fail:slice_discontinuity", "delete:0:88", t1_json)
        )
        cases.append(Case(f"t1w-zero88-{sub}", _t1(sub), ("--profile", "@sagittal"), "fail:blank_slice", "zero:0:88", t1_json))
        cases.append(
            Case(f"bold-dropout-{sub}", _bold(sub), ("--preset", "epi-bold"), "fail:temporal_slice_dropout", "dropout:73:20:0.1", bold_json)
        )
        cases.append(Case(f"bold-spike-{sub}", _bold(sub), ("--preset", "epi-bold"), "flag:rf_spike", "spike:73:20", bold_json))
    cases.append(Case("dwi-preset-01", DWI, ("--preset", "dwi-4d"), "any"))
    return cases


def data_dir() -> Path:
    return Path(os.environ.get("PROTOQC_REALDATA_DIR", ".realdata")).resolve()


def _download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_S) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)
        expected = resp.headers.get("Content-Length")
    size = dest.stat().st_size
    if expected is not None and size != int(expected):
        raise OSError(f"Incomplete download of {url}: got {size} of {expected} bytes")


def fetch(cases: list[Case]) -> None:
    root = data_dir()
    for rel in sorted({c.scan for c in cases} | set(SUPPORT_FILES)):
        dest = root / rel
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetch {rel}", flush=True)
        tmp = dest.with_name(dest.name + ".part")
        _download(f"{S3}/{rel}", tmp)
        tmp.replace(dest)


def _inject(src: Path, spec: str, dest: Path) -> None:
    import nibabel as nib
    import numpy as np

    kind, *params = spec.split(":")
    img = nib.load(src)
    data = np.asanyarray(img.dataobj)
    if kind == "delete":
        axis, index = int(params[0]), int(params[1])
        data = np.delete(data, index, axis=axis)
    elif kind == "zero":
        axis, index = int(params[0]), int(params[1])
        data = data.copy()
        sl = [slice(None)] * data.ndim
        sl[axis] = index
        data[tuple(sl)] = 0
    elif kind == "dropout":
        vol, z, factor = int(params[0]), int(params[1]), float(params[2])
        data = data.copy()
        data[:, :, z, vol] = (data[:, :, z, vol] * factor).astype(data.dtype)
    elif kind == "spike":
        vol, z = int(params[0]), int(params[1])
        data = data.astype(np.float32)
        k = np.fft.fft2(data[:, :, z, vol])
        k[9, 13] += 0.25 * np.abs(k[0, 0])
        k[-9, -13] += 0.25 * np.abs(k[0, 0])
        data[:, :, z, vol] = np.abs(np.fft.ifft2(k))
    else:
        raise ValueError(f"unknown injection: {spec}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, img.affine, img.header), dest)


def run_case(case: Case, out_root: Path) -> dict[str, str]:
    root = data_dir()
    scan = root / case.scan
    out_dir = out_root / case.name
    args = list(case.args)
    for i, arg in enumerate(args):
        if arg in PROFILES:
            prof = out_root / f"{arg[1:]}.yaml"
            prof.write_text(PROFILES[arg], encoding="utf-8")
            args[i] = str(prof)
    if case.inject:
        injected = out_root / "injected" / f"{case.name}.nii.gz"
        _inject(scan, case.inject, injected)
        scan = injected
    if case.sidecar:
        args += ["--sidecar", str(root / case.sidecar)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
    proc = subprocess.run(
        [sys.executable, "-m", "protoqc", "run", str(scan), *args, "--out", str(out_dir), "-q"],
        capture_output=True,
        text=True,
        env=env,
    )
    report_path = out_dir / "report.json"
    if not report_path.is_file():
        return {"case": case.name, "verdict": "ERROR", "flags": proc.stderr.strip()[-200:], "expect": case.expect, "ok": "no"}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    flagged = {c["id"]: c["status"] for c in report["checks"] if c["status"] in ("fail", "warn", "unavailable")}
    verdict = report["verdict"]
    if case.expect == "any":
        ok = True
    elif case.expect == "not_fail":
        ok = verdict in ("PASS", "WARN")
    else:
        kind, check_id = case.expect.split(":", 1)
        ok = flagged.get(check_id) in (("fail",) if kind == "fail" else ("fail", "warn"))
    return {
        "case": case.name,
        "verdict": verdict,
        "flags": ",".join(f"{k}={v}" for k, v in sorted(flagged.items())),
        "expect": case.expect,
        "ok": "yes" if ok else "no",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    run = sub.add_parser("run")
    run.add_argument("--jobs", type=int, default=1, help="parallel runs; a 1 mm T1w run needs about 1.5 GB")
    run.add_argument("--only", default=None, help="regex on case names")
    run.add_argument("--out", type=Path, default=Path("realdata_results.tsv"))
    run.add_argument("--work", type=Path, default=None, help="output directory for reports (default: <data>/out)")
    ns = parser.parse_args(argv)

    cases = build_cases()
    if ns.cmd == "fetch":
        fetch(cases)
        return 0
    if ns.only:
        cases = [c for c in cases if re.search(ns.only, c.name)]
    fetch(cases)
    out_root = (ns.work or data_dir() / "out").resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=ns.jobs) as pool:
        rows = list(pool.map(lambda c: run_case(c, out_root), cases))
    cols = ["case", "verdict", "flags", "expect", "ok"]
    lines = ["\t".join(cols)] + ["\t".join(r[c] for c in cols) for r in rows]
    ns.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    bad = [r["case"] for r in rows if r["ok"] != "yes"]
    print(f"\n{len(rows) - len(bad)}/{len(rows)} cases meet expectation" + (f"; failing: {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
