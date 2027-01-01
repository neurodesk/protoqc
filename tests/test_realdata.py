"""Real-scan regression: unmodified scans must not FAIL, injected defects must."""

import importlib.util
import sys
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "realdata.py"


@pytest.mark.realdata
def test_realdata_expectations(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("realdata", _TOOL)
    realdata = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = realdata
    spec.loader.exec_module(realdata)
    assert realdata.main(["run", "--jobs", "2", "--out", str(tmp_path / "results.tsv")]) == 0
