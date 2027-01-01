"""The package has to parse on the oldest Python that pyproject.toml declares."""

import io
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted(p for d in ("src", "tests", "tools") for p in (ROOT / d).rglob("*.py"))


def _f_strings_that_need_python_3_12(source: str) -> list[int]:
    """Lines where an f-string expression holds a backslash, a comment or its own quote (PEP 701)."""
    lines = []
    quotes: list[str] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        name = tokenize.tok_name[token.type]
        if name == "FSTRING_END":
            quotes.pop()
        elif quotes and name != "FSTRING_MIDDLE":
            if name == "COMMENT" or "\\" in token.string or any(q in token.string for q in quotes):
                lines.append(token.start[0])
        if name == "FSTRING_START":
            quotes.append(token.string.lstrip("rRfFbBuU"))
    return lines


@pytest.mark.skipif(sys.version_info < (3, 12), reason="older Pythons reject these files on import")
def test_sources_parse_on_python_3_10() -> None:
    nested = "f\"{d[\"k\"]} {re.match(r'\\d', s)}\"\n"
    assert _f_strings_that_need_python_3_12(nested) == [1, 1]
    found = {str(p.relative_to(ROOT)): _f_strings_that_need_python_3_12(p.read_text("utf-8")) for p in SOURCES}
    assert {name: lines for name, lines in found.items() if lines} == {}
