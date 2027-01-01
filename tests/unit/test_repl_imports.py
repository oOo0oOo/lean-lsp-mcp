"""Unit tests for REPL import header splitting."""

from __future__ import annotations

import pytest

from lean_lsp_mcp.repl import _split_imports, _split_imports_with_offset


@pytest.mark.parametrize(
    ("code", "expected_header", "expected_body", "expected_offset"),
    [
        (
            "public import Mathlib\n\n#check Nat",
            "public import Mathlib",
            "#check Nat",
            2,
        ),
        (
            "import Init\npublic import Mathlib.Data.Nat.Basic\n\n#check Nat",
            "import Init\npublic import Mathlib.Data.Nat.Basic",
            "#check Nat",
            3,
        ),
        (
            "meta import Lean\nmeta public import all Mathlib\n\ndef x := 1",
            "meta import Lean\nmeta public import all Mathlib",
            "def x := 1",
            3,
        ),
        (
            "  import all Mathlib\n  public import Mathlib\n\ndef x := 1",
            "import all Mathlib\npublic import Mathlib",
            "def x := 1",
            3,
        ),
        (
            "public import Mathlib\npublic import Mathlib\n\ndef x := 1",
            "public import Mathlib",
            "def x := 1",
            3,
        ),
        (
            "/-! Module docstring. -/\npublic import Mathlib\n\n#check Nat",
            "/-! Module docstring. -/\npublic import Mathlib",
            "#check Nat",
            3,
        ),
        (
            "/-! Outer /- nested -/ doc. -/\n-- copyright\nimport Foo\nimport Foo\n\ndef x := 1",
            "/-! Outer /- nested -/ doc. -/\n-- copyright\nimport Foo",
            "def x := 1",
            5,
        ),
        (
            "import Foo\n-- note\n\ndef x := 1",
            "-- note\nimport Foo",
            "def x := 1",
            3,
        ),
    ],
)
def test_split_imports_with_offset_handles_module_imports_and_comments(
    code: str,
    expected_header: str,
    expected_body: str,
    expected_offset: int,
) -> None:
    header, body, offset = _split_imports_with_offset(code)
    assert header == expected_header
    assert body == expected_body
    assert offset == expected_offset


def test_split_imports_does_not_extract_imports_from_comments_or_code() -> None:
    commented = "/-\nimport Fake\n-/\ndef x := 1"
    header, body, offset = _split_imports_with_offset(commented)
    assert header == ""
    assert body == commented
    assert offset == 0

    unclosed = "/- unclosed\nimport Fake\ndef x := 1"
    header, body, offset = _split_imports_with_offset(unclosed)
    assert header == ""
    assert body == unclosed
    assert offset == 0

    doc_only = "/-! Module doc. -/\n\ndef x := 1"
    header, body, offset = _split_imports_with_offset(doc_only)
    assert header == ""
    assert body == doc_only
    assert offset == 0

    inline_comment_code = "/- inline -/ def x := 1"
    header, body, offset = _split_imports_with_offset(inline_comment_code)
    assert header == ""
    assert body == inline_comment_code
    assert offset == 0


def test_split_imports_mixed_module_imports() -> None:
    code = "import Init\nmeta import Lean\npublic import Mathlib\n\ndef x := 1"
    header, body = _split_imports(code)
    assert header == "import Init\nmeta import Lean\npublic import Mathlib"
    assert body == "def x := 1"
