"""Unit tests for multi-attempt and REPL diagnostic helpers."""

from __future__ import annotations

import pytest

from lean_lsp_mcp import config
from lean_lsp_mcp.attempt_utils import _attempt_results, build_attempt_text
from lean_lsp_mcp.diagnostic_utils import resolve_multi_attempt_column
from lean_lsp_mcp.models import DiagnosticCategory
from lean_lsp_mcp.repl import SnippetResult
from lean_lsp_mcp.utils import LeanToolError


def test_attempt_results_handles_null_pos_and_normalizes_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(config.MAX_OUTPUT_CHARS_ENV, "120")
    snippet_result = SnippetResult(
        goals=["⊢ True"],
        messages=[
            {
                "severity": "information",
                "data": "Try this: simp only [h]",
                "pos": None,
            },
            {
                "severity": "warning",
                "data": "declaration uses 'sorry'",
                "pos": {"line": 4, "column": 2},
            },
            {
                "severity": "error",
                "data": (
                    "failed to synthesize instance of type class\n  DecidableEq α "
                    + ("x" * 200)
                ),
                "pos": {"line": 5},
            },
        ],
    )

    result = _attempt_results(["simp?"], [snippet_result])
    diags = result.items[0].diagnostics

    assert len(diags) == 3
    assert diags[0].severity == "info"
    assert diags[0].line == 0
    assert diags[0].column == 0
    assert diags[0].category == DiagnosticCategory.suggestion

    assert diags[1].severity == "warning"
    assert diags[1].line == 4
    assert diags[1].column == 2
    assert diags[1].category == DiagnosticCategory.sorry

    assert diags[2].severity == "error"
    assert diags[2].line == 5
    assert diags[2].column == 0
    assert "characters elided" in diags[2].message
    assert diags[2].hint is not None


def test_attempt_results_bounds_error_and_classifies_proof_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(config.MAX_OUTPUT_CHARS_ENV, "80")
    snippet_result = SnippetResult(
        error="tactic failed " + ("y" * 200),
        proof_status="Incomplete: contains sorry",
    )

    result = _attempt_results(["omega"], [snippet_result])
    diags = result.items[0].diagnostics

    assert len(diags) == 2
    assert diags[0].severity == "error"
    assert "characters elided" in diags[0].message
    assert diags[0].category == DiagnosticCategory.diagnostic

    assert diags[1].severity == "warning"
    assert "REPL proof status" in diags[1].message


@pytest.mark.parametrize("bad_column", [0, -1])
def test_resolve_multi_attempt_column_rejects_non_positive(bad_column: int) -> None:
    with pytest.raises(LeanToolError, match="out of range"):
        resolve_multi_attempt_column("  exact h", bad_column)


def test_resolve_multi_attempt_column_accepts_valid_range() -> None:
    assert resolve_multi_attempt_column("  exact h", None) == 2
    assert resolve_multi_attempt_column("  exact h", 1) == 0
    assert resolve_multi_attempt_column("  exact h", 10) == 9
    assert (
        build_attempt_text(["  exact h"], "  exact h", 9, "trivial", 1)[1]
        == "  exact htrivial\n"
    )
