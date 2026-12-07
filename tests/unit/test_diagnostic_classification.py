from __future__ import annotations

import pytest

from lean_lsp_mcp.diagnostic_utils import goal_to_structured, process_diagnostics
from lean_lsp_mcp.models import DiagnosticCategory


def _diag(message: str, severity: int = 1, line: int = 0) -> dict:
    return {
        "severity": severity,
        "message": message,
        "range": {
            "start": {"line": line, "character": 0},
            "end": {"line": line, "character": 1},
        },
    }


def test_linter_noise_is_separated_from_real_warnings() -> None:
    """Severity alone cannot say which warnings a caller may ignore.

    Lean reports unused variables at the same severity as a warning that
    matters, so a caller triaging by severity treats them alike.
    """
    result = process_diagnostics(
        [
            _diag("unused variable `h`\nnote: this linter can be disabled", 2, 1),
            _diag("this looks genuinely suspicious", severity=2, line=2),
        ],
        build_success=True,
    )

    categories = [item.category for item in result.items]
    assert categories == [
        DiagnosticCategory.linter,
        DiagnosticCategory.diagnostic,
    ]


def test_sorry_is_not_ignorable_linter_noise() -> None:
    """A sorry'd declaration is unproved; filtering out linter output must
    not hide it."""
    result = process_diagnostics(
        [
            _diag("declaration uses 'sorry'", severity=2, line=0),
            _diag("declaration uses `sorry`", severity=2, line=1),
        ],
        build_success=True,
    )

    assert [item.category for item in result.items] == [
        DiagnosticCategory.sorry,
        DiagnosticCategory.sorry,
    ]


def test_try_this_is_marked_as_a_suggestion() -> None:
    result = process_diagnostics(
        [_diag("Try this: exact foo bar", severity=3)], build_success=True
    )

    assert result.items[0].category is DiagnosticCategory.suggestion


def test_recognised_errors_carry_a_hint() -> None:
    """The message states the symptom; the hint states the remedy."""
    result = process_diagnostics(
        [
            _diag(
                "failed to synthesize instance of type class\n  DecidableEq α",
                line=0,
            ),
            _diag("some error nobody has a hint for", line=1),
        ],
        build_success=True,
    )

    assert result.items[0].hint is not None
    assert "classical" in result.items[0].hint
    assert result.items[1].hint is None


def test_unresolved_binder_hint_only_fires_on_a_metavariable() -> None:
    """A concrete binder type is a different problem from an unresolved one."""
    marker = "invalid binder annotation, type is not a class instance"

    unresolved = process_diagnostics([_diag(f"{marker}\n  ?m.2\n")], build_success=True)
    assert unresolved.items[0].hint is not None
    assert "unresolved" in unresolved.items[0].hint

    concrete = process_diagnostics([_diag(f"{marker}\n  Nat\n")], build_success=True)
    assert concrete.items[0].hint is None


def test_warnings_never_carry_a_hint() -> None:
    """Hints are for what is blocking the caller."""
    result = process_diagnostics(
        [
            _diag(
                "failed to synthesize instance of type class\n  DecidableEq α",
                severity=2,
            )
        ],
        build_success=True,
    )

    assert result.items[0].hint is None


def test_exact_repeats_are_dropped_and_source_order_survives() -> None:
    """A re-elaborated declaration can report the same diagnostic twice.

    Only exact repeats go; a same-message diagnostic at another position is a
    distinct fact about the file and must stay, in the order Lean gave it.
    """
    result = process_diagnostics(
        [
            _diag("type mismatch", line=4),
            _diag("type mismatch", line=4),
            _diag("type mismatch", line=9),
        ],
        build_success=True,
    )

    assert [item.line for item in result.items] == [5, 10]


def test_severity_filter_still_applies_before_dedup() -> None:
    result = process_diagnostics(
        [_diag("a warning", severity=2), _diag("an error", severity=1)],
        build_success=True,
        severity="error",
    )

    assert [item.message for item in result.items] == ["an error"]


def test_structured_goal_keeps_a_turnstile_notation_in_its_hypothesis() -> None:
    """A project can declare its own `⊢` notation, for derivability say."""
    result = goal_to_structured("Γ : List Formula\nφ : Formula\nh : Γ ⊢ φ\n⊢ Γ ⊢ φ")

    assert [(entry.name, entry.type) for entry in result.context] == [
        ("Γ", "List Formula"),
        ("φ", "Formula"),
        ("h", "Γ ⊢ φ"),
    ]
    assert result.goal == "Γ ⊢ φ"


def test_structured_goal_ignores_an_indented_turnstile_in_its_target() -> None:
    """Lean indents a target's later lines, even ones that begin with `⊢`."""
    result = goal_to_structured("⊢ let a := 1;\n  ⊢ a")

    assert result.goal == "let a := 1;\n  ⊢ a"


@pytest.mark.parametrize(
    ("goal", "target"),
    [
        # `Std.Do` proof mode after `let w := ih`.
        (
            "case succ\nP : SPred []\nn : Nat\nih :\n  \n  hP : P\n  ⊢ₛ P\n"
            "w : \nhP : P\n⊢ₛ P := ih\n⊢ \n  hP : P\n  ⊢ₛ P",
            "hP : P\n  ⊢ₛ P",
        ),
        # The same shape from goal syntax like iris-lean's, with a plain `⊢ `.
        (
            "P Q : Prop\nih :\n  \n  ∗HP : P\n  ⊢ Q\nw : \n∗HP : P\n⊢ Q := ih\n⊢ True",
            "True",
        ),
    ],
)
def test_structured_goal_skips_an_unindented_let_type(goal: str, target: str) -> None:
    """Lean does not indent a `let` type, so its lines can reach column 0."""
    assert goal_to_structured(goal).goal == target


def test_structured_goal_without_a_goal_turnstile_is_unknown() -> None:
    """A `conv` goal starts with `|`, so a hypothesis `⊢` is not its split."""
    goal = "h : Γ ⊢ φ\n| φ"

    result = goal_to_structured(goal)

    assert result.status == "unknown"
    assert result.context == []
    assert result.goal == goal
