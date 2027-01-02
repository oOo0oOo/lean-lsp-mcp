"""Unit tests for the minimal_hypotheses parser helpers."""

from __future__ import annotations

import pytest

from lean_lsp_mcp.minimal_hypotheses import (
    _find_balanced_close,
    disable_auto_implicit_for_theorem,
    drop_binder,
    explicit_hypotheses,
    find_theorem_binders,
    line_of_offset,
    theorem_declared,
)


class TestFindBalancedClose:
    def test_simple(self):
        assert _find_balanced_close("(a)", 0, "(", ")") == 2

    def test_nested(self):
        assert _find_balanced_close("((x)y)", 0, "(", ")") == 5
        assert _find_balanced_close("((x)y)", 1, "(", ")") == 3

    def test_unbalanced_returns_negative(self):
        assert _find_balanced_close("((x)", 0, "(", ")") == -1


class TestFindTheoremBinders:
    def test_returns_each_binder_in_order(self):
        src = (
            "theorem foo (h1 : P) (h2 : Q) {x : Nat} [DecidableEq α] : R := by\n"
            "  exact h1\n"
        )
        texts = [b[0] for b in find_theorem_binders(src, "foo")]
        assert texts == ["(h1 : P)", "(h2 : Q)", "{x : Nat}", "[DecidableEq α]"]

    def test_handles_nested_parens_in_type(self):
        src = "theorem foo (h : P → (Q ∧ R)) (k : S) : T := sorry\n"
        texts = [b[0] for b in find_theorem_binders(src, "foo")]
        assert texts == ["(h : P → (Q ∧ R))", "(k : S)"]

    def test_no_binders(self):
        assert (
            find_theorem_binders("theorem trivial : True := trivial\n", "trivial") == []
        )

    def test_unknown_name(self):
        assert find_theorem_binders("theorem foo (h : P) : Q := sorry\n", "bar") == []

    def test_lemma_keyword(self):
        src = "lemma bar (h : 1 = 1) : True := trivial\n"
        texts = [b[0] for b in find_theorem_binders(src, "bar")]
        assert texts == ["(h : 1 = 1)"]

    @pytest.mark.parametrize("suffix", ["₁", "ᵢ", "!", "?", ".bar", ".«bar»", ".β"])
    def test_skips_longer_name_with_same_prefix(self, suffix):
        # `foo₁` / `foo!` / `foo.bar` are different Lean names, not `foo` + suffix.
        src = (
            f"theorem foo{suffix} (h : P) : Q := sorry\n"
            "theorem foo (g : R) : S := sorry\n"
        )
        assert [b[0] for b in find_theorem_binders(src, "foo")] == ["(g : R)"]
        assert [b[0] for b in find_theorem_binders(src, f"foo{suffix}")] == ["(h : P)"]


@pytest.mark.parametrize(
    ("name", "declared"),
    [
        ("foo", "foo₁"),
        ("α", "α₁"),
        ("x", "xᵢ"),
        ("foo", "foo!"),
        ("bar", "bar?"),
        ("foo", "foo.bar"),
        ("foo", "foo.«bar»"),
    ],
)
def test_theorem_declared_needs_the_whole_identifier(name, declared):
    src = f"theorem {declared} (h : P) : Q := sorry\n"
    assert theorem_declared(src, declared)
    assert not theorem_declared(src, name)


def test_theorem_declared_with_universe_parameters():
    # `.{u}` lists universe parameters; it does not extend the name.
    src = "theorem foo.{u} {α : Sort u} (h : P) : Q := sorry\n"
    assert theorem_declared(src, "foo")
    assert [b[0] for b in find_theorem_binders(src, "foo")] == [
        "{α : Sort u}",
        "(h : P)",
    ]


@pytest.mark.parametrize(
    "src",
    [
        "theorem foo.{u, v} {α : Sort u} {β : Sort v} (h : P) : Q := sorry\n",
        "theorem foo. {u} {α : Sort u} (h : P) : Q := sorry\n",
        "theorem Foo.foo.{u} (h : P) : Q := sorry\n",
        "theorem _root_.foo.{u} (h : P) : Q := sorry\n",
    ],
)
def test_find_theorem_binders_skips_universe_parameters(src: str) -> None:
    binders = [b[0] for b in find_theorem_binders(src, "foo")]
    assert "(h : P)" in binders


def test_declaration_matching_skips_comments_and_strings() -> None:
    src = (
        "/-- Helper; see theorem foo for background.\n"
        "    theorem foo (fake : Nat) : True := trivial\n"
        "-/\n"
        "-- Another note about theorem foo\n"
        'def note : String := "theorem foo (fake : Nat)"\n'
        "theorem foo (h1 : P) (h2 : Q) : R := h1\n"
    )
    assert theorem_declared(src, "foo")
    assert [b[0] for b in find_theorem_binders(src, "foo")] == [
        "(h1 : P)",
        "(h2 : Q)",
    ]
    wrapped = disable_auto_implicit_for_theorem(src, "foo")
    assert wrapped == (
        "/-- Helper; see theorem foo for background.\n"
        "    theorem foo (fake : Nat) : True := trivial\n"
        "-/\n"
        "-- Another note about theorem foo\n"
        'def note : String := "theorem foo (fake : Nat)"\n'
        "set_option autoImplicit false in\n"
        "set_option relaxedAutoImplicit false in\n"
        "theorem foo (h1 : P) (h2 : Q) : R := h1\n"
    )


def test_declaration_matching_returns_false_when_only_in_comment() -> None:
    src = "/-- Mentions theorem foo -/\ntheorem bar (h : P) : Q := h\n"
    assert not theorem_declared(src, "foo")
    assert find_theorem_binders(src, "foo") == []
    assert disable_auto_implicit_for_theorem(src, "foo") == src


def test_declaration_matching_handles_qualified_and_root_names() -> None:
    src = "theorem Foo.bar (h1 : P) : Q := h1\ntheorem _root_.baz (h2 : R) : S := h2\n"
    assert theorem_declared(src, "bar")
    assert theorem_declared(src, "Foo.bar")
    assert [b[0] for b in find_theorem_binders(src, "bar")] == ["(h1 : P)"]
    assert [b[0] for b in find_theorem_binders(src, "Foo.bar")] == ["(h1 : P)"]
    assert theorem_declared(src, "baz")
    assert [b[0] for b in find_theorem_binders(src, "baz")] == ["(h2 : R)"]


def test_find_theorem_binders_ignores_delimiters_in_strings_and_comments() -> None:
    src = (
        "def quote : Char := '\"'\n"
        'theorem foo (h : ")".length = 1) -- (not a binder\n'
        "  /- ) -/ (h2 : True) : True := by\n"
        "  trivial\n"
    )
    assert [b[0] for b in find_theorem_binders(src, "foo")] == [
        '(h : ")".length = 1)',
        "(h2 : True)",
    ]


class TestExplicitHypotheses:
    def test_filters_out_implicit_and_instance(self):
        src = "theorem foo (h : P) {x : Nat} [DecidableEq α] : Q := sorry"
        binders = find_theorem_binders(src, "foo")
        explicit = explicit_hypotheses(binders)
        assert [b[0] for b in explicit] == ["(h : P)"]

    def test_only_keeps_colon_paren_groups(self):
        src = "theorem foo (h : P) (a b c : Nat) (no_colon_here) : Q := sorry"
        binders = find_theorem_binders(src, "foo")
        explicit = [b[0] for b in explicit_hypotheses(binders)]
        # Last group has no colon, so it's not treated as a hypothesis.
        assert explicit == ["(h : P)", "(a b c : Nat)"]


class TestDropBinder:
    def test_removes_binder_and_one_leading_space(self):
        src = "theorem foo (h1 : P) (h2 : Q) : R := sorry"
        binders = find_theorem_binders(src, "foo")
        # Drop h2
        _, start, end = binders[1]
        out = drop_binder(src, start, end)
        assert out == "theorem foo (h1 : P) : R := sorry"

    def test_first_binder_with_no_leading_space_is_safe(self):
        # Synthetic: drop a binder at offset 0 (would not happen in real Lean
        # source but the helper shouldn't crash).
        out = drop_binder("(h : P) rest", 0, 7)
        assert out == " rest"


def test_line_of_offset_one_indexed():
    src = "a\nbb\nccc\n"
    assert line_of_offset(src, 0) == 1
    assert line_of_offset(src, 2) == 2
    assert line_of_offset(src, 5) == 3


def test_auto_implicit_options_are_scoped_to_the_selected_declaration():
    src = "lemma before : True := trivial\nlemma target (x : Nat) : x = x := rfl\n"

    result = disable_auto_implicit_for_theorem(src, "target")

    assert result == (
        "lemma before : True := trivial\n"
        "set_option autoImplicit false in\n"
        "set_option relaxedAutoImplicit false in\n"
        "lemma target (x : Nat) : x = x := rfl\n"
    )
