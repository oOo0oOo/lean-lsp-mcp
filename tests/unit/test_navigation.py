"""Unit tests for hover, declaration lookup, and references edge cases."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from leanclient.aio import DiagnosticsReport

from lean_lsp_mcp import server
from lean_lsp_mcp.tools import navigation as navigation_tools
from lean_lsp_mcp.utils import LeanToolError


def _make_project(root: Path) -> Path:
    root.mkdir()
    (root / "lean-toolchain").write_text("leanprover/lean4:v4.35.0\n")
    (root / "lakefile.toml").write_text('name = "test"\n')
    return root


def _make_ctx(project: Path, client: object) -> SimpleNamespace:
    context = server.AppContext(
        lean_project_path=project,
        client=client,
        rate_limit={"test": []},
        lean_search_available=True,
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=context))


def _patch_setup(monkeypatch: pytest.MonkeyPatch, rel_path: str = "Main.lean") -> None:
    async def fake_setup(_ctx, _path, **_kwargs):
        return rel_path

    monkeypatch.setattr(navigation_tools, "require_client_for_file", fake_setup)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("contents", "expected_substring"),
    [
        ("Nat : Type", "Nat : Type"),
        (
            [
                {"language": "lean", "value": "```lean\nNat.add\n```"},
                "Adds two naturals.",
            ],
            "Nat.add",
        ),
        ([], "No hover information available."),
        (None, "No hover information available."),
    ],
)
async def test_hover_handles_marked_string_and_list_contents(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    contents: object,
    expected_substring: str,
) -> None:
    project = _make_project(tmp_path / "proj")

    class _Client:
        async def reload_from_disk(self, _path: str, wait: bool = False):
            return None

        def content(self, _path: str) -> str:
            return "def x := Nat.add 1 2\n"

        async def hover(self, _path: str, _line: int, _col: int):
            return {
                "contents": contents,
                "range": {
                    "start": {"line": 0, "character": 9},
                    "end": {"line": 0, "character": 16},
                },
            }

        async def diagnostics(self, _path: str, fresh: bool = True):
            return DiagnosticsReport(items=[], version=1)

    _patch_setup(monkeypatch)
    result = await navigation_tools.hover(
        ctx=_make_ctx(project, _Client()),
        file_path="Main.lean",
        line=1,
        column=10,
    )
    assert expected_substring in result.info


def test_qualified_declaration_lookup_handles_universe_params_and_mutual() -> None:
    content = "\n".join(
        [
            "namespace Outer -- start",
            "mutual",
            "def a : Nat := 0",
            "def b : Nat := 1",
            "end",
            "public theorem poly.{u} (α : Sort u) (x : α) : x = x := rfl",
            "end Outer -- done",
            "theorem outside : True := trivial",
        ]
    )
    pos = navigation_tools._qualified_source_declaration_position(content, "Outer.poly")
    assert pos == {"line": 5, "column": 15}
    assert (
        navigation_tools._qualified_source_declaration_position(
            content, "Outer.outside"
        )
        is None
    )
    lines = content.splitlines()
    assert navigation_tools._namespace_at(lines, 5) == "Outer"
    assert navigation_tools._namespace_at(lines, 7) == ""


def test_to_additive_source_declaration_handles_universe_params() -> None:
    lines = [
        "namespace Prod",
        "@[to_additive]",
        "theorem prod_mk.{u} : True := trivial",
        "end Prod",
    ]
    assert (
        navigation_tools._to_additive_source_declaration(lines, "Prod.sum_mk", 1)
        == "Prod.prod_mk"
    )


@pytest.mark.asyncio
async def test_declaration_file_rejects_empty_or_directory_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = _make_project(tmp_path / "proj")

    class _Client:
        project_path = str(project)

        async def reload_from_disk(self, _path: str, wait: bool = False):
            return None

        def content(self, _path: str) -> str:
            return "#check target\n"

        async def goto(self, _kind: str, _path: str, _line: int, _col: int):
            return [{"path": "", "range": {"start": {"line": 0, "character": 0}}}]

    _patch_setup(monkeypatch)
    with pytest.raises(LeanToolError, match="Could not open declaration file"):
        await navigation_tools.declaration_file(
            ctx=_make_ctx(project, _Client()),
            file_path="Main.lean",
            symbol="target",
        )


@pytest.mark.asyncio
async def test_declaration_file_empty_file_does_not_emit_inverted_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = _make_project(tmp_path / "proj")
    empty_file = project / "Empty.lean"
    empty_file.write_text("", encoding="utf-8")

    class _Client:
        project_path = str(project)

        async def reload_from_disk(self, _path: str, wait: bool = False):
            return None

        def content(self, _path: str) -> str:
            return "#check emptySym\n"

        async def goto(self, _kind: str, _path: str, _line: int, _col: int):
            return [
                {"path": "Empty.lean", "range": {"start": {"line": 0, "character": 0}}}
            ]

    _patch_setup(monkeypatch)
    result = await navigation_tools.declaration_file(
        ctx=_make_ctx(project, _Client()),
        file_path="Main.lean",
        symbol="emptySym",
    )
    assert result.start_line <= result.end_line
    assert result.content == ""


@pytest.mark.asyncio
async def test_references_skips_empty_paths_and_handles_null_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = _make_project(tmp_path / "proj")

    class _Client:
        project_path = str(project)

        async def reload_from_disk(self, _path: str, wait: bool = False):
            return None

        async def references(self, _path: str, _line: int, _col: int, **_kwargs):
            return [
                {"path": "", "range": None},
                {
                    "path": "Main.lean",
                    "range": None,
                },
            ]

    _patch_setup(monkeypatch)
    result = await navigation_tools.references(
        ctx=_make_ctx(project, _Client()),
        file_path="Main.lean",
        line=1,
        column=1,
    )
    assert [item.file_path for item in result.items] == ["Main.lean"]
