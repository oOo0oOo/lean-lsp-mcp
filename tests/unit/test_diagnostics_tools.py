"""Unit tests for diagnostic_messages and code_actions edge cases."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from leanclient.aio import DiagnosticsReport

from lean_lsp_mcp import server
from lean_lsp_mcp.tools import diagnostics as diagnostic_tools
from lean_lsp_mcp.utils import LeanToolError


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

    monkeypatch.setattr(diagnostic_tools, "require_client_for_file", fake_setup)


@pytest.mark.asyncio
async def test_interactive_diagnostics_surfaces_rpc_error_as_tool_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = tmp_path / "proj"
    project.mkdir()

    class _Client:
        async def reload_from_disk(self, _path: str, wait: bool = False):
            return None

        async def rpc_call(self, *_args, **_kwargs):
            return {"error": {"message": "RPC session expired"}}

    _patch_setup(monkeypatch)
    with pytest.raises(LeanToolError, match="RPC session expired"):
        await diagnostic_tools.diagnostic_messages(
            ctx=_make_ctx(project, _Client()),
            file_path="Main.lean",
            interactive=True,
        )


@pytest.mark.asyncio
async def test_diagnostic_messages_rejects_inverted_line_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = tmp_path / "proj"
    project.mkdir()

    class _Client:
        async def reload_from_disk(self, _path: str, wait: bool = False):
            return None

        async def diagnostics(
            self, _path: str, fresh: bool = True, timeout=None, partial_ok: bool = False
        ):
            return DiagnosticsReport(
                items=[
                    {
                        "severity": 1,
                        "message": "type mismatch",
                        "range": {
                            "start": {"line": 14, "character": 0},
                            "end": {"line": 14, "character": 5},
                        },
                    }
                ],
                version=1,
            )

    _patch_setup(monkeypatch)
    with pytest.raises(LeanToolError, match="start_line"):
        await diagnostic_tools.diagnostic_messages(
            ctx=_make_ctx(project, _Client()),
            file_path="Main.lean",
            start_line=25,
            end_line=10,
        )


@pytest.mark.asyncio
async def test_code_actions_supports_workspace_edit_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    source = "import Init\n\nexample : True := by\n  simp?\n"

    class _Client:
        async def reload_from_disk(self, _path: str, wait: bool = False):
            return None

        def content(self, _path: str) -> str:
            return source

        async def diagnostics(self, _path: str, fresh: bool = True, timeout=None):
            return DiagnosticsReport(items=[], version=1)

        async def code_actions(
            self, _path: str, s_line: int, s_char: int, e_line: int, e_char: int
        ):
            if (s_line, s_char, e_line, e_char) == (3, 0, 3, len("  simp?")):
                return [
                    {
                        "title": "Try this: trivial",
                        "edit": {
                            "changes": {
                                "file:///proj/Main.lean": [
                                    {
                                        "range": {
                                            "start": {"line": 3, "character": 2},
                                            "end": {"line": 3, "character": 7},
                                        },
                                        "newText": "trivial",
                                    }
                                ]
                            }
                        },
                    }
                ]
            return []

    _patch_setup(monkeypatch)
    result = await diagnostic_tools.code_actions(
        ctx=_make_ctx(project, _Client()),
        file_path="Main.lean",
        line=4,
    )
    assert len(result.actions) == 1
    assert result.actions[0].title == "Try this: trivial"
    assert len(result.actions[0].edits) == 1
    edit = result.actions[0].edits[0]
    assert edit.new_text == "trivial"
    assert (edit.start_line, edit.start_column, edit.end_line, edit.end_column) == (
        4,
        3,
        4,
        8,
    )
