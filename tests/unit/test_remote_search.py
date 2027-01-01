"""Unit tests for remote search tool URL handling, rate-limit bypass, and payloads."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lean_lsp_mcp import config, server
from lean_lsp_mcp.loogle import loogle_remote
from lean_lsp_mcp.tools import search as search_tools
from lean_lsp_mcp.utils import LeanToolError


def _make_ctx(rate_limit: dict[str, list[int]] | None = None) -> SimpleNamespace:
    context = server.AppContext(
        lean_project_path=None,
        client=None,
        rate_limit=rate_limit
        or {
            "leansearch": [],
            "loogle": [],
            "leanfinder": [],
            "hammer_premise": [],
        },
        lean_search_available=True,
    )
    return SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context=context),
        report_progress=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_leanfinder_bypasses_rate_limit_for_custom_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = iter([100, 101, 102])
    monkeypatch.setattr("lean_lsp_mcp.tool_utils.time.time", lambda: next(times))
    monkeypatch.setenv(config.LEANFINDER_URL_ENV, "https://finder.example.com/search")
    monkeypatch.setattr(
        server,
        "_urlopen_json",
        AsyncMock(
            return_value={
                "results": [
                    {
                        "formal_name": "Nat.add_comm",
                        "informal_name": "add comm",
                        "kind": "theorem",
                        "type": "∀ n m, n + m = m + n",
                        "informal_description": "Addition commutes.",
                        "path": "Mathlib/Data/Nat/Basic",
                    }
                ]
            }
        ),
    )

    ctx = _make_ctx()
    result = await search_tools.leanfinder(ctx=ctx, query="add comm")
    assert len(result.items) == 1
    assert result.items[0].formal_name == "Nat.add_comm"
    assert ctx.request_context.lifespan_context.rate_limit["leanfinder"] == []


@pytest.mark.asyncio
async def test_leanfinder_handles_null_results_and_null_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(config.LEANFINDER_URL_ENV, "https://finder.example.com/search")
    monkeypatch.setattr(
        server,
        "_urlopen_json",
        AsyncMock(
            side_effect=[
                {"results": None},
                {
                    "results": [
                        {
                            "formal_name": "Nat.add_comm",
                            "informal_name": "add comm",
                            "kind": "theorem",
                            "type": "Nat",
                            "informal_description": "desc",
                            "path": None,
                        }
                    ]
                },
            ]
        ),
    )

    ctx = _make_ctx()
    empty = await search_tools.leanfinder(ctx=ctx, query="nothing")
    assert empty.items == []

    one = await search_tools.leanfinder(ctx=ctx, query="add")
    assert len(one.items) == 1
    assert one.items[0].path == ""


@pytest.mark.asyncio
async def test_leanfinder_rejects_non_dict_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(config.LEANFINDER_URL_ENV, "https://finder.example.com/search")
    monkeypatch.setattr(server, "_urlopen_json", AsyncMock(return_value=["unexpected"]))

    with pytest.raises(LeanToolError, match="Unexpected response"):
        await search_tools.leanfinder(ctx=_make_ctx(), query="add")


@pytest.mark.asyncio
async def test_leansearch_surfaces_error_object_and_malformed_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        server,
        "_urlopen_json",
        AsyncMock(side_effect=[{"error": "backend overloaded"}, {"bad": "shape"}]),
    )

    with pytest.raises(LeanToolError, match="backend overloaded"):
        await search_tools.leansearch(ctx=_make_ctx(), query="even")

    with pytest.raises(LeanToolError, match="Unexpected response"):
        await search_tools.leansearch(ctx=_make_ctx(), query="even")


@pytest.mark.asyncio
async def test_hammer_premise_strips_trailing_slash_and_validates_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from leanclient.aio import GoalResult

    monkeypatch.setenv(config.HAMMER_URL_ENV, "http://localhost:8000/")

    class _FakeClient:
        async def reload_from_disk(self, _path: str, wait: bool = False):
            return None

        async def goal(self, _path: str, _line: int, _col: int):
            return GoalResult(status="goals", goals=["⊢ True"])

    async def fake_setup(_ctx, _path, **_kwargs):
        return "Foo.lean"

    monkeypatch.setattr(search_tools, "require_client_for_file", fake_setup)

    seen_urls: list[str] = []

    async def fake_urlopen(req, timeout):
        seen_urls.append(req.full_url)
        if len(seen_urls) == 1:
            return [{"name": "Nat.trivial"}]
        if len(seen_urls) == 2:
            return {"error": "invalid goal state"}
        return {"not": "a list"}

    monkeypatch.setattr(server, "_urlopen_json", fake_urlopen)

    ctx = _make_ctx()
    ctx.request_context.lifespan_context.client = _FakeClient()

    ok = await search_tools.hammer_premise(
        ctx=ctx, file_path="Foo.lean", line=1, column=1
    )
    assert [p.name for p in ok.items] == ["Nat.trivial"]
    assert seen_urls == ["http://localhost:8000/retrieve"]

    with pytest.raises(LeanToolError, match="invalid goal state"):
        await search_tools.hammer_premise(
            ctx=ctx, file_path="Foo.lean", line=1, column=1
        )

    with pytest.raises(LeanToolError, match="Unexpected response"):
        await search_tools.hammer_premise(
            ctx=ctx, file_path="Foo.lean", line=1, column=1
        )


def test_loogle_remote_strips_trailing_slash_from_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(config.LOOGLE_URL_ENV, "https://loogle.example.com/")
    monkeypatch.delenv(config.LOOGLE_LOCAL_ONLY_ENV, raising=False)
    seen_urls: list[str] = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self) -> bytes:
            return b'{"hits": [{"name": "Nat.add", "type": "Nat", "module": "Init"}]}'

    def fake_urlopen(req, timeout=10, context=None):
        seen_urls.append(req.full_url)
        return _Resp()

    monkeypatch.setattr("lean_lsp_mcp.loogle.urllib.request.urlopen", fake_urlopen)
    results = loogle_remote("Nat.add", 1)
    assert isinstance(results, list) and len(results) == 1
    assert seen_urls == ["https://loogle.example.com/json?q=Nat.add"]
