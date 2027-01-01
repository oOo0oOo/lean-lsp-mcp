"""Exercise the registered tools over stdio against a local GigaLean fixture."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from lean_lsp_mcp import config, server
from tests.helpers.mcp_client import connect_stdio_client, result_text


@pytest.fixture
def api():
    calls = []
    replies = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            calls.append((url.path, parse_qs(url.query)))
            status, body = replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        try:
            yield (
                {config.GIGALEAN_URL_ENV: f"http://127.0.0.1:{httpd.server_port}/"},
                calls,
                replies,
            )
        finally:
            httpd.shutdown()
            thread.join()


async def test_search_and_read_pinned_header(api):
    env, calls, replies = api
    repo = "owner/project"
    source = {
        "repo": repo,
        "path": "A.lean",
        "url": "https://example.org/A.lean",
        "name": "A",
    }
    hit = dict(source, kind="theorem", type_sig=": True", decl_id="gld1.id")
    header = dict(
        source,
        decl_id="gld1.id",
        source_header="theorem A : True",
        pinned=True,
        head_sha="a" * 40,
        line=1,
    )
    replies.extend(
        [
            (200, {"hits": [hit, dict(hit, name="B")]}),
            (200, header),
            (
                200,
                {
                    "papers": [
                        {
                            "paper_id": "arXiv:2501.03234",
                            "repo": repo,
                            "file_count": 2,
                            "url": source["url"],
                        }
                    ]
                },
            ),
            (
                200,
                {
                    "results": [
                        {"repo": repo, "path": "A.lean", "blob_url": source["url"]}
                    ]
                },
            ),
            (200, {"hits": []}),
            (200, header),
        ]
    )
    async with connect_stdio_client(
        sys.executable, ["-m", "lean_lsp_mcp"], env=env
    ) as client:
        query = "∀ {n : Nat}, n < n + 1 & x=2"
        result = await client.call_tool(
            "lean_gigalean_type_search",
            {"query": query, "repo": repo, "num_results": 1},
        )
        assert result.structured_content == {"items": [hit]}
        result = await client.call_tool(
            "lean_gigalean_get_decl", {"decl_id": hit["decl_id"]}
        )
        assert result.structured_content == header
        paper = await client.call_tool(
            "lean_gigalean_search_papers", {"query": "2501.03234"}
        )
        assert paper.structured_content["items"][0]["paper_id"] == "arXiv:2501.03234"
        files = await client.call_tool(
            "lean_gigalean_search", {"query": "entropy", "domain": "analysis"}
        )
        assert files.structured_content["items"][0]["path"] == "A.lean"
        empty = await client.call_tool("lean_gigalean_type_search", {"query": "absent"})
        assert empty.structured_content == {"items": []}
        mismatch = await client.call_tool(
            "lean_gigalean_get_decl", {"decl_id": "other"}, expect_error=True
        )
        assert mismatch.is_error and "different declaration ID" in result_text(mismatch)
    assert calls[:4] == [
        (
            "/api/v1/typesearch",
            {
                "q": [query],
                "repo": [repo],
                "limit": ["1"],
                "include_upstream": ["false"],
                "prefer_mathlib": ["true"],
                "exclude_private": ["true"],
                "sorry_free": ["true"],
                "include_compiled": ["true"],
                "deduplicate": ["true"],
            },
        ),
        ("/api/v1/decl", {"decl_id": ["gld1.id"]}),
        ("/api/v1/papers", {"q": ["2501.03234"], "limit": ["5"]}),
        (
            "/api/v1/search",
            {
                "q": ["entropy"],
                "assistant": ["lean4"],
                "domain": ["analysis"],
                "sorry_free": ["true"],
                "limit": ["5"],
            },
        ),
    ]


async def test_rich_metadata_and_v13_filters(api):
    env, calls, replies = api
    rich_hit = {
        "name": "Cslib.DFA.accepts",
        "kind": "theorem",
        "type_sig": "(M : DFA α σ) : Prop",
        "elaborated_type": "∀ {α σ : Type}, DFA α σ → Prop",
        "repo": "leanprover/cslib",
        "path": "Cslib/Automata/DFA.lean",
        "url": "https://example.org/DFA.lean",
        "decl_id": "gld1.cslib",
        "is_cslib_core": True,
        "is_foundation_core": True,
        "sorry_free": True,
        "t0_verified": True,
        "assurance_level": "T0",
        "t0_receipt_url": "https://api.gigalean.org/api/v1/t0/receipt/abc",
        "duplicate_count": 2,
        "lean_toolchain": "leanprover/lean4:v4.37.1",
        "snapshot_id": "snap-42",
    }
    replies.extend(
        [
            (200, {"hits": [rich_hit]}),
            (
                200,
                {
                    "results": [
                        {
                            "repo": "leanprover/cslib",
                            "path": "Cslib/Automata/DFA.lean",
                            "blob_url": "https://example.org/DFA.lean",
                            "sorry_free": True,
                            "t0_verified": True,
                            "assurance_level": "T0",
                            "lean_toolchain": "leanprover/lean4:v4.37.1",
                        }
                    ]
                },
            ),
            (409, {"error": "stale_snapshot"}),
        ]
    )
    async with connect_stdio_client(
        sys.executable, ["-m", "lean_lsp_mcp"], env=env
    ) as client:
        res = await client.call_tool(
            "lean_gigalean_type_search",
            {
                "query": "DFA.accepts",
                "prefer_cslib": "true",
                "t0_only": True,
                "sorry_free": False,
                "include_compiled": False,
                "deduplicate": False,
                "lean_version": "4.37.1",
                "snapshot_id": "snap-42",
            },
        )
        assert res.structured_content == {"items": [rich_hit]}
        files = await client.call_tool(
            "lean_gigalean_search",
            {
                "query": "DFA",
                "t0_only": True,
                "sorry_free": False,
                "lean_version": "4.37.1",
            },
        )
        assert files.structured_content["items"][0]["t0_verified"] is True
        assert files.structured_content["items"][0]["assurance_level"] == "T0"
        stale = await client.call_tool(
            "lean_gigalean_type_search",
            {"query": "DFA", "snapshot_id": "old-snap"},
            expect_error=True,
        )
        assert stale.is_error and "Stale GigaLean snapshot" in result_text(stale)
    assert calls[0] == (
        "/api/v1/typesearch",
        {
            "q": ["DFA.accepts"],
            "include_upstream": ["false"],
            "prefer_mathlib": ["true"],
            "prefer_cslib": ["true"],
            "exclude_private": ["true"],
            "sorry_free": ["false"],
            "t0_only": ["true"],
            "include_compiled": ["false"],
            "deduplicate": ["false"],
            "lean_version": ["4.37.1"],
            "snapshot_id": ["snap-42"],
            "limit": ["5"],
        },
    )
    assert calls[1] == (
        "/api/v1/search",
        {
            "q": ["DFA"],
            "assistant": ["lean4"],
            "sorry_free": ["false"],
            "t0_only": ["true"],
            "lean_version": ["4.37.1"],
            "limit": ["5"],
        },
    )


async def test_failures_are_not_empty_results(api):
    env, calls, replies = api
    replies.extend(
        [
            (409, {"error": "stale_snapshot"}),
            (200, {"error": "index unavailable"}),
            (200, {"hits": [{"name": "missing source"}]}),
            (200, {"wrong_key": []}),
        ]
    )
    async with connect_stdio_client(
        sys.executable, ["-m", "lean_lsp_mcp"], env=env
    ) as client:
        stale = await client.call_tool(
            "lean_gigalean_get_decl", {"decl_id": "old"}, expect_error=True
        )
        assert stale.is_error and "lean_gigalean_type_search" in result_text(stale)
        for error in ["index unavailable", "Invalid GigaLean", "Missing or invalid"]:
            r = await client.call_tool(
                "lean_gigalean_type_search", {"query": "Nat"}, expect_error=True
            )
            assert r.is_error and error in result_text(r)
        for args in [{"query": " "}, {"query": "Nat", "num_results": 101}]:
            r = await client.call_tool("lean_gigalean_search", args, expect_error=True)
            assert r.is_error
    assert len(calls) == 4


async def test_disable_gigalean(monkeypatch):
    names = {
        t.name
        for t in await server.create_server().list_tools()
        if t.name.startswith("lean_gigalean_")
    }
    assert len(names) == 4
    monkeypatch.setenv(config.DISABLED_TOOLS_ENV, ",".join(names))
    assert names.isdisjoint(t.name for t in await server.create_server().list_tools())
