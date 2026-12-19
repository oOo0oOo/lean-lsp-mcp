"""lean_qed_search: the request it sends and how it reads QED's answers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lean_lsp_mcp import server
from lean_lsp_mcp.tools import search


def _ctx() -> SimpleNamespace:
    lifespan = SimpleNamespace(rate_limit={"qed": []})
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=lifespan))


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch):
    requests = []

    async def no_progress(*_args, **_kwargs):
        return None

    monkeypatch.setattr(server, "_safe_report_progress", no_progress)
    monkeypatch.delenv("LEAN_QED_URL", raising=False)

    def answer(body):
        async def fake(req, timeout):
            requests.append(req)
            return body

        monkeypatch.setattr(server, "_urlopen_json", fake)

    return requests, answer


@pytest.mark.asyncio
async def test_results_carry_the_statement_axioms_and_page(sent) -> None:
    requests, answer = sent
    answer(
        {
            "items": [
                {
                    "project": "mathlib",
                    "name": "Nat.exists_infinite_primes",
                    "status": "verified",
                    "statement": "theorem Nat.exists_infinite_primes (n : ℕ) : ∃ p, n ≤ p ∧ Nat.Prime p",
                    "module": "Mathlib.Data.Nat.Prime.Infinite",
                    "nonstandard_axioms": [],
                    "kernels_accepted": 6,
                    "kernels": 6,
                    "last_verified_at": "2026-12-19T12:00:00Z",
                    "url": "https://qedsquare.com/t/mathlib/Nat.exists_infinite_primes",
                    "extra": "ignored",
                }
            ],
            "matched": "every word",
        }
    )
    out = await search.qed_search(
        ctx=_ctx(), query="infinitely many primes", num_results=3
    )
    assert [r.name for r in out.items] == ["Nat.exists_infinite_primes"]
    assert out.items[0].status == "verified"
    assert out.matched == "every word"
    assert out.items[0].kernels_accepted == 6
    assert out.items[0].url.endswith("/t/mathlib/Nat.exists_infinite_primes")
    url = requests[0].full_url
    assert url.startswith("https://qedsquare.com/api/v1/theorems?")
    assert "q=infinitely+many+primes" in url and "limit=3" in url


@pytest.mark.asyncio
async def test_an_empty_answer_is_an_empty_list(sent) -> None:
    _, answer = sent
    answer({"items": []})
    out = await search.qed_search(ctx=_ctx(), query="Foo.bar", num_results=5)
    assert out.items == []


@pytest.mark.asyncio
async def test_errors_and_malformed_answers_are_reported(sent) -> None:
    _, answer = sent
    answer(
        {
            "error": {
                "code": "bad_query",
                "message": "The query is empty.",
                "next": "Send q.",
            }
        }
    )
    with pytest.raises(server.LeanToolError, match="QED: The query is empty."):
        await search.qed_search(ctx=_ctx(), query=" ", num_results=5)
    answer(["not", "an", "object"])
    with pytest.raises(server.LeanToolError, match="unexpected"):
        await search.qed_search(ctx=_ctx(), query="x", num_results=5)
    answer({"cursor": None})
    with pytest.raises(server.LeanToolError, match="no result list"):
        await search.qed_search(ctx=_ctx(), query="x", num_results=5)


@pytest.mark.asyncio
async def test_a_self_hosted_instance_is_used(
    sent, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests, answer = sent
    monkeypatch.setenv("LEAN_QED_URL", "http://localhost:8791/")
    answer({"items": []})
    await search.qed_search(ctx=_ctx(), query="x", num_results=1)
    assert requests[0].full_url.startswith("http://localhost:8791/api/v1/theorems?")
