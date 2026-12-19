"""Search tools: local ripgrep search plus the remote search backends."""

from __future__ import annotations

import asyncio
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Annotated, Literal

import orjson
from mcp.types import ToolAnnotations
from pydantic import Field

from lean_lsp_mcp import config, server
from lean_lsp_mcp.client_utils import (
    bind_lean_project_path,
    build_lean_path_policy,
    get_client,
    open_synced,
    require_client_for_file,
    running_shared_client,
)
from lean_lsp_mcp.file_utils import LeanPathPolicy
from lean_lsp_mcp.loogle import LoogleQueryError, loogle_remote
from lean_lsp_mcp.search_utils import (
    merge_local_search_matches,
    workspace_symbol_matches,
)
from lean_lsp_mcp.models import (
    IndexStatus,
    LeanFinderResult,
    LeanFinderResults,
    QedResults,
    QedTheorem,
    LeanSearchResult,
    LeanSearchResults,
    LocalSearchResult,
    LocalSearchResults,
    LoogleResult,
    LoogleResults,
    PremiseResult,
    PremiseResults,
)
from lean_lsp_mcp.tool_registry import tool
from lean_lsp_mcp.utils import LeanToolError


class LocalSearchError(LeanToolError):
    pass


async def _with_index_matches(
    source_matches: list[dict[str, str]],
    query: str,
    limit: int,
    policy: LeanPathPolicy,
) -> tuple[list[dict[str, str]], IndexStatus]:
    """Add declarations that exist in the symbol index but not in source text.

    Ripgrep can only match declarations someone wrote. Mathlib derives a large
    part of its API from attributes: ``@[to_additive]`` alone accounts for
    roughly sixteen thousand declarations, and ``@[simps]``, ``@[to_dual]`` and
    ``@[mk_iff]`` add thousands more. Those names never appear as source text,
    so a source-only search reports them as absent, which reads as "this lemma
    does not exist" rather than "this search cannot see it".

    The returned status is what lets a caller tell those two apart: only
    ``consulted`` makes an empty result mean the declaration is absent.
    """
    client = running_shared_client(policy.project_root)
    if client is None:
        # Starting a language server costs a full ``lake serve`` boot, and a
        # search is not the right moment to pay it.
        return source_matches, IndexStatus.unavailable

    try:
        # wait_for_index=0: report what the index has now rather than stalling
        # a search behind index loading.
        symbols, index_ready = await client.workspace_symbol(
            query, max_results=limit, wait_for_index=0.0, timeout=2.0
        )
    except Exception as exc:  # a search must survive a symbol query failure
        server.logger.warning(f"workspace/symbol lookup failed: {exc}")
        return source_matches, IndexStatus.error

    return (
        merge_local_search_matches(
            source_matches,
            workspace_symbol_matches(symbols, policy, query),
            query,
            limit,
        ),
        # The server reports whether the index finished loading. Claiming
        # "consulted" without it would promise a completeness nobody checked.
        IndexStatus.consulted if index_ready else IndexStatus.warming,
    )


@tool(
    "lean_local_search",
    annotations=ToolAnnotations(
        title="Local Search",
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def local_search(
    ctx: server.ToolContext,
    query: Annotated[str, Field(description="Declaration name or prefix")],
    limit: Annotated[int, Field(description="Max matches", ge=1)] = 10,
    project_root: Annotated[
        str | None, Field(description="Project root (inferred if omitted)")
    ] = None,
) -> LocalSearchResults:
    """Fast local search to verify declarations exist. Use BEFORE trying a lemma name."""
    if not server._RG_AVAILABLE:
        raise LocalSearchError(server._RG_MESSAGE)

    lifespan = ctx.request_context.lifespan_context
    stored_root = lifespan.lean_project_path

    if project_root:
        try:
            root_path = Path(project_root).expanduser()
            if not root_path.is_absolute() and stored_root is not None:
                root_path = stored_root / root_path
            previous_root = stored_root
            resolved_root = bind_lean_project_path(ctx, root_path)
            if previous_root is not None and previous_root != resolved_root:
                await server._close_repl_for_project_switch(lifespan)
        except (OSError, ValueError) as exc:
            raise LocalSearchError(f"Invalid project root '{project_root}': {exc}")
    else:
        resolved_root = stored_root

    if resolved_root is None:
        raise LocalSearchError(
            "Lean project path not set. Call a file-based tool first."
        )

    try:
        policy = build_lean_path_policy(resolved_root)
        normalized_query = query.strip()
        raw_results = await asyncio.to_thread(
            server.lean_local_search,
            query=normalized_query,
            limit=limit,
            project_root=policy.project_root,
            path_policy=policy,
        )
        raw_results, index_status = await _with_index_matches(
            raw_results, normalized_query, limit, policy
        )
        results = [
            LocalSearchResult(name=r["name"], kind=r["kind"], file=r["file"])
            for r in raw_results
        ]
        sources_searched: list[Literal["source_text", "symbol_index"]] = ["source_text"]
        if index_status in {IndexStatus.consulted, IndexStatus.warming}:
            sources_searched.append("symbol_index")
        return LocalSearchResults(
            items=results,
            sources_searched=sources_searched,
            index=index_status,
        )
    except RuntimeError as exc:
        raise LocalSearchError(f"Search failed: {exc}")


@tool(
    "lean_leansearch",
    annotations=ToolAnnotations(
        title="LeanSearch",
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
# leansearch.net raised capacity to ~40 req/s (per-IP ~120 req/min) and asked
# us to lift our previously very conservative 3 req/30s. This client-side
# throttle mainly guards against runaway loops; the server enforces its own
# per-IP limit, which the maintainers adjust dynamically as capacity allows.
@server.rate_limited("leansearch", *config.RATE_LIMITS["leansearch"])
async def leansearch(
    ctx: server.ToolContext,
    query: Annotated[str, Field(description="Natural language or Lean term query")],
    num_results: Annotated[int, Field(description="Max results", ge=1)] = 5,
) -> LeanSearchResults:
    """Search Mathlib via leansearch.net using natural language.

    Examples: "sum of two even numbers is even", "Cauchy-Schwarz inequality",
    "{f : A → B} (hf : Injective f) : ∃ g, LeftInverse g f"
    """
    headers = {"User-Agent": config.user_agent(), "Content-Type": "application/json"}
    payload = orjson.dumps({"num_results": str(num_results), "query": [query]})

    req = urllib.request.Request(
        "https://leansearch.net/search",
        data=payload,
        headers=headers,
        method="POST",
    )

    await server._safe_report_progress(
        ctx, progress=1, total=10, message="Awaiting response from leansearch.net"
    )
    results = await server._urlopen_json(req, timeout=10)

    if not results or not results[0]:
        return LeanSearchResults(items=[])

    raw_results = [r["result"] for r in results[0][:num_results]]
    items = [
        LeanSearchResult(
            name=".".join(r["name"]),
            module_name=".".join(r["module_name"]),
            kind=r.get("kind"),
            type=r.get("type"),
        )
        for r in raw_results
    ]
    return LeanSearchResults(items=items)


@tool(
    "lean_loogle",
    annotations=ToolAnnotations(
        title="Loogle",
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
async def loogle(
    ctx: server.ToolContext,
    query: Annotated[
        str, Field(description="Type pattern, constant, or name substring")
    ],
    num_results: Annotated[int, Field(description="Max results", ge=1)] = 8,
) -> LoogleResults:
    """Search Mathlib by type signature via loogle.lean-lang.org.

    Examples: `Real.sin`, `"comm"`, `(?a → ?b) → List ?a → List ?b`,
    `_ * (_ ^ _)`, `|- _ < _ → _ + 1 < _ + 1`
    """
    app_ctx = ctx.request_context.lifespan_context

    # Try local loogle first if available (no rate limiting)
    if app_ctx.loogle_local_available and app_ctx.loogle_manager:
        # Restart under the new project's toolchain and Lake environment.
        if app_ctx.lean_project_path != app_ctx.loogle_manager.project_path:
            if app_ctx.loogle_manager.set_project_path(app_ctx.lean_project_path):
                # Restart to pick up the new toolchain and Lake environment.
                await app_ctx.loogle_manager.stop()
        try:
            results = await app_ctx.loogle_manager.query(query, num_results)
            if not results:
                return LoogleResults(items=[])
            items = [
                LoogleResult(
                    name=r.get("name", ""),
                    type=r.get("type", ""),
                    module=r.get("module", ""),
                )
                for r in results
            ]
            return LoogleResults(items=items)
        except LoogleQueryError as e:
            # The query itself is malformed — remote would reject it too.
            raise server.LeanToolError(str(e)) from e
        except Exception as e:
            server.logger.warning(f"Local loogle failed: {e}, falling back to remote")

    # Fall back to remote. Rate limit only the default public instance; a
    # custom LOOGLE_URL (self-hosted backend) is not rate limited.
    if not server._custom_backend("LOOGLE_URL", config.DEFAULT_LOOGLE_URL):
        max_requests, per_seconds = config.RATE_LIMITS["loogle"]
        rate_limit = app_ctx.rate_limit["loogle"]
        now = int(time.time())
        rate_limit[:] = [t for t in rate_limit if now - t < per_seconds]
        if len(rate_limit) >= max_requests:
            raise server.LeanToolError(
                f"Rate limit exceeded: {max_requests} requests per {per_seconds}s. "
                "Use --loogle-local to avoid limits."
            )
        rate_limit.append(now)

    await server._safe_report_progress(
        ctx,
        progress=1,
        total=10,
        message="Awaiting response from loogle.lean-lang.org",
    )
    result = await asyncio.to_thread(loogle_remote, query, num_results)
    if isinstance(result, str):
        raise server.LeanToolError(result)  # Error message from remote
    return LoogleResults(items=result)


@tool(
    "lean_leanfinder",
    annotations=ToolAnnotations(
        title="Lean Finder",
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
@server.rate_limited("leanfinder", *config.RATE_LIMITS["leanfinder"])
async def leanfinder(
    ctx: server.ToolContext,
    query: Annotated[str, Field(description="Mathematical concept or proof state")],
    num_results: Annotated[int, Field(description="Max results", ge=1)] = 5,
    version: Annotated[
        Literal["v4.19.0", "v4.24.0", "v4.28.0"],
        Field(description="Mathlib version index to search"),
    ] = "v4.28.0",
) -> LeanFinderResults:
    """Semantic search by mathematical meaning via Lean Finder.

    Examples: "commutativity of addition on natural numbers",
    "I have h : n < m and need n + 1 < m + 1", proof state text.

    The `version` argument selects which mathlib snapshot to query
    (v4.19.0, v4.24.0, or v4.28.0). Default: v4.28.0.
    """
    headers = {"User-Agent": config.user_agent(), "Content-Type": "application/json"}
    request_url = config.leanfinder_url()
    payload = orjson.dumps(
        {"inputs": query, "top_k": int(num_results), "version": version}
    )
    req = urllib.request.Request(
        request_url, data=payload, headers=headers, method="POST"
    )

    await server._safe_report_progress(
        ctx,
        progress=1,
        total=10,
        message="Awaiting response from Lean Finder",
    )
    data = await server._urlopen_json(req, timeout=10)
    if isinstance(data, dict) and "error" in data:
        raise server.LeanToolError(str(data["error"]))

    results: list[LeanFinderResult] = []
    for r in data.get("results", []):
        results.append(
            LeanFinderResult(
                formal_name=r.get("formal_name", ""),
                informal_name=r.get("informal_name", ""),
                kind=r.get("kind", ""),
                type=r.get("type", ""),
                informal_description=r.get("informal_description", ""),
                path=r.get("path", "").replace("/", "."),
            )
        )

    return LeanFinderResults(items=results)


@tool(
    "lean_hammer_premise",
    annotations=ToolAnnotations(
        title="Hammer Premises",
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
@server.rate_limited(
    "hammer_premise",
    *config.RATE_LIMITS["hammer_premise"],
    bypass=lambda: server._custom_backend("LEAN_HAMMER_URL", config.DEFAULT_HAMMER_URL),
)
async def hammer_premise(
    ctx: server.ToolContext,
    file_path: Annotated[
        str, Field(description="Absolute or project-root-relative path to Lean file")
    ],
    line: Annotated[int, Field(description="Line number (1-indexed)", ge=1)],
    column: Annotated[int, Field(description="Column number (1-indexed)", ge=1)],
    num_results: Annotated[int, Field(description="Max results", ge=1)] = 32,
) -> PremiseResults:
    """Get premise suggestions for automation tactics at a goal position.

    Returns lemma names to try with `simp only [...]`, `aesop`, or as hints.
    """
    rel_path = await require_client_for_file(ctx, file_path)

    client = get_client(ctx)
    await open_synced(ctx, rel_path)
    goal = await client.goal(rel_path, line - 1, column - 1)

    if goal.status != "goals":
        raise server.LeanToolError(
            f"No goals found at line {line}, column {column} "
            f"(status: {goal.status}). Try a different position."
        )

    data = {
        "state": goal.goals[0],
        "new_premises": [],
        "k": num_results,
    }

    url = config.hammer_url()
    req = urllib.request.Request(
        url + "/retrieve",
        headers={
            "User-Agent": config.user_agent(),
            "Content-Type": "application/json",
        },
        method="POST",
        data=orjson.dumps(data),
    )

    await server._safe_report_progress(
        ctx, progress=1, total=10, message=f"Awaiting response from {url}"
    )
    results = await server._urlopen_json(req, timeout=10)

    items = [PremiseResult(name=r["name"]) for r in results]
    return PremiseResults(items=items)


@tool(
    "lean_qed_search",
    annotations=ToolAnnotations(
        title="QED Search",
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
@server.rate_limited(
    "qed",
    *config.RATE_LIMITS["qed"],
    bypass=lambda: config.is_custom_backend(config.QED_URL_ENV, config.DEFAULT_QED_URL),
)
async def qed_search(
    ctx: server.ToolContext,
    query: Annotated[
        str,
        Field(description="Lean name, words, or a Lean statement or part of one"),
    ],
    num_results: Annotated[int, Field(description="Max results", ge=1, le=50)] = 5,
) -> QedResults:
    """Search theorems QED verified across published Lean projects, beyond mathlib.

    QED builds each project, replays every declaration in several Lean kernels and
    checks its axioms. Each result has the exact statement, its non-standard axioms
    and the page with the evidence. Use it to learn whether a statement is already
    proved elsewhere before proving it, then check what applies locally.

    Examples: "Nat.exists_infinite_primes", "infinitely many primes",
    "∀ n : ℕ, ∃ p, n ≤ p ∧ Nat.Prime p".
    """
    params = urllib.parse.urlencode({"q": query, "limit": int(num_results)})
    req = urllib.request.Request(
        f"{config.qed_url()}/api/v1/theorems?{params}",
        headers={"User-Agent": config.user_agent(), "Accept": "application/json"},
        method="GET",
    )
    await server._safe_report_progress(
        ctx, progress=1, total=10, message="Awaiting response from QED"
    )
    data = await server._urlopen_json(req, timeout=10)
    if not isinstance(data, dict):
        raise server.LeanToolError("QED returned an unexpected response.")
    if "error" in data:
        err = data["error"]
        message = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        raise server.LeanToolError(f"QED: {message}")
    items = data.get("items")
    if not isinstance(items, list):
        raise server.LeanToolError("QED returned no result list.")

    results: list[QedTheorem] = []
    for r in items[: int(num_results)]:
        if not isinstance(r, dict):
            continue
        results.append(
            QedTheorem(
                name=r.get("name", ""),
                project=r.get("project", ""),
                status=r.get("status", ""),
                statement=r.get("statement", ""),
                module=r.get("module"),
                nonstandard_axioms=list(r.get("nonstandard_axioms") or []),
                kernels_accepted=r.get("kernels_accepted"),
                kernels=r.get("kernels"),
                last_verified_at=r.get("last_verified_at"),
                url=r.get("url", ""),
            )
        )
    matched = data.get("matched")
    return QedResults(
        items=results, matched=matched if isinstance(matched, str) else None
    )
