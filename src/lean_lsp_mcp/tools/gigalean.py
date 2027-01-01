"""Read-only searches across public repositories indexed by GigaLean."""

import urllib.error
import urllib.parse
import urllib.request
from typing import Annotated, Literal, TypeVar

from mcp.types import ToolAnnotations
from pydantic import Field, ValidationError

from lean_lsp_mcp import config, server
from lean_lsp_mcp.models import (
    GigaLeanDeclaration,
    GigaLeanFiles,
    GigaLeanPapers,
    GigaLeanTypes,
    ToolOutputModel,
)
from lean_lsp_mcp.tool_registry import tool
from lean_lsp_mcp.utils import LeanToolError


def _annotations(title: str) -> ToolAnnotations:
    return ToolAnnotations(
        title=title, read_only_hint=True, idempotent_hint=True, open_world_hint=True
    )


def _bool_param(value: bool) -> str:
    return "true" if value else "false"


_limited = server.rate_limited(
    "gigalean",
    *config.RATE_LIMITS["gigalean"],
    bypass=lambda: config.is_custom_backend(
        config.GIGALEAN_URL_ENV, config.DEFAULT_GIGALEAN_URL
    ),
)
_Limit = Annotated[int, Field(description="Max results", ge=1, le=100)]
_Repo = Annotated[str, Field(description="Restrict to owner/repository")]
_Domain = Annotated[str, Field(description="Restrict to a GigaLean domain slug")]
_LeanVersion = Annotated[
    str, Field(description="Optional Lean toolchain version filter, e.g. 4.37.1")
]
_Result = TypeVar("_Result", bound=ToolOutputModel)


async def _request(
    ctx: server.ToolContext,
    endpoint: str,
    model: type[_Result],
    *,
    result_key: str = "",
    **params: str | int,
) -> _Result:
    if not str(params.get("q", params.get("decl_id", ""))).strip():
        raise LeanToolError("Provide a nonempty GigaLean query or declaration ID.")
    query = urllib.parse.urlencode({k: v for k, v in params.items() if v != ""})
    req = urllib.request.Request(
        f"{config.gigalean_url()}/api/v1/{endpoint}?{query}",
        headers={"User-Agent": config.user_agent(), "Accept": "application/json"},
    )
    await server._safe_report_progress(
        ctx, progress=1, total=2, message="Waiting for GigaLean"
    )
    try:
        data = await server._urlopen_json(
            req, timeout=120 if endpoint == "typesearch" else 20
        )
    except LeanToolError as exc:
        cause = exc.__cause__
        if (
            endpoint in {"decl", "typesearch"}
            and isinstance(cause, urllib.error.HTTPError)
            and cause.code == 409
        ):
            raise LeanToolError(
                "Stale GigaLean snapshot. Run lean_gigalean_type_search again."
            ) from exc
        raise
    if isinstance(data, dict) and ("error" in data or data.get("ok") is False):
        raise LeanToolError(
            f"GigaLean {endpoint} failed: {data.get('error', 'unknown error')}"
        )
    try:
        if result_key:
            items = data.get(result_key) if isinstance(data, dict) else None
            if not isinstance(items, list):
                raise LeanToolError(f"Missing or invalid GigaLean {result_key} list.")
            data = {"items": items[: int(params["limit"])]}
        result = model.model_validate(data)
    except ValidationError as exc:
        raise LeanToolError(f"Invalid GigaLean {endpoint} response.") from exc
    return result


@tool("lean_gigalean_search", annotations=_annotations("GigaLean files"))
@_limited
async def gigalean_search(
    ctx: server.ToolContext,
    query: str,
    repo: _Repo = "",
    domain: _Domain = "",
    sorry_free: Annotated[
        bool,
        Field(description="Exclude files containing indexed sorry/admit/sorryAx"),
    ] = True,
    t0_only: Annotated[
        bool,
        Field(description="Restrict to T0 kernel-verified files with cone receipts"),
    ] = False,
    lean_version: _LeanVersion = "",
    num_results: _Limit = 5,
) -> GigaLeanFiles:
    """Search public Lean files by keyword, e.g. entropy. Returns repository paths and source links."""
    return await _request(
        ctx,
        "search",
        GigaLeanFiles,
        result_key="results",
        q=query,
        assistant="lean4",
        repo=repo,
        domain=domain,
        sorry_free=_bool_param(sorry_free),
        t0_only="true" if t0_only else "",
        lean_version=lean_version,
        limit=num_results,
    )


@tool("lean_gigalean_search_papers", annotations=_annotations("GigaLean papers"))
@_limited
async def gigalean_search_papers(
    ctx: server.ToolContext,
    query: str,
    domain: _Domain = "",
    num_results: _Limit = 5,
) -> GigaLeanPapers:
    """Find public formalizations by arXiv ID, paper slug or topic, e.g. 2501.03234."""
    return await _request(
        ctx,
        "papers",
        GigaLeanPapers,
        result_key="papers",
        q=query,
        domain=domain,
        limit=num_results,
    )


@tool("lean_gigalean_type_search", annotations=_annotations("GigaLean type search"))
@_limited
async def gigalean_type_search(
    ctx: server.ToolContext,
    query: str,
    repo: _Repo = "",
    domain: _Domain = "",
    prefer_mathlib: Annotated[
        bool,
        Field(
            description="Prioritize directly importable Mathlib and Lean core declarations"
        ),
    ] = True,
    prefer_cslib: Annotated[
        Literal["auto", "true", "false"],
        Field(
            description="Boost leanprover/cslib into the foundation core stack (auto, true, or false)"
        ),
    ] = "auto",
    exclude_private: Annotated[
        bool, Field(description="Exclude private declarations")
    ] = True,
    sorry_free: Annotated[
        bool,
        Field(description="Exclude declarations containing sorry/admit/sorryAx"),
    ] = True,
    t0_only: Annotated[
        bool,
        Field(description="Restrict to T0 kernel-verified declarations"),
    ] = False,
    include_compiled: Annotated[
        bool,
        Field(description="Include compiled .olean elaborated types when indexed"),
    ] = True,
    deduplicate: Annotated[
        bool,
        Field(description="Collapse duplicate cross-repository declaration copies"),
    ] = True,
    lean_version: _LeanVersion = "",
    snapshot_id: Annotated[
        str,
        Field(
            description="Optional atomic snapshot ID to enforce snapshot consistency"
        ),
    ] = "",
    num_results: _Limit = 5,
) -> GigaLeanTypes:
    """Search public Lean declarations by name, type or conclusion (e.g. Nat.add_comm, |- _ + _ = _).
    Defaults to sorry-free, non-private, Mathlib/foundation-prioritized, deduplicated results with
    compiled .olean types. Pass a returned decl_id to lean_gigalean_get_decl. Matches may be unavailable locally.
    """
    return await _request(
        ctx,
        "typesearch",
        GigaLeanTypes,
        result_key="hits",
        q=query,
        include_upstream="false",
        repo=repo,
        domain=domain,
        prefer_mathlib=_bool_param(prefer_mathlib),
        prefer_cslib="" if prefer_cslib == "auto" else prefer_cslib,
        exclude_private=_bool_param(exclude_private),
        sorry_free=_bool_param(sorry_free),
        t0_only="true" if t0_only else "",
        include_compiled=_bool_param(include_compiled),
        deduplicate=_bool_param(deduplicate),
        lean_version=lean_version,
        snapshot_id=snapshot_id,
        limit=num_results,
    )


@tool("lean_gigalean_get_decl", annotations=_annotations("GigaLean declaration"))
@_limited
async def gigalean_get_decl(
    ctx: server.ToolContext,
    decl_id: Annotated[
        str,
        Field(description="Exact ID from lean_gigalean_type_search", max_length=4096),
    ],
) -> GigaLeanDeclaration:
    """Read a revision-pinned source header. Check the statement and axioms locally before reuse."""
    result = await _request(ctx, "decl", GigaLeanDeclaration, decl_id=decl_id)
    if result.decl_id != decl_id:
        raise LeanToolError("GigaLean returned a different declaration ID.")
    return result
