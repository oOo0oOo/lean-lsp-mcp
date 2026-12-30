"""Unit tests for lean_build."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from lean_lsp_mcp.models import BuildResult
from lean_lsp_mcp.server import BuildCoordinator, lsp_build


class _FailingClient:
    def __init__(self) -> None:
        self.close_calls = 0

    async def close(self) -> None:
        self.close_calls += 1
        raise PermissionError("operation not permitted")


def _make_project(root):
    root.mkdir()
    (root / "lean-toolchain").write_text("leanprover/lean4:v4.24.0\n")
    (root / "lakefile.toml").write_text('name = "test"\n')
    return root


@pytest.fixture
def build_mocks(tmp_path):
    """Shared mocks for lsp_build tests."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "lean-toolchain").write_text("leanprover/lean4:v4.24.0\n")
    (project / "lakefile.toml").write_text('name = "test"\n')

    ctx = MagicMock()
    ctx.request_context.lifespan_context.lean_project_path = project
    ctx.request_context.lifespan_context.client = None
    ctx.request_context.lifespan_context.build_coordinator = None
    ctx.info = AsyncMock()
    ctx.debug = AsyncMock()
    ctx.report_progress = AsyncMock()

    # Simple process for cache (no stdout needed)
    cache_proc = MagicMock()
    cache_proc.wait = AsyncMock()
    cache_proc.stdout.read = AsyncMock(return_value=b"")

    # Build process with stdout
    build_proc = MagicMock()
    build_proc.returncode = 0
    build_proc.wait = AsyncMock()

    return project, ctx, cache_proc, build_proc


@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.parametrize("switch_project", [False, True])
async def test_share_only_follows_builds_of_same_project(
    build_mocks, tmp_path, switch_project
):
    project, ctx, _, _ = build_mocks
    lifespan = ctx.request_context.lifespan_context
    lifespan.build_coordinator = BuildCoordinator("share")
    lifespan.project_switching_allowed = True
    lifespan.repl = None
    target = _make_project(tmp_path / "other") if switch_project else project
    started = asyncio.Event()

    async def build(ctx, root, *args):
        if not started.is_set():
            assert root == project
            started.set()
            await asyncio.Event().wait()
        return BuildResult(success=True, output=root.name)

    with patch("lean_lsp_mcp.server._run_build", side_effect=build):
        first = asyncio.create_task(lsp_build(ctx))
        await started.wait()
        started.clear()
        second = asyncio.create_task(lsp_build(ctx, str(project / ".." / project.name)))
        await started.wait()
        one, two, latest = await asyncio.gather(
            first, second, lsp_build(ctx, str(target))
        )

    assert latest.success and latest.output == target.name
    for result in (one, two):
        if switch_project:
            assert not result.success and not result.output
            assert result.errors == ["Build superseded by newer request."]
        else:
            assert result == latest


def make_read(output: bytes):
    """Create async read that streams output in requested chunk sizes."""
    remaining = output

    async def read(size: int):
        nonlocal remaining
        if not remaining:
            return b""

        chunk = remaining[:size]
        remaining = remaining[size:]
        return chunk

    return read


@pytest.fixture
def patch_build():
    """Context manager to patch all build dependencies."""
    client_cls = MagicMock()
    client_cls.return_value.start = AsyncMock()
    with (
        patch("lean_lsp_mcp.build_utils.asyncio.create_subprocess_exec") as mock_exec,
        patch("lean_lsp_mcp.build_utils.AsyncLeanLSPClient", client_cls),
    ):
        yield mock_exec


@pytest.mark.asyncio
async def test_progress_parsing(build_mocks, patch_build, tmp_path):
    """Progress markers [n/m] are parsed and reported."""
    project, ctx, _cache_proc, build_proc = build_mocks
    progress_calls = []
    ctx.report_progress = AsyncMock(
        side_effect=lambda progress, total, message: progress_calls.append(
            (progress, total, message)
        )
    )

    build_proc.stdout.read = make_read(
        b"[0/8] Ran job\n[1/8] Built A\n[2/10] Built B\n"
    )
    patch_build.side_effect = [build_proc]

    await lsp_build(ctx, lean_project_path=str(project))

    # Check build progress calls (exclude setup phases)
    build_progress = [
        (p, t) for p, t, m in progress_calls if "Built" in m or "Ran" in m
    ]
    assert build_progress == [(0, 8), (1, 8), (2, 10)]


@pytest.mark.asyncio
async def test_filters_trace_lines(build_mocks, patch_build, tmp_path):
    """Verbose trace: and LEAN_PATH= lines are filtered from output."""
    project, ctx, _cache_proc, build_proc = build_mocks
    build_proc.stdout.read = make_read(
        b"[0/2] Built A\ntrace: .> LEAN_PATH=/x lean cmd\n[1/2] Built B\n"
    )
    patch_build.side_effect = [build_proc]

    result = await lsp_build(ctx, lean_project_path=str(project), output_lines=100)

    assert "trace:" not in result.output
    assert "LEAN_PATH" not in result.output
    assert "Built" in result.output


@pytest.mark.asyncio
async def test_output_truncation(build_mocks, patch_build, tmp_path):
    """output_lines parameter truncates to last N lines."""
    project, ctx, _cache_proc, build_proc = build_mocks
    lines = b"\n".join(f"[{i}/50] Built M{i}".encode() for i in range(50))
    build_proc.stdout.read = make_read(lines + b"\nDone\n")
    patch_build.side_effect = [build_proc]

    result = await lsp_build(ctx, lean_project_path=str(project), output_lines=5)

    # Should only have last 5 lines
    assert len(result.output.strip().split("\n")) <= 5


@pytest.mark.asyncio
async def test_output_lines_zero(build_mocks, patch_build, tmp_path):
    """output_lines=0 returns empty output."""
    project, ctx, _cache_proc, build_proc = build_mocks
    build_proc.stdout.read = make_read(b"[0/1] Built\nDone\n")
    patch_build.side_effect = [build_proc]

    result = await lsp_build(ctx, lean_project_path=str(project), output_lines=0)

    assert result.output == ""
    assert result.success


@pytest.mark.asyncio
async def test_default_build_skips_cache_fetch(build_mocks, patch_build, tmp_path):
    """Default build runs lake build without fetching caches."""
    project, ctx, _cache_proc, build_proc = build_mocks
    build_proc.stdout.read = make_read(b"Done\n")
    patch_build.side_effect = [build_proc]

    result = await lsp_build(ctx, lean_project_path=str(project), output_lines=100)

    assert result.success
    assert patch_build.await_count == 1
    assert patch_build.await_args.args[:2] == ("lake", "build")


@pytest.mark.asyncio
async def test_reports_cache_progress(build_mocks, patch_build, tmp_path):
    """Cache fetch is reported via progress."""
    project, ctx, cache_proc, build_proc = build_mocks
    progress_calls = []
    ctx.report_progress = AsyncMock(
        side_effect=lambda progress, total, message: progress_calls.append(
            (progress, total, message)
        )
    )
    build_proc.stdout.read = make_read(b"Done\n")
    patch_build.side_effect = [cache_proc, build_proc]

    await lsp_build(
        ctx, lean_project_path=str(project), fetch_cache=True, output_lines=100
    )

    # Should have reported cache fetch progress
    assert any("cache" in m.lower() for p, t, m in progress_calls)
    assert patch_build.await_args_list[0].args[:4] == (
        "lake",
        "exe",
        "cache",
        "get",
    )


@pytest.mark.asyncio
async def test_setup_subprocesses_pipe_output(build_mocks, patch_build, tmp_path):
    """Setup subprocesses must not inherit stdio."""
    project, ctx, cache_proc, build_proc = build_mocks
    clean_proc = MagicMock()
    clean_proc.wait = AsyncMock()
    clean_proc.stdout.read = AsyncMock(return_value=b"")
    build_proc.stdout.read = make_read(b"Done\n")
    patch_build.side_effect = [clean_proc, cache_proc, build_proc]

    await lsp_build(
        ctx,
        lean_project_path=str(project),
        clean=True,
        fetch_cache=True,
        output_lines=100,
    )

    clean_call = patch_build.await_args_list[0]
    cache_call = patch_build.await_args_list[1]
    assert clean_call.kwargs["stdout"] == asyncio.subprocess.PIPE
    assert clean_call.kwargs["stderr"] == asyncio.subprocess.STDOUT
    assert cache_call.kwargs["stdout"] == asyncio.subprocess.PIPE
    assert cache_call.kwargs["stderr"] == asyncio.subprocess.STDOUT


@pytest.mark.asyncio
async def test_handles_long_verbose_line(build_mocks, patch_build, tmp_path):
    """Long verbose lines do not overflow the stream reader limit."""
    project, ctx, _cache_proc, build_proc = build_mocks
    long_trace = b"trace: " + (b"x" * (70 * 1024)) + b"\n[1/2] Built A\nDone\n"
    build_proc.stdout.read = make_read(long_trace)
    patch_build.side_effect = [build_proc]

    result = await lsp_build(ctx, lean_project_path=str(project), output_lines=100)

    assert result.success
    assert "trace:" not in result.output
    assert "[1/2] Built A" in result.output


@pytest.mark.asyncio
async def test_lsp_build_continues_when_client_close_fails(
    build_mocks, patch_build, tmp_path
):
    """Pre-build client close failure is logged and does not abort the build."""
    project, ctx, _cache_proc, build_proc = build_mocks
    failing_client = _FailingClient()
    failing_client.project_path = tmp_path / "old-proj"
    ctx.request_context.lifespan_context.client = failing_client

    build_proc.stdout.read = make_read(b"[0/1] Built\nDone\n")
    patch_build.side_effect = [build_proc]

    result = await lsp_build(ctx, lean_project_path=str(project), output_lines=100)

    assert failing_client.close_calls == 1
    assert result.success
    assert ctx.request_context.lifespan_context.client is not failing_client
