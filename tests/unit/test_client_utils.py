from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from leanclient.aio import LeanClientError
import pytest

from lean_lsp_mcp import client_utils
from lean_lsp_mcp.client_utils import (
    attach_shared_client,
    bind_lean_project_path,
    close_shared_client,
    get_run_code_pool,
    get_serial_scratch_pool,
    get_scratch_pool,
    resolve_file_path,
    set_build_in_progress,
    setup_client_for_file,
    startup_client,
    valid_lean_project_path,
)
from lean_lsp_mcp.utils import LeanToolError


class _FakeTransport:
    def __init__(self) -> None:
        self.kill_calls = 0

    def _kill_group(self) -> None:
        self.kill_calls += 1


class _MockAioClient:
    def __init__(self, project_path: Path) -> None:
        self.project_path = str(project_path)
        self.closed = False
        self._alive = True
        self._transport = _FakeTransport()

    @property
    def alive(self) -> bool:
        return self._alive and not self.closed

    async def close(self) -> None:
        self.closed = True


class _FailingCloseClient(_MockAioClient):
    def __init__(self, project_path: Path) -> None:
        super().__init__(project_path)
        self.close_calls = 0

    async def close(self) -> None:
        self.close_calls += 1
        raise PermissionError("operation not permitted")


class _LifespanContext:
    def __init__(
        self,
        lean_project_path: Path | None,
        client: _MockAioClient | None,
        *,
        active_transport: str = "stdio",
        project_switching_allowed: bool = True,
    ) -> None:
        self.lean_project_path = lean_project_path
        self.client = client
        self.active_transport = active_transport
        self.project_switching_allowed = project_switching_allowed
        self.file_content_hashes: dict[str, int] = {}
        self.project_cache: dict[str, Path | str] = {}


class _RequestContext:
    def __init__(self, lifespan_context: _LifespanContext) -> None:
        self.lifespan_context = lifespan_context


class _Context:
    def __init__(self, lifespan_context: _LifespanContext) -> None:
        self.request_context = _RequestContext(lifespan_context)


def _make_project(root: Path) -> Path:
    root.mkdir()
    (root / "lean-toolchain").write_text("leanprover/lean4:v4.24.0\n")
    (root / "lakefile.toml").write_text('name = "test"\n')
    return root


def _make_dependency(project: Path, dep_root: Path) -> Path:
    dep_file = dep_root / "Mathlib" / "Foo.lean"
    dep_file.parent.mkdir(parents=True)
    dep_file.write_text("theorem dep : True := by trivial\n")

    dep_link = project / ".lake" / "packages" / "mathlib"
    dep_link.parent.mkdir(parents=True)
    dep_link.symlink_to(dep_root, target_is_directory=True)
    return dep_file


@pytest.fixture(autouse=True)
def _reset_shared_clients() -> None:
    client_utils._project_runtimes.clear()
    yield
    client_utils._project_runtimes.clear()


@pytest.fixture
def patched_clients(monkeypatch: pytest.MonkeyPatch) -> list[_MockAioClient]:
    created: list[_MockAioClient] = []

    async def _constructor(project_path: Path) -> _MockAioClient:
        client = _MockAioClient(project_path)
        created.append(client)
        return client

    monkeypatch.setattr(client_utils, "_start_client", _constructor)
    return created


@pytest.mark.asyncio
async def test_startup_client_reuses_existing(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project = _make_project(tmp_path / "proj")
    ctx = _Context(_LifespanContext(project, None))

    await startup_client(ctx)
    first = ctx.request_context.lifespan_context.client
    assert isinstance(first, _MockAioClient)
    assert not first.closed

    await startup_client(ctx)
    assert ctx.request_context.lifespan_context.client is first
    assert len(patched_clients) == 1


@pytest.mark.asyncio
async def test_startup_client_keeps_project_specific_clients(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project1 = _make_project(tmp_path / "proj1")
    project2 = _make_project(tmp_path / "proj2")
    ctx = _Context(_LifespanContext(project1, None))

    await startup_client(ctx)
    first = ctx.request_context.lifespan_context.client

    ctx.request_context.lifespan_context.lean_project_path = project2
    await startup_client(ctx)
    second = ctx.request_context.lifespan_context.client

    ctx.request_context.lifespan_context.lean_project_path = project1
    await startup_client(ctx)

    assert first is not None
    assert second is not None
    assert first is not second
    assert ctx.request_context.lifespan_context.client is first
    assert not first.closed
    assert not second.closed
    assert len(patched_clients) == 2


@pytest.mark.asyncio
async def test_startup_client_recreates_dead_shared_client(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project = _make_project(tmp_path / "proj")
    ctx = _Context(_LifespanContext(project, None))

    await startup_client(ctx)
    first = ctx.request_context.lifespan_context.client
    first._alive = False

    await startup_client(ctx)

    second = ctx.request_context.lifespan_context.client
    assert second is not first
    assert first.closed
    assert len(patched_clients) == 2


@pytest.mark.asyncio
async def test_startup_client_recreates_dead_client_even_if_close_fails(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project = _make_project(tmp_path / "proj")
    old_client = _FailingCloseClient(project)
    old_client._alive = False

    attach_shared_client(project, old_client)

    ctx = _Context(_LifespanContext(project, old_client))
    await startup_client(ctx)

    new_client = ctx.request_context.lifespan_context.client
    assert isinstance(new_client, _MockAioClient)
    assert new_client is not old_client
    assert Path(new_client.project_path) == project.resolve()
    assert old_client.close_calls == 1
    assert len(patched_clients) == 1


def test_valid_lean_project_path_requires_lakefile(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "lean-toolchain").write_text("leanprover/lean4:v4.24.0\n")

    assert not valid_lean_project_path(project)
    assert not valid_lean_project_path(project / "missing")

    (project / "lakefile.lean").write_text("import Lake\n")
    assert valid_lean_project_path(project)


@pytest.mark.asyncio
async def test_setup_client_for_file_discovers_project(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project = _make_project(tmp_path / "proj")
    lean_file = project / "src" / "Example.lean"
    lean_file.parent.mkdir(parents=True)
    lean_file.write_text("example")

    ctx = _Context(_LifespanContext(None, None))

    rel_path = await setup_client_for_file(ctx, str(lean_file))
    assert rel_path == "src/Example.lean"
    assert (
        Path(ctx.request_context.lifespan_context.client.project_path)
        == project.resolve()
    )
    assert len(patched_clients) == 1


@pytest.mark.asyncio
async def test_setup_client_for_file_reuses_client_for_same_project(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project = _make_project(tmp_path / "proj")
    file1 = project / "File1.lean"
    file1.write_text("theorem a : True := by trivial")
    file2 = project / "src" / "File2.lean"
    file2.parent.mkdir(parents=True)
    file2.write_text("theorem b : True := by trivial")

    ctx = _Context(_LifespanContext(None, None))

    rel_path1 = await setup_client_for_file(ctx, str(file1))
    assert rel_path1 == "File1.lean"
    first_client = ctx.request_context.lifespan_context.client
    assert len(patched_clients) == 1

    rel_path2 = await setup_client_for_file(ctx, str(file2))
    assert rel_path2 == "src/File2.lean"
    assert ctx.request_context.lifespan_context.client is first_client
    assert not first_client.closed
    assert len(patched_clients) == 1


@pytest.mark.asyncio
async def test_setup_client_for_file_switches_projects_without_closing_cache(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project1 = _make_project(tmp_path / "proj1")
    file1 = project1 / "File1.lean"
    file1.write_text("theorem a : True := by trivial")

    project2 = _make_project(tmp_path / "proj2")
    file2 = project2 / "File2.lean"
    file2.write_text("theorem b : True := by trivial")

    ctx = _Context(_LifespanContext(None, None))

    assert await setup_client_for_file(ctx, str(file1)) == "File1.lean"
    first_client = ctx.request_context.lifespan_context.client

    assert await setup_client_for_file(ctx, str(file2)) == "File2.lean"
    second_client = ctx.request_context.lifespan_context.client

    assert first_client is not second_client
    assert not first_client.closed
    assert not second_client.closed
    assert len(patched_clients) == 2
    assert ctx.request_context.lifespan_context.lean_project_path == project2


@pytest.mark.asyncio
async def test_setup_client_for_dependency_file_uses_parent_project(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project = _make_project(tmp_path / "proj")
    try:
        dep_file = _make_dependency(project, tmp_path / "deps" / "mathlib")
    except OSError as exc:  # pragma: no cover - platform dependent
        pytest.skip(f"symlinks unavailable: {exc}")

    ctx = _Context(_LifespanContext(project, None))

    rel_path = await setup_client_for_file(ctx, str(dep_file))

    assert rel_path == os.path.relpath(dep_file, project)
    assert ctx.request_context.lifespan_context.lean_project_path == project
    assert (
        Path(ctx.request_context.lifespan_context.client.project_path)
        == project.resolve()
    )
    assert len(patched_clients) == 1


def test_bind_lean_project_path_rejects_switch_on_remote_transport(
    tmp_path: Path,
) -> None:
    project1 = _make_project(tmp_path / "proj1")
    project2 = _make_project(tmp_path / "proj2")
    ctx = _Context(
        _LifespanContext(
            project1,
            None,
            active_transport="streamable-http",
            project_switching_allowed=False,
        )
    )

    with pytest.raises(ValueError, match="Project switching is disabled"):
        bind_lean_project_path(ctx, project2)


@pytest.mark.asyncio
async def test_startup_client_serializes_concurrent_calls(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project = _make_project(tmp_path / "proj")
    ctx = _Context(_LifespanContext(project, None))

    await asyncio.gather(*(startup_client(ctx) for _ in range(10)))

    assert len(patched_clients) == 1
    assert ctx.request_context.lifespan_context.client is patched_clients[0]


def test_serial_pool_is_single_slot_and_separate(tmp_path: Path) -> None:
    project = _make_project(tmp_path / "proj")
    client = _MockAioClient(project)
    attach_shared_client(project, client)
    ctx = _Context(_LifespanContext(project, client))

    serial_pool = get_serial_scratch_pool(ctx)
    scratch_pool = get_scratch_pool(ctx)

    assert serial_pool is get_serial_scratch_pool(ctx)
    assert serial_pool is get_run_code_pool(ctx)
    assert serial_pool is not scratch_pool
    assert serial_pool._size == 1
    assert serial_pool._paths == ["_mcp_serial_0.lean"]
    assert scratch_pool._paths[0].startswith("_mcp_scratch_")


@pytest.mark.asyncio
async def test_build_in_progress_blocks_only_same_project(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project1 = _make_project(tmp_path / "proj1")
    project2 = _make_project(tmp_path / "proj2")

    set_build_in_progress(project1, True)

    try:
        with pytest.raises(LeanToolError, match="build is in progress"):
            await startup_client(_Context(_LifespanContext(project1, None)))

        other_ctx = _Context(_LifespanContext(project2, None))
        await startup_client(other_ctx)

        assert other_ctx.request_context.lifespan_context.client is patched_clients[0]
        assert len(patched_clients) == 1
    finally:
        set_build_in_progress(project1, False)


@pytest.mark.asyncio
async def test_build_in_progress_until_last_overlapping_build_ends(
    tmp_path: Path, patched_clients: list[_MockAioClient]
) -> None:
    project = _make_project(tmp_path / "proj")
    ctx = _Context(_LifespanContext(project, None))

    set_build_in_progress(project, True)
    set_build_in_progress(project, True)

    set_build_in_progress(project, False)
    with pytest.raises(LeanToolError, match="build is in progress"):
        await startup_client(ctx)
    assert patched_clients == []

    set_build_in_progress(project, False)
    await startup_client(ctx)
    assert len(patched_clients) == 1


@pytest.mark.parametrize(
    "get_state",
    [client_utils.get_path_policy, client_utils.get_client, get_serial_scratch_pool],
)
def test_missing_client_state_is_a_tool_error(get_state) -> None:
    ctx = _Context(_LifespanContext(None, None))
    with pytest.raises(LeanToolError, match="not set|not running"):
        get_state(ctx)


@pytest.mark.asyncio
async def test_startup_client_invalid_project_is_a_tool_error(tmp_path: Path) -> None:
    ctx = _Context(_LifespanContext(tmp_path / "missing", None))
    with pytest.raises(LeanToolError, match="does not exist"):
        await startup_client(ctx)


@pytest.mark.asyncio
async def test_setup_client_remote_project_switch_is_a_tool_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project1 = _make_project(tmp_path / "proj1")
    project2 = _make_project(tmp_path / "proj2")
    proof_file = project2 / "Proof.lean"
    proof_file.write_text("theorem test : True := by trivial\n")
    monkeypatch.setattr("lean_lsp_mcp.file_utils._stdlib_src_root", lambda _root: None)
    ctx = _Context(
        _LifespanContext(
            project1,
            None,
            active_transport="streamable-http",
            project_switching_allowed=False,
        )
    )
    with pytest.raises(LeanToolError, match="Project switching is disabled"):
        await setup_client_for_file(ctx, str(proof_file))
    assert ctx.request_context.lifespan_context.lean_project_path == project1


@pytest.mark.asyncio
async def test_startup_client_does_not_reclassify_unexpected_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path / "proj")

    async def crash(_project):
        raise RuntimeError("private implementation detail")

    monkeypatch.setattr(client_utils, "_get_or_create_shared_client", crash)
    with pytest.raises(RuntimeError, match="private implementation detail"):
        await startup_client(_Context(_LifespanContext(project, None)))


@pytest.mark.parametrize(
    "error,expected_type",
    [
        (FileNotFoundError("missing lake executable"), LeanToolError),
        (LeanClientError("unsupported toolchain"), LeanToolError),
        (asyncio.TimeoutError("initialize timed out"), LeanToolError),
        (RuntimeError("private implementation detail"), RuntimeError),
    ],
)
async def test_start_client_classifies_only_operational_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error, expected_type
) -> None:
    client = SimpleNamespace(start=AsyncMock(side_effect=error))
    monkeypatch.setattr(
        client_utils, "AsyncLeanLSPClient", lambda *_args, **_kwargs: client
    )
    with pytest.raises(expected_type, match=str(error)):
        await client_utils._start_client(tmp_path)


def test_close_shared_client_kills_process_group(tmp_path: Path) -> None:
    """close_shared_client() is the post-event-loop exit path: it must
    terminate synchronously via the transport's process-group kill."""
    project = _make_project(tmp_path / "proj")
    client = _MockAioClient(project)
    attach_shared_client(project, client)

    close_shared_client()

    assert client._transport.kill_calls == 1
    assert client_utils._project_runtimes == {}


def test_close_shared_client_suppresses_error(tmp_path: Path) -> None:
    project = _make_project(tmp_path / "proj")
    client = _MockAioClient(project)

    def _boom() -> None:
        raise PermissionError("operation not permitted")

    client._transport._kill_group = _boom
    attach_shared_client(project, client)

    close_shared_client()  # should not raise
    assert client_utils._project_runtimes == {}


def test_resolve_file_path_uses_project_root_for_relative(tmp_path: Path) -> None:
    project = _make_project(tmp_path / "proj")
    target = project / "src" / "Example.lean"
    target.parent.mkdir(parents=True)
    target.write_text("theorem t : True := by trivial")

    ctx = _Context(_LifespanContext(project, None))
    resolved = resolve_file_path(ctx, "src/Example.lean")
    assert resolved == target.resolve()


def test_nested_project_owns_its_files_over_the_active_project(tmp_path: Path) -> None:
    """A Lean project checked out inside another belongs to itself.

    The usual case is a git worktree under the outer repository. The file is
    path-contained in the active project, so the containment shortcut would
    claim it and serve it from the wrong `lake` environment.
    """
    outer = _make_project(tmp_path / "outer")
    (outer / ".worktrees").mkdir()
    inner = _make_project(outer / ".worktrees" / "feature")
    nested_file = inner / "Feature.lean"
    nested_file.write_text("theorem t : True := by trivial\n")

    ctx = _Context(_LifespanContext(outer, None))

    assert client_utils.infer_project_path(str(nested_file), ctx=ctx) == inner


def test_dependency_files_still_resolve_to_the_depending_project(
    tmp_path: Path,
) -> None:
    """A vendored package is a project directory, but its files are not its own.

    `.lake/packages/<dep>` has a lakefile and a toolchain, so treating it as a
    nested project would hand every dependency file to the wrong root.
    """
    project = _make_project(tmp_path / "proj")
    (project / ".lake" / "packages").mkdir(parents=True)
    dep = _make_project(project / ".lake" / "packages" / "mathlib")
    dep_file = dep / "Mathlib" / "Foo.lean"
    dep_file.parent.mkdir(parents=True)
    dep_file.write_text("theorem dep : True := by trivial\n")

    ctx = _Context(_LifespanContext(project, None))

    assert client_utils.infer_project_path(str(dep_file), ctx=ctx) == project


def test_active_project_still_serves_its_own_files(tmp_path: Path) -> None:
    """The containment shortcut must survive for the ordinary case."""
    project = _make_project(tmp_path / "proj")
    source = project / "Sub" / "Dir" / "Main.lean"
    source.parent.mkdir(parents=True)
    source.write_text("theorem t : True := by trivial\n")

    ctx = _Context(_LifespanContext(project, None))

    assert client_utils.infer_project_path(str(source), ctx=ctx) == project
