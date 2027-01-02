"""Lean REPL for fast multi-attempt tactic execution using tactic mode."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import psutil

from lean_lsp_mcp import config
from lean_lsp_mcp.outline_utils import _strip_line_comment

if platform.system() != "Windows":
    import resource


class ReplError(Exception):
    pass


class ReplProcessError(ReplError):
    """The REPL process or protocol is unavailable, rather than Lean rejecting code."""


@dataclass
class SnippetResult:
    goals: list[str] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    proof_status: str | None = None
    error: str | None = None


@dataclass
class ReplRunResult:
    messages: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    line_offset: int = 0


def repl_enabled() -> bool:
    return config.repl_enabled()


def find_repl_binary(project_dir: str | None = None) -> str | None:
    """Find REPL binary: env var > .lake/packages > PATH."""
    import shutil
    from pathlib import Path

    # 1. Explicit env var
    if path := config.repl_path():
        return path if Path(path).exists() or shutil.which(path) else None

    # 2. Auto-detect from .lake/packages (common location after `lake build`)
    if project_dir:
        candidates = [
            Path(project_dir)
            / ".lake"
            / "packages"
            / "repl"
            / ".lake"
            / "build"
            / "bin"
            / "repl",
            Path(project_dir)
            / ".lake"
            / "packages"
            / "REPL"
            / ".lake"
            / "build"
            / "bin"
            / "repl",
            Path(project_dir) / ".lake" / "build" / "bin" / "repl",
        ]
        for p in candidates:
            if p.exists():
                return str(p)

    # 3. Fall back to PATH
    if found := shutil.which("repl"):
        return found

    return None


_IMPORT_LINE_RE = re.compile(r"^(?:(?:public|meta)\s+)*import(?:\s+all\s+\S+|\s+\S+)")
_COMMENT_TOKEN_RE = re.compile(r"/-|-/|--")


def _classify_header_line(line: str, block_depth: int) -> tuple[int, str]:
    """Classify *line* as 'comment', 'import', or 'code' while tracking block comments."""
    stripped = line.strip()
    if block_depth == 0:
        if not stripped or stripped.startswith("--"):
            return 0, "comment"
        if stripped.startswith("/-"):
            depth = block_depth
            pos = 0
            last_close_end: int | None = None
            while match := _COMMENT_TOKEN_RE.search(line, pos):
                token = match.group()
                pos = match.end()
                if token == "/-":
                    depth += 1
                elif token == "-/":
                    depth = max(depth - 1, 0)
                    if depth == 0:
                        last_close_end = pos
                else:
                    break
            if depth > 0:
                return depth, "comment"
            assert last_close_end is not None
            tail = _strip_line_comment(line[last_close_end:])
            return depth, "comment" if not tail.strip() else "code"
        if _IMPORT_LINE_RE.match(stripped):
            return 0, "import"
        return 0, "code"

    depth = block_depth
    pos = 0
    last_close_end: int | None = None
    while match := _COMMENT_TOKEN_RE.search(line, pos):
        token = match.group()
        pos = match.end()
        if token == "/-":
            depth += 1
        elif token == "-/":
            depth = max(depth - 1, 0)
            if depth == 0:
                last_close_end = pos
                break
        else:
            pos = match.start() + 1
    if depth > 0:
        return depth, "comment"
    assert last_close_end is not None
    tail = _strip_line_comment(line[last_close_end:])
    return depth, "comment" if not tail.strip() else "code"


def _split_imports_with_offset(code: str) -> tuple[str, str, int]:
    """Split code into imports, body, and the body's zero-based line offset."""
    lines = code.splitlines()
    i = 0
    depth = 0
    has_imports = False
    imports: list[str] = []
    non_imports: list[str] = []
    while i < len(lines):
        depth, kind = _classify_header_line(lines[i], depth)
        if kind == "code":
            break
        if kind == "import":
            has_imports = True
            imports.append(lines[i].strip())
        else:
            non_imports.append(lines[i])
        i += 1

    if not has_imports:
        return "", "\n".join(lines), 0

    # Trim leading/trailing blank lines from the non-import comment block while
    # preserving comments and deduplicated import order.
    while non_imports and not non_imports[0].strip():
        non_imports.pop(0)
    while non_imports and not non_imports[-1].strip():
        non_imports.pop()

    header_lines = [*non_imports, *dict.fromkeys(imports)]
    return "\n".join(header_lines), "\n".join(lines[i:]), i


def _split_imports(code: str) -> tuple[str, str]:
    """Split code into (header with imports, body)."""
    header, body, _ = _split_imports_with_offset(code)
    return header, body


def _memory_limit_preexec(mem_mb: int):
    """Use Linux's address-space cap; Darwin needs an RSS watchdog instead."""
    system = platform.system()
    if system != "Linux":
        return None
    mem = mem_mb * 1024 * 1024

    def set_memory_limit() -> None:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = min(mem, hard) if hard != resource.RLIM_INFINITY else mem
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    return set_memory_limit


class Repl:
    """Lean REPL using tactic mode for fast multi-attempt."""

    def __init__(self, project_dir: str, repl_path: str | None = None):
        self.project_dir = project_dir
        self.repl_path = repl_path or find_repl_binary(project_dir) or "repl"
        self.timeout = config.repl_timeout()
        self.mem_mb = config.repl_mem_mb()
        self._proc: asyncio.subprocess.Process | None = None
        self._header: str | None = None
        self._header_env: int | None = None
        self._lock = asyncio.Lock()
        self._memory_task: asyncio.Task[None] | None = None
        self._memory_error: str | None = None
        self._terminated_proc: asyncio.subprocess.Process | None = None

    async def _start(self) -> None:
        """Start REPL subprocess."""
        self._memory_error = None
        kwargs: dict[str, Any] = {
            "cwd": self.project_dir,
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if platform.system() != "Windows":
            kwargs["start_new_session"] = True
            kwargs["preexec_fn"] = _memory_limit_preexec(self.mem_mb)
        self._proc = await asyncio.create_subprocess_exec(
            "lake", "env", self.repl_path, **kwargs
        )
        if platform.system() == "Darwin":
            self._memory_task = asyncio.create_task(self._watch_memory(self._proc))

    def _kill_process(self, proc: asyncio.subprocess.Process) -> None:
        if self._terminated_proc is proc:
            return
        # OSError covers a gone process and macOS EPERM on a group with zombies.
        with suppress(OSError):
            if platform.system() != "Windows":
                # _start owns a new session; descendants can outlive its leader.
                os.killpg(proc.pid, 9)
            else:
                proc.kill()
        self._terminated_proc = proc

    async def _watch_memory(self, proc: asyncio.subprocess.Process) -> None:
        """Bound Darwin resident memory, including Lake's child process.

        Darwin aliases RLIMIT_RSS to RLIMIT_AS, which counts large reserved
        mappings and can reject the cap before exec. Poll actual RSS instead.
        This is a sampled guard, not an allocation-time kernel limit.
        """
        try:
            process = psutil.Process(proc.pid)
            while proc.returncode is None:
                rss = process.memory_info().rss
                for child in process.children(recursive=True):
                    with suppress(psutil.NoSuchProcess):
                        rss += child.memory_info().rss
                if rss > self.mem_mb * 1024 * 1024:
                    self._memory_error = (
                        f"REPL exceeded resident memory limit of {self.mem_mb} MiB"
                    )
                    return
                await asyncio.sleep(0.1)
        except psutil.NoSuchProcess:
            return
        except (psutil.Error, OSError) as exc:
            # Do not silently run without the configured protection.
            self._memory_error = f"Cannot monitor REPL resident memory: {exc}"
        finally:
            # A launcher or REPL can exit first while descendants keep allocating.
            self._kill_process(proc)

    async def _process_error(self, reason: str) -> ReplProcessError:
        """Describe a dead or unresponsive REPL without hiding its exit details."""
        proc = self._proc
        if proc is None:
            return ReplProcessError(reason)

        try:
            await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=0.2)
        except asyncio.TimeoutError:
            pass

        stderr = ""
        if proc.stderr is not None and proc.returncode is not None:
            try:
                raw_stderr = await asyncio.wait_for(proc.stderr.read(), timeout=0.2)
                stderr = raw_stderr.decode(errors="replace").strip()
            except asyncio.TimeoutError:
                pass

        details = [reason]
        if self._memory_error:
            details.append(self._memory_error)
        if proc.returncode is not None:
            details.append(f"exit code {proc.returncode}")
        if stderr:
            details.append(f"stderr: {stderr[-2000:]}")
        details.append(f"memory limit: {self.mem_mb} MiB ({config.REPL_MEM_MB_ENV})")
        return ReplProcessError("; ".join(details))

    async def _send(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """Send command and return response."""
        if not self._proc or not self._proc.stdin or not self._proc.stdout:
            raise ReplProcessError("REPL not running")

        try:
            self._proc.stdin.write((json.dumps(cmd) + "\n\n").encode())
            await self._proc.stdin.drain()

            lines = []
            while True:
                line = await self._proc.stdout.readline()
                if not line or not line.strip():
                    break
                lines.append(line)

            if not lines:
                raise await self._process_error("No response from REPL")
            response = json.loads(b"".join(lines))
            if not isinstance(response, dict):
                raise ReplProcessError("REPL response is not an object")
            if set(response) == {"message"} and isinstance(response["message"], str):
                response = {"error": response["message"]}
            if "error" in response and (
                not isinstance(response["error"], str) or not response["error"]
            ):
                raise ReplProcessError("Invalid REPL error response")
            return response
        except ReplProcessError:
            raise
        except Exception as exc:
            raise await self._process_error(f"REPL command failed: {exc}") from exc

    async def _send_cmd(self, code: str, env: int | None = None) -> dict[str, Any]:
        """Send a command (code) to the REPL."""
        cmd: dict[str, Any] = {"cmd": code}
        if env is not None:
            cmd["env"] = env
        return await self._send(cmd)

    async def _send_tactic(self, tactic: str, proof_state: int) -> dict[str, Any]:
        """Send a tactic to run in a proof state."""
        response = await self._send({"tactic": tactic, "proofState": proof_state})
        if "error" not in response and not (
            type(response.get("proofState")) is int
            and response["proofState"] >= 0
            and isinstance(response.get("goals"), list)
            and all(isinstance(goal, str) for goal in response["goals"])
            and (
                "proofStatus" not in response
                or isinstance(response["proofStatus"], str)
            )
        ):
            raise ReplProcessError("Incomplete REPL tactic response")
        return response

    async def _ensure_header(self, header: str) -> int | None:
        """Ensure REPL is running with given header, return header env."""
        if (
            self._header != header
            or not self._proc
            or self._proc.returncode is not None
        ):
            await self.close()
            self._header = header
            self._header_env = None
            await self._start()
            if header:
                resp = await self._send_cmd(header, env=None)
                if "error" in resp:
                    raise ReplError(f"Failed to load imports: {resp['error']}")
                self._header_env = resp.get("env")

        return self._header_env

    async def run_code(self, code: str) -> ReplRunResult:
        """Elaborate self-contained code against a cached import environment."""
        header, body, line_offset = _split_imports_with_offset(code)

        async with self._lock:
            try:
                header_env = await asyncio.wait_for(
                    self._ensure_header(header), timeout=self.timeout
                )
                if not body.strip():
                    return ReplRunResult(line_offset=line_offset)

                resp = await asyncio.wait_for(
                    self._send_cmd(body, env=header_env),
                    timeout=self.timeout,
                )
                return ReplRunResult(
                    messages=resp.get("messages", []),
                    error=resp.get("error"),
                    line_offset=line_offset,
                )
            except ReplError:
                await self.close()
                raise
            except asyncio.TimeoutError as exc:
                await self.close()
                raise ReplProcessError(
                    f"REPL command timed out after {self.timeout}s"
                ) from exc
            except Exception as exc:
                await self.close()
                raise ReplProcessError(str(exc)) from exc

    async def run_snippets(
        self, base_code: str, snippets: list[str]
    ) -> list[SnippetResult]:
        """Run multiple tactic snippets using tactic mode.

        1. Load header (imports) - cached across calls
        2. Send body + sorry to get proofState
        3. Run each tactic via tactic mode (very fast)
        """
        header, body = _split_imports(base_code)

        async with self._lock:
            try:
                # Load imports (cached)
                header_env = await asyncio.wait_for(
                    self._ensure_header(header), timeout=self.timeout
                )

                # Send body with sorry to get proof state
                if not body.strip():
                    return [SnippetResult(error="No proof body") for _ in snippets]

                # Match indentation of the last non-empty body line
                body_lines = body.splitlines()
                last_line = next((ln for ln in reversed(body_lines) if ln.strip()), "")
                indent = last_line[: len(last_line) - len(last_line.lstrip())]
                # A fresh `by` block has no preceding tactic to align with.
                # Lean 4.34 requires its first tactic to be indented further
                # than the line introducing the block. The comment goes first,
                # so `simp -- closed by` does not read as opening one.
                if re.search(r"\bby$", _strip_line_comment(last_line.rstrip())):
                    indent += "  "
                body_with_sorry = body.rstrip() + "\n" + indent + "sorry"
                resp = await asyncio.wait_for(
                    self._send_cmd(body_with_sorry, env=header_env),
                    timeout=self.timeout,
                )

                if "error" in resp:
                    return [SnippetResult(error=resp["error"]) for _ in snippets]

                # Get proof state from the sorry (use last — ours is always
                # appended at the end; earlier entries may be pre-existing).
                sorries = resp.get("sorries", [])
                if not sorries:
                    # No sorry = no proof goal, check messages for errors
                    msgs = resp.get("messages", [])
                    err = "; ".join(
                        m.get("data", "") for m in msgs if m.get("severity") == "error"
                    )
                    return [
                        SnippetResult(error=err or "No proof goal found")
                        for _ in snippets
                    ]

                proof_state = sorries[-1].get("proofState")
                if proof_state is None:
                    return [
                        SnippetResult(error="No proofState returned") for _ in snippets
                    ]

                # Run each tactic in tactic mode
                results = []
                for snippet in snippets:
                    try:
                        resp = await asyncio.wait_for(
                            self._send_tactic(snippet.strip(), proof_state),
                            timeout=self.timeout,
                        )

                        if "error" in resp:
                            # Lean error (tactic failed)
                            results.append(SnippetResult(error=resp["error"]))
                        else:
                            goals = resp.get("goals", [])
                            messages = resp.get("messages", [])
                            proof_status = resp.get("proofStatus")
                            results.append(
                                SnippetResult(
                                    goals=goals,
                                    messages=messages,
                                    proof_status=proof_status,
                                )
                            )
                    except ReplError:
                        raise
                    except asyncio.TimeoutError as exc:
                        raise ReplProcessError(
                            f"REPL tactic timed out after {self.timeout}s"
                        ) from exc
                    except Exception as e:
                        raise ReplProcessError(str(e)) from e

                return results

            except ReplError:
                await self.close()
                raise
            except asyncio.TimeoutError as exc:
                await self.close()
                raise ReplProcessError(
                    f"REPL command timed out after {self.timeout}s"
                ) from exc
            except Exception as e:
                await self.close()
                raise ReplProcessError(str(e)) from e

    async def close(self) -> None:
        if self._memory_task is not None:
            task, self._memory_task = self._memory_task, None
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        if not self._proc:
            return
        proc, self._proc = self._proc, None
        self._header = None
        self._header_env = None
        self._kill_process(proc)
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        except asyncio.TimeoutError:
            pass
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            transport.close()
