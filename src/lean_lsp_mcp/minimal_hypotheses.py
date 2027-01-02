"""Minimal-hypothesis pruning: parse a theorem's binders, drop each
explicit `(h : T)` in turn, and let the caller re-check via the LSP.

Pure parsing utilities — no I/O, no LSP. Designed so that callers (server.py)
can drive the LSP overlay loop without re-implementing the binder parser.
"""

from __future__ import annotations

import re

from lean_lsp_mcp.lean_names import LEAN_ID_FIRST, LEAN_ID_REST, LEAN_NAME_END

_LEAN_ID = f"{LEAN_ID_FIRST}{LEAN_ID_REST}*"
_DECL_SEGMENT = rf"(?:{_LEAN_ID}|«[^»\r\n]+»)"
_DECL_RE = re.compile(
    rf"\b(?:theorem|lemma|example|def)\s+((?:_root_\.)?{_LEAN_ID}(?:\.{_DECL_SEGMENT})*)"
)
_LEAN_NAME_END_RE = re.compile(LEAN_NAME_END)


def _mask_comments_and_strings(source: str) -> str:
    """Replace comments and string literals with spaces, preserving offsets."""
    out = list(source)
    n = len(source)
    i = 0
    block_depth = 0
    in_string = False

    while i < n:
        ch = source[i]
        if block_depth > 0:
            if ch == "/" and i + 1 < n and source[i + 1] == "-":
                out[i] = " "
                out[i + 1] = " "
                block_depth += 1
                i += 2
            elif ch == "-" and i + 1 < n and source[i + 1] == "/":
                out[i] = " "
                out[i + 1] = " "
                block_depth -= 1
                i += 2
            else:
                if ch != "\n":
                    out[i] = " "
                i += 1
        elif in_string:
            if ch == "\\" and i + 1 < n:
                out[i] = " "
                if source[i + 1] != "\n":
                    out[i + 1] = " "
                i += 2
            elif ch == '"':
                out[i] = " "
                in_string = False
                i += 1
            elif ch == "\n":
                in_string = False
                i += 1
            else:
                out[i] = " "
                i += 1
        else:
            if ch == "/" and i + 1 < n and source[i + 1] == "-":
                out[i] = " "
                out[i + 1] = " "
                block_depth = 1
                i += 2
            elif (
                ch == "-"
                and i + 1 < n
                and source[i + 1] == "-"
                and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] in "_'"))
            ):
                while i < n and source[i] != "\n":
                    out[i] = " "
                    i += 1
            elif ch == '"':
                out[i] = " "
                in_string = True
                i += 1
            elif (
                ch == "'"
                and i + 2 < n
                and source[i + 1] in ('"', "'")
                and source[i + 2] == "'"
                and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] in "_'"))
            ):
                out[i] = " "
                out[i + 1] = " "
                out[i + 2] = " "
                i += 3
            else:
                i += 1

    return "".join(out)


def _find_declaration_match(masked: str, name: str) -> re.Match[str] | None:
    """Find the first real declaration in *masked* matching bare or qualified *name*."""
    for match in _DECL_RE.finditer(masked):
        if _LEAN_NAME_END_RE.match(masked, match.end()) is None:
            continue
        declared = match.group(1).removeprefix("_root_.")
        if declared == name or declared.endswith(f".{name}"):
            return match
    return None


def _skip_universe_params(masked: str, pos: int) -> int | None:
    """Advance past an optional `.{u, v}` universe parameter list, or return None if malformed."""
    rest = masked[pos:]
    stripped = rest.lstrip(" \t\n\r")
    ws_len = len(rest) - len(stripped)
    if not stripped.startswith("."):
        return pos

    brace_pos = pos + ws_len + 1
    while brace_pos < len(masked) and masked[brace_pos] in " \t\n\r":
        brace_pos += 1
    if brace_pos < len(masked) and masked[brace_pos] == "{":
        close = _find_balanced_close(masked, brace_pos, "{", "}")
        if close == -1:
            return None
        return close + 1
    return pos


def _find_balanced_close(s: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    """Index of the matching close char, or -1 if unbalanced.
    Counts opens and closes only; does not skip strings or comments."""
    depth = 0
    for i in range(open_pos, len(s)):
        ch = s[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def theorem_declared(source: str, name: str) -> bool:
    """True if `source` declares a theorem/lemma/example/def named `name`.

    Lets callers distinguish a genuinely-missing theorem from one that simply
    has no binders (``find_theorem_binders`` returns ``[]`` for both).
    """
    return _find_declaration_match(_mask_comments_and_strings(source), name) is not None


def disable_auto_implicit_for_theorem(source: str, name: str) -> str:
    """Scope both auto-implicit options off around one declaration.

    A dropped explicit binder can otherwise be silently recreated as an
    auto-implicit parameter, making the declaration appear to elaborate.
    """
    match = _find_declaration_match(_mask_comments_and_strings(source), name)
    if match is None:
        return source

    # Put the scoped commands at the declaration's line start so same-line
    # attributes and modifiers remain part of the wrapped declaration.
    declaration_start = source.rfind("\n", 0, match.start()) + 1
    options = (
        "set_option autoImplicit false in\nset_option relaxedAutoImplicit false in\n"
    )
    return source[:declaration_start] + options + source[declaration_start:]


def find_theorem_binders(source: str, name: str) -> list[tuple[str, int, int]]:
    """Find the binder list of a theorem/lemma/def.

    Walks forward from the declaration name (skipping optional `.{...}` universe
    parameters), consuming consecutive top-level `(...)`, `{...}`, and `[...]`
    groups until it hits the type-introducing `:` or end-of-binders. Returns
    `[(binder_text, start, end_exclusive), ...]` in source order.

    Comments and string literals are ignored during matching so documentation
    or string values do not confuse the declaration or delimiter scan.
    """
    masked = _mask_comments_and_strings(source)
    match = _find_declaration_match(masked, name)
    if match is None:
        return []

    after_univ = _skip_universe_params(masked, match.end())
    if after_univ is None:
        return []
    pos = after_univ

    binders: list[tuple[str, int, int]] = []
    closers = {"(": ")", "{": "}", "[": "]"}
    while pos < len(masked):
        while pos < len(masked) and masked[pos] in " \t\n\r":
            pos += 1
        if pos >= len(masked):
            break
        ch = masked[pos]
        if ch in closers:
            close = _find_balanced_close(masked, pos, ch, closers[ch])
            if close == -1:
                break
            binders.append((source[pos : close + 1], pos, close + 1))
            pos = close + 1
        else:
            break
    return binders


def explicit_hypotheses(
    binders: list[tuple[str, int, int]],
) -> list[tuple[str, int, int]]:
    """Filter a binder list to just `(h : T)` style explicit hypotheses.

    Skips implicit `{x : α}` and instance `[inst : C]` binders — those are
    inferable / always load-bearing in practice.
    """
    return [(b, s, e) for (b, s, e) in binders if b.startswith("(") and ":" in b]


def drop_binder(source: str, start: int, end: int) -> str:
    """Return `source` with the binder at [start, end) removed,
    also absorbing one preceding space so two single-spaces don't collide."""
    cut = start - 1 if start > 0 and source[start - 1] == " " else start
    return source[:cut] + source[end:]


def line_of_offset(source: str, offset: int) -> int:
    """1-indexed line number of a character offset."""
    return source.count("\n", 0, offset) + 1
