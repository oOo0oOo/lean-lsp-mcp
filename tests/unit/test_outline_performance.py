"""Unit tests for indexed outline merging, single-pass extraction, and cache cloning."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from lean_lsp_mcp import outline_utils
from lean_lsp_mcp.outline_utils import (
    _OUTLINE_CACHE,
    _OUTLINE_CACHE_LOCK,
    _copy_outline,
    _extract_declarations,
    _flatten_symbols,
    _merge_source_declarations,
    generate_outline_data,
)


def _reference_merge(
    all_symbols: list[tuple[dict, int]], source_decls: list[dict]
) -> list[tuple[dict, int]]:
    """Original O(D * S) linear merge used as a semantic oracle."""
    merged = [(dict(sym), indent) for sym, indent in all_symbols]
    for text_decl in source_decls:
        decl_line = text_decl["range"]["start"]["line"]
        decl_name = text_decl["name"].rsplit(".", 1)[-1]
        match = next(
            (
                sym
                for sym, _ in merged
                if sym.get("kind") != "namespace"
                and sym.get("name", "").rsplit(".", 1)[-1] == decl_name
                and sym.get("range", {}).get("start", {}).get("line", -1)
                <= decl_line
                <= sym.get("range", {}).get("end", {}).get("line", -1)
            ),
            None,
        )
        if match is None:
            merged.append((dict(text_decl), 0))
        else:
            match["_keyword"] = text_decl["_keyword"]
            if text_decl["_type"]:
                match["_type"] = text_decl["_type"]
    return merged


def test_merge_source_declarations_matches_linear_oracle_with_many_same_names() -> None:
    """Exercises the >8-entry sorted prefix-max-end interval bucket path."""
    symbols: list[tuple[dict, int]] = [
        (
            {
                "name": "Ns",
                "kind": "namespace",
                "range": {"start": {"line": 0}, "end": {"line": 100}},
            },
            0,
        ),
    ]
    for idx in range(25):
        # Mix disjoint, overlapping, nested, and inverted intervals.
        if idx == 5:
            start, end = 50, 40  # inverted range must never match
        elif idx == 6:
            start, end = 10, 90  # wide enclosing interval
        else:
            start = idx * 4
            end = start + 5
        symbols.append(
            (
                {
                    "name": f"A{idx}.dup",
                    "kind": "method",
                    "range": {"start": {"line": start}, "end": {"line": end}},
                },
                1,
            )
        )
    # Also include a symbol with missing range and one with different name.
    symbols.append(({"name": "A0.dup", "kind": "method"}, 0))
    symbols.append(
        (
            {
                "name": "A99.other",
                "kind": "method",
                "range": {"start": {"line": 0}, "end": {"line": 100}},
            },
            0,
        )
    )

    source_decls: list[dict] = []
    for line in range(0, 100, 3):
        name = "dup" if line % 6 == 0 else "missing_sym"
        source_decls.append(
            {
                "name": name,
                "kind": "method",
                "range": {
                    "start": {"line": line, "character": 0},
                    "end": {"line": line, "character": 10},
                },
                "_keyword": "theorem",
                "_type": f": P {line}",
            }
        )

    actual = [(dict(sym), indent) for sym, indent in symbols]
    _merge_source_declarations(actual, source_decls)
    expected = _reference_merge(symbols, source_decls)

    assert actual == expected


def test_copy_outline_isolates_nested_children_and_metadata() -> None:
    from lean_lsp_mcp.models import FileOutline, OutlineEntry

    original = FileOutline(
        imports=["Mathlib"],
        declarations=[
            OutlineEntry(
                name="Point",
                kind="Struct",
                start_line=2,
                end_line=5,
                type_signature=None,
                children=[
                    OutlineEntry(
                        name="x",
                        kind="field",
                        start_line=2,
                        end_line=2,
                        type_signature="Nat",
                        children=[],
                    )
                ],
            )
        ],
    )

    cloned = _copy_outline(original)
    assert cloned == original
    cloned.imports.append("Init")
    cloned.declarations[0].name = "Mutated"
    cloned.declarations[0].children[0].name = "y"
    cloned.declarations[0].children.append(
        OutlineEntry(name="z", kind="field", start_line=2, end_line=2)
    )

    assert original.imports == ["Mathlib"]
    assert original.declarations[0].name == "Point"
    assert original.declarations[0].children[0].name == "x"
    assert len(original.declarations[0].children) == 1


def test_flatten_symbols_standalone_preserves_namespace_extraction() -> None:
    source = "namespace Foo\ntheorem bar : True := trivial\nend Foo\n"
    symbols = [
        {
            "name": "Foo",
            "kind": 3,
            "range": {
                "start": {"line": 0, "character": 0},
                "end": {"line": 2, "character": 7},
            },
            "children": [],
        }
    ]
    flattened = _flatten_symbols(copy.deepcopy(symbols), content=source)
    names = [sym["name"] for sym, _ in flattened]
    assert names == ["Foo", "bar"]
    assert flattened[1][0]["_type"] == ": True"
    assert _extract_declarations(source, 0, 3)[0]["_type"] == ": True"


class _SyntheticOutlineClient:
    def __init__(self, project_path: Path, content: str, symbols: list[dict]) -> None:
        self.project_path = str(project_path)
        self._content = content
        self._symbols = symbols

    async def reload_from_disk(self, path: str, wait: bool = False):
        return SimpleNamespace(text=self._content)

    def content(self, path: str) -> str:
        return self._content

    async def document_symbols(self, path: str, fresh: bool = False) -> list[dict]:
        return copy.deepcopy(self._symbols)


@pytest.mark.asyncio
async def test_generate_outline_data_large_file_scales_linearly(tmp_path: Path) -> None:
    """2,000 declarations across 40 namespaces must complete well under 1s without duplication."""
    per_ns = 50
    n_decls = 2000
    lines = ["import Mathlib", ""]
    symbols: list[dict] = []
    ns_idx = 0
    children: list[dict] = []
    ns_start = 0
    for i in range(n_decls):
        if i % per_ns == 0:
            if i > 0:
                end_line = len(lines)
                lines.append(f"end Ns{ns_idx}")
                symbols.append(
                    {
                        "name": f"Ns{ns_idx}",
                        "kind": 3,
                        "range": {
                            "start": {"line": ns_start, "character": 0},
                            "end": {"line": end_line, "character": 10},
                        },
                        "children": children,
                    }
                )
                lines.append("")
                ns_idx += 1
            ns_start = len(lines)
            lines.append(f"namespace Ns{ns_idx}")
            lines.append("")
            children = []
        decl_line = len(lines)
        lines.append(f"theorem thm_{i} (n : Nat) (h : n = n) : n + 0 = n := by")
        lines.append("  have h1 : n = n := h")
        lines.append("  simp [Nat.add_zero, h1]")
        lines.append("")
        children.append(
            {
                "name": f"Ns{ns_idx}.thm_{i}",
                "kind": 6,
                "range": {
                    "start": {"line": decl_line, "character": 0},
                    "end": {"line": decl_line + 2, "character": 25},
                },
                "children": [],
            }
        )
    end_line = len(lines)
    lines.append(f"end Ns{ns_idx}")
    symbols.append(
        {
            "name": f"Ns{ns_idx}",
            "kind": 3,
            "range": {
                "start": {"line": ns_start, "character": 0},
                "end": {"line": end_line, "character": 10},
            },
            "children": children,
        }
    )

    content = "\n".join(lines) + "\n"
    client = _SyntheticOutlineClient(tmp_path, content, symbols)

    with _OUTLINE_CACHE_LOCK:
        _OUTLINE_CACHE.clear()

    started = time.perf_counter()
    outline = await generate_outline_data(client, "Large.lean")
    elapsed = time.perf_counter() - started

    assert outline.imports == ["Mathlib"]
    # 40 namespaces + 2000 theorems (no duplicates)
    assert len(outline.declarations) == n_decls + ns_idx + 1
    assert elapsed < 1.0, (
        f"generate_outline_data took {elapsed:.2f}s for {n_decls} decls"
    )
    assert outline_utils._OUTLINE_CACHE
