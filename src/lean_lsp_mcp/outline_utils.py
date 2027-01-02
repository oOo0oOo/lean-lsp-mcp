import re
from bisect import bisect_right
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from threading import Lock

from leanclient.aio import AsyncLeanLSPClient
from leanclient.utils import SYMBOL_KIND_MAP

from lean_lsp_mcp.models import FileOutline, OutlineEntry

METHOD_KIND = {6, "method"}
KIND_TAGS = {
    "namespace": "Ns",
    "struct": "Struct",
    "structure": "Struct",
    "class": "Class",
}
_OUTLINE_CACHE_MAX_SIZE = 32
_OUTLINE_CACHE_LOCK = Lock()
_OUTLINE_CACHE: "OrderedDict[tuple[str, str, str, int, int], FileOutline]" = (
    OrderedDict()
)


def _outline_cache_key(
    client: AsyncLeanLSPClient, path: str, content: str
) -> tuple[str, str, str, int, int]:
    project_path = Path(getattr(client, "project_path", ""))
    digest = sha256(content.encode("utf-8")).hexdigest()
    try:
        stat = (project_path / path).stat()
    except OSError:
        return (str(project_path), path, digest, -1, -1)
    return (str(project_path), path, digest, stat.st_mtime_ns, stat.st_size)


def _clone_outline_entry(entry: OutlineEntry) -> OutlineEntry:
    return OutlineEntry(
        name=entry.name,
        kind=entry.kind,
        start_line=entry.start_line,
        end_line=entry.end_line,
        type_signature=entry.type_signature,
        children=[_clone_outline_entry(child) for child in entry.children],
    )


def _copy_outline(outline: FileOutline) -> FileOutline:
    return FileOutline(
        imports=list(outline.imports),
        declarations=[_clone_outline_entry(entry) for entry in outline.declarations],
        total_declarations=outline.total_declarations,
    )


def _get_cached_outline(
    key: tuple[str, str, str, int, int],
) -> FileOutline | None:
    with _OUTLINE_CACHE_LOCK:
        outline = _OUTLINE_CACHE.get(key)
        if outline is None:
            return None
        _OUTLINE_CACHE.move_to_end(key)
        return outline


def _store_cached_outline(
    key: tuple[str, str, str, int, int], outline: FileOutline
) -> None:
    cloned = _copy_outline(outline)
    with _OUTLINE_CACHE_LOCK:
        _OUTLINE_CACHE[key] = cloned
        _OUTLINE_CACHE.move_to_end(key)
        while len(_OUTLINE_CACHE) > _OUTLINE_CACHE_MAX_SIZE:
            _OUTLINE_CACHE.popitem(last=False)


def _with_max_declarations(
    outline: FileOutline, max_declarations: int | None, *, copy: bool = True
) -> FileOutline:
    result = _copy_outline(outline) if copy else outline
    if max_declarations and len(result.declarations) > max_declarations:
        result.total_declarations = len(result.declarations)
        result.declarations = result.declarations[:max_declarations]
    return result


def _strip_line_comment(text: str) -> str:
    """Drop a trailing `--` comment, ignoring one inside a string literal.

    The `--` must be at the start or follow whitespace, which keeps `/--` (a
    doc comment) and any `--` inside an identifier out of it.
    """
    if "--" not in text:
        return text
    in_string = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and in_string:
            index += 2
            continue
        if char == '"':
            in_string = not in_string
        elif (
            not in_string
            and char == "-"
            and text.startswith("--", index)
            and (index == 0 or text[index - 1].isspace())
        ):
            return text[:index].rstrip()
        index += 1
    return text


# `let`/`letI`/`haveI` each spend one `:=` inside a statement, before the one
# that starts the declaration body.
# A `let x ← e` in `do` notation binds without `:=`, so it is not counted.
_ASSIGNMENT_OR_BINDER_RE = re.compile(
    r"(?P<binder>(?<![A-Za-z0-9_\'])(?:let|letI|haveI)\s(?!(?:(?!:=|;).)*←))|:="
)

# Lines that end a signature which has no body `:=` of its own. A match arm
# (`| 0 => ...`) begins an equation-compiled body; checking for `=>` keeps an
# absolute value (`|x| ≤ 1`) that opens a continuation line in the signature.
_MATCH_ARM_RE = re.compile(r"^\|.*=>")
# `where` introduces a structure-instance body or auxiliary definitions.
_WHERE_RE = re.compile(r"(?<![A-Za-z0-9_\'.])where(?![A-Za-z0-9_\'])")
# The next declaration or command: the current one is over, whatever it was.
# `#check` and friends count only at column 0: an indented `#` is cardinality
# notation (`#s ≤ n`) continuing the signature.
_HASH_COMMAND_RE = re.compile(r"^#[A-Za-z_]")
_DECLARATION_START_RE = re.compile(
    r"^(?:(?:@\[[^\]]*\]\s*)|"
    r"(?:(?:private|protected|noncomputable|partial|unsafe|nonrec)\s+))*"
    r"(?P<keyword>theorem|lemma|def|structure|class)\s+(?P<name>[^\s:]+)"
)
_NEXT_COMMAND_RE = re.compile(
    r"^(?:@\[|/--|"
    r"(?:(?:private|protected|noncomputable|partial|unsafe|nonrec)\s+)*"
    r"(?:theorem|lemma|def|abbrev|instance|example|structure|class|inductive"
    r"|axiom|opaque|namespace|section|end|open|variable|universe|attribute"
    r"|set_option|mutual|macro|syntax|notation|elab)\b)"
)


def _scan_assignments(text: str, pending: int = 0) -> tuple[int | None, int]:
    """Find the body `:=` in *text*, carrying unspent binders across calls.

    *pending* counts statement binders seen earlier whose own `:=` has not
    appeared yet. Returns the body index (or None) and the updated count, so a
    caller reading line by line never rescans what it has already seen.
    """
    if ":=" not in text and "let" not in text and "haveI" not in text:
        return None, pending
    if pending == 0 and "let" not in text and "haveI" not in text:
        idx = text.find(":=")
        return (idx if idx != -1 else None), 0
    for match in _ASSIGNMENT_OR_BINDER_RE.finditer(text):
        if match.group("binder"):
            pending += 1
        elif pending:
            pending -= 1
        else:
            return match.start(), pending
    return None, pending


def _body_assignment_index(text: str) -> int | None:
    """Index of the `:=` that begins the declaration body, or None.

    A statement may bind values of its own -- `let m := n + 1` ahead of the
    conclusion -- and each binding spends one `:=`. Splitting on the first one
    cuts the type at that binder and hides everything after it, including the
    conclusion the caller is reading the outline for.
    """
    return _scan_assignments(text)[0]


_DECLARATION_START_CHARS = frozenset("@plnustdc")
_SCOPED_SYMBOL_RE = re.compile(
    r"^\s*(?:namespace|class|structure|inductive|instance)\b", re.M
)


def _signature_text_from_first_line(
    first_line_rest: str,
    lines: list[str],
    start: int,
    end: int,
) -> tuple[str | None, bool]:
    """Scan the declaration signature starting at *start*, with *first_line_rest*
    as the already-sliced remainder of ``lines[start]`` after keyword and name.

    Returns ``(type_signature, truncated_at_end)``.
    """
    parts: list[str] = []
    pending = 0
    line = _strip_line_comment(first_line_rest.strip())
    where = _WHERE_RE.search(line) if "where" in line else None
    if where is not None:
        line = line[: where.start()]
    body_at, pending = _scan_assignments(line, pending)
    if body_at is not None:
        sig = line[:body_at].strip()
        return sig, False
    parts.append(line)
    if where is not None:
        return " ".join(parts).strip(), False

    for index in range(start + 1, end):
        line = _strip_line_comment(lines[index].strip())
        if not line or line.startswith(("--", "/-")):
            continue
        if _MATCH_ARM_RE.match(line):
            return " ".join(parts).strip(), False
        if _NEXT_COMMAND_RE.match(line) or _HASH_COMMAND_RE.match(lines[index]):
            return None, False
        where = _WHERE_RE.search(line) if "where" in line else None
        if where is not None:
            line = line[: where.start()]
        body_at, pending = _scan_assignments(line, pending)
        if body_at is not None:
            parts.append(line[:body_at])
            return " ".join(parts).strip(), False
        parts.append(line)
        if where is not None:
            return " ".join(parts).strip(), False
    return None, True


def _signature_text(lines: list[str], start: int, end: int) -> str | None:
    """Source text of the declaration header at *start*, up to its body.

    The header ends at the body `:=`, at a `where`, or before a match arm.
    Reaching another command first means no header was recognised, and None
    is returned rather than text that belongs to something else.
    """
    parts: list[str] = []
    pending = 0
    for index in range(start, end):
        line = _strip_line_comment(lines[index].strip())
        if index > start:
            if not line or line.startswith(("--", "/-")):
                continue
            if _MATCH_ARM_RE.match(line):
                return " ".join(parts)
            if _NEXT_COMMAND_RE.match(line) or _HASH_COMMAND_RE.match(lines[index]):
                return None
        where = _WHERE_RE.search(line) if "where" in line else None
        if where is not None:
            line = line[: where.start()]
        body_at, pending = _scan_assignments(line, pending)
        if body_at is not None:
            parts.append(line[:body_at])
            return " ".join(parts)
        parts.append(line)
        if where is not None:
            return " ".join(parts)
    return None


def _extract_declarations_from_lines(
    lines: list[str],
    start: int,
    end: int,
    *,
    truncated_lines: set[int] | None = None,
) -> list[dict]:
    """Extract outline declarations from pre-split *lines[start:end]*."""
    decls: list[dict] = []
    stop = min(end, len(lines))

    for i in range(start, stop):
        raw_line = lines[i]
        line = raw_line.strip()
        if not line or line[0] not in _DECLARATION_START_CHARS:
            continue
        declaration = _DECLARATION_START_RE.match(line)
        if declaration:
            keyword = declaration.group("keyword")
            name = declaration.group("name")
            if name and not name.startswith("_"):
                # Each line sheds its trailing comment first: a comment
                # belongs to its physical line, and joining before stripping
                # would let it swallow the rest of the signature.
                type_sig, truncated = _signature_text_from_first_line(
                    line[declaration.end() :], lines, i, stop
                )
                if truncated and truncated_lines is not None:
                    truncated_lines.add(i)
                decls.append(
                    {
                        "name": name,
                        "kind": "method",
                        "range": {
                            "start": {"line": i, "character": 0},
                            "end": {"line": i, "character": len(raw_line)},
                        },
                        "_keyword": keyword,
                        "_type": type_sig,
                    }
                )
    return decls


def _extract_declarations(content: str, start: int, end: int) -> list[dict]:
    """Extract outline declarations from file content."""
    return _extract_declarations_from_lines(content.splitlines(), start, end)


def _flatten_symbols(
    symbols: list[dict], indent: int = 0, content: str = ""
) -> list[tuple[dict, int]]:
    """Recursively flatten symbol hierarchy, extracting declarations from namespaces."""
    result = []
    for sym in symbols:
        if isinstance(sym.get("kind"), int):
            sym["kind"] = SYMBOL_KIND_MAP.get(sym["kind"], "unknown")
        result.append((sym, indent))
        children = sym.get("children", [])

        # Extract theorem/lemma/def from namespace bodies
        if content and sym.get("kind") == "namespace":
            ns_range = sym["range"]
            ns_start = ns_range["start"]["line"]
            ns_end = ns_range["end"]["line"]
            children = children + _extract_declarations(content, ns_start, ns_end)

        if children:
            result.extend(_flatten_symbols(children, indent + 1, content))
    return result


def _merge_source_declarations(
    all_symbols: list[tuple[dict, int]],
    source_decls: list[dict],
) -> None:
    """Merge source-scan declarations into *all_symbols* by name and line range."""
    symbols_by_name: dict[str, list[tuple[int, int, int, dict]]] = {}
    sorted_buckets: dict[
        str, tuple[list[int], list[int], list[int], list[int], list[dict]]
    ] = {}

    for order, (sym, _) in enumerate(all_symbols):
        if sym.get("kind") == "namespace":
            continue
        sym_range = sym.get("range")
        if not sym_range:
            continue
        start_info = sym_range.get("start")
        end_info = sym_range.get("end")
        if not start_info or not end_info:
            continue
        start_line = start_info.get("line", -1)
        if start_line == -1:
            continue
        end_line = end_info.get("line", -1)
        bare = sym.get("name", "").rsplit(".", 1)[-1]
        entry = (start_line, end_line, order, sym)
        bucket = symbols_by_name.get(bare)
        if bucket is None:
            symbols_by_name[bare] = [entry]
        else:
            bucket.append(entry)

    def find_match(decl_name: str, decl_line: int) -> dict | None:
        bucket = symbols_by_name.get(decl_name)
        if not bucket:
            return None
        if len(bucket) <= 8:
            for start_line, end_line, _, sym in bucket:
                if start_line <= decl_line <= end_line:
                    return sym
            return None
        indexed = sorted_buckets.get(decl_name)
        if indexed is None:
            bucket.sort(key=lambda item: item[0])
            starts = [item[0] for item in bucket]
            ends = [item[1] for item in bucket]
            orders = [item[2] for item in bucket]
            syms = [item[3] for item in bucket]
            max_ends: list[int] = []
            running = -1
            for end_line in ends:
                if end_line > running:
                    running = end_line
                max_ends.append(running)
            indexed = (starts, ends, orders, max_ends, syms)
            sorted_buckets[decl_name] = indexed
        starts, ends, orders, max_ends, syms = indexed
        idx = bisect_right(starts, decl_line) - 1
        best_order: int | None = None
        best_sym: dict | None = None
        while idx >= 0 and max_ends[idx] >= decl_line:
            if ends[idx] >= decl_line:
                order = orders[idx]
                if best_order is None or order < best_order:
                    best_order = order
                    best_sym = syms[idx]
            idx -= 1
        return best_sym

    for text_decl in source_decls:
        decl_line = text_decl["range"]["start"]["line"]
        decl_name = text_decl["name"].rsplit(".", 1)[-1]
        match = find_match(decl_name, decl_line)
        if match is None:
            all_symbols.append((text_decl, 0))
        else:
            match["_keyword"] = text_decl["_keyword"]
            if text_decl["_type"]:
                match["_type"] = text_decl["_type"]


def _fields_from_symbols(symbols: list[dict]) -> dict[str, list[tuple[str, str]]]:
    """Read structure/class fields and details already present in LSP symbols."""
    fields_map: dict[str, list[tuple[str, str]]] = {}

    def visit(symbol: dict) -> None:
        fields = []
        for child in symbol.get("children", []):
            if child.get("kind") not in {7, 8, "property", "field"}:
                continue
            name = child.get("name", "").rsplit(".", 1)[-1]
            detail = child.get("detail", "")
            if detail.startswith(f"{name} : "):
                detail = detail[len(name) + 3 :]
            fields.append((name, detail))
        if fields:
            fields_map[symbol.get("name", "")] = fields
        for child in symbol.get("children", []):
            visit(child)

    for symbol in symbols:
        visit(symbol)
    return fields_map


def _detect_tag(
    name: str, kind: str, type_sig: str, has_fields: bool, keyword: str | None
) -> str:
    """Determine the appropriate tag for a symbol."""
    if kind in {"struct", "structure"}:
        return "Struct"
    if kind == "class":
        return "Class"
    if keyword == "structure":
        return "Struct"
    if keyword == "class":
        return "Class"
    if has_fields:
        return "Class" if "→" in type_sig else "Struct"
    if name == "example":
        return "Ex"
    if keyword in {"theorem", "lemma"}:
        return "Thm"
    if type_sig and any(marker in type_sig for marker in ["∀", "="]):
        return "Thm"
    if type_sig and "→" in type_sig.replace(" → ", "", 1):  # More than one arrow
        return "Thm"
    return KIND_TAGS.get(kind, "Def")


def _build_outline_entry(
    sym: dict, type_sigs: dict, fields_map: dict, indent: int
) -> OutlineEntry | None:
    """Build a structured outline entry for a symbol."""
    name = sym["name"].strip()
    type_sig = sym.get("_type") or type_sigs.get(name, "") or sym.get("detail", "")
    fields = fields_map.get(name, [])

    tag = _detect_tag(
        name, sym.get("kind", ""), type_sig, bool(fields), sym.get("_keyword")
    )
    start = sym["range"]["start"]["line"] + 1
    end = sym["range"]["end"]["line"] + 1

    # Add fields as children for structs/classes
    children = [
        OutlineEntry(
            name=fname,
            kind="field",
            start_line=start,
            end_line=start,
            type_signature=ftype,
            children=[],
        )
        for fname, ftype in fields
    ]

    return OutlineEntry(
        name=name,
        kind=tag,
        start_line=start,
        end_line=end,
        type_signature=type_sig if type_sig else None,
        children=children,
    )


def _symbol_completeness(symbol: dict) -> tuple[int, int, int, int]:
    """Rank duplicate symbol records by the information they preserve."""
    sym_range = symbol.get("range")
    if sym_range:
        start = sym_range.get("start", {}).get("line", -1)
        end = sym_range.get("end", {}).get("line", start)
    else:
        start = -1
        end = -1
    signature = symbol.get("_type") or symbol.get("detail") or ""
    return (
        max(0, end - start),
        bool(signature),
        len(signature),
        len(symbol.get("children", ())),
    )


def _deduplicate_symbols(symbols: list[tuple[dict, int]]) -> list[tuple[dict, int]]:
    """Merge duplicate symbols by name and source position, preserving detail."""
    result: list[tuple[dict, int]] = []
    positions: dict[tuple[str, int], int] = {}
    for symbol, indent in symbols:
        name = symbol.get("name", "").strip()
        sym_range = symbol.get("range")
        start = sym_range.get("start", {}).get("line", -1) if sym_range else -1
        key = (name.rsplit(".", 1)[-1], start)
        existing_index = positions.get(key)
        if existing_index is None:
            positions[key] = len(result)
            result.append((symbol, indent))
            continue

        existing, existing_indent = result[existing_index]
        if _symbol_completeness(symbol) > _symbol_completeness(existing):
            preferred, fallback = symbol, existing
            preferred_indent = indent
        else:
            preferred, fallback = existing, symbol
            preferred_indent = existing_indent

        merged = None
        for field in ("_keyword", "_type", "detail"):
            if not preferred.get(field) and fallback.get(field):
                if merged is None:
                    merged = dict(preferred)
                merged[field] = fallback[field]
        if not preferred.get("children") and fallback.get("children"):
            if merged is None:
                merged = dict(preferred)
            merged["children"] = fallback["children"]
        result[existing_index] = (
            merged if merged is not None else preferred,
            preferred_indent,
        )

    return result


def _flatten_symbol_tree(
    symbols: list[dict], indent: int = 0
) -> list[tuple[dict, int]]:
    """Flatten LSP document symbols into ``(symbol, indent)`` pairs."""
    result: list[tuple[dict, int]] = []
    for sym in symbols:
        if isinstance(sym.get("kind"), int):
            sym["kind"] = SYMBOL_KIND_MAP.get(sym["kind"], "unknown")
        result.append((sym, indent))
        children = sym.get("children")
        if children:
            result.extend(_flatten_symbol_tree(children, indent + 1))
    return result


async def generate_outline_data(
    client: AsyncLeanLSPClient,
    path: str,
    max_declarations: int | None = None,
) -> FileOutline:
    """Generate structured outline data for a Lean file."""
    await client.reload_from_disk(path)
    content = client.content(path)
    cache_key = _outline_cache_key(client, path, content)
    if cached := _get_cached_outline(cache_key):
        return _with_max_declarations(cached, max_declarations)

    lines = content.splitlines()
    # Extract imports (handles both 'import X' and 'public import X')
    imports = []
    for line in lines:
        if "import" not in line:
            continue
        s = line.strip()
        if s.startswith("public import "):
            imports.append(s[14:])
        elif s.startswith("import "):
            imports.append(s[7:])

    source_decls = _extract_declarations_from_lines(lines, 0, len(lines))

    # Document-symbol requests are barrier-gated by default. Lean can answer
    # from the current document snapshot, so don't wait for full elaboration.
    symbols = await client.document_symbols(path, fresh=False)
    # Flatten symbol tree, converting numeric LSP kinds to names.
    all_symbols = _flatten_symbol_tree(symbols)

    # Document symbols can omit declarations or their details while Lean is
    # elaborating. Merge source-scan records by source range so reported LSP
    # symbols are enriched instead of duplicated.
    _merge_source_declarations(all_symbols, source_decls)

    all_symbols = _deduplicate_symbols(all_symbols)

    type_sigs: dict[str, str] = {}
    fields_map = _fields_from_symbols(symbols) if symbols else {}

    # Build declarations list
    declarations = []
    for sym, indent in all_symbols:
        if (
            sym.get("kind") in METHOD_KIND
            or sym.get("_keyword")
            or sym.get("kind") == "namespace"
            or sym.get("kind") in {"struct", "structure", "class"}
        ):
            entry = _build_outline_entry(sym, type_sigs, fields_map, indent)
            if entry:
                declarations.append(entry)

    declarations.sort(key=lambda entry: entry.start_line)

    outline = FileOutline(imports=imports, declarations=declarations)
    # Do not freeze a syntax-only snapshot in the cache while Lean is still
    # producing symbol details. A later call can then pick up signatures that
    # have become available, without making the first call wait for them.
    has_unreported_scoped_symbols = not symbols and bool(
        _SCOPED_SYMBOL_RE.search(content)
    )
    has_unresolved_details = any(
        (sym.get("kind") in METHOD_KIND or sym.get("_keyword"))
        and not (sym.get("_type") or sym.get("detail"))
        for sym, _ in all_symbols
    )
    if not has_unreported_scoped_symbols and not has_unresolved_details:
        _store_cached_outline(cache_key, outline)
    return _with_max_declarations(outline, max_declarations, copy=False)
