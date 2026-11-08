"""Discipline tool implementation for aliasing XOR mutation (AXM) violations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, override

from pydantic import BaseModel, ConfigDict

from dr_agent.tools.base import (
    DisciplineTool,
    Instrumentation,
    Occurrence,
    normalise_path,
)

if TYPE_CHECKING:
    from dr_agent.models import InstrumentationReport

_AXM_VIOLATION_INSTRUCTIONS = """\
# Aliasing XOR Mutation (AXM) violations

Rust references require upholding the aliasing XOR mutation invariant: data may either
have multiple shared readers (`&T`) or a single exclusive writer (`&mut T`), but never
both concurrently.

In translated C code, raw pointers often alias each other while performing interleaved
writes. When an invalidated pointer is subsequently dereferenced (read or written),
the dynamic analysis flags an AXM violation.

The repair is to restructure the pointer access patterns to satisfy Rust borrow rules:
1. Split borrows: if pointers access disjoint regions or fields, ensure the borrow
   checker can verify their independence (e.g. using disjoint slice indexing or
   separate subfields).
2. Use non-overlapping indexing: instead of multiple aliased mutable pointers, keep a
   single base slice or buffer and index into it.
3. Eliminate interleaved writes across aliases: ensure writes finish before derived
   aliases are read, or avoid retaining multiple active references to the same memory.

## Reading an occurrence

Each occurrence is `<location>: invalid <read|write> through <pointer> (<loc>)`, then
one line per cause: `caused by the write at <loc> through <pointer> (<loc>)`. The
location after a pointer is where it got its value: an assignment, the call that
passed it, or, for a pointer that came from outside (FFI), its first use. A temporary
is named after the pointer it was computed from (`a temporary from `p``).
`derived from <pointer>` names the pointer the accessed one was obtained from, when
the write invalidated that one rather than the accessed pointer itself. The two
pointers were live over the same memory at the same time, which references do not
allow: the repair belongs at their origins, which can be in other functions than the
access.

A cause can also be `outside the field it was borrowed from at <loc>`: the pointer
was obtained from a struct field at `<loc>`, and the access reaches memory outside
that field (a header before it, the struct around it, or the next fields used as an
array). A reference to a field cannot do that: keep a pointer to the whole object,
or make the fields an array. Up to three causes are listed; the rest are counted.

## Constraints

- Work only inside the workspace named below. A copy of this project may exist
  elsewhere on the machine; it is not yours to read or change.
- Preserve observable behaviour exactly. The test suite must still pass.
- Do not change the signature of any exported (`#[no_mangle] pub extern "C"`)
  function. This crate is a library and its public API is fixed.
- Keep the change scoped to the target below and to the code at the locations its
  occurrences name: where each pointer got its value and where the invalidating
  write is. These can be in other functions or files than the target; change them
  when that is where the two pointers start to overlap. Do not restructure
  unrelated code, reformat the file, or 'improve' anything you were not asked about.
"""


MAX_CAUSES = 3
"""Causes listed per site; the rest are counted."""


class AxmCause(BaseModel):
    """Why the pointer accessed at a site was invalid.

    `by_site` is the invalidating write; `pointer` is the accessed pointer and
    `by_pointer` the one the write went through, each with the location where it
    got its value. A temporary also names the pointer it derives from
    (`pointer_from`, `by_pointer_from`). When the write invalidated a pointer the
    accessed one derives from, rather than the accessed one itself, `hit` names it
    (with `hit_site`, `hit_from`). Instead of a write, `outside` is set when the
    access left the field the pointer was borrowed from, at that location. Any
    part the analyzer did not record is empty.
    """

    model_config = ConfigDict(frozen=True)

    by_site: str = ""
    pointer: str = ""
    pointer_site: str = ""
    by_pointer: str = ""
    by_pointer_site: str = ""
    pointer_from: str = ""
    by_pointer_from: str = ""
    hit: str = ""
    hit_site: str = ""
    hit_from: str = ""
    outside: str = ""


def _pointer(name: str, site: str, derived_from: str = "") -> str | None:
    """A pointer as the agent can find it: its name and where it got its value.

    A temporary has no name to find; the named pointer it derives from stands in.
    """
    if name.startswith("<"):
        shown = "a temporary"
        if derived_from and not derived_from.startswith("<"):
            shown += f" from `{derived_from}`"
    elif name:
        shown = f"`{name}`"
    else:
        shown = "a pointer" if site else ""
    if not shown:
        return None
    return f"{shown} ({site})" if site else shown


def _accessed(cause: AxmCause) -> str | None:
    """The accessed pointer and, when the write invalidated another, that one."""
    own = _pointer(cause.pointer, cause.pointer_site, cause.pointer_from)
    hit = _pointer(cause.hit, cause.hit_site, cause.hit_from)
    if hit is None:
        return own
    return f"{own or 'a pointer'}, derived from {hit}"


def _cause(cause: AxmCause) -> str:
    """`caused by the write at <loc> through <pointer> (<loc>)`, or the field
    the access left."""
    if cause.outside:
        return f"outside the field it was borrowed from at {cause.outside}"
    line = "caused by the write"
    if cause.by_site:
        line += f" at {cause.by_site}"
    writer = _pointer(cause.by_pointer, cause.by_pointer_site, cause.by_pointer_from)
    return f"{line} through {writer}" if writer else line


class AxmViolationOccurrence(Occurrence):
    """AXM (aliasing XOR mutation) violation observed at runtime."""

    access: str = "read"
    causes: tuple[AxmCause, ...] = ()
    more_causes: int = 0
    """Causes beyond those in `causes`, which keeps at most `MAX_CAUSES`."""

    def details(self, indent: str = "  ") -> str:
        """The access and its causes, one per line, without the site.

        What every cause shares (the accessed pointer, and the one it derives
        from) is on the first line; otherwise each cause line starts with it.
        """
        if not self.causes:
            return f"invalid {self.access} dereference"
        accessed = [_accessed(c) for c in self.causes]
        shared = accessed[0] if len(set(accessed)) == 1 else None

        first = f"invalid {self.access}"
        if shared:
            first += f" through {shared}"
        lines = [first]
        for cause, own in zip(self.causes, accessed, strict=True):
            line = _cause(cause)
            if not shared and own:
                line = f"through {own}: {line}"
            lines.append(indent + line)
        if self.more_causes:
            plural = "s" if self.more_causes > 1 else ""
            lines.append(f"{indent}and {self.more_causes} more cause{plural}")
        return "\n".join(lines)

    @override
    def describe(self) -> str:
        span = self.span
        if span.line is not None and span.column is not None:
            where = f"{normalise_path(self.file)}:{span.line}:{span.column}"
        else:
            where = f"{normalise_path(self.file)}@{span.identity()}"
        return f"{where}: {self.details()}"


_CHECK_SCRIPT = ".scripts/check_axm.sh"


class AxmViolationTool(DisciplineTool):
    """Discipline tool for resolving aliasing XOR mutation (AXM) violations."""

    name = "axm-violation"
    instructions = _AXM_VIOLATION_INSTRUCTIONS
    workspace_files = (_CHECK_SCRIPT,)

    def __init__(
        self, instrumentation: Instrumentation, *, debuginfo: bool = True
    ) -> None:
        self.instrumentation = instrumentation
        self.debuginfo = debuginfo
        """Whether the agent's check script builds with debug info, as the gate does."""

    @override
    def report(self, project: Path) -> InstrumentationReport:
        return self.instrumentation.report(project)

    @override
    def scaffold_workspace(
        self, workspace: Path, *, repo_root: Path | None = None
    ) -> None:
        if repo_root is None:
            repo_root = Path(__file__).resolve().parents[4]
        script_path = workspace / _CHECK_SCRIPT
        script_path.parent.mkdir(parents=True, exist_ok=True)
        flags = "" if self.debuginfo else " --no-debuginfo"
        content = f"""\
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(dirname "$(realpath "${{BASH_SOURCE[0]}}")")"
PROJECT_DIR="$(realpath "$SCRIPT_DIR/..")"
DR_AGENT_REPO="${{PROCTOR_DR_AGENT_ROOT:-{repo_root}}}"

exec uv run --directory "$DR_AGENT_REPO" \\
    axm-violation-analyzer --rust-project "$PROJECT_DIR"{flags} "$@"
"""
        script_path.write_text(content, encoding="utf-8")
        script_path.chmod(0o755)

    @override
    def verification_command(self, target: Any) -> str | None:
        cmd = _CHECK_SCRIPT
        if getattr(target, "function", None):
            cmd += f" --function {target.function}"
        return cmd
